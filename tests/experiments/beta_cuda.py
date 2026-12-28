"""Opt-in, bounded end-to-end CUDA check using only newly generated weights and data."""
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[2] / "build/reforge/experiments/cuda"
STOP = ROOT / "STOP"
DEVICE = "cuda:0"
BUDGET = 512 << 20
SEED = 1537


class Guard:
    def __init__(self):
        self.start = time.monotonic()
        self.latest = 0
        self.samples = []

    def check(self, *, initial=False):
        from forge.monitor import gpus

        if os.path.lexists(STOP) or time.monotonic() - self.start > 120:
            raise RuntimeError("The project STOP marker is present or the check exceeded its budget.")
        cards = gpus()
        if not cards or cards[0]["index"] != 0:
            raise RuntimeError("No telemetry for device 0.")
        gpu = cards[0]
        if (not gpu["processes_known"] or any(p["pid"] != os.getpid() for p in gpu["processes"])
                or gpu["throttle"] is not False
                or any(gpu[k] is None for k in ("temp", "free", "power", "util"))
                or gpu["temp"] >= (55 if initial else 68) or gpu["free"] < (4 << 30)
                or initial and (gpu["util"] > 8 or gpu["power"] > 80)):
            raise RuntimeError("GPU is busy, too warm or not reliably monitored.")
        self.samples.append({k: gpu[k] for k in ("name", "driver", "temp", "power", "util", "free")})
        self.latest = time.monotonic()

    def control(self):
        if time.monotonic() - self.latest >= 0.25:
            self.check()
        return "run"


def initialize(guard):
    import torch

    guard.check(initial=True)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Check the installed CUDA runtime and device selection.")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.memory.set_per_process_memory_fraction(BUDGET / total, device=0)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is required by this experiment.")


def verify_stream(root, guard):
    from forge import ml

    options = dict(device=DEVICE, threads=1, chat=False, max_tokens=6, seed=SEED, temperature=0.85, top_k=32)
    results = []
    for path in (ml.resolve_checkpoint(root / "teacher"), ml.resolve_checkpoint(root / "student"),
                 root / "portable"):
        guard.check()
        events = []
        answer = ml.generate(path, "Число после 25?", options, events.append, guard.control)
        if (not events or answer["device"] != DEVICE or not 0 < answer["peak_vram_bytes"] <= BUDGET
                or [e["token_id"] for e in events] != answer["output_ids"]):
            raise RuntimeError("Incomplete CUDA stream.")
        results.append({k: answer[k] for k in ("output_ids", "peak_vram_bytes", "ttft_ms", "tps")})
    if results[1]["output_ids"] != results[2]["output_ids"]:
        raise RuntimeError("The merged model changed the stream.")
    guard.check()
    return dict(options=options, results=results, samples=guard.samples)


def run(root, guard):
    import torch
    from forge import data, ml
    from forge.data.common import sha256

    train = dict(device=DEVICE, precision="bf16", threads=1, mode="sft", seed=SEED,
                 batch_size=2, steps=4, whole_examples=True, save_interval=0, save_seconds=0,
                 eval_interval=2, eval_batches=1, warmup_steps=1, keep=6)
    raw = root / "examples.jsonl"
    rows = [dict(question=f"Число после {i}?", answer=f"Это {i+1}.",
                 split="train" if i < 16 else "val", synthetic=True,
                 origin=dict(generator="beta_cuda.py", index=i)) for i in range(20)]
    raw.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf8")
    review, docs, tok, pack = (root / name for name in ("review", "docs", "tok", "pack"))
    data.prepare([raw], review, dict(near_dedup=False, val_pct=0, test_pct=0))
    checked = []
    for row in data.documents(review)["items"]:
        expected = rows[row["id"] - 1]
        if (row["split"] != expected["split"] or row.get("origin") != expected["origin"]
                or row["messages"] != [dict(role="user", content=expected["question"]),
                                       dict(role="assistant", content=expected["answer"])]):
            raise RuntimeError("Unexpected local test fixture.")
        checked.append(row["id"])
    if len(checked) != 20:
        raise RuntimeError("Incomplete test dataset.")
    data.revise(review, docs, {"approve": checked})
    info = data.train_tokenizer(docs, tok, dict(algorithm="byte_bpe", vocab_size=352))
    data.tokenize(docs, tok, pack)
    sources = [dict(id="beta-fixture", path=pack)]
    config = dict(ml.presets(info["vocab_size"])["tiny"], context=64, kv_heads=1)
    estimate = ml.estimate(config, train)
    guard.check()
    events, commands = [], {1: "save", 2: "pause"}

    def control():
        guard.control()
        last = next((e["step"] for e in reversed(events) if e["type"] == "metric"), 0)
        return commands.pop(last, "run")

    directory = root / "teacher"
    partial = ml.train(directory, config, train, sources, tok, events.append, control)
    if (partial["status"] != "paused" or partial["step"] != 2 or commands
            or not any(v["manual"] and v["step"] == 1 for v in ml.list_checkpoints(directory))):
        raise RuntimeError("Pause or manual checkpoint failed.")
    student = ml.resolve_checkpoint(directory)
    initial = sha256(student / "model.safetensors")
    guard.check()
    full = ml.train(directory, config, train, sources, tok, events.append, guard.control, resume=student)
    teacher = ml.resolve_checkpoint(directory)
    if (full["step"] != 4 or full["tokens"] <= partial["tokens"]
            or sha256(teacher / "model.safetensors") == initial):
        raise RuntimeError("No progress after resume.")
    options = dict(device=DEVICE, threads=1, max_tokens=6, seed=SEED, temperature=0)
    answer = ml.generate(teacher, "Число после 25?", options, control=guard.control)
    if not answer["probabilities"] or answer["device"] != DEVICE:
        raise RuntimeError("Missing inference data.")
    cache = root / "teacher-targets"
    guard.check()
    settings = dict(method="topk", k=8, temperature=2.0, device=DEVICE, threads=1, max_cache_bytes=2 << 20)
    targets = ml.prepare_distillation(cache, teacher, student, sources, settings, control=guard.control)
    if not targets["verified"] or targets["documents"] != 16:
        raise RuntimeError("Incomplete teacher cache.")
    guard.check()
    tuning = dict(train, steps=2, mode="lora_sft", objective="topk", rank=4, gradient_checkpointing=True,
                  qlora=True, precision="fp16")
    tuned = ml.train(root / "student", config, tuning, sources, tok, control=guard.control,
                     base=student, distillation=cache)
    metric = tuned["metrics"]
    if (tuned["step"] != 2 or tuned["nf4_weights_bytes"] <= 0 or not tuned["supervised_tokens"]
            or not all(math.isfinite(metric[k]) for k in ("loss", "kl_loss", "ce_loss"))):
        raise RuntimeError("Invalid student update.")
    checkpoint = Path(tuned["checkpoint"])
    export = root / "portable"
    result = ml.export_model(checkpoint, export, merge=True, control=guard.control)
    before = ml.generate(checkpoint, "Число после 25?", options, control=guard.control)
    after = ml.generate(export, "Число после 25?", options, control=guard.control)
    if (not result["verified"] or before["output_ids"] != after["output_ids"]
            or sha256(student / "model.safetensors") != initial):
        raise RuntimeError("Merge verification or source immutability failed.")
    torch.cuda.synchronize()
    guard.check()
    peaks = [x["peak_vram_bytes"] for x in (partial, full, answer, tuned, before, after)]
    if not all(0 < x <= BUDGET for x in peaks):
        raise RuntimeError("Unexpected memory use.")
    return dict(torch=str(torch.__version__), cuda=torch.version.cuda, seed=SEED, cap=BUDGET,
                parameters=estimate["parameters"], train=train, tune=tuning, peak_vram_bytes=peaks,
                saved_step=1, paused_step=partial["step"], completed_step=full["step"],
                teacher_metrics=full["metrics"], student_metrics=metric, cache_bytes=targets["cache_data_bytes"],
                supervised_tokens=targets["supervised_tokens"], output_tokens=answer["output_tokens"],
                ttft_ms=answer["ttft_ms"], nf4_bytes=tuned["nf4_weights_bytes"],
                merge_max_abs_error=result["max_abs_error"], identical_output_ids=True,
                elapsed=time.monotonic() - guard.start, samples=guard.samples)


def main():
    verify = len(sys.argv) == 3 and sys.argv[1] == "--verify" and re.fullmatch(r"cuda-[a-z0-9_]+", sys.argv[2])
    if (sys.argv[1:] != ["--run"] and not verify) or os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise SystemExit("Explicit --run and CUDA_VISIBLE_DEVICES=0 required.")
    if not ROOT.is_absolute() or ROOT.resolve() != ROOT:
        raise RuntimeError("The isolated scratch path is unavailable.")
    ROOT.mkdir(parents=True, exist_ok=True)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", RAYON_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false", OPENBLAS_NUM_THREADS="1",
                      HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", CUDA_DEVICE_ORDER="PCI_BUS_ID",
                      HF_HOME=str(ROOT / "hf"), TORCH_HOME=str(ROOT / "torch"),
                      FORGE_AI_ROOT=str(ROOT / "ai"), FORGE_HOME=str(ROOT / "library"),
                      FORGE_CACHE=str(ROOT / "cache"), FORGE_SESSION_DIR=str(ROOT / "session"),
                      TEMP=str(ROOT), TMP=str(ROOT), CUDA_CACHE_PATH=str(ROOT / "cuda"))
    guard = Guard()
    for _ in range(3):
        guard.check(initial=True)
        time.sleep(0.4)
    path = ROOT / sys.argv[2] if verify else Path(tempfile.mkdtemp(dir=ROOT, prefix="cuda-"))
    if path.resolve() != path or not path.is_dir():
        raise RuntimeError("Invalid experiment directory.")
    initialize(guard)
    if not verify:
        result = run(path, guard)
        (path / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), "utf8")
    stream = verify_stream(path, guard)
    with (path / f"stream-{time.time_ns()}.json").open("x", encoding="utf8") as file:
        json.dump(stream, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(path.name, stream["results"])


if __name__ == "__main__":
    main()
