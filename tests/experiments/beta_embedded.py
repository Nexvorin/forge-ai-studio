"""Exercise bytecode-only Forge in a throwaway tree using the packaged CPU interpreter."""
import json
import os
from pathlib import Path
import py_compile
import sys
import tempfile


def main():
    root = Path(__file__).resolve().parents[2] / "build/reforge/experiments/embedded"
    if not root.is_absolute() or root.resolve() != root:
        raise RuntimeError("A local project scratch directory is required.")
    root.mkdir(parents=True, exist_ok=True)
    dest = Path(tempfile.mkdtemp(dir=root, prefix="embedded-"))
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
                      FORGE_CACHE=str(dest / "cache"), FORGE_HOME=str(dest / "library"),
                      FORGE_AI_ROOT=str(dest / "ai"), TEMP=str(dest), TMP=str(dest),
                      HF_HOME=str(dest / "hf"), TORCH_HOME=str(dest / "torch"),
                      HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    sys.dont_write_bytecode = True
    project = Path(__file__).resolve().parents[2]
    for source in (project / "forge").rglob("*.py"):
        relative = source.relative_to(project)
        py_compile.compile(str(source), str(dest / relative.with_suffix(".pyc")), dfile=str(relative),
                           doraise=True)
    sys.path.insert(0, str(dest))
    from forge import data, ml
    from forge.ml.install_gguf import EMBEDDED
    from forge.ml.storage import versions

    if not EMBEDDED or versions()["cuda"] is not None or not Path(ml.__file__).is_relative_to(dest):
        raise RuntimeError("An embedded CPU runtime with no packaged source files is required.")
    # This fixed unit-test string is the complete training input.
    source = dest / "tiny.txt"
    source.write_text("A tiny beta model with a synthetic test sentence.\n" * 32, encoding="utf8")
    docs, tok, pack = (dest / name for name in ("docs", "tokenizer", "pack"))
    data.prepare([source], docs, dict(val_pct=0, test_pct=0, remove_repeated_lines=False))
    info = data.train_tokenizer(docs, tok, dict(algorithm="byte_bpe", vocab_size=300))
    data.tokenize(docs, tok, pack)
    config = ml.presets(info["vocab_size"])["tiny"]
    sources = [{"path": pack, "id": "synthetic-test"}]
    opts = dict(device="cpu", threads=1, steps=2, batch_size=1, eval_interval=0, seed=733)
    model = ml.train(dest / "base", config, opts, sources, tok)
    base = Path(model["checkpoint"])
    before = ml.generate(base, "A tiny", dict(chat=False, temperature=0, max_tokens=3, threads=1))
    hf = ml.export_model(base, dest / "hf", format="transformers")
    imported = ml.import_model(dest / "hf", dest / "imported")
    trained = ml.train(dest / "run", config, dict(opts, mode="lora", qlora=True, rank=4),
                       sources, tok, base=base)
    adapter = ml.export_model(Path(trained["checkpoint"]), dest / "adapter", format="adapter")
    attached = ml.attach_adapter(base, dest / "adapter", dest / "attached")
    if not all(x["verified"] for x in (hf, imported, adapter, attached, adapter["peft"])):
        raise RuntimeError("An interchange check failed.")
    result = dict(versions=versions(), parameters=hf["parameters"], steps=trained["step"],
                  input_tokens=before["input_tokens"], output_tokens=before["output_tokens"],
                  training_loss=trained["metrics"]["loss"], hf_error=hf["max_abs_error"],
                  peft_error=adapter["peft"]["max_abs_error"])
    (dest / "results.json").write_text(json.dumps(result, indent=2), "utf8")
    print(dest, result)


if __name__ == "__main__":
    main()
