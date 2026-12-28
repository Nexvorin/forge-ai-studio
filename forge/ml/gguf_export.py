"""Offline export via pinned llama.cpp, checked on a private CPU-only server."""
import math
import subprocess
import tempfile
import time
from pathlib import Path

import torch

from forge.data.common import checkpoint, local, progress, sha256
from forge.gguf import read_header
from forge.paths import AI
from forge.runners import checked_llama_archive, llama_binary, llama_session, server_env, server_process

from .install_gguf import HOME, REVISION, command
from .interchange import _hf_config, _save_hf
from .runtime import require_ram
from .storage import staged


# ggml tensor type, general.file_type and absolute tolerance on log probabilities.
TYPES = {
    "fp32": ("F32", 0, 0, 0.01),
    "fp16": ("F16", 1, 1, 0.05),
    "int8": ("Q8_0", 8, 7, 0.35),
    "int4": ("Q4_0", 2, 2, 2.0),
}
PROBES = ("Once upon a time", "Почему идёт дождь?", "x = 12 + 5\nprint(x)")


def _run(cmd, control, *, converting):
    checkpoint(control)
    with tempfile.TemporaryDirectory(dir=local(HOME), prefix="convert-") as scratch:
        env = server_env(True, Path(scratch))
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", RAYON_NUM_THREADS="1",
                   HF_HOME=scratch, FORGE_AI_ROOT=str(AI))
        _convert(cmd, env, control, converting)


def _convert(cmd, env, control, converting):
    start = time.monotonic()
    with (tempfile.TemporaryFile(dir=HOME) as log,
          server_process(cmd, cmd[0].parent, env, log=log) as proc):
        while proc.poll() is None:
            checkpoint(control)
            if time.monotonic() - start > 1800:
                raise ValueError("Конвертер GGUF не завершил работу за 30 минут.")
            try:
                proc.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                pass
        if proc.returncode:
            log.seek(max(0, log.tell() - 32_768))
            detail = log.read(32_768).lower()
            if b"bpe pre-tokenizer was not recognized" in detail:
                raise ValueError("В llama.cpp нет правил предварительного разбиения этого BPE. "
                                 "Для сохранения его токенизации выберите Forge или Transformers.")
            if b"no space left" in detail:
                raise ValueError("На диске закончилось место для промежуточных файлов GGUF.")
            if b"importerror" in detail or b"modulenotfounderror" in detail:
                raise ValueError("Компоненты конвертера GGUF недоступны. Проверьте окружение в docs/ENGINE.md.")
            if converting:
                raise ValueError("Конвертер llama.cpp не распознал архитектуру или токенизатор. "
                                 "Для собственного BPE выберите экспорт Forge или Transformers.")
            raise ValueError("llama-quantize не смог закодировать матрицы. Выберите FP16 или FP32.")


def _packet(endpoint, route, payload):
    with endpoint.response(route, payload, timeout=60) as response:
        return next(endpoint.packets(response, time.monotonic() + 60), {})


@torch.inference_mode()
def _verify(meta, net, codec, tolerance, control):
    options = {"device": "cpu", "threads": 1, "context": min(net.config["context"], 128)}
    worst, matches = 0.0, 0
    with llama_session(meta, options, control) as endpoint:
        # llama.cpp's native routes include token IDs alongside log probabilities.
        endpoint.url = endpoint.url.removesuffix("/v1")
        for text in PROBES:
            checkpoint(control)
            ids = codec.encode(text)
            tokens = _packet(endpoint, "/tokenize", dict(content=text, add_special=False, parse_special=False))
            if tokens.get("tokens") != ids or not 0 < len(ids) < options["context"]:
                raise ValueError("При переводе в GGUF изменилась токенизация контрольного текста.")
            request = dict(prompt=ids, n_predict=1, n_probs=16, temperature=-1.0, top_k=0, top_p=1.0,
                           min_p=0.0, repeat_penalty=1.0, cache_prompt=False, return_tokens=True,
                           post_sampling_probs=False)
            result = _packet(endpoint, "/completion", request)
            try:
                top = result["completion_probabilities"][0]["top_logprobs"]
                reference = net.eval()(torch.tensor([ids]), last=True)[0].log_softmax(-1)
                if (result.get("truncated") or len(top) != min(16, reference.numel())
                        or len({row["id"] for row in top}) != len(top)):
                    raise ValueError("Неполный ответ проверочного сервера GGUF.")
                for row in top:
                    idx = row["id"]
                    if type(idx) is not int or not 0 <= idx < reference.numel():
                        raise ValueError("Идентификатор токена GGUF выходит за пределы словаря модели.")
                    error = abs(reference[idx].item() - float(row["logprob"]))
                    if not math.isfinite(error):
                        raise ValueError("При проверке GGUF обнаружены NaN или Inf.")
                    worst = max(worst, error)
                matches += int(reference.argmax().item() == top[0]["id"])
            except (KeyError, IndexError, TypeError) as exc:
                raise ValueError("llama-server не вернул вероятности контрольных токенов.") from exc
    if worst > tolerance:
        raise ValueError("Отклонение логарифмов вероятностей GGUF выше допуска. "
                         f"Выберите более высокую точность. · {worst:.4g} > {tolerance}")
    return dict(verifier="llama-server CPU", probes=len(PROBES), argmax_matches=matches,
                logprob_max_abs_error=worst, tolerance=tolerance)


def export_gguf(source, dest, precision, net, codec, emit, control):
    if precision not in TYPES:
        raise ValueError("Для GGUF выберите FP32, FP16, INT8 или INT4.")
    if net.adapter:
        raise ValueError("Для экспорта GGUF объедините LoRA с базой в отдельной копии.")
    family = _hf_config(net.config, codec, "fp32")["model_type"]
    if family not in ("llama", "qwen2", "qwen3") or net.config["context"] < 64:
        raise ValueError("GGUF проверен для Llama, Qwen2 и Qwen3 с контекстом от 64 токенов.")
    if codec.kind != "tokenizers" or codec.algorithm != "byte_bpe":
        raise ValueError("Конвертер GGUF требует совместимый словарь ByteLevel BPE в tokenizer.json.")
    quant, matrix_type, file_type, tolerance = TYPES[precision]
    integer = precision in ("int8", "int4")
    if integer and any(v.ndim == 2 and v.size(1) % 32 for v in net.parameters()):
        raise ValueError("Для Q4_0 и Q8_0 ширина каждой матрицы должна быть кратна 32. Выберите FP16.")
    convert = command()
    # Fail before any conversion if the local CPU verifier was not provisioned.
    checked_llama_archive()
    count = sum(p.numel() for p in net.parameters())
    require_ram(count * 8 + (512 << 20))
    filename = f"model-{quant}.gguf"
    with staged(dest, count * (10 if integer else 8) + (192 << 20)) as stage:
        out = stage / filename
        with tempfile.TemporaryDirectory(dir=stage, prefix=".convert-") as tmp:
            scratch = Path(tmp)
            hf = scratch / "hf"
            hf.mkdir()
            # Do not pass any input repository, auto_map, external code or templates to the converter.
            _save_hf(hf, source, net, codec, "fp32")
            progress(emit, "Преобразование проверенных весов в GGUF", 2, 4)
            target = scratch / "model-F32.gguf" if integer else out
            _run([*convert, hf, "--outfile", target, "--outtype",
                  "f16" if precision == "fp16" else "f32"], control, converting=True)
            if integer:
                progress(emit, "Квантование GGUF · " + quant, 2, 4)
                with llama_binary("quantize") as quantizer:
                    _run([quantizer, "--pure", "--output-tensor-type", quant.lower(),
                          "--token-embedding-type", quant.lower(), target, out, quant, "1"], control, converting=False)
        progress(emit, "Проверка токенов и вероятностей в llama.cpp на CPU", 3, 4)
        checkpoint(control)
        meta = read_header(out)
        if (meta["config"]["architecture"] != family or meta["config"]["context"] != net.config["context"]
                or meta["parameters"] != count or meta["file_type"] != file_type or meta["eos_id"] != codec.eos_id
                or meta["config"]["vocab_size"] != net.config["vocab_size"] + net.config["vocab_padding"]):
            raise ValueError("Заголовок GGUF не соответствует конфигурации модели или типу экспорта.")
        if set(meta["matrix_types"]) != {str(matrix_type)}:
            raise ValueError("Фактическая точность матриц GGUF отличается от выбранного типа.")
        validation = _verify(meta, net, codec, tolerance, control)
        digest = sha256(out)
        checkpoint(control)
    return dict(format="gguf", path=str(dest), file=filename, precision=precision, quantization=quant,
                packed_bytes=meta["bytes"], files={filename: digest}, verified=True, config=net.config,
                parameters=count, converter_revision=REVISION, matrix_types=meta["matrix_types"], **validation)
