"""Bounded local model client. No DNS, forwarded credentials, proxies, tools or redirects."""
import json
import math
import re
import time
from contextlib import contextmanager

import httpx

from .data.common import checkpoint
from .myai import read_external
from .planning import checkpoint_for, model_with_weights, number
from .store import title


def local_url(raw):
    match = re.fullmatch(r"http://(localhost|127\.0\.0\.1|\[::1\]):([0-9]{1,5})(?:/v1)?/?", str(raw).strip(), re.I)
    if not match or not 1 <= int(match[2]) <= 65535:
        raise ValueError("Нужен адрес локального сервера вида http://127.0.0.1:1234/v1.")
    host = "[::1]" if match[1] == "[::1]" else "127.0.0.1"
    return f"http://{host}:{int(match[2])}/v1"


def model_name(raw):
    value = title(raw)
    if any(ord(c) < 32 for c in value) or re.search(r"(?:https?://|[?&#]|(?:hf_|sk-)[\w-]{15,})", value):
        raise ValueError("Укажите локальное имя модели без URL, параметров или ключа.")
    return value


def external_guard(store):
    # A server outside Forge can lazily load a model onto a GPU on the first POST.
    if (read_external() or {}).get("status") == "running":
        raise ValueError("Идёт внешнее обучение MyAI. Для генерации выберите небольшой GGUF на CPU.")
    with store.connection() as db:
        if db.execute("SELECT 1 FROM jobs WHERE status='running' AND device!='cpu' AND kind IN ('train','benchmark')").fetchone():
            raise ValueError("Дождитесь окончания обучения перед обращением к локальному серверу.")


def configured_endpoint(store, control=None):
    settings = store.settings()
    if not settings.get("local_model"):
        raise ValueError("Сначала выберите модель локального сервера в настройках.")
    external_guard(store)
    return Endpoint(settings["endpoint"], settings["local_model"], control=control)


class LocalError(ValueError):
    def __init__(self, status):
        self.status = status
        detail = {
            400: "Проверьте шаблон, параметры и размер контекста.",
            401: "Проверьте локальный режим авторизации.",
            403: "Сервер запретил запрос.",
            404: "Проверьте имя загруженной модели и поддержку /v1.",
            429: "Локальный сервер занят.",
            503: "Модель ещё не готова.",
        }
        super().__init__(f"Ошибка локального сервера HTTP {status}. " + detail.get(status, "Проверьте состояние модели."))


def count(value):
    return value if type(value) is int and 0 <= value < 10**9 else None


def rate(value):
    return value if type(value) in (float, int) and math.isfinite(value) and value >= 0 else None


def decode_json(raw):
    try:
        payload = json.loads(raw)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ValueError("Локальный сервер вернул повреждённый JSON.") from exc
    if not isinstance(payload, dict) or payload.get("error"):
        raise ValueError("Сервер сообщил об ошибке. Проверьте модель и шаблон диалога.")
    return payload


class Endpoint:
    def __init__(self, endpoint, model, options=None, *, token=None, control=None, backend="api", context=4096):
        self.url = local_url(endpoint)
        self.model = model_name(model) if model else ""
        self.options = options or {}
        self.backend = backend
        self.control = control
        self.token = token
        self.load_seconds = 0.0
        self.manifest = {"config": {"context": context}}
        self.codec = None

    @contextmanager
    def response(self, route, body=None, timeout=90):
        headers = {"Accept-Encoding": "identity"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        try:
            with httpx.Client(trust_env=False, follow_redirects=False, timeout=httpx.Timeout(timeout, connect=2)) as client:
                with client.stream("GET" if body is None else "POST", self.url + route, headers=headers, json=body) as r:
                    if r.status_code != 200:
                        raise LocalError(r.status_code)
                    if r.headers.get("content-encoding", "identity") != "identity":
                        raise ValueError("Локальный сервер прислал сжатый ответ. Отключите сжатие.")
                    yield r
        except httpx.TimeoutException as exc:
            raise ValueError("Сервер не успел ответить. Проверьте загрузку модели и контекст.") from exc
        except httpx.HTTPError as exc:
            raise ValueError("Локальный сервер недоступен. Проверьте адрес и запустите модель.") from exc

    @staticmethod
    def packets(response, deadline):
        stream = "text/event-stream" in response.headers.get("content-type", "").lower()
        pending = bytearray()
        size = 0
        for chunk in response.iter_raw():
            size += len(chunk)
            if size > 8 << 20 or time.monotonic() > deadline:
                raise ValueError("Превышен лимит объёма или времени ответа локальной модели.")
            pending.extend(chunk)
            if stream:
                while b"\n" in pending:
                    line, _, pending = pending.partition(b"\n")
                    if line.startswith(b"data:"):
                        raw = line[5:].strip()
                        if raw == b"[DONE]":
                            return
                        if raw:
                            yield decode_json(raw)
        if pending.strip():
            raw = pending.removeprefix(b"data:").strip() if stream else pending
            if raw and raw != b"[DONE]":
                yield decode_json(raw)

    def models(self, timeout=5):
        with self.response("/models", timeout=timeout) as r:
            packet = next(self.packets(r, time.monotonic() + timeout), {})
        raw = packet.get("data")
        if not isinstance(raw, list):
            raise ValueError("Сервер не предоставил список моделей.")
        return [model_name(entry["id"]) for entry in raw[:128] if isinstance(entry, dict) and entry.get("id")]

    def complete(self, messages, options):
        if options.get("model") and options["model"] != self.model:
            raise ValueError("Настройки сервера изменились. Начните с новой версии набора.")
        result = self.generate(messages, options, control=self.control)
        if result["finish_reason"] == "stopped":
            checkpoint(self.control)
        if not result["text"].strip():
            raise ValueError("Модель не вернула текст ответа.")
        return result["text"]

    def generate(self, prompt, options=None, emit=None, control=None, *, structured=False, logprobs=False):
        o = self.options | (options or {})
        if not self.model:
            raise ValueError("Выберите имя модели локального сервера.")
        turns = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
        if o.get("system"):
            turns.insert(0, {"role": "system", "content": o["system"]})
        if any(m.get("role") not in ("system", "user", "assistant") or not isinstance(m.get("content"), str)
               for m in turns) or sum(len(m["content"]) for m in turns) > 400_000:
            raise ValueError("Недопустимый формат или длина диалога.")
        limit = number(o.get("max_tokens", 256), 1, 32768, "Лимит ответа", integer=True)
        timeout = number(o.get("timeout", 120), 1, 1800, "Тайм-аут")
        body = dict(model=self.model, messages=turns, max_tokens=limit,
                    temperature=number(o.get("temperature", .5), 0, 10, "Температура"),
                    top_p=number(o.get("top_p", .95), 1e-6, 1, "Top-p"),
                    seed=number(o.get("seed", 42), 0, 2**53-1, "Seed", integer=True),
                    stream=True, stream_options={"include_usage": True})
        if self.backend == "llama.cpp":
            body.update(top_k=number(o.get("top_k", 40), 0, 1_048_576, "Top-k", integer=True),
                        min_p=number(o.get("min_p", 0), 0, 1, "Min-p"),
                        repeat_penalty=number(o.get("repetition_penalty", 1.1), .1, 10, "Штраф за повтор"),
                        chat_template_kwargs={"enable_thinking": False})
        if o.get("stop"):
            stops = o["stop"]
            if not isinstance(stops, list) or len(stops) > 32 or any(not isinstance(s, str) or not 1 <= len(s) <= 512 for s in stops):
                raise ValueError("Проверьте список стоп-строк.")
            body["stop"] = stops
        if structured:
            body["response_format"] = {"type": "json_object"}
        if logprobs:
            body.update(logprobs=True, top_logprobs=3)
        route = "/chat/completions"
        if self.backend == "llama.cpp" and o.get("chat") is False:
            route = "/completions"
            body["prompt"] = "\n".join(m["content"] for m in body.pop("messages"))
        checkpoint(control)
        start = time.monotonic()
        text, finish, first, scores, timings, usage = "", None, None, False, {}, {}
        chunks = 0
        with self.response(route, body, timeout) as response:
            for msg in self.packets(response, start + timeout):
                if control:
                    action = control()
                    if action == "pause":
                        from .data.common import Interrupted
                        raise Interrupted("pause")
                    if action == "stop":
                        finish = "stopped"
                        break
                if isinstance(msg.get("usage"), dict):
                    usage.update(msg["usage"])
                if isinstance(msg.get("timings"), dict):
                    timings.update(msg["timings"])
                if not msg.get("choices"):
                    continue
                choice = msg["choices"][0]
                finish = choice.get("finish_reason") or finish
                lp = choice.get("logprobs") or {}
                scores |= bool(lp.get("content") or lp.get("token_logprobs"))
                content = (choice.get("delta") or choice.get("message") or {}).get("content") or choice.get("text")
                if isinstance(content, str) and content:
                    first = first or time.monotonic()
                    chunks += 1
                    text += content
                    if len(text) > 512_000:
                        raise ValueError("Слишком длинный ответ сервера.")
                    if emit:
                        emit({"type": "token", "text": text, "chunks": chunks})
        if not finish:
            raise ValueError("Поток оборвался до завершения ответа. Повторите запрос.")
        elapsed = time.monotonic() - start
        n = count(usage.get("completion_tokens"))
        return dict(text=text, input_tokens=count(usage.get("prompt_tokens")), output_tokens=n,
                    tps=n / elapsed if n and elapsed else None, elapsed=elapsed, chunks=chunks,
                    prefill_tps=rate(timings.get("prompt_per_second")), decode_tps=rate(timings.get("predicted_per_second")),
                    cached_tokens=count(timings.get("cache_n")), prefill_tokens=count(timings.get("prompt_n")),
                    ttft_ms=(first - start) * 1000 if first else None, finish_reason=str(finish)[:32],
                    context=self.manifest["config"]["context"], device="cpu" if self.backend == "llama.cpp" else "server",
                    peak_vram_bytes=None, probabilities=[], truncated=None, logprobs=scores)


@contextmanager
def open_model(store, model, version, options, control):
    item = model_with_weights(store, model)
    if item["meta"].get("inference_only"):
        from .runners import llama_session
        with llama_session(item["meta"], options, control) as session:
            yield session
    else:
        from .ml import Session
        session = Session(checkpoint_for(store, model, version), options)
        try:
            yield session
        finally:
            del session.net
