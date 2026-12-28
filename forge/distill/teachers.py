"""Teacher connections are versioned by value when a study starts."""
import json
import time
from contextlib import contextmanager

from .. import ml
from ..data.common import checkpoint
from ..data.review import strict_json
from ..local import Endpoint, LocalError, external_guard, local_url, model_name, open_model
from ..paths import identifier
from ..planning import checkpoint_for, model_with_weights, number
from ..runners import STRATA_DISABLED, installation
from ..store import dump, log, new_id, title


def text(value, limit=4096):
    if not isinstance(value, str) or len(value) > limit or "\x00" in value:
        raise ValueError(f"Ожидался текст длиной до {limit} символов.")
    return value.strip()


def pin(store, key, version):
    model = model_with_weights(store, key)
    meta = model["meta"]
    if meta.get("inference_only"):
        return "last", None
    folder = checkpoint_for(store, key, version, verify=False)
    manifest = ml.describe(folder)
    return folder.name if meta.get("job_id") else "last", manifest["files"]["model.safetensors"]


def profile(store, p):
    backend = p.get("backend", "forge")
    model, version, endpoint = p.get("model"), p.get("checkpoint") or "last", None
    hardware, fingerprint, info = "cpu", None, {}
    if backend == "forge":
        item = model_with_weights(store, model)
        version, fingerprint = pin(store, model, version)
        meta = item["meta"]
        config = meta["config"]
        info = dict(family=meta.get("family") or config.get("family"),
                    architecture=config.get("architecture") or config.get("family"),
                    max_context=config["context"], parameters=meta.get("parameters"),
                    quantization=meta.get("quantization"), format=meta.get("format", "Safetensors"),
                    backend=meta.get("backend", "Forge"), tokenizer_hash=meta.get("tokenizer_hash"),
                    template=meta.get("has_template"), source_license=meta.get("license"))
        if not meta.get("inference_only"):
            hardware = p.get("device", "cpu")
            if hardware not in ("cpu", "cuda", "cuda:0"):
                raise ValueError("Выберите CPU или первую видеокарту.")
        else:
            info["max_context"] = min(config["context"], 32768)
    elif backend == "api":
        endpoint, model = local_url(p["endpoint"]), model_name(model)
        info = dict(backend="Локальный API", max_context=None, format=None)
    elif backend == "strata":
        raise ValueError(STRATA_DISABLED)
    else:
        raise ValueError("Неизвестный способ подключения учителя.")
    opts = p.get("options", {})
    maximum = info["max_context"] or 131072
    context = number(opts.get("context") or min(maximum, 4096), min(64, maximum),
                     maximum, "Контекст", integer=True)
    options = dict(context=context, device=hardware,
                   threads=number(opts.get("threads", 2), 1, 128, "Потоки", integer=True),
                   temperature=number(opts.get("temperature", .65), 0, 2, "Температура"),
                   top_p=number(opts.get("top_p", .95), 1e-6, 1, "Top-p"),
                   top_k=number(opts.get("top_k", 40), 0, 32768, "Top-k", integer=True),
                   max_tokens=number(opts.get("max_tokens", min(256, context//2)), 1,
                                     min(32768, context-1), "Длина ответа", integer=True),
                   seed=number(opts.get("seed", 42), 0, 2**31-1, "Seed", integer=True),
                   system=text(opts.get("system", ""), 8192), chat=True)
    return dict(backend=backend, model=model, device=hardware, checkpoint=version, weights=fingerprint,
                endpoint=endpoint, info=info, options=options, specialization=title(p.get("specialization") or "Универсальный"),
                license=text(p.get("license", "") or info.get("source_license") or "", 2000),
                priority=number(p.get("priority", 1), 1, 100, "Приоритет", integer=True),
                ram_gb=number(p["ram_gb"], .1, 2048, "RAM") if p.get("ram_gb") is not None else None,
                vram_gb=number(p["vram_gb"], .1, 256, "VRAM") if p.get("vram_gb") is not None else None)


def teacher_record(row):
    return dict(id=row["id"], name=row["name"], **json.loads(row["meta"]),
                probe=json.loads(row["probe"]) if row["probe"] else None, updated=row["updated"])


def teacher(store, key):
    with store.connection() as db:
        row = db.execute("SELECT * FROM teachers WHERE id=?", (identifier(key),)).fetchone()
        if not row:
            raise ValueError("Профиль учителя не найден.")
        return teacher_record(row)


def teacher_action(store, action, p):
    if action == "teacher_list":
        with store.connection() as db:
            items = [teacher_record(r) for r in db.execute("SELECT * FROM teachers ORDER BY updated DESC")]
        return dict(teachers=items, installation=installation())
    if action == "teacher_delete":
        with store.connection(write=True) as db:
            if not db.execute("DELETE FROM teachers WHERE id=?", (identifier(p["id"]),)).rowcount:
                raise ValueError("Подключение уже удалено.")
            log(db, "Удалено подключение учителя. Файлы модели сохранены.")
        return {"removed": True}
    if action != "teacher_save":
        raise ValueError("Неизвестное действие с учителем.")
    key = identifier(p["id"]) if p.get("id") else new_id()
    now = time.time()
    meta = profile(store, p)
    name = title(p["name"])
    with store.connection(write=True) as db:
        if p.get("id"):
            if not db.execute("UPDATE teachers SET name=?,meta=?,updated=?,probe=NULL WHERE id=? AND updated=?",
                              (name, dump(meta), now, key, p.get("updated"))).rowcount:
                raise ValueError("Настройки уже изменились. Откройте профиль заново.")
        else:
            db.execute("INSERT INTO teachers(id,name,meta,created,updated) VALUES(?,?,?,?,?)",
                       (key, name, dump(meta), now, now))
        log(db, "Сохранён учитель · " + name)
    return teacher(store, key)


@contextmanager
def connect(ctx, t):
    options = t["options"]
    checkpoint(ctx.control)
    if t["backend"] == "forge":
        if pin(ctx.store, t["model"], t["checkpoint"])[1] != t["weights"]:
            raise ValueError("Версия учителя изменилась. Укажите исходную контрольную точку.")
        with open_model(ctx.store, t["model"], t["checkpoint"], options, ctx.control) as model:
            yield model
    elif t["backend"] == "strata":
        # A profile made by an earlier release cannot authorize a new process.
        raise ValueError(STRATA_DISABLED)
    else:
        external_guard(ctx.store)
        client = Endpoint(t["endpoint"], t["model"], options, control=ctx.control, context=options["context"])
        if client.model not in client.models():
            raise ValueError("Выбранной модели нет в списке локального сервера.")
        yield client


def ask(model, prompt, control, **options):
    structured = options.pop("structured", False)
    if isinstance(model, Endpoint):
        return model.generate(prompt, options, control=control, structured=structured and model.backend == "llama.cpp")
    return model.generate(prompt, options, control=control)


def probe(ctx):
    p = ctx.job["params"]
    t = teacher(ctx.store, p["teacher"])
    if t["updated"] != p["updated"]:
        raise ValueError("Учитель изменился. Повторите проверку профиля.")
    ctx.stage("Подключение к учителю")
    with connect(ctx, t) as model:
        ctx.stage("Проверка шаблона и ответа")
        prompt = 'Верни только объект JSON с единственным полем answer и числом 7. Без пояснений.'
        opts = {"temperature": 0, "max_tokens": min(48, t["options"]["max_tokens"])}
        capabilities = dict(logits=None, logprobs=None, batch=None, structured=None,
                            special_tokens=None, template=None, json=None)
        if isinstance(model, Endpoint):
            try:
                r = model.generate(prompt, opts, control=ctx.control, structured=True, logprobs=True)
                capabilities["logprobs"] = bool(r["logprobs"])
                capabilities["structured"] = True
            except LocalError as exc:
                if exc.status not in (400, 422, 501):
                    raise
                r = model.generate(prompt, opts, control=ctx.control)
        else:
            result = model.diagnose("7")
            capabilities["logits"] = bool(result["probabilities"])
            c = model.codec
            ids = [v for v in (c.eos_id, c.bos_id, c.user_id, c.bot_id, c.nl_id) if v is not None]
            capabilities["special_tokens"] = bool(ids) and all(0 <= i < c.vocab_size for i in ids)
            r = model.generate(prompt, opts, control=ctx.control)
        checkpoint(ctx.control)
        if not r["text"].strip():
            raise ValueError("Сервер доступен, но вернул пустой ответ. Проверьте шаблон и лимит токенов.")
        try:
            content = strict_json(r["text"])
            capabilities["json"] = isinstance(content, dict)
            capabilities["template"] = content == {"answer": 7}
        except ValueError:
            capabilities["json"] = False
        if capabilities["structured"]:
            capabilities["structured"] = capabilities["json"]
        result = dict(at=time.time(), api=True, capabilities=capabilities, load_seconds=model.load_seconds,
                      request={k: v for k, v in r.items() if k != "probabilities"})
    with ctx.store.connection(write=True) as db:
        if not db.execute("UPDATE teachers SET probe=? WHERE id=? AND updated=?",
                          (dump(result), t["id"], t["updated"])).rowcount:
            raise ValueError("Параметры учителя изменились за время проверки.")
    return result
