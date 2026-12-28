"""Поиск по публичным каталогам. Карточки основаны только на ответах источников."""
import html
import json
import re
from itertools import zip_longest
from urllib.parse import quote, unquote, urlsplit

from .clean import PRIVATE, _structure, render
from .common import bounded_int
from .downloads import PROVIDERS, acceptable
from .extract import HTML, TEXT, strip_html, suffix
from .web import WebError, api, public_url, read_bytes, request

TOPICS = (
    (r"диалог|общени|переписк|разгово|бесед", "chat"),
    (r"энциклопед|википеди", "wikimedia/wikipedia"),
    (r"python|питон", "python"), (r"программирован|исходн\w* код", "code"),
    (r"физик", "physics"), (r"математ|арифмет", "math"), (r"информати", "computer science"),
    (r"научн|исследован", "science"), (r"задач|упражнен", "problems"),
    (r"художеств|литератур|книг", "books"), (r"новост", "news"), (r"инструкц", "instruct")
)
PLAIN = TEXT | HTML | {"csv", "tsv", "jsonl", "json", "ndjson", "xml"}
_DATA_TYPES = {"text", "dialogue", "qa", "code", "preference"}
_SIZE = re.compile(r"\b(?:(не более|не менее|максимум|минимум|до|от)\s+)?"
                   r"(\d{1,6}(?:[.,]\d{1,3})?)\s*([кмгтkmgt])([иi]?)[бb]\b", re.I)


def _description(value):
    return " ".join(strip_html(str(value or "")[:6000]).split())[:640]


def _card(provider, key, url, **fields):
    row = dict(provider=provider, id=key, name=key, url=public_url(url), description=None, license=None,
               language=None, updated=None, bytes=None, examples=None, formats=[], streaming=None)
    row.update(fields)
    return row


def _terms(query):
    if re.fullmatch(r"[\w.-]+/[\w.-]+", query):
        return [query]
    terms = [term for pattern, term in TOPICS if re.search(pattern, query, re.I)]
    if "python" in terms and "code" in terms:
        terms.remove("code")
    return terms[:3] or [query]


def _language(value):
    if value in (None, "", "all", "any"):
        return None
    if not isinstance(value, str) or not re.fullmatch(r"[a-z]{2,8}", value):
        raise ValueError("Укажите код языка, например ru или en")
    return value


def _repo(value):
    if not isinstance(value, str) or not re.fullmatch(r"[\w-][\w.-]{0,150}(?:/[\w-][\w.-]{0,150})?", value):
        raise ValueError("Неизвестный идентификатор репозитория")
    return value


def _tags(tags, label):
    return [tag[len(label)+1:] for tag in tags if tag.startswith(label + ":")]


def _str_list(value):
    return [str(v) for v in value if v] if isinstance(value, list) else [str(value)] if value else []


def _count(configs, key):
    values = [cfg.get(key) for cfg in configs]
    return sum(values) if values and all(type(n) is int for n in values) else None


def _data_types(key, tags, configs):
    """Describe evidence in the catalogue without turning these clues into quality scores."""
    columns = {str(f.get("name", "")).casefold() for cfg in configs for f in (cfg.get("features") or ())
               if isinstance(f, dict)}
    labels = set(re.findall(r"[a-z0-9а-яё]+", " ".join([key, *tags]).casefold()))
    types = set()
    if {"chosen", "rejected"} <= columns or labels & {"dpo", "preference", "preferences", "rlhf"}:
        types.add("preference")
    if (columns & {"messages", "dialog", "dialogue", "conversation", "conversations"}
            or labels & {"chat", "conversation", "conversations", "dialogue", "dialogs", "dialog", "диалоги"}):
        types.add("dialogue")
    if (columns & {"question", "prompt", "instruction", "query"} and
            columns & {"answer", "response", "output", "completion"} or
            labels & {"qa", "answering", "instruct", "instructions"}):
        types.add("qa")
    if (columns & {"code", "solution", "source_code"} or labels & {"code", "coding", "programming", "код"}
            or "python" in labels and not labels & {"image", "audio", "video"}):
        types.add("code")
    if columns & {"text", "content", "article", "document", "sentence"} or labels & {
            "wikipedia", "corpus", "books", "articles", "news", "тексты"}:
        types.add("text")
    return sorted(types)


def _hf_card(provider, record, language=None):
    key = _repo(record["id"])
    if any(record.get(k) for k in ("gated", "disabled", "private")):
        raise ValueError("Выберите открытый репозиторий без ограничений доступа")
    model = provider == "models"
    tags = record.get("tags") or []
    card = record.get("cardData") or {}
    licenses = _str_list(card.get("license")) or _tags(tags, "license")
    langs = _str_list(card.get("language")) or _tags(tags, "language")
    formats = _tags(tags, "format")
    if model:
        formats = [v for v in ("safetensors", "gguf") if v in tags]
    data = card.get("dataset_info") or []
    configs = [data] if isinstance(data, dict) else data
    matches = [cfg for cfg in configs if (cfg.get("config_name") or "").split(".")[-1] == language]
    selected = matches if len(matches) == 1 else configs
    subset = selected[0].get("config_name") if len(selected) == 1 else None
    splits = [s for cfg in selected for s in cfg.get("splits", [])]
    return _card(provider, key, "https://huggingface.co/" + ("" if model else "datasets/") + key,
                 description=_description(record.get("description")) or None, license=", ".join(licenses) or None,
                 language=language if language in langs or matches else ", ".join(langs[:12]) or None,
                 updated=record.get("lastModified"), revision=record.get("sha"), formats=formats,
                 bytes=_count(selected, "download_size"), examples=_count(splits, "num_examples"),
                 subset=subset, downloads=record.get("downloads"),
                 data_types=[] if model else _data_types(key, tags, selected),
                 streaming=True if set(formats) & {"parquet", "jsonl", "csv", "arrow"} else None)


def _hf_search(terms, provider, language, limit, warnings):
    model = provider == "models"
    url = "https://huggingface.co/api/" + ("models" if model else "datasets")
    candidates = list(terms)
    if not model and language == "ru" and "chat" in terms:
        candidates.append("Vikhrmodels/GrandMaster-PRO-MAX")
        warnings.append("Для русских диалогов дополнительно проверена открытая карточка Vikhrmodels/GrandMaster-PRO-MAX.")
    cards = {}
    topics = []
    for term in candidates:
        params = dict(search=term, limit=limit, gated="false", full="true", sort="downloads", direction=-1)
        if language:
            params["filter"] = "language:" + language
        try:
            rows = api(url, params)
            if not rows and not model and term == "computer science" and language == "ru":
                rows = api(url, {**params, "search":"programming"})
                if rows:
                    warnings.append("По computer science точных совпадений нет. Добавлены смежные материалы по программированию.")
        except ValueError as exc:
            if len(candidates) == 1:
                raise
            warnings.append(str(exc))
            continue
        matches = []
        for record in rows:
            if any(record.get(k) for k in ("gated", "disabled", "private")):
                continue
            try:
                card = _hf_card(provider, record, language)
            except (KeyError, TypeError, AttributeError, ValueError):
                continue
            matches.append(card)
        if not matches and term in terms:
            warnings.append(f"В каталоге нет открытых совпадений по запросу «{term}».")
        if not model:
            # Prefer sources with evidence of the requested material within each topic.
            wanted = {"chat":"dialogue", "python":"code", "code":"code", "instruct":"qa"}.get(term)
            matches.sort(key=lambda c: (bool(wanted and wanted not in c["data_types"]), not c["license"],
                                        c["bytes"] is None))
        topics.append(matches)
    # Round-robin keeps a multi-subject search from being filled entirely by the first topic.
    for group in zip_longest(*topics):
        for card in group:
            if card is not None:
                cards.setdefault(card["id"], card)
    return list(cards.values())


def _github_card(repo):
    key = _repo(repo["full_name"])
    license_id = (repo.get("license") or {}).get("spdx_id")
    return _card("github", key, "https://github.com/" + key,
                 description=_description(repo.get("description")) or None,
                 license=None if license_id == "NOASSERTION" else license_id,
                 updated=repo.get("pushed_at"), code_language=repo.get("language"))


def _wiki(provider, query, language, limit):
    base = f"https://{language}.{provider}.org"
    data = api(base + "/w/api.php", dict(action="query", format="json", formatversion=2, list="search",
               srsearch=query, srlimit=limit, meta="siteinfo", siprop="rightsinfo"))
    if "query" not in data:
        raise ValueError("Вики-проект не вернул результаты поиска")
    rights = data["query"].get("rightsinfo", {})
    return [_card(provider, str(item["pageid"]), base + "/wiki/" + quote(item["title"].replace(" ", "_")),
                  name=item["title"], updated=item.get("timestamp"), language=language,
                  description=_description(item.get("snippet")), formats=["html"], license=rights.get("text"),
                  license_url=rights.get("url")) for item in data["query"]["search"]]


def _dump_card(language, books=False):
    wiki = language + ("wikibooks" if books else "wiki")
    link = f"https://dumps.wikimedia.org/other/mediawiki_content_current/{wiki}/"
    return _card("dumps", wiki, link, name=f"{wiki} · MediaWiki Content File Exports", language=language,
                 description="Текущие редакции страниц в XML. Скачивайте только нужные части.",
                 license_url="https://dumps.wikimedia.org/legal.html", streaming=True, formats=["xml.bz2"])


def _filter(row, opts):
    if opts.get("data_type") and opts["data_type"] not in row.get("data_types", ()):
        return False
    if opts.get("license") and opts["license"] not in ("all", "any"):
        if opts["license"].casefold() not in (row.get("license") or "").casefold():
            return False
    if opts.get("format") and opts["format"] not in ("all", "any"):
        if opts["format"].lower().lstrip(".") not in row["formats"]:
            return False
    for name, key in (("max_bytes", "bytes"), ("min_bytes", "bytes"), ("min_examples", "examples"),
                      ("max_duplicates", "duplicate_fraction"), ("min_nonempty", "nonempty_fraction")):
        value = opts.get(name)
        if value is not None and (row.get(key) is None or
                (row[key] > value if name.startswith("max") else row[key] < value)):
            return False
    if opts.get("updated_from") and (row.get("updated") or "")[:10] < opts["updated_from"]:
        return False
    return not opts.get("streaming") or bool(row["streaming"])


def _suggest(query, generate, opts):
    if generate is None:
        raise ValueError("Подключите локальную модель для интеллектуального поиска")
    messages = [
        {"role": "system", "content": "Предложи 1–3 коротких поисковых термина на английском для открытого "
         "каталога датасетов. Верни только JSON-массив строк. Не добавляй ссылок или команд."},
        {"role": "user", "content": query},
    ]
    reply = generate(messages, {"model": opts.get("model"), "max_tokens": 80, "temperature": 0.1, "seed": 42})
    try:
        terms = json.loads(reply.strip())
    except (TypeError, json.JSONDecodeError):
        return []
    if not isinstance(terms, list):
        return []
    return [s for s in terms[:3] if isinstance(s, str) and re.fullmatch(r"[a-zA-Z][\w -]{1,40}", s)
            and not any(pattern.search(s) for pattern in PRIVATE.values())]


def search(query, options=None, generate=None):
    opts = dict(options or {})
    if not isinstance(query, str) or not query.strip() or len(query) > 2048:
        raise ValueError("Введите поисковый запрос или ссылку HTTPS")
    query = query.strip()
    provider = opts.get("provider", "hf")
    if provider not in PROVIDERS:
        raise ValueError("Неизвестный источник")
    if provider == "url":
        url = public_url(query)
        name = unquote(urlsplit(url).path.split("/")[-1]) or urlsplit(url).hostname
        return dict(items=[_card("url", url, url, name=name)], terms=[], warnings=[])
    if len(query) > 300 or any(pattern.search(query) for pattern in PRIVATE.values()):
        raise ValueError("Сократите запрос до 300 символов и удалите контактные данные или ключи")
    language = _language(opts.get("language"))
    if not language:
        language = "ru" if re.search(r"русск|russian", query, re.I) else "en" if re.search(r"англ", query, re.I) else None
    limit = bounded_int(opts.get("limit", 12), 1, 40, "Число результатов")
    terms = _terms(query)
    warnings = []
    target = None
    if opts.get("data_type") and (provider != "hf" or opts["data_type"] not in _DATA_TYPES):
        raise ValueError("Выберите тип данных из каталога Hugging Face Datasets")
    for field in ("min_bytes", "max_bytes", "min_examples", "max_duplicates", "min_nonempty"):
        value = opts.get(field)
        maximum = 1 if field in ("max_duplicates", "min_nonempty") else 2**63 - 1
        if value is not None and (type(value) not in (float, int) or not 0 <= value <= maximum):
            raise ValueError("Проверьте числовые фильтры поиска")
    if provider == "hf" and (size := _SIZE.search(query.casefold())):
        factor = 1024 if size[4] else 1000
        power = "кмгт".find(size[3]) + 1 or "kmgt".index(size[3]) + 1
        amount = int(float(size[2].replace(",", ".")) * factor**power)
        if size[1] in {"не более", "до", "максимум"}:
            opts.setdefault("max_bytes", amount)
        elif size[1] in {"не менее", "от", "минимум"}:
            opts.setdefault("min_bytes", amount)
        else:
            target = amount
            warnings.append(f"Размер {size[0]} используется как ориентир для сортировки известных объёмов.")
    if opts.get("intelligent") and provider in ("hf", "models", "github"):
        suggested = _suggest(query, generate, opts)
        if suggested:
            terms = suggested
        else:
            warnings.append("Локальная модель не вернула подходящие термины. Выполнен обычный поиск.")
    if provider in ("hf", "models"):
        cards = _hf_search(terms, provider, language, limit, warnings)
    elif provider == "github":
        phrase = " ".join(terms) if terms != [query] else query
        if language == "ru" and "russian" not in phrase.lower():
            phrase += " russian"
        if "dataset" not in phrase.lower():
            phrase += " dataset"
        data = api("https://api.github.com/search/repositories", dict(q=phrase, per_page=limit))
        cards = [_github_card(r) for r in data["items"] if not (r["private"] or r.get("disabled"))]
    elif provider == "dumps":
        cards = [_dump_card(language or "ru", books) for books in (False, True)]
    else:
        cards = _wiki(provider, query, language or "ru", limit)
    basic = {k:v for k, v in opts.items() if k not in ("max_duplicates", "min_nonempty")}
    candidates = [row for row in cards if _filter(row, basic)]
    if target is not None:
        candidates.sort(key=lambda row: (row["bytes"] is None, abs((row["bytes"] or 0) - target)))
    if opts.get("max_duplicates") is not None or opts.get("min_nonempty") is not None:
        if provider != "hf":
            raise ValueError("Для фильтров выборки выберите Hugging Face Datasets")
        for row in candidates[:3]:
            try:
                info = _hf_info(row)
            except ValueError as exc:
                warnings.append(str(exc))
                continue
            for field in ("sample_stats", "duplicate_fraction", "nonempty_fraction"):
                row[field] = info.get(field)
        warnings.append("Сравнены образцы не более трёх источников. Это оценка только первых строк.")
    items = [r for r in candidates if _filter(r, opts)][:limit]
    if len(items) < min(limit, len(cards)):
        warnings.append("Карточки, где выбранный показатель неизвестен, исключены фильтром.")
    return dict(items=items, terms=terms, warnings=warnings)


def _sample_text(value):
    try:
        plain, messages, _ = _structure(value, {})
        return (render(messages) if messages else plain).strip()
    except (ValueError, TypeError, KeyError):
        return json.dumps(value, ensure_ascii=False)


def _sample_stats(result, samples, method, *, truncated=False):
    stripped = [s.strip() for s in samples if s.strip()]
    result["samples"] = [s[:800] for s in stripped[:5]]
    result["sample_stats"] = dict(n=len(samples), method=method, empty=len(samples)-len(stripped),
                                  repeated=len(stripped) - len(set(stripped)))
    result["duplicate_fraction"] = (len(stripped) - len(set(stripped))) / len(stripped) if stripped else None
    result["nonempty_fraction"] = len(stripped) / len(samples) if samples else None
    if stripped and result.get("examples") and not truncated:
        # Approximate only. The dataset card does not identify the user's future tokenizer.
        estimated_chars = sum(map(len, stripped)) * result["examples"] / len(samples)
        result["token_estimate"] = dict(low=int(estimated_chars/5), high=int(estimated_chars/2),
            method=f"Средняя длина по {len(samples)} строкам × число примеров. Допущение 2–5 символов на токен.")


def _hf_info(source):
    provider = source["provider"]
    key = _repo(source["id"])
    model = provider == "models"
    url = "https://huggingface.co/api/" + ("models/" if model else "datasets/") + key
    data = api(url, {"blobs": "true"}, limit=16 << 20)
    language = source.get("language")
    row = _hf_card(provider, data, language)
    if not re.fullmatch(r"[0-9a-f]{40,64}", row["revision"] or ""):
        raise ValueError("Нужна опубликованная версия репозитория")
    files = []
    for item in data.get("siblings", []):
        path = item["rfilename"]
        if not acceptable(path, provider) or path.lower() in ("readme.md", "license.txt", "license.md"):
            continue
        files.append(dict(path=path, url=f"{row['url']}/resolve/{row['revision']}/{quote(path)}",
                          bytes=item.get("size"), sha256=(item.get("lfs") or {}).get("sha256")))
    if row["subset"]:
        selected = [f for f in files if row["subset"] in f["path"].split("/")]
        if selected:
            files = selected
    files.sort(key=lambda f: (0 if re.search(r"(^|[/_.-])train([/_.-]|$)", f["path"], re.I) else 1,
                              f["path"]))
    row.update(files=files, warnings=[])
    if not model:
        try:
            splits = api("https://datasets-server.huggingface.co/splits", {"dataset": key}, timeout=6)["splits"]
            variants = [s for s in splits if not row["subset"] or s["config"] == row["subset"]]
            if variants:
                chosen = min(variants, key=lambda r: r["split"] != "train")
                params = {k: chosen[k] for k in ("dataset", "config", "split")}
                samples = api("https://datasets-server.huggingface.co/first-rows", params, timeout=8)
                fetched = samples["rows"][:20]
                truncated = any(r.get("truncated_cells") for r in fetched)
                if truncated:
                    row["warnings"].append("Каталог обрезал отдельные поля. Сравнивается только доступное содержание.")
                _sample_stats(row, [_sample_text(r["row"]) for r in fetched],
                              f"Первые строки {chosen['config']}/{chosen['split']}. Сравнение полученного текста целиком. "
                              "В просмотре до 800 символов на запись.", truncated=truncated)
        except (ValueError, KeyError, TypeError):
            row["warnings"].append("Сервис просмотра не вернул примеры. Загрузка ещё не начата.")
    return row


def _github_info(source):
    repo = _repo(source["id"])
    base = "https://api.github.com/repos/" + repo
    details = api(base)
    if details.get("private") or details.get("disabled"):
        raise ValueError("Репозиторий недоступен публично")
    row = _github_card(details)
    revision = api(base + "/commits/" + quote(details["default_branch"], safe=""))["sha"]
    if not re.fullmatch(r"[0-9a-f]{40,64}", revision):
        raise ValueError("Не удалось определить версию репозитория")
    listing = api(base + f"/git/trees/{revision}", dict(recursive=1), limit=16 << 20)
    row.update(files=[], revision=revision, warnings=[])
    for f in listing["tree"]:
        path = f["path"]
        if (f["type"] == "blob" and f.get("mode") != "120000" and acceptable(path, "github")
                and path.lower() not in ("readme.md", "license.md", "license.txt")):
            row["files"].append(dict(path=path, bytes=f.get("size"), sha256=None,
                url=f"https://raw.githubusercontent.com/{repo}/{revision}/{quote(path)}"))
    if listing.get("truncated"):
        row["warnings"].append("GitHub вернул только часть списка файлов.")
    if preview := next((f for f in row["files"] if suffix(f["path"]) in PLAIN), None):
        try:
            with request(preview["url"], {"Range": "bytes=0-8191"}) as response:
                _sample_stats(row, [response.read(8192).decode("utf-8", "replace")[:800]], preview["path"])
        except ValueError:
            row["warnings"].append("Предпросмотр файла недоступен.")
    return row


def _dump_info(source):
    key = source.get("id") or ""
    match = re.fullmatch(r"([a-z]{2,8})(wiki|wikibooks)", key)
    if not match:
        raise ValueError("Неизвестное название вики-проекта")
    row = _dump_card(match[1], match[2] == "wikibooks")
    dates = re.findall(r'href="(\d{4}-\d{2}-\d{2})/"', read_bytes(row["url"], 65536).decode())
    for date in sorted(dates, reverse=True)[:2]:
        base = row["url"] + date + "/xml/bzip2/"
        try:
            sums = read_bytes(base + "SHA256SUMS", 2 << 20).decode()
        except WebError as exc:
            if exc.status == 404:
                continue
            raise
        listing = read_bytes(base, 4 << 20).decode()
        sizes = {p: int(n) for p, n in re.findall(r'href="([^"/]+\.xml\.bz2)">[^\n]*?\s(\d+)\s*$', listing, re.M)}
        files = [dict(path=p, sha256=digest, url=base+p, bytes=sizes.get(p))
                 for digest, p in re.findall(r"([a-f0-9]{64})\s+([\w.-]+\.xml\.bz2)", sums)
                 if acceptable(p, "dumps")]
        if files:
            row.update(files=files, updated=date, revision=date,
                       warnings=["Проверьте правила атрибуции каждой статьи перед использованием."])
            return row
    raise ValueError("Нет опубликованного экспорта с контрольными суммами")


def _page_info(source):
    url = public_url(source["url"])
    host = urlsplit(url).hostname
    provider = source["provider"]
    if provider != "url":
        if not host.endswith("." + provider + ".org") or not urlsplit(url).path.startswith("/wiki/"):
            raise ValueError("Страница не относится к выбранному вики-проекту")
        name = f"{provider}-{int(source['id'])}.html"
    else:
        name = unquote(urlsplit(url).path.split("/")[-1])
    row = _card(provider, source.get("id") or url, url,
                name=source.get("name") or name or host, language=source.get("language"),
                license=source.get("license"), license_url=source.get("license_url"),
                description=source.get("description"), warnings=[])
    with request(url, {"Range": "bytes=0-8191"}) as response:
        mime = response.getheader("Content-Type", "").split(";")[0]
        if not acceptable(name, provider):
            name = {"text/html": "article.html", "text/plain": "document.txt",
                    "application/pdf": "document.pdf", "application/json": "data.json",
                    "text/csv": "data.csv"}.get(mime, "")
        if not acceptable(name, provider):
            raise ValueError("Этот формат загрузки не поддерживается")
        length = (response.getheader("Content-Range", "").split("/")[-1] if response.status == 206
                  else response.getheader("Content-Length", ""))
        size = int(length) if length.isdecimal() else None
        if suffix(name) in PLAIN:
            raw = response.read(8192).decode("utf-8", "replace")
            sample = strip_html(raw) if suffix(name) in HTML else raw
            _sample_stats(row, [sample.strip()[:800]], "Начало файла, до 8192 байт.")
    row["files"] = [dict(path=name, url=url, bytes=size, sha256=None)]
    if not row.get("samples") and source.get("description"):
        row["samples"] = [html.unescape(source["description"])]
    return row


def source_info(source):
    provider = source.get("provider")
    if provider in ("hf", "models"):
        row = _hf_info(source)
    elif provider == "github":
        row = _github_info(source)
    elif provider in ("url", "wikipedia", "wikibooks"):
        row = _page_info(source)
    elif provider == "dumps":
        row = _dump_info(source)
    else:
        raise ValueError("Неизвестный источник")
    files = row["files"]
    row.setdefault("samples", [])
    row["bytes"] = _count(files, "bytes")
    if provider != "dumps":
        row["formats"] = sorted({suffix(f["path"]) for f in files})
    if not files:
        row["warnings"].append("Не найдены совместимые файлы для прямой загрузки.")
    if len(files) > 2048:
        row["warnings"].append("Показаны первые 2048 файлов. Размер указан для всех совместимых файлов.")
        row["files"] = files[:2048]
    if not row.get("license"):
        row["warnings"].append("Лицензия не определена. Ознакомьтесь с условиями источника до загрузки.")
    if re.search(r"telegram|whatsapp|chat[-_ ]?logs|sms[-_ ]", row["id"], re.I):
        row["warnings"].append("Набор может содержать личную переписку. Проверьте права и персональные данные.")
    if any(re.search(r"(^|[/_.-])(test|val|validation|dev)([/_.-]|$)", f["path"], re.I) for f in files):
        row["warnings"].append("Храните тестовые и проверочные данные отдельно от обучающего набора.")
    return row
