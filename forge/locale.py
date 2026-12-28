"""Translate presentation fields without changing stored records or user content."""
import json
from functools import cache
from pathlib import Path
import re
from .modules import MODULES


@cache
def catalog():
    root = Path(__file__).parent
    translations = json.loads((root / "messages.json").read_text(encoding="utf8"))
    runners = root / "runners.messages.json"
    if runners.is_file():
        translations.update(json.loads(runners.read_text(encoding="utf8")))
    for module in ("hardware", "advanced"):
        file = root / "reforge" / (module + ".messages.json")
        if file.is_file():
            translations.update(json.loads(file.read_text(encoding="utf8")))
    for folder in ("reforge", *(m.key for m in MODULES)):
        file = root / folder / "messages.json"
        if file.is_file():
            translations.update(json.loads(file.read_text(encoding="utf8")))
    for module in ("captions", "encoders", "stream"):
        file = root / "imaging" / (module + ".messages.json")
        if file.is_file():
            translations.update(json.loads(file.read_text(encoding="utf8")))
    return translations


@cache
def _prefixes():
    return sorted((s for s in catalog() if len(s)>7 and s.endswith((" ", "("))),key=len,reverse=True)


# Only match complete, known message templates. Captured filenames, schema
# keys, provider names and numbers are inserted literally, never translated.
_FORMATS = (
    (r"Операция не выполнена \((\w+)\)\. Проверьте данные и журнал диагностики\.",
     "Operation failed ({}). Check the data and the diagnostic log."),
    (r"Нарушена целостность файла (.+)\. Создайте результат заново", "File verification failed for {}. Recreate the result"),
    (r"Документ (\S+) не является парой из обучающей выборки", "Document {} is not a training pair"),
    (r"Ответы пары (\S+) совпадают", "The answers in pair {} are identical"),
    (r"Неподдерживаемый формат файла (.+)", "Unsupported file format {}"),
    (r"Строка длиннее (\d+) символов\. Разделите её перед импортом",
     "A line exceeds {} characters. Split the line before importing"),
    (r"Ошибка кодировки в файле (.+)\. Укажите её вручную", "Unable to decode {}. Choose the encoding manually"),
    (r"Архив (.+) повреждён", "The archive {} is damaged"),
    (r"Не удалось прочитать (.+) около записи (\d+)\. Проверьте формат и целостность",
     "Could not read {} near record {}. Check the file format and integrity"),
    (r"Для BERT нужен локальный файл (.+) до (\d+) МиБ", "BERT needs a local {} file of up to {} MiB"),
    (r"(.+) отсутствует, не является текстом или превышает предел длины",
     "{} is missing, is not text or exceeds the length limit"),
    (r"Средняя длина по (\d+) строкам × число примеров\. Допущение 2–5 символов на токен\.",
     "Average length over {} rows × number of examples. Assumes 2–5 characters per token."),
    (r"Размер (.+) используется как ориентир для сортировки известных объёмов\.",
     "Results with known sizes are ranked by proximity to {}."),
    (r"Первые строки (.+)\. Сравнение полученного текста целиком\. В просмотре до 800 символов на запись\.",
     "First rows of {}. Comparison uses the entire text received. Previews show up to 800 characters per record."),
    (r"В каталоге нет открытых совпадений по запросу «(.+)»\.", "No public matches for “{}” in this catalogue."),
    (r"Задание (\d+) пересекается с контрольными материалами\. Запрос учителю отменён\.",
     "Task {} overlaps with evaluation material. The request to the teacher was cancelled."),
    (r"Ожидался текст длиной до (\d+) символов\.", "Expected text of up to {} characters."),
    (r"В модели только (\d+) блоков\. Измените номера обучаемых слоёв\.",
     "This model only has {} blocks. Adjust the trainable layer numbers."),
    (r"Лимит токенов меньше одного шага \((\d+)\)\. Уменьшите батч или контекст\.",
     "One step needs at least {} tokens. Reduce the batch size or context length."),
    (r"Обучение использует окна по (\d+) токенов из контекста (\d+)\.",
     "Training uses windows of {} tokens within a context of {}."),
    (r"(\w+): требуется целое число от ([-+\d.eE]+) до ([-+\d.eE]+)\.",
     "{} requires an integer from {} to {}."),
    (r"(\w+): требуется число от ([-+\d.eE]+) до ([-+\d.eE]+)\.",
     "{} requires a number from {} to {}."),
    (r"(\w+): допустимые значения — (.+)\.", "Allowed values for {} are {}."),
    (r"Повреждён (.+)\. Повторите подготовку данных\.", "{} is damaged. Prepare the data again."),
    (r"Изменился (.+)\. Повторите подготовку данных\.", "{} changed. Prepare the data again."),
    (r"Нарушена целостность (.+)\. Подготовьте кэш заново\.", "Integrity check failed for {}. Rebuild the cache."),
    (r"Доступный размер контекста — от 2 до (\d+) токенов\.", "Available context length is 2 to {} tokens."),
    (r"Недостаточно ОЗУ\. По оценке нужно ([\d.]+) ГиБ, доступно ([\d.]+) ГиБ\.",
     "Insufficient RAM. An estimated {} GiB is required and {} GiB is available."),
    (r"Недостаточно видеопамяти\. По оценке нужно ([\d.]+) ГиБ, свободно ([\d.]+) ГиБ\. Уменьшите батч или контекст\.",
     "Insufficient VRAM. An estimated {} GiB is required and {} GiB is available. Reduce batch size or context length."),
    (r"Переполнение градиентов\. Масштаб снижен до ([-+\d.eE]+)\. Повторяется тот же шаг\.",
     "Gradient overflow. Scale reduced to {}. Retrying the same step."),
    (r"Исключены диалоги без полного ответа или длиннее (\d+) токенов\. Обучение — (\d+), проверка — (\d+)\.",
     "Excluded conversations without a complete reply or longer than {} tokens. Training {}. Validation {}."),
    (r"С учётом запаса памяти 15% выбран микробатч (\d+)\.",
     "Selected a microbatch of {} with a 15% memory reserve."),
    (r"Недостаточно памяти\. Новый микробатч — (\d+)\.", "Insufficient memory. Microbatch size reduced to {}."),
)
_PATTERNS = tuple((re.compile(expr), message) for expr, message in _FORMATS)


def english(text):
    if not isinstance(text, str) or text.isascii():
        return text
    words = catalog()
    if text in words:
        return words[text]
    if len(text) > 4096:
        return text
    for template, translation in _PATTERNS:
        match = template.fullmatch(text)
        if match:
            return translation.format(*match.groups())
    whole = re.fullmatch(r"(.{1,100}) должно быть целым числом от (-?\d+) до (-?\d+)", text)
    if whole:
        label, low, high = whole.groups()
        return f"{words.get(label,label)} must be an integer from {low} to {high}"
    local = re.fullmatch(r"Ошибка локального сервера HTTP (\d+)\. (.+)", text)
    if local:
        code, reason = local.groups()
        return f"Local server error HTTP {code}. {words.get(reason,reason)}"
    task = re.fullmatch(r"Задание (\d+) больше не проходит проверку\. (.*)", text)
    if task:
        index, tail = task.groups()
        reasons = " · ".join(words.get(part, part) for part in tail.split(" · "))
        return f"Task {index} no longer passes validation. {reasons}".rstrip()
    limits = re.fullmatch(r"(.{1,100}) должен быть в диапазоне от ([-+\d.eE]+) до ([-+\d.eE]+)\.", text)
    if limits:
        label, low, high = limits.groups()
        return f"{words.get(label,label)} must be between {low} and {high}."
    for head in _prefixes():
        if text.startswith(head):
            rest = text[len(head):]
            if head == "Операция недоступна. ":
                rest = words.get(rest,rest)
            if head.startswith("Не хватает места на диске."):
                rest = rest.replace(" ГиБ.", " GiB.")
            return words[head] + rest
    for sep in (" · ", ": ", " «", " ("):
        start, mark, rest = text.partition(sep)
        if mark and start in words:
            return words[start] + mark + rest
    return text


def localized(result, action):
    storage = action.startswith("storage_")
    fields = {"stage", "error", "warning", "warnings", "gpu_blocked", "training_blocked",
              "blocked", "reasons", "flags", "consequences", "reason"}
    if storage:
        fields.add("category")
    if action.startswith("pipeline_"):
        fields.add("message")
    if action == "distill_list":
        fields.update(("categories", "tasks"))

    def walk(value, key=""):
        if isinstance(value, dict):
            return {k: walk(v, k) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            if key == "activity":
                return [{**a, "text": english(a["text"])} for a in value]
            return [walk(v, key) for v in value]
        return english(value) if key in fields else value

    if action == "energy":
        return {**result, "periods": [{**row, "name": english(row["name"])} for row in result["periods"]]}
    if action == "preview":
        # Translate only provider diagnostics, never the user's document columns or text.
        return {**result, **{k: [english(s) for s in result[k]]
                            for k in ("suggestions", "warnings") if k in result}}
    if action in ("search", "source_info"):
        def source(info):
            view = dict(info)
            if "warnings" in info:
                view["warnings"] = [english(s) for s in info["warnings"]]
            if info.get("provider") == "dumps":
                view["description"] = english(info.get("description"))
            for name in ("sample_stats", "token_estimate"):
                field = info.get(name)
                if field and field.get("method") and not (name == "sample_stats" and info.get("provider") == "github"):
                    view[name] = dict(field, method=english(field["method"]))
            return view
        translated = source(result)
        if "items" in result:
            translated["items"] = [source(item) for item in result["items"]]
        return translated
    if action in ("documents", "local_models", "chat_messages"):
        return result
    return walk(result)
