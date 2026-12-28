"""Translation is limited to Studio-owned presentation messages."""
import ast
import json
from pathlib import Path
import re

import pytest

from forge import locale
from forge.local import LocalError

ROOT = Path(__file__).absolute().parents[1]
CYRILLIC = re.compile("[а-яё]", re.I)


def unique_pairs(items):
    found = dict(items)
    assert len(items) == len(found)
    return found


def test_catalogues_have_unique_translated_entries():
    paths = [ROOT / "frontend/en.json", *(ROOT / "frontend/src").rglob("*en.json"),
             *(ROOT / "forge").rglob("*messages.json")]
    for path in paths:
        obj = json.loads(path.read_text("utf8"), object_pairs_hook=unique_pairs)
        for key, value in obj.items():
            assert isinstance(value, str) and value.strip(), (path.name, key)
            if path.name.endswith("messages.json"):
                assert not CYRILLIC.search(value), (path.name, key)
                assert not re.search(r"&(?:apos|quot|#39);|\b(?:booth|warehouse)\b", value, re.I), (path.name, key)
    assert "ё" not in locale.catalog()


def test_studio_errors_have_english_equivalents():
    missing = []
    for path in (ROOT / "forge").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text("utf8"))):
            if not isinstance(node, ast.Raise) or not isinstance(node.exc, ast.Call) or not node.exc.args:
                if isinstance(node, ast.Call) and getattr(node.func, "id", None) in (
                        "number", "bounded", "bounded_int", "require", "progress"):
                    for arg in node.args[1:]:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            if CYRILLIC.search(locale.english(arg.value)):
                                missing.append((path.name, node.lineno, arg.value[:80]))
                continue
            arg = node.exc.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                if CYRILLIC.search(locale.english(arg.value)):
                    missing.append((path.name, node.lineno, arg.value[:80]))
    assert not missing, missing


@pytest.mark.parametrize("message,numbers", [
    ("Исключены диалоги без полного ответа или длиннее 213 токенов. Обучение — 7, проверка — 6.", ["213", "7", "6"]),
    ("Недостаточно ОЗУ. По оценке нужно 9.99 ГиБ, доступно 2.45 ГиБ.", ["9.99", "2.45"]),
    ("Недостаточно видеопамяти. По оценке нужно 17.12 ГиБ, свободно 1.53 ГиБ. Уменьшите батч или контекст.", ["17.12", "1.53"]),
    ("Проверок должно быть целым числом от 1 до 77", ["1", "77"]),
    ("steps: требуется целое число от 1 до 300.", ["1", "300"]),
    ("precision: допустимые значения — fp32, bf16.", ["fp32", "bf16"]),
    ("С учётом запаса памяти 15% выбран микробатч 2.", ["15%", "2"]),
    ("Возобновление с проверенной точки, шаг 19.", ["19"]),
    ("Операция не выполнена (KeyError). Проверьте данные и журнал диагностики.", ["KeyError"]),
    ("Задание 3 больше не проходит проверку. Ответ обрезан или не завершён штатно · В ответе нет букв или цифр", ["3"]),
    (str(LocalError(503)), ["503"]),
])
def test_dynamic_messages(message, numbers):
    result = locale.english(message)
    assert not CYRILLIC.search(result), result
    assert all(value in result for value in numbers)


def test_user_text_is_opaque_in_english_catalogue():
    label = "Проверьте код языка"
    text = "Завершено"
    name = "Точность"
    item = dict(name=name, provider="hf", description=label, samples=[text],
                sample_stats={"method": "Начало файла, до 8192 байт."},
                token_estimate={"method": "Средняя длина по 22 строкам × число примеров. Допущение 2–5 символов на токен."},
                warnings=["Сервис просмотра не вернул примеры. Загрузка ещё не начата."])
    page = locale.localized(item, "source_info")
    assert page["description"] == label and page["samples"] == [text] and page["name"] == name
    assert not CYRILLIC.search(page["warnings"][0])
    assert not CYRILLIC.search(page["token_estimate"]["method"])
    assert "22" in page["token_estimate"]["method"]
    assert item["warnings"][0].startswith("Сервис")
    listing = locale.localized({"items":[item], "terms":[text], "warnings":item["warnings"]}, "search")
    assert listing["items"] == [page] and listing["terms"] == [text]
    assert listing["warnings"] == page["warnings"]
    assert locale.localized({"text":text, "error":text}, "chat_messages") == {"text":text, "error":text}
    msg = locale.english("Ошибка кодировки в файле данные.{x}.txt. Укажите её вручную")
    assert "данные.{x}.txt" in msg and "Ошибка" not in msg
