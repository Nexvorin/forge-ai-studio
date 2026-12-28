"""Versioned disk index. Only generated file names reach the managed directory.

Large imports put input paths in a separate, disposable staging DB. The published
index stores just metadata, an integer key and the digest of each RGB frame.
"""
import json
import os
import re
import sqlite3
import stat
from contextlib import closing, contextmanager
from functools import lru_cache
from pathlib import Path

from forge.data.common import available, checkpoint, progress, sha256, sqlite_control
from forge.images import EXTENSIONS, atomic_json
from forge.ml.checkpoints import read_json
from forge.paths import is_link, local_path, managed
from forge.store import dump

from .settings import BAD_DATA, DATA, MAX_RECORDS, bounded, require, text

INLINE_ROWS = 512
PAGE_LIMIT = 128
GROUP_LIMIT = 512
GROUP_SHAPE = re.compile(r"[1-9]\d{0,4}×[1-9]\d{0,4}")


def frame_name(i):
    # Keep the original file layout for small datasets. Shard larger folders.
    return f"{i:04d}.png" if i < INLINE_ROWS else f"f{i//1024:07d}/{i:08d}.png"


def build_db(path):
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA trusted_schema=OFF")
    conn.execute("PRAGMA cache_size=-4096")
    conn.execute("PRAGMA temp_store=FILE")
    return conn


@contextmanager
def input_list(stage, ctx, paths, limit):
    """Sort and deduplicate paths on disk before decoding a single image."""
    filename = managed(stage, ".sources.sqlite")
    with closing(build_db(filename)) as db, sqlite_control(db, ctx.control):
        db.execute("CREATE TABLE sources (id TEXT PRIMARY KEY, source TEXT NOT NULL) WITHOUT ROWID")
        count = scanned = 0

        def add(path, depth):
            nonlocal scanned, count
            scanned += 1
            if scanned % 128 == 1:
                checkpoint(ctx.control)
                progress(ctx.emit, "Поиск изображений", count)
            if scanned % 4096 == 1:
                available(stage)
            require(scanned <= max(100_000, limit * 8 + 4096),
                    "Слишком много объектов. Разделите дерево папок на части.")
            require(depth <= 32, "Слишком глубокое дерево папок. Выберите вложенную папку.")
            require(not is_link(path), "В папке изображений обнаружена ссылка. Выберите папку без ссылок.")
            if path.is_dir():
                # This directory and its scratch files can never be import inputs.
                if path == stage:
                    return
                with os.scandir(local_path(path)) as files:
                    for entry in files:
                        add(Path(entry.path), depth + 1)
            elif path.suffix.casefold() in EXTENSIONS and path.is_file():
                value = str(local_path(path))
                if db.execute("INSERT OR IGNORE INTO sources VALUES(?,?)",
                              (os.path.normcase(value), value)).rowcount:
                    count += 1
                    require(count <= limit, "Превышено выбранное число изображений. Увеличьте лимит или выберите меньшую папку.")

        for source in paths:
            add(local_path(source), 0)
        require(count, "Нет изображений. Выберите JPEG, PNG, WebP, BMP или статический GIF.")
        db.commit()
        yield count, (Path(row[0]) for row in db.execute("SELECT source FROM sources ORDER BY id"))
    filename.unlink()


def write_catalog(db):
    db.execute("""CREATE TABLE frames (
        id INTEGER PRIMARY KEY, digest TEXT NOT NULL UNIQUE,
        shape TEXT NOT NULL, meta TEXT NOT NULL)""")
    db.execute("CREATE INDEX by_shape ON frames(shape,id)")


def finish_catalog(stage, db, count):
    if count <= INLINE_ROWS:
        rows, groups = [], {}
        for shape, payload in db.execute("SELECT shape,meta FROM frames ORDER BY id"):
            rows.append(json.loads(payload))
            groups[shape] = groups.get(shape, 0) + 1
        db.commit()
        return dict(format="forge-images-v1", rows=rows, groups=groups)
    db.execute("CREATE TABLE groups (shape TEXT PRIMARY KEY, size INTEGER NOT NULL)")
    db.execute("INSERT INTO groups SELECT shape,count(*) FROM frames GROUP BY shape")
    db.execute("CREATE INDEX by_size ON groups(size DESC,shape)")
    db.commit()
    return dict(format="forge-images-v2", count=count)


@contextmanager
def writer(stage, control):
    filename = managed(stage, "frames.sqlite")
    count = 0
    with closing(build_db(filename)) as db, sqlite_control(db, control):
        write_catalog(db)

        def insert(row):
            nonlocal count
            shape = f"{row['width']}×{row['height']}"
            require(count == row["index"] and count < MAX_RECORDS, BAD_DATA)
            if not db.execute("INSERT OR IGNORE INTO frames VALUES(?,?,?,?)",
                              (count, row["digest"], shape, dump(row))).rowcount:
                return False
            count += 1
            if count % 2048 == 0:
                db.commit()
            return True

        yield insert
        require(count, "Нет пригодных изображений. Проверьте формат, размер и целостность файлов.")
        spec = finish_catalog(stage, db, count)
    if count > INLINE_ROWS:
        spec["index_hash"] = sha256(filename, control)
    else:
        filename.unlink()
    atomic_json(stage / "dataset.json", spec)


@lru_cache(maxsize=32)
def _verified(file, identity):
    # Cache only successful reads of the same regular file version. Workers
    # always verify anew in their own process, including on resume.
    return sha256(file)


def _identity(path, size_limit):
    info = path.stat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and
            0 < info.st_size <= size_limit, BAD_DATA)
    return (info.st_ino, info.st_size, info.st_ctime_ns, info.st_mtime_ns)


def _row(payload, index):
    require(isinstance(payload, str) and len(payload) <= 8192, BAD_DATA)
    row = json.loads(payload)
    require(isinstance(row, dict) and row.get("index") == index and
            isinstance(row.get("digest"), str) and re.fullmatch(r"[a-f0-9]{64}", row["digest"]), BAD_DATA)
    bounded(row["width"], 1, 16_384)
    bounded(row["height"], 1, 16_384)
    text(row["caption"])
    require(isinstance(row["tags"], list) and len(row["tags"]) <= 24, BAD_DATA)
    for tag in row["tags"]:
        text(tag, 48)
    return row


class Catalog:
    def __init__(self, folder, count, spec, db=None):
        self.folder, self.count, self.spec, self.db = folder, count, spec, db

    def __len__(self):
        return self.count

    def _decode(self, pair):
        if self.db is None:
            return pair
        return _row(pair[1], pair[0])

    def __getitem__(self, index):
        bounded(index, 0, self.count-1)
        if self.db is None:
            return self.spec["rows"][index]
        pair = self.db.execute("SELECT id,meta FROM frames WHERE id=?", (index,)).fetchone()
        require(pair is not None, BAD_DATA)
        return self._decode(pair)

    def __iter__(self):
        if self.db is None:
            yield from self.spec["rows"]
        else:
            for pair in self.db.execute("SELECT id,meta FROM frames ORDER BY id"):
                yield self._decode(pair)

    def ordered_ids(self):
        if self.db is None:
            yield from sorted(range(self.count), key=lambda i: self.spec["rows"][i]["digest"])
        else:
            for row in self.db.execute("SELECT id FROM frames ORDER BY digest"):
                yield row[0]

    def picture(self, index, row=None):
        from forge.images import image_digest, load_image
        bounded(index, 0, self.count-1)
        name = f"{index:04d}.png" if self.db is None else frame_name(index)
        image = load_image(managed(self.folder, name))
        expect = self[index] if row is None else row
        require(expect["index"] == index and image_digest(image) == expect["digest"], BAD_DATA)
        return image

    def page(self, offset, limit, group):
        require(isinstance(group, str) and (not group or GROUP_SHAPE.fullmatch(group)), BAD_DATA)
        bounded(offset, 0, self.count-1)
        bounded(limit, 1, PAGE_LIMIT)
        if self.db is None:
            groups = self.spec["groups"]
            group_count = len(groups)
            subset = [row for row in self if not group or f"{row['width']}×{row['height']}" == group]
            rows, total = subset[offset:offset+limit], len(subset)
        else:
            groups = dict(self.db.execute("SELECT shape,size FROM groups ORDER BY size DESC,shape LIMIT ?",
                                          (GROUP_LIMIT,)))
            group_count = self.db.execute("SELECT count(*) FROM groups").fetchone()[0]
            if group:
                match = self.db.execute("SELECT size FROM groups WHERE shape=?", (group,)).fetchone()
                total = match[0] if match else 0
                if match:
                    groups[group] = total
                pairs = self.db.execute("SELECT id,meta FROM frames WHERE shape=? ORDER BY id LIMIT ? OFFSET ?",
                                        (group, limit, offset))
            else:
                total = self.count
                pairs = self.db.execute("SELECT id,meta FROM frames WHERE id>=? ORDER BY id LIMIT ?",
                                        (offset, limit))
            rows = [self._decode(pair) for pair in pairs]
        return dict(format=self.spec["format"], rows=rows, groups=groups, group_count=group_count, total=total)


@contextmanager
def catalog(store, dataset, control=None):
    item = store.item(dataset, DATA)
    folder = Path(item["path"])
    file = managed(folder, "dataset.json")
    count = bounded(item["meta"]["count"], 1, MAX_RECORDS)
    _identity(file, 16 << 20)
    require(sha256(file) == item["meta"]["dataset_hash"], BAD_DATA)
    spec = read_json(file, 16 << 20)
    if spec.get("format") == "forge-images-v1":
        rows = spec.get("rows")
        require(isinstance(rows, list) and len(rows) == count and isinstance(spec.get("groups"), dict), BAD_DATA)
        yield Catalog(folder, count, spec)
        return
    require(spec.get("format") == "forge-images-v2" and spec.get("count") == count, BAD_DATA)
    file = managed(folder, "frames.sqlite")
    identity = _identity(file, (1 << 20) + count * 16384)
    digest = sha256(file, control) if control else _verified(file, identity)
    require(digest == spec.get("index_hash"), BAD_DATA)
    with closing(sqlite3.connect(file.as_uri()+"?mode=ro&immutable=1", uri=True)) as db, sqlite_control(db, control):
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA cache_size=-4096")
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 64 << 10)
        require(not db.execute("SELECT 1 FROM sqlite_schema WHERE type IN ('view','trigger') LIMIT 1").fetchone(),
                BAD_DATA)
        require(db.execute("SELECT max(id) FROM frames").fetchone()[0] == count-1, BAD_DATA)
        yield Catalog(folder, count, spec, db)
