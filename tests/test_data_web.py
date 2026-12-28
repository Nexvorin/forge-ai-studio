"""Пограничные случаи поиска и загрузки. В этих тестах сеть не используется."""
import hashlib
import io
import json
import socket
from contextlib import contextmanager

import pytest

from forge import data
from forge.data import downloads, sources, web

URL = "https://public.example.org/train.jsonl"


class Body(io.BytesIO):
    def __init__(self, body, status=200, headers=None):
        super().__init__(body)
        self.status = status
        self.headers = {"Content-Length": str(len(body)), **(headers or {})}

    def getheader(self, name, default=None):
        return self.headers.get(name, default)


def spec(body=b"abc", name="train.jsonl"):
    src = dict(url=URL, provider="url", name="source", files=[dict(
        path=name, url=URL, bytes=len(body), sha256=hashlib.sha256(body).hexdigest())])
    opts = dict(files=[name], max_bytes=max(1, len(body)), license_confirmed=True)
    return src, opts


@pytest.mark.parametrize("url", [
    "http://example.org/data", "file:///tmp/d", "https://127.0.0.1/x", "https://127.0.0.1:3000/",
    "https://user:pw@example.org/data", "https://169.254.169.254/latest/meta-data",
    "https://[::1]/", "https://[::ffff:10.0.0.1]/", "https://[64:ff9b::a00:1]/",
    "https://localhost/data", "https://home.local/x", "https://224.0.0.1/x", "https://10.0.0.3/x",
    "https://example.org/data?token=value", "https://example.org/data?X-Amz-Signature=test",
])
def test_block_private_or_sensitive_urls(url):
    with pytest.raises(ValueError):
        web.public_url(url)


@pytest.mark.parametrize("url", [
    "https://127.1", "https://0177.0.0.1", "https://0x7f.0.0.1", "https://[fec0::1]",
    "https://[64:ff9b:1::1]", "https://[2002:7f00:1::1]", "https://[3fff::1]",
    "https://192.88.99.1", "https://foo..example.com", "https://example.com/?%6bey=x",
    "https://example.com/?download=yes;authorization=x", "https://example.com/\x1f",
])
def test_reject_ambiguous_and_special_destinations(url):
    with pytest.raises(ValueError):
        web.public_url(url)


def test_direct_network_and_vpn_rejected_before_socket(monkeypatch):
    from types import SimpleNamespace

    nic = SimpleNamespace(family=socket.AF_INET, address="8.8.8.40", netmask="255.255.255.0", ptp="1.1.1.1")
    monkeypatch.setattr(web.psutil, "net_if_addrs", lambda: {"test": [nic]})
    monkeypatch.setattr(web.socket, "socket", lambda *_: pytest.fail("Network connection not expected"))
    for ip in ("8.8.8.40", "8.8.8.80", "1.1.1.1"):
        answers = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 443))]
        monkeypatch.setattr(web.socket, "getaddrinfo", lambda *_, **kw: answers)
        with pytest.raises(ValueError, match="сети"):
            web._connect("example.org", 1)


def test_only_range_headers_and_signed_redirects_are_supported(monkeypatch):
    monkeypatch.setattr(web, "_connect", lambda *_: pytest.fail("Network connection not expected"))
    for header in ({"Host": "example.org"}, {"Cookie": "x"}, {"If-Range": "x\r\n y"}):
        with pytest.raises(ValueError), web.request(URL, header):
            pass
    signed = URL + "?X-Amz-Signature=dummy"
    assert web.public_url(signed, transient=True) == signed


@pytest.mark.parametrize("name", ["../data.txt", "/bad.json", "a\\b.txt", "folder/CON.txt",
                                   "a.txt:ads", ".git/hooks/evil.py", "meta.json", "file.exe", "a//b.txt",
                                   "META.json/data.txt"])
def test_block_download_paths(name):
    source, options = spec(name=name)
    with pytest.raises(ValueError):
        data.validate_download(source, options)


def test_preflight_rejects_nested_file_collision_and_malformed_card():
    source, opts = spec()
    with pytest.raises(ValueError, match="папка"):
        data.validate_download(source, dict(opts, files=["train.jsonl", "TRAIN.jsonl/sub.txt"]))
    for entry in (None, ["a"], {"path": "train.jsonl", "sha256": 45}):
        with pytest.raises(ValueError):
            data.validate_download(dict(source, files=[entry]), opts)


def test_resumed_download_rechecks_source_not_only_local_marker(tmp_path, monkeypatch):
    source, opts = spec()
    stage = tmp_path / ".forge-download"
    stage.mkdir()
    name = "train.jsonl"
    local_bytes = b"xyz"
    (tmp_path / name).write_bytes(local_bytes)
    sidecar = stage / (hashlib.sha256(name.encode()).hexdigest() + ".json")
    result = dict(path=name, bytes=3, sha256=hashlib.sha256(local_bytes).hexdigest(), verified=True)
    sidecar.write_text(json.dumps(dict(source=source["files"][0], result=result)))
    monkeypatch.setattr(downloads, "request", lambda *_: pytest.fail("Network connection not expected"))
    with pytest.raises(ValueError, match="источника"):
        data.download(source, tmp_path, opts)
    assert not (tmp_path / "meta.json").exists()


def test_dns_private_answer_and_redirect(monkeypatch):
    addresses = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 443)),
                 (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.10", 443))]
    monkeypatch.setattr(web.socket, "getaddrinfo", lambda *a, **kw: addresses)
    with pytest.raises(ValueError, match="частные"):
        web.api(URL)

    class Redirect:
        def request(self, *a, **kw):
            pass

        def getresponse(self):
            return Body(b"", 302, {"Location": "https://192.168.0.1/"})

        def close(self):
            pass

    monkeypatch.setattr(web, "_connect", lambda *_: Redirect())
    with pytest.raises(ValueError, match="частные"):
        web.api(URL)


def test_interrupted_resume_and_checksum(tmp_path, monkeypatch):
    content = b"a" * (400 << 10)
    src, opts = spec(content)
    prior = []

    @contextmanager
    def serve(url, headers, timeout):
        if prior:
            assert headers == {"Range": f"bytes={256 << 10}-", "If-Range": '"v1"'}
            head = {"Content-Range": f"bytes {256 << 10}-{len(content)-1}/{len(content)}", "ETag": '"v1"'}
            prior.append("resumed")
            yield Body(content[256 << 10:], 206, head)
        else:
            class Cut(Body):
                def read(self, size):
                    if self.tell():
                        raise data.Interrupted("pause")
                    return super().read(size)
            prior.append("initial")
            yield Cut(content, headers={"ETag": '"v1"'})

    monkeypatch.setattr(downloads, "request", serve)
    checked = data.validate_download(src, opts)
    assert data.validate_download(checked, opts) == checked
    out = tmp_path / "download"
    with pytest.raises(data.Interrupted):
        data.download(checked, out, opts)
    assert not (out / "train.jsonl").exists()
    reserved = []
    monkeypatch.setattr(downloads, "available", lambda out, required=0: reserved.append(required))
    result = data.download(checked, out, opts)
    assert reserved[0] == len(content) - (256 << 10)
    assert prior == ["initial", "resumed"]
    assert result["files"][0]["verified"]
    assert result["bytes"] == len(content)
    assert (out / "train.jsonl").read_bytes() == content
    assert data.download(checked, out, opts) == result
    assert prior == ["initial", "resumed"]
    with (out / "train.jsonl").open("r+b") as stream:
        stream.write(b"X")
    with pytest.raises(ValueError, match="целостность"):
        data.download(checked, out, opts)


def test_download_fails_closed(tmp_path, monkeypatch):
    source, opts = spec()
    with pytest.raises(ValueError):
        data.download(source, tmp_path, {**opts, "license_confirmed": False})
    with pytest.raises(ValueError):
        data.download(source, tmp_path, {**opts, "max_bytes": 2})

    @contextmanager
    def serve(*a, **kw):
        yield Body(b"bad")
    monkeypatch.setattr(downloads, "request", serve)
    with pytest.raises(ValueError, match="Контрольная сумма"):
        data.download(source, tmp_path, opts)
    assert not (tmp_path / "train.jsonl").exists() and not (tmp_path / "meta.json").exists()

    def offline(*a):
        raise socket.gaierror
    monkeypatch.setattr(web, "_connect", offline)
    with pytest.raises(ValueError, match="Интернет"):
        data.search("Справочник")


def test_missing_or_untrusted_reference_fails_before_network(tmp_path, monkeypatch):
    source, opts = spec()
    monkeypatch.setattr(downloads, "request", lambda *a, **k: pytest.fail("No network allowed"))
    name = source["files"][0]["path"]
    with pytest.raises(ValueError, match="SHA-256"):
        data.download(source, tmp_path, dict(opts, checksums={name: "d" * 64}))
    source["files"][0]["sha256"] = None
    for bad in (None, {}, [], {"other.txt": "d" * 64}, {name: 75}, {name: "G" * 64},
                {name: "d" * 65}, {name: "d" * 63}):
        with pytest.raises(ValueError, match="SHA-256"):
            data.download(source, tmp_path, dict(opts, checksums=bad))
    with pytest.raises(ValueError, match="SHA-256"):
        data.download(source, tmp_path, opts)
    assert not list(tmp_path.iterdir())


def test_manual_reference_is_pinned_before_queue_and_resume(tmp_path, monkeypatch):
    source, opts = spec()
    entry = source["files"][0]
    supplied = {entry["path"]: entry.pop("sha256").upper()}
    clean = data.validate_download(source, dict(opts, checksums=supplied))
    assert clean["files"][0]["sha256"] == hashlib.sha256(b"abc").hexdigest()
    assert data.validate_download(clean, opts) == clean
    assert data.validate_download(clean, dict(opts, checksums=supplied)) == clean
    attempts = [b"a", b"xx", b"abc"]
    ranges = []

    @contextmanager
    def serve(url, headers, **kwargs):
        ranges.append(headers.get("Range"))
        raw = attempts.pop(0)
        if headers.get("Range"):
            yield Body(raw, status=206, headers={"Content-Range": "bytes 1-2/3"})
        else:
            yield Body(raw, headers={"Content-Length": "3"})

    monkeypatch.setattr(downloads, "request", serve)
    with pytest.raises(ValueError, match="Загрузка неполная"):
        data.download(clean, tmp_path, opts)
    with pytest.raises(ValueError, match="Контрольная сумма"):
        data.download(clean, tmp_path, opts)
    assert not (tmp_path / "meta.json").exists()
    assert not (tmp_path / entry["path"]).exists()
    result = data.download(clean, tmp_path, opts)
    assert ranges == [None, "bytes=1-", None]
    assert result["files"][0]["verified"] is True
    assert (tmp_path / entry["path"]).read_bytes() == b"abc"


def test_parallel_and_no_credentials(tmp_path, monkeypatch):
    src, opts = spec()
    opts["files"].append("sub/other.jsonl")
    opts["max_bytes"] = 6
    src["files"].append({**src["files"][0], "path": "sub/other.jsonl", "url": URL + "?raw=1"})
    src["internal"] = "unused information"
    assert "internal" not in data.validate_download(src, opts)

    @contextmanager
    def serve(*a, **kw):
        yield Body(b"abc")
    monkeypatch.setattr(downloads, "request", serve)
    detail = data.download(src, tmp_path, opts)
    assert detail["bytes"] == 6 and len(detail["files"]) == 2
    assert (tmp_path / "sub/other.jsonl").read_bytes() == b"abc"


def test_search_public_metadata_and_safe_llm(monkeypatch):
    queries = []

    def lookup(url, params, **kw):
        queries.append((url, params))
        return [{"id": "open/corpus", "tags": ["language:ru", "license:cc0-1.0", "format:parquet"],
                 "cardData": {"dataset_info": {"download_size": 100, "splits": [{"num_examples": 7}]}}}]
    monkeypatch.setattr(sources, "api", lookup)
    result = data.search("Найди русские диалоги", {"format": "parquet", "license": "CC0"})
    assert result["terms"] == ["chat"] and result["items"][0]["examples"] == 7
    assert all(p["filter"] == "language:ru" for _, p in queries)
    assert data.search("диалоги", {"max_bytes": 99})["items"] == []
    result = data.search("диалоги", {"intelligent": True}, generate=lambda *_:
                         json.dumps(["conversations", "https://localhost", "bad&&command"]))
    assert result["terms"] == ["conversations"]
    assert queries[-1][1]["search"] == "conversations"
    with pytest.raises(ValueError):
        data.search("user@example.org")


def test_search_interleaves_topics_and_filters_data_type(monkeypatch):
    topics = {"physics":["physics-notes","physics-corpus"], "math":["math-qa","math-chat"],
              "computer science":[], "programming":["code-python"]}
    def fetch(url, params):
        return [dict(id="open/" + name, tags=["language:ru"]) for name in topics[params["search"]]]
    monkeypatch.setattr(sources, "api", fetch)
    query = "Материалы по физике, математике и информатике на русском"
    results = data.search(query, {"limit":3})
    assert [row["id"] for row in results["items"]] == ["open/physics-notes", "open/math-qa", "open/code-python"]
    assert any("программированию" in note for note in results["warnings"])
    assert data.search(query, {"data_type":"code"})["items"][0]["id"] == "open/code-python"
    assert data.search(query, {"data_type":"dialogue"})["items"][0]["id"] == "open/math-chat"


def test_natural_size_target_and_hard_cap(monkeypatch):
    def fetch(url, params):
        return [{"id":f"open/corpus-{n}", "cardData":{"dataset_info":{"download_size":n}}}
                for n in (1_000_000, 4_950_000_000, 2_000_000_000, 2_097_152)]
    monkeypatch.setattr(sources, "api", fetch)
    assert data.search("Найди 5 ГБ энциклопедических данных")["items"][0]["bytes"] == 4_950_000_000
    assert [r["bytes"] for r in data.search("Данные до 2 МиБ")["items"]] == [1_000_000, 2_097_152]
    assert [r["bytes"] for r in data.search("Данные от 2,1 ГБ")["items"]] == [4_950_000_000]
    for opts in ({"max_duplicates":2}, {"min_bytes":"1000"}, {"data_type":"unsupported"}):
        with pytest.raises(ValueError):
            data.search("Материалы", opts)


def test_sample_stats_compare_full_rows_not_display_prefixes():
    response = {"examples":1000}
    samples = [sources._sample_text({"text":"а" * 900 + str(i)}) for i in (1, 2, 2)]
    sources._sample_stats(response, samples, "проверка")
    assert response["sample_stats"]["repeated"] == 1
    assert response["token_estimate"]["low"] == 901 * 1000 // 5
    assert len(response["samples"][0]) == 800
    partial = {"examples":1000}
    sources._sample_stats(partial, samples, "проверка", truncated=True)
    assert "token_estimate" not in partial


def test_card_structures_inferred_from_features():
    card = sources._hf_card("hf", {"id":"source/mixed","cardData":{"dataset_info":{"features":[
        {"name":"chosen"},{"name":"rejected"},{"name":"question"},{"name":"answer"},{"name":"text"}]}}})
    assert card["data_types"] == ["preference","qa","text"]
