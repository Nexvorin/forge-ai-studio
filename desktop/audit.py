"""Perform a local OSV range check without transmitting package names or project files.
Inputs are the complete upstream PyPI/all.zip and npm/all.zip OSV data dumps.
No network I/O; no files from the archives are extracted or executed.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote
import zipfile

from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version, InvalidVersion

HERE = Path(__file__).resolve().parent


def inventory():
    packages = {"npm": defaultdict(set), "PyPI": defaultdict(set)}
    for directory in (HERE, HERE.parent / "frontend"):
        lock = json.loads((directory / "package-lock.json").read_text("utf8"))
        for key, entry in lock["packages"].items():
            if not key:
                continue
            if (not entry.get("resolved", "").startswith("https://registry.npmjs.org/")
                    or not entry.get("integrity", "").startswith("sha512-")):
                raise ValueError(f"Unverified npm source: {key}")
            packages["npm"][entry.get("name", key.split("node_modules/")[-1])].add(entry["version"])
    for file in (HERE.parent / "requirements.lock", HERE / "cpu.lock"):
        for line in file.read_text("utf8").splitlines():
            if line and not line.startswith("#"):
                name, version = line.split("==")
                packages["PyPI"][canonicalize_name(name)].add(Version(version).public)
    for url, _, _ in json.loads((HERE / "cuda.json").read_text("utf8")):
        name, version, *_ = parse_wheel_filename(unquote(url.rsplit("/", 1)[-1]))
        packages["PyPI"][name].add(version.public)
    index = HERE.parent / "docs/COMPONENTS-0.3.0.csv"
    with index.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["scope"] == "vendored-python" or (row["scope"] == "optional-wasi" and row["component"] == "wasmtime"):
                packages["PyPI"][canonicalize_name(row["component"])].add(Version(row["version"]).public)
    app = json.loads((HERE / "upstream.json").read_text("utf8"))[0][0]
    packages["npm"]["electron"].add(app.split("/download/v")[1].split("/")[0])
    return packages


def compare(a, b, ecosystem):
    if ecosystem == "PyPI":
        x, y = Version(a), Version(b)
    else:
        def semver(text):
            v = text.removeprefix("v").split("+")[0]
            m = re.fullmatch(r"(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:-([A-Za-z0-9.-]+))?", v)
            if not m:
                raise InvalidVersion(text)
            pre = tuple((0, int(p)) if p.isdigit() else (1, p) for p in (m[4] or "").split("."))
            return int(m[1]), int(m[2] or 0), int(m[3] or 0), m[4] is None, pre
        x, y = semver(a), semver(b)
    return (x > y) - (x < y)


def affected(info, version, ecosystem):
    """Match explicit versions and each introduced/fixed or last_affected interval."""
    listed = info.get("versions", [])
    if version in listed:
        return True
    matched_ranges = False
    for interval in info.get("ranges", []):
        if interval["type"] not in ("ECOSYSTEM", "SEMVER"):
            continue
        matched_ranges = True
        on = False
        for event in interval["events"]:
            bound, endpoint = next(iter(event.items()))
            # Some torch PYSEC records encode a build suffix as "-cu124" or "-NA".
            # Compare the public release, as for both +cpu and +cu132 in the lock.
            if ecosystem == "PyPI" and info.get("package", {}).get("name") == "torch":
                endpoint = re.sub(r"^(\d+(?:\.\d+){2})-(?:cu\d+|NA)$", r"\1", endpoint)
            if bound == "introduced":
                on = endpoint == "0" or compare(version, endpoint, ecosystem) >= 0
            elif on and bound in ("fixed", "limit", "last_affected"):
                if endpoint == "*" or compare(version, endpoint, ecosystem) < int(bound == "last_affected"):
                    return True
                on = False
            elif bound not in ("fixed", "limit", "last_affected"):
                raise ValueError("Unsupported OSV interval")
        if on:
            return True
    if not matched_ranges and not listed:
        raise ValueError("No matching range or version list")
    return False


def check(archive, ecosystem, packages):
    records, findings, unknown = 0, set(), set()
    with archive.open("rb") as fp:
        checksum = hashlib.file_digest(fp, "sha256").hexdigest()
    with zipfile.ZipFile(archive) as source:
        entries = source.infolist()
        if len(entries) > 750_000 or sum(e.file_size for e in entries) > 2 << 30:
            raise ValueError("OSV dataset exceeds the audit limit.")
        for entry in entries:
            if entry.file_size > 16 << 20 or not entry.filename.endswith(".json"):
                raise ValueError("Unexpected OSV record.")
            record = json.loads(source.read(entry))
            if record.get("withdrawn"):
                continue
            records += 1
            for item in record.get("affected", []):
                package = item.get("package") or {}
                if package.get("ecosystem") != ecosystem:
                    continue
                name = package["name"]
                if ecosystem == "PyPI":
                    name = canonicalize_name(name)
                for version in packages.get(name, ()):
                    key = (name, version, record["id"])
                    try:
                        if affected(item, version, ecosystem):
                            findings.add(key)
                    except (ValueError, KeyError, TypeError):
                        unknown.add(key)
    return {"sha256": checksum, "advisories": records, "unique_names": len(packages),
            "versions": sum(map(len, packages.values())),
            "matches": sorted(findings), "manual_review": sorted(unknown - findings)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, help="directory with npm.zip and PyPI.zip")
    args = cli.parse_args()
    result = {eco: check(args.folder / f"{eco}.zip", eco, pkgs) for eco, pkgs in inventory().items()}
    print(json.dumps(result, indent=2))
    if any(group["matches"] or group["manual_review"] for group in result.values()):
        raise SystemExit(1)
