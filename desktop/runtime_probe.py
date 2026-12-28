"""Run offline library and image tests in the packaged CPU interpreter, without installing pytest there.

Run from the project root using the test venv with pinned pytest, pluggy and
iniconfig. The probe verifies the packaged build before use. It copies only
the test runner's .py files (checked against their local RECORDs) into a new
private QA directory. It never writes to the packaged application.
"""
from __future__ import annotations

import argparse
import base64
from importlib.metadata import distribution
import os
from pathlib import Path
import subprocess
import tempfile

from runtime_setup import digest, local
from stage import BUILD, ROOT, copy
from verify_setup import verified_application

CASES = (
    "tests/test_storage_publish.py",
    "tests/test_vision.py::test_cc0_licenses_english_and_splits",
    "tests/test_vision.py::test_annotation_version_conflict_preview_and_snapshot",
    "tests/test_vision.py::test_annotation_can_mark_empty_frame_and_annotate_mask",
    "tests/test_vision.py::test_tutorial_first_image_requires_annotation_and_rechecks_values",
    "tests/test_vision.py::test_cpu_learning_validation_export_local_import_and_prediction",
    "tests/test_imaging.py::test_edit_dataset_keeps_originals_and_reports_bad_files",
    "tests/test_imaging.py::test_training_history_and_transfer",
    "tests/test_imaging.py::test_seeded_generation_lora_export_and_repeat",
    "tests/test_imaging.py::test_image_transfer_inpaint_and_private_export",
    "tests/test_image_captions.py::test_conditional_offline_copy_and_manual_correction",
)


def test_support(target):
    pins = (ROOT / "requirements.lock").read_text("utf8").splitlines()
    for name in ("pytest", "pluggy", "iniconfig"):
        dist = distribution(name)
        if f"{name}=={dist.version}" not in pins:
            raise ValueError("Check the isolated Python test environment")
        for file in dist.files:
            if file.suffix != ".py":
                continue
            if (file.parts[0] not in {"pytest", "_pytest", "pluggy", "iniconfig", "py.py"}
                    or ".." in file.parts or not file.hash or file.hash.mode != "sha256"):
                raise ValueError("Unexpected test runner source")
            original = local(Path(dist.locate_file(file)))
            sha = digest(original)
            if file.hash.value != base64.urlsafe_b64encode(bytes.fromhex(sha)).decode().rstrip("="):
                raise ValueError("Test runner hashes differ from the installed RECORD")
            copy(original, target / file)
            if digest(target / file) != sha:
                raise ValueError("Test runner source changed")


def environment(rt, trial):
    env = {k: os.environ[k] for k in ("SystemRoot", "SystemDrive", "WINDIR", "ProgramFiles", "ProgramFiles(x86)",
           "ProgramData", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE") if k in os.environ}
    env["PATH"] = os.pathsep.join((str(rt), env["SystemRoot"] + r"\System32", env["SystemRoot"]))
    for key in ("TEMP", "TMP", "APPDATA", "LOCALAPPDATA", "USERPROFILE", "HOME", "FORGE_AI_ROOT",
                "FORGE_CACHE", "FORGE_HOME", "FORGE_SESSION_DIR", "HF_HOME", "TORCH_HOME"):
        (trial / key).mkdir()
        env[key] = str(trial / key)
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    return env


# Pass a fixed source string only. The two paths and the fixed case names are
# arguments, never interpolated code. Tests run without the development venv.
CHECK = """
import sys, importlib.util, io
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw, ImageEnhance, ImageStat, ImageChops, features
from forge.images import load_image, preview, FORMATS
from forge.vision.schema import raster
from forge import server
assert Path(Image.__file__).is_relative_to(Path(sys.executable).parent)
assert str(server.__file__).endswith('server.pyc')
for name in ('_imagingft', '_imagingtk', '_imagingcms', '_avif', '_imagingmath', 'ImageMath', '_imagingmorph'):
    assert importlib.util.find_spec('PIL.' + name) is None
for kind in FORMATS:
    image = Image.new('RGB', (16, 16), 'purple')
    ImageDraw.Draw(image).polygon([(0, 3), (13, 8), (3, 12)], fill='white')
    out = io.BytesIO()
    image.save(out, kind)
    clean = load_image(out.getvalue())
    assert clean.size == (16, 16) and preview(clean).startswith('data:image/jpeg;base64,')
    assert ImageStat.Stat(clean).extrema[0][1] > 220
    assert ImageEnhance.Contrast(clean).enhance(.25).size == (16, 16)
box = {'label': 0, 'kind': 'box', 'points': [(.25, .25), (.75, .75)]}
assert raster([box], (16, 16)).getpixel((7, 7)) == 1
print('Formats', FORMATS, 'features', [(k, features.version(k)) for k in features.get_supported()])
sys.path.append(sys.argv[1])
import pytest
raise SystemExit(pytest.main(['-p', 'no:cacheprovider', '-q', '--tb=no', '--import-mode=importlib',
                             '--basetemp', sys.argv[2], *sys.argv[3:]]))
"""


def run_checks(app):
    trial = Path(tempfile.mkdtemp(dir=BUILD, prefix="runtime-qa-"))
    support = trial / "support"
    rt = local(app / "resources/runtime")
    test_support(support)
    print("Private CPU test folder:", trial.name, flush=True)
    subprocess.run([local(rt / "python.exe"), "-I", "-B", "-X", "utf8", "-u", "-c", CHECK,
                    support, trial / "tests", *CASES],
                   cwd=ROOT, env=environment(rt, trial), timeout=420, check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--installed", action="store_true", help="Test the kept offline installation")
    args = cli.parse_args()
    app, profile = verified_application(args.work.absolute(), installed=args.installed)
    print("Verified package profile:", profile)
    run_checks(app)
