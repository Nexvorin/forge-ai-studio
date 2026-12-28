"""Static extension contract. No third-party module or remote code is loaded."""
from types import SimpleNamespace

import pytest

from forge import modules, paths, planning, queue
from forge.modules import Module, registry


def test_installed_families_share_queue_and_storage_contracts():
    assert set(modules.BY_KEY) == {"vision", "imaging"}
    assert set(modules.MODULE_TRAIN) == {"vision_train", "imaging_train"}
    assert set(modules.MODULE_INFER) == {"vision_predict", "imaging_generate"}
    assert modules.MODULE_JOBS <= planning.KINDS
    assert modules.MODULE_TRAIN <= queue.PAUSABLE
    assert modules.MODULE_TRAIN | modules.MODULE_INFER <= queue.PYTORCH_JOBS
    assert dict(modules.OUTPUTS).items() <= paths.FOLDERS.items()
    for family in modules.MODULES:
        backend = family.backend
        assert backend.__name__ == "forge." + family.key
        for kind in family.jobs:
            assert modules.BY_JOB[f"{family.key}_{kind}"].backend is backend
        assert callable(backend.run) and callable(backend.prepare) and callable(backend.action)


def test_compile_extensions_without_loading_code_or_exposing_uninstalled_routes(monkeypatch):
    hypothetical = [("tts", "speak"), ("asr", "transcribe"), ("audio", "generate"),
                    ("video", "render"), ("mesh3d", "reconstruct"), ("forecast", "predict")]
    monkeypatch.setattr(modules, "import_module", lambda *a: pytest.fail("Unexpected package import"))
    extra = tuple(Module(key, ("import", "fit", infer, "export"), ("dataset", "model", "result"),
                         training=("fit",), inference=(infer,)) for key, infer in hypothetical)
    version = registry(modules.MODULES + extra)
    for family in extra:
        key = family.key
        action = key + "_" + family.inference[0]
        assert action in version.inference and version.jobs[action] is family
        assert key + "_fit" in version.training
        assert version.folders[key + "_result"] == key + "-results"
        assert key not in modules.BY_KEY and action not in planning.KINDS
        with pytest.raises(ValueError):
            _ = family.backend
    with pytest.raises(TypeError):
        version.families["tts"] = extra[0]
    with pytest.raises(ValueError):
        registry(extra + extra)
    with pytest.raises(ValueError):
        registry((SimpleNamespace(key="video"),))


@pytest.mark.parametrize("key", ("distill", "desktop", "model", "storage", "aux", "com1", "nul", "x/y",
                                 "upperCASE", "3d", "a.b", "x_v", "ключ", "lambda", "\0", "", None))
def test_conflicting_prefixes_are_rejected(key):
    with pytest.raises(ValueError):
        Module(key, ("train",), ("model",))


@pytest.mark.parametrize("override", [
    {"jobs": ("import",)}, {"outputs": ()}, {"training": ["train"]},
    {"jobs": ("train", "train")}, {"outputs": ("../data",)}, {"outputs": ("model", "model")},
    {"inference": ("train",)}, {"inference": ("render",)}, {"training": ("train", "train")},
    {"jobs": ("train", "a__b")}, {"outputs": ("",)}, {"outputs": (3,)},
])
def test_bad_capabilities_fail_during_registration(override):
    with pytest.raises(ValueError):
        Module(**(dict(key="audio", jobs=("train",), outputs=("model",)) | override))
