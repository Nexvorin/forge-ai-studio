"""Public ML API. The manager can calculate estimates without importing torch."""
from .checkpoints import describe, list_checkpoints, resolve_checkpoint
from .config import estimate, presets


def __getattr__(name):
    if name in {"estimate_dpo", "prepare_dpo"}:
        from . import preferences
        return getattr(preferences, name)
    if name in {"estimate_distillation", "prepare_distillation"}:
        from . import distillation
        return getattr(distillation, name)
    if name == "compare_logits":
        from .probabilities import compare_logits
        return compare_logits
    if name == "attach_adapter":
        from .interchange import attach_adapter
        return attach_adapter
    if name in {"train", "benchmark"}:
        from . import training
        return getattr(training, name)
    if name in {"generate", "diagnose", "Session"}:
        from . import inference
        return getattr(inference, name)
    if name in {"import_model", "import_myai", "export_model"}:
        from . import storage
        return getattr(storage, name)
    raise AttributeError(name)
