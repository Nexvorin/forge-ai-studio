"""Static extension points for shipped model families. Never load paths from user input."""
import keyword
import re
from dataclasses import dataclass
from functools import cached_property
from importlib import import_module
from types import MappingProxyType
from typing import Mapping, Protocol


# The first segment of an action is the module key. Leave core API prefixes and
# runtime packages alone, even if a future adapter were added under a wrong name.
_RESERVED = frozenset("""
    api arena benchmark build chat compare control create data demo desktop detach
    device diagnose distill documents download energy estimate evaluate export
    generate hardware history import inspect interface job language link local
    ml model models pipeline presets preview queue rate recipe reforge report
    retrieve runtime schedule search server settings source state storage submit
    synthesize teacher train update worker con prn aux nul
""".split())


class Backend(Protocol):
    def action(self, studio, action: str, p: dict) -> dict: ...
    def prepare(self, store, kind: str, params: dict) -> tuple[dict, str]: ...
    def run(self, ctx) -> dict: ...


def _names(values: tuple[str, ...], *, optional=False):
    if (type(values) is not tuple or not optional and not values
            or any(type(v) is not str or len(v) > 48 or not re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", v)
                   for v in values) or len(values) != len(set(values))):
        raise ValueError("Expected distinct lower-case action or output identifiers")


@dataclass(frozen=True)
class Module:
    key: str
    jobs: tuple[str, ...]
    outputs: tuple[str, ...]
    training: tuple[str, ...] = ("train",)
    inference: tuple[str, ...] = ()

    def __post_init__(self):
        if (type(self.key) is not str or not re.fullmatch("[a-z][a-z0-9]{0,30}", self.key)
                or keyword.iskeyword(self.key) or self.key in _RESERVED
                or re.fullmatch("(?:com|lpt)[0-9]", self.key)):
            raise ValueError("Invalid or reserved model family name")
        _names(self.jobs)
        _names(self.outputs)
        _names(self.training, optional=True)
        _names(self.inference, optional=True)
        if set(self.training).intersection(self.inference):
            raise ValueError("A job cannot be both training and inference")
        if not set(self.training + self.inference) <= set(self.jobs):
            raise ValueError("Training and inference must reference registered jobs")

    @cached_property
    def backend(self) -> Backend:
        if BY_KEY.get(self.key) is not self:
            raise ValueError("The module must ship with the application")
        module = import_module("." + self.key, __package__)
        if not all(callable(getattr(module, name, None)) for name in ("action", "prepare", "run")):
            raise TypeError("Incomplete Forge module")
        return module


@dataclass(frozen=True)
class Registry:
    families: Mapping[str, Module]
    jobs: Mapping[str, Module]
    folders: Mapping[str, str]
    training: frozenset[str]
    inference: frozenset[str]


def registry(modules: tuple[Module, ...]) -> Registry:
    """Compile the declarative catalogue once. Does not import any adapter or ML runtime."""
    families, jobs, folders = {}, {}, {}
    training, inference = set(), set()
    for module in modules:
        if type(module) is not Module or module.key in families:
            raise ValueError("Duplicate or unknown model family")
        name = module.key
        families[name] = module
        jobs.update({name + "_" + job: module for job in module.jobs})
        folders.update({name + "_" + out: name + "-" + out + "s" for out in module.outputs})
        training.update(name + "_" + job for job in module.training)
        inference.update(name + "_" + job for job in module.inference)
    return Registry(MappingProxyType(families), MappingProxyType(jobs), MappingProxyType(folders),
                    frozenset(training), frozenset(inference))


MODULES = (
    Module("vision", ("import", "train", "predict", "export"), ("dataset", "model"),
           inference=("predict",)),
    Module("imaging", ("import", "train", "generate", "export", "encoder_import"),
           ("dataset", "model", "result", "encoder"), inference=("generate",)),
)
STUDIO = registry(MODULES)
BY_KEY, BY_JOB, OUTPUTS = STUDIO.families, STUDIO.jobs, STUDIO.folders
MODULE_JOBS = frozenset(BY_JOB)
MODULE_TRAIN, MODULE_INFER = STUDIO.training, STUDIO.inference
