"""Objective plugins for the continued-pretraining runner (S4X, DECISIONS.md D-033).

The S4.1/S4.2 objectives are hard-wired into :mod:`src.objectives.pretrain`.
The S4X arms (JEPA-style latent targets, LeJEPA with leads as views,
variational shared/private latents, territory-conditional decoding, ...) are
larger and are developed in parallel, so instead of each arm editing the
runner, an arm is a class in its own module under ``src.objectives`` and is
named from the pretraining YAML::

    objective: plugin
    plugin: src.objectives.<module>:<Class>
    plugin_kwargs: {...}          # passed to the constructor; hashed into config_sha

Contract with the runner (``pretrain.train``):

* the plugin is built once, **after** the encoder, as
  ``Class(cfg, arch, encoder, **plugin_kwargs)`` -- so it can hold an EMA copy
  of the encoder as a teacher;
* its parameters that require gradients join the optimiser with the encoder's
  (parameters with ``requires_grad=False``, e.g. a teacher, are never updated
  by it);
* :meth:`step` is called for every batch inside the runner's autocast and
  returns ``(loss, components)``; ``rows`` are the batch's cache row indices, so
  a plugin can look up any per-record target (descriptors, beats, metadata)
  from arrays it loads itself -- in cache row order, never from the reporting
  fold, which the runner has already excluded from the loader;
* :meth:`after_optimizer_step` is called after every optimiser step (EMA
  updates, schedules);
* :meth:`diagnostics` is merged into ``diagnostics.json`` under ``"plugin"``;
* :meth:`state_dict_for_save` is what lands in ``aux.pt`` (drop large buffers
  such as a teacher by overriding it).

The downstream contract is unchanged: only the encoder (``encoder.pt``) is
used after pretraining, and features are its per-lead CLS / mean tokens.
"""

from __future__ import annotations

import importlib
from typing import Any

import torch
import torch.nn as nn

#: Plugins must live in this package, so a YAML cannot import arbitrary code.
PLUGIN_PACKAGE = "src.objectives."


class ObjectivePlugin(nn.Module):
    """Base class for an S4X pretraining objective. See the module docstring."""

    def __init__(self, cfg: Any, arch: dict, encoder: nn.Module, **kwargs: Any) -> None:
        super().__init__()
        if kwargs:
            raise TypeError(f"{type(self).__name__} got unexpected plugin_kwargs {sorted(kwargs)}")
        self.arch = dict(arch)
        self.mask_ratio = float(getattr(cfg, "mask_ratio", 0.9))

    def step(
        self,
        encoder: nn.Module,
        x: torch.Tensor,
        beta: float,
        generator: torch.Generator,
        *,
        rows: torch.Tensor | None = None,
        targets: torch.Tensor | None = None,
        progress: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        raise NotImplementedError

    def after_optimizer_step(self, encoder: nn.Module, *, step: int, progress: float) -> None:
        return None

    @torch.no_grad()
    def diagnostics(self, encoder: nn.Module, x: torch.Tensor) -> dict[str, Any]:
        return {}

    def state_dict_for_save(self) -> dict[str, Any]:
        return self.state_dict()


def load_plugin_class(spec: str | None) -> type[ObjectivePlugin]:
    """``"src.objectives.module:Class"`` -> the class, validated."""
    if not spec or ":" not in spec:
        raise ValueError(f"plugin must look like 'src.objectives.<module>:<Class>', got {spec!r}")
    module, _, name = spec.partition(":")
    if not module.startswith(PLUGIN_PACKAGE):
        raise ValueError(f"plugins must live under {PLUGIN_PACKAGE!r}, got {module!r}")
    cls = getattr(importlib.import_module(module), name, None)
    if not (isinstance(cls, type) and issubclass(cls, ObjectivePlugin)):
        raise TypeError(f"{spec} is not an ObjectivePlugin subclass")
    return cls


__all__ = ["ObjectivePlugin", "load_plugin_class", "PLUGIN_PACKAGE"]
