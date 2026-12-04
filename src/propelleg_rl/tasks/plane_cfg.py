"""V1 flat-ground locomotion task configuration (`plane`)."""

from __future__ import annotations

from dataclasses import dataclass

from .base_cfg import BaseTaskCfg


@dataclass
class PlaneTaskCfg(BaseTaskCfg):
    """Clean v1 flat-ground task (vx ±1.5, yaw ±2, height 0.09..0.15 m, no zero-speed mix)."""

    name: str = "plane"


_TASK_REGISTRY: dict[str, type[BaseTaskCfg]] = {
    "plane": PlaneTaskCfg,
}


def list_tasks() -> tuple[str, ...]:
    """Return registered task names."""
    return tuple(_TASK_REGISTRY)


def get_task_cfg(name: str) -> BaseTaskCfg:
    """Instantiate a task configuration by name."""
    if name not in _TASK_REGISTRY:
        raise KeyError(f"Unknown task {name!r}. Available: {list_tasks()}")
    return _TASK_REGISTRY[name]()
