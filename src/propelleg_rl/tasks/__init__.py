"""Task configuration registry."""

from __future__ import annotations

from .base_cfg import (
    ActuatorCfg,
    BaseTaskCfg,
    CommandCfg,
    ObsCfg,
    PhysicsCfg,
    RandomizationCfg,
    RewardCfg,
    TerminationCfg,
    TrainCfg,
    task_from_dict,
)
from .plane_cfg import PlaneTaskCfg, get_task_cfg, list_tasks

__all__ = [
    "ActuatorCfg",
    "BaseTaskCfg",
    "CommandCfg",
    "ObsCfg",
    "PhysicsCfg",
    "PlaneTaskCfg",
    "RandomizationCfg",
    "RewardCfg",
    "TerminationCfg",
    "TrainCfg",
    "get_task_cfg",
    "list_tasks",
    "task_from_dict",
]
