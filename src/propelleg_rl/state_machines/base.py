"""Base interface for modular task state machines (jump, airborne, flight, single-wheel)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from ..env.base_env import BaseEnv


class StateMachineBase:
    """Lifecycle hooks invoked by `BaseEnv` without hardcoding task branches."""

    def reset(self, env: BaseEnv, env_ids: torch.Tensor) -> None:
        """Reset per-environment state-machine buffers for `env_ids`."""

    def pre_step(self, env: BaseEnv, actions: torch.Tensor) -> None:
        """Run once per 100 Hz policy step before physics substeps."""

    def post_step(self, env: BaseEnv, metrics: dict[str, torch.Tensor]) -> None:
        """Run once per 100 Hz policy step after physics substeps."""

    def command_override(
        self, env: BaseEnv, commands: torch.Tensor, jump_commands: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Optionally adjust `(commands, jump_commands)` before building observations."""
        return commands, jump_commands

    def reward_terms(
        self, env: BaseEnv, metrics: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Return additional unweighted reward rates or per-step terms."""
        return {}

    def termination_reasons(
        self, env: BaseEnv, metrics: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Return additional boolean termination masks."""
        return {}

    def extra_logs(self, env: BaseEnv, env_ids: torch.Tensor) -> dict[str, Any]:
        """Return episode summary scalars logged on reset."""
        return {}


class NullStateMachine(StateMachineBase):
    """No-op state machine used by pure flat-ground locomotion (`plane`)."""
