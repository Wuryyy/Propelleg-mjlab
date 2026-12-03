"""Running observation normalizer safe for constant-zero reserved channels and ONNX baking."""

from __future__ import annotations

import torch
from torch import nn


class SafeRunningNormalizer(nn.Module):
    """Welford running normalizer that leaves near-constant channels unscaled (`std = 1.0`).

    Reserved channels (such as jump commands `[9:12]` or disabled rotor speeds `[30:32]`
    during flat-ground training) have zero variance. Using `std = 1.0` and `mean = 0.0`
    when `var < var_threshold` avoids dividing by `eps` and keeps resume transitions smooth.
    """

    def __init__(
        self,
        dim: int,
        *,
        eps: float = 1e-2,
        var_threshold: float = 1e-8,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.var_threshold = float(var_threshold)
        self.enabled = bool(enabled)
        self.register_buffer("count", torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("running_mean", torch.zeros(self.dim, dtype=torch.float32))
        self.register_buffer("running_var", torch.ones(self.dim, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """Update running mean and variance from batch `x` of shape `(..., dim)`."""
        if not self.enabled:
            return
        flat = x.reshape(-1, self.dim).to(dtype=torch.float64)
        batch_count = flat.shape[0]
        if batch_count == 0:
            return
        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False) if batch_count > 1 else torch.zeros_like(batch_mean)

        old_count = float(self.count.item())
        if old_count == 0.0:
            self.running_mean.copy_(batch_mean.to(torch.float32))
            self.running_var.copy_(batch_var.to(torch.float32))
            self.count.fill_(float(batch_count))
            return

        new_count = old_count + batch_count
        delta = batch_mean - self.running_mean.to(torch.float64)
        new_mean = self.running_mean.to(torch.float64) + delta * (batch_count / new_count)
        m_a = self.running_var.to(torch.float64) * old_count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.square() * (old_count * batch_count / new_count)
        self.running_mean.copy_(new_mean.to(torch.float32))
        self.running_var.copy_((m2 / new_count).to(torch.float32))
        self.count.fill_(new_count)

    def effective_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(mean, std)` with zero-variance dimensions guarded to `(0.0, 1.0)`."""
        if not self.enabled or float(self.count.item()) == 0.0:
            return torch.zeros_like(self.running_mean), torch.ones_like(self.running_var)
        active = self.running_var >= self.var_threshold
        mean = torch.where(active, self.running_mean, torch.zeros_like(self.running_mean))
        std = torch.where(active, torch.sqrt(self.running_var + self.eps), torch.ones_like(self.running_var))
        return mean, std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize `x` using current statistics (ONNX-exportable pure tensor ops)."""
        if not self.enabled:
            return x
        mean, std = self.effective_stats()
        return (x - mean) / std


class FrozenAffineNorm(nn.Module):
    """Static `(x - mean) / std` layer baked into ONNX at export time."""

    def __init__(self, normalizer: SafeRunningNormalizer) -> None:
        super().__init__()
        mean, std = normalizer.effective_stats()
        self.register_buffer("mean", mean.detach().clone())
        self.register_buffer("inv_std", (1.0 / std.detach()).clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) * self.inv_std
