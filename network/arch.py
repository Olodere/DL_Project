"""Model architectures: (B, T, D) -> (B,)

Every architecture registers itself via @register_arch(name, **defaults).
The registry powers `build(name, input_dim, **overrides)` and provides
metadata for checkpoint files (so loaded models rebuild themselves).

To add a new architecture:
  1. Define a class or factory returning an nn.Module.
  2. Decorate it with @register_arch("name", **default_kwargs).
  3. Reference it by name in the notebook's MODEL_PLAN.

See the example LSTM at the bottom of this file.
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn


ARCHITECTURES: dict[str, dict] = {}


def register_arch(name: str, **defaults):
    """Register a factory function as a named architecture."""
    def deco(fn: Callable[..., nn.Module]) -> Callable[..., nn.Module]:
        ARCHITECTURES[name] = {"factory": fn, "defaults": defaults}
        return fn
    return deco


def build(arch_name: str, input_dim: int, **overrides) -> nn.Module:
    """Instantiate a registered architecture with defaults + overrides."""
    if arch_name not in ARCHITECTURES:
        raise ValueError(
            f"unknown arch {arch_name!r}; "
            f"available: {sorted(ARCHITECTURES)}"
        )
    spec = ARCHITECTURES[arch_name]
    kwargs = {**spec["defaults"], **overrides}
    return spec["factory"](input_dim, **kwargs)


# ---------------------------------------------------------------------------
# Implementations
# ---------------------------------------------------------------------------

class GRUForecaster(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_dim, hidden, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class CNNRNNForecaster(nn.Module):
    def __init__(
        self,
        input_dim: int,
        channels: int = 32,
        hidden: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.gru = nn.GRU(channels, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.conv(x)
        x = x.transpose(1, 2)
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)
    
# --- Example: adding an LSTM is 15 lines. Uncomment to try. -----------------
#
class LSTMForecaster(nn.Module):
    def __init__(self, input_dim, hidden=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden // 2, 1),
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


# ---------------------------------------------------------------------------
# Registrations
# ---------------------------------------------------------------------------

@register_arch("gru", hidden=64, num_layers=2)
def build_gru(input_dim, hidden=64, num_layers=2, dropout=0.2):
    return GRUForecaster(input_dim, hidden, num_layers, dropout)


@register_arch("hybrid", channels=32, hidden=64)
def build_hybrid(input_dim, channels=32, hidden=64, dropout=0.2):
    return CNNRNNForecaster(input_dim, channels, hidden, dropout)


@register_arch("lstm", hidden=64, num_layers=2)
def build_lstm(input_dim, hidden=64, num_layers=2, dropout=0.2):
    return LSTMForecaster(input_dim, hidden, num_layers, dropout)