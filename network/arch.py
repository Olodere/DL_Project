"""Model architectures: (B, T, D) -> (B,)

  - Input: float32 tensor (batch, window, features).
  - Output: float32 tensor (batch,), one predicted log-return per sample.

"""
from __future__ import annotations

import torch
import torch.nn as nn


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
            input_dim,
            hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        out, _ = self.gru(x)
        last = out[:, -1, :]
        return self.head(last).squeeze(-1)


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
        # x: (B, T, D) conv1d expects (B, C, T)
        x = x.transpose(1, 2)
        x = self.conv(x)
        x = x.transpose(1, 2)
        out, _ = self.gru(x)
        last = out[:, -1, :]
        return self.head(last).squeeze(-1)


def build_gru(
    input_dim: int,
    hidden: int = 64,
    num_layers: int = 2,
    dropout: float = 0.2,
) -> nn.Module:
    return GRUForecaster(input_dim, hidden, num_layers, dropout)


def build_hybrid(
    input_dim: int,
    window: int = 60,
    channels: int = 32,
    hidden: int = 64,
    dropout: float = 0.2,
) -> nn.Module:
    return CNNRNNForecaster(input_dim, channels, hidden, dropout)