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

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import (
    PatchTSTConfig,
    PatchTSTForPrediction,
)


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

class MambaBlock(nn.Module):
    """Single Mamba block: selective SSM with causal depthwise conv."""
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)
        self.d_state = d_state

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner,
            kernel_size=d_conv, groups=self.d_inner,
            padding=d_conv - 1, bias=True,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        # x: (B, L, D)
        B, L, D = x.shape
        xz = self.in_proj(x)                    # (B, L, 2*d_inner)
        x_ssm, z = xz.chunk(2, dim=-1)

        # Causal conv over time
        x_ssm = x_ssm.transpose(1, 2)           # (B, d_inner, L)
        x_ssm = self.conv1d(x_ssm)[..., :L]     # trim padding
        x_ssm = x_ssm.transpose(1, 2)           # (B, L, d_inner)
        x_ssm = F.silu(x_ssm)

        # Selective parameters
        x_dbl = self.x_proj(x_ssm)
        dt, B_sel, C_sel = x_dbl.split(
            [self.dt_rank, self.d_state, self.d_state], dim=-1,
        )                                              # ← no hasattr fallback
        dt = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log)

        # Selective scan (simple loop; L=60 is small enough)
        h = x_ssm.new_zeros(B, self.d_inner, self.d_state)
        ys = []
        for t in range(L):
            dt_t = dt[:, t, :].unsqueeze(-1)     # (B, d_inner, 1)
            B_t = B_sel[:, t, :].unsqueeze(1)    # (B, 1, d_state)
            C_t = C_sel[:, t, :].unsqueeze(1)    # (B, 1, d_state)
            x_t = x_ssm[:, t, :].unsqueeze(-1)   # (B, d_inner, 1)
            h = torch.exp(dt_t * A) * h + dt_t * B_t * x_t
            y_t = (h @ C_t.transpose(1, 2)).squeeze(-1)  # (B, d_inner)
            ys.append(y_t)
        y = torch.stack(ys, dim=1)               # (B, L, d_inner)
        y = y + x_ssm * self.D                   # skip connection
        y = y * F.silu(z)
        return self.out_proj(y)

class MambaForecaster(nn.Module):
    def __init__(self, input_dim, d_model=64, d_state=16, d_conv=4,
                 expand=2, num_layers=1, dropout=0.2):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList([
            MambaBlock(d_model, d_state, d_conv, expand)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x):
        # x: (B, L, D)
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x) + x          # residual
        x = self.norm(x[:, -1, :])    # last time step
        return self.head(x).squeeze(-1)

class KANLinear(nn.Module):
    def __init__(self, in_features, out_features,
                 grid_size=5, spline_order=3, grid_range=(-3.0, 3.0)):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = torch.arange(
            -spline_order, grid_size + spline_order + 1
        ) * h + grid_range[0]
        self.register_buffer("grid", grid)

        self.coeff = nn.Parameter(
            torch.empty(in_features, out_features,
                        grid_size + spline_order)
        )
        nn.init.kaiming_uniform_(self.coeff, a=math.sqrt(5))

        # (out_features, in_features) — matches F.linear convention.
        self.base_weight = nn.Parameter(
            torch.empty(out_features, in_features)
        )
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))

    def _bspline_basis(self, x):
        x = x.unsqueeze(-1)
        grid = self.grid
        bases = ((x >= grid[:-1]) & (x < grid[1:])).float()
        for k in range(1, self.spline_order + 1):
            left = (x - grid[:-(k+1)]) / (grid[k:-1] - grid[:-(k+1)])
            right = (grid[k+1:] - x) / (grid[k+1:] - grid[1:-k])
            bases = left * bases[..., :-1] + right * bases[..., 1:]
        return bases

    def forward(self, x):
        basis = self._bspline_basis(x)               # (B, L, I, G+k)
        spline = torch.einsum("blig,iog->blo", basis, self.coeff)
        base = F.linear(x, self.base_weight)         # (B, L, O)
        return spline + base
    
class KANForecaster(nn.Module):
    def __init__(self, input_dim, hidden=64, num_layers=2,
                 grid_size=5, spline_order=3, dropout=0.2):
        super().__init__()
        layers = []
        d_in = input_dim
        for _ in range(num_layers):
            layers.append(KANLinear(d_in, hidden,
                                    grid_size=grid_size,
                                    spline_order=spline_order))
            layers.append(nn.LayerNorm(hidden))
            layers.append(nn.Dropout(dropout))
            d_in = hidden
        self.layers = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        # x: (B, L, D) -> apply KAN per timestep, then pool
        x = self.layers(x)                           # (B, L, hidden)
        x = x.mean(dim=1)                            # temporal mean pool
        return self.head(x).squeeze(-1)

class PatchEmbedding(nn.Module):
    """Split each feature's time series into patches and project to d_model."""
    def __init__(self, seq_len, patch_len, d_model, stride=None, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.stride = stride if stride is not None else patch_len // 2
        self.num_patches = (seq_len - patch_len) // self.stride + 1
        self.linear = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, T, D) -> (B, D, num_patches, d_model)
        B, T, D = x.shape
        x = x.permute(0, 2, 1).reshape(B * D, T)  # (B*D, T)
        patches = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # patches: (B*D, num_patches, patch_len)
        out = self.linear(patches) + self.pos
        return self.dropout(out)  # (B*D, num_patches, d_model)

class PatchTSTForecaster(nn.Module):
    def __init__(self, input_dim, seq_len=60, patch_len=8, d_model=64,
                 nhead=4, num_layers=2, dropout=0.2, ff_mult=4):
        super().__init__()
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.patch_embed = PatchEmbedding(seq_len, patch_len, d_model, dropout=dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model * ff_mult,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(d_model // 2, 1),
        )

    def forward(self, x):
        # x: (B, T, D)
        B, T, D = x.shape
        tokens = self.patch_embed(x)           # (B*D, num_patches, d_model)
        tokens = self.encoder(tokens)          # (B*D, num_patches, d_model)
        tokens = self.norm(tokens.mean(dim=1)) # (B*D, d_model)
        tokens = tokens.reshape(B, D, -1).mean(dim=1)  # (B, d_model)
        return self.head(tokens).squeeze(-1)   # (B,)

class iTransformerForecaster(nn.Module):
    def __init__(self, input_dim, seq_len=60, d_model=64,
                 nhead=4, num_layers=2, dropout=0.2, ff_mult=4):
        super().__init__()
        self.seq_len = seq_len
        self.input_dim = input_dim
        # Project each feature's full sequence to d_model
        self.embed = nn.Linear(seq_len, d_model)
        self.pos = nn.Parameter(torch.randn(1, input_dim, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model * ff_mult,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(d_model // 2, 1),
        )

    def forward(self, x):
        # x: (B, T, D)
        B, T, D = x.shape
        # Invert: each feature becomes a token of length T
        x = x.permute(0, 2, 1)                 # (B, D, T)
        tokens = self.embed(x) + self.pos      # (B, D, d_model)
        tokens = self.encoder(tokens)          # (B, D, d_model)
        tokens = self.norm(tokens.mean(dim=1)) # (B, d_model)
        return self.head(tokens).squeeze(-1)

class HFPatchTSTRegressor(nn.Module):
    """
    Hugging Face pretrained PatchTST adapted for
    one-day-ahead scalar return prediction.

    Input:  (B, 60, input_dim)
    Output: (B,)
    """

    MODEL_ID = "ibm-granite/granite-timeseries-patchtst"

    def __init__(
        self,
        input_dim: int,
        context_length: int = 60,
        model_id: str = MODEL_ID,
        head_hidden: int = 64,
        dropout: float = 0.1,
        backbone_lr_scale: float = 0.01,
        head_lr_scale: float = 0.5,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.context_length = context_length

        # Load the pretrained Hugging Face configuration.
        config = PatchTSTConfig.from_pretrained(model_id)

        # Verify that the checkpoint supports shared channel weights.
        if not config.share_embedding:
            raise ValueError(
                "Checkpoint must use shared channel embeddings."
            )

        if config.channel_attention:
            raise ValueError(
                "This implementation expects channel_attention=False."
            )

        # Adapt the input configuration to this project.
        config.num_input_channels = input_dim
        config.context_length = context_length
        config.do_mask_input = False

        # Load pretrained weights.
        #
        # The original checkpoint uses context_length=512.
        # ignore_mismatched_sizes handles the changed positional
        # encoding size when adapting it to 60 observations.
        pretrained = PatchTSTForPrediction.from_pretrained(
            model_id,
            config=config,
            ignore_mismatched_sizes=True,
        )

        # Retain the pretrained encoder.
        # Discard its original forecasting head.
        self.backbone = pretrained.model

        self.d_model = config.d_model
        self.use_cls_token = config.use_cls_token

        # New regression head for next-day return prediction.
        self.head = nn.Sequential(
            nn.LayerNorm(input_dim * self.d_model),
            nn.Linear(input_dim * self.d_model, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 1),
        )

        # Differential learning rates.
        self.backbone_lr_scale = backbone_lr_scale
        self.head_lr_scale = head_lr_scale

        del pretrained

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        if x.ndim != 3:
            raise ValueError(
                f"Expected (B,T,C), received {tuple(x.shape)}"
            )

        if x.shape[1] != self.context_length:
            raise ValueError(
                f"Expected {self.context_length} time steps, "
                f"received {x.shape[1]}"
            )

        if x.shape[2] != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} channels, "
                f"received {x.shape[2]}"
            )

        # Handle any missing feature observations.
        observed_mask = torch.isfinite(x)
        x = torch.nan_to_num(
            x, nan=0.0, posinf=0.0, neginf=0.0
        )

        # Match the backbone's parameter dtype.
        backbone_dtype = next(
            self.backbone.parameters()
        ).dtype

        x = x.to(dtype=backbone_dtype)

        # Obtain pretrained representations.
        output = self.backbone(
            past_values=x,
            past_observed_mask=observed_mask,
            return_dict=True,
        )

        # Shape: (B, channels, patches, d_model)
        hidden = output.last_hidden_state

        # Use the pretrained CLS representation when available.
        if self.use_cls_token:
            hidden = hidden[:, :, 0, :]
        else:
            hidden = hidden.mean(dim=2)

        # Combine the representations of all 11 features.
        hidden = hidden.flatten(start_dim=1)

        # Predict next-day return.
        return self.head(hidden).squeeze(-1)

    def optimizer_param_groups(self, base_lr: float):
        return [
            {
                "params": self.backbone.parameters(),
                "lr": base_lr * self.backbone_lr_scale,
            },
            {
                "params": self.head.parameters(),
                "lr": base_lr * self.head_lr_scale,
            },
        ]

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


@register_arch("mamba", d_model=64, d_state=16, d_conv=4, expand=2,
               num_layers=1, dropout=0.2)
def build_mamba(input_dim, d_model=64, d_state=16, d_conv=4, expand=2,
                num_layers=1, dropout=0.2):
    return MambaForecaster(input_dim, d_model, d_state, d_conv, expand,
                           num_layers, dropout)


@register_arch("kan", hidden=64, num_layers=2, grid_size=5,
               spline_order=3, dropout=0.2)
def build_kan(input_dim, hidden=64, num_layers=2, grid_size=5,
              spline_order=3, dropout=0.2):
    return KANForecaster(input_dim, hidden, num_layers,
                         grid_size, spline_order, dropout)


@register_arch("patchtst", seq_len=60, patch_len=8, d_model=64,
               nhead=4, num_layers=2, dropout=0.2)
def build_patchtst(input_dim, seq_len=60, patch_len=8, d_model=64,
                   nhead=4, num_layers=2, dropout=0.2):
    return PatchTSTForecaster(input_dim, seq_len, patch_len, d_model,
                              nhead, num_layers, dropout)


@register_arch("itransformer", seq_len=60, d_model=64, nhead=4,
               num_layers=2, dropout=0.2)
def build_itransformer(input_dim, seq_len=60, d_model=64, nhead=4,
                       num_layers=2, dropout=0.2):
    return iTransformerForecaster(input_dim, seq_len, d_model,
                                  nhead, num_layers, dropout)


@register_arch("hf_patchtst")
def build_hf_patchtst(input_dim, **kwargs):
    return HFPatchTSTRegressor(
        input_dim=input_dim,
        **kwargs,
    )