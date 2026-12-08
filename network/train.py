"""Training loop for forecaster models.

Checkpoints store {state_dict, extra} where extra carries
(arch_name, arch_kwargs, input_dim, history). This lets
rebuild_and_load reconstruct the architecture without any
out-of-band knowledge.
"""
from __future__ import annotations

from pathlib import Path

import torch

from . import arch, evaluate


def train_model(
    model: torch.nn.Module,
    train_loader,
    val_loader,
    *,
    epochs: int = 50,
    lr: float = 1e-3,
    patience: int = 10,
    device: str | torch.device = "cpu",
    checkpoint_path: Path | str | None = None,
    checkpoint_extra: dict | None = None,
) -> dict:
    device = torch.device(device) if isinstance(device, str) else device
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "val_loss": [], "val_ic": []}
    best_val = float("inf")
    best_state: dict | None = None
    best_epoch = -1
    epochs_no_improve = 0

    for epoch in range(epochs):
        train_loss = _train_epoch(model, train_loader, opt, device)
        val_loss, val_ic = _eval_epoch(model, val_loader, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_ic"].append(val_ic)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    history["best_val_loss"] = best_val

    if checkpoint_path is not None:
        extra = {"history": history}
        if checkpoint_extra:
            extra.update(checkpoint_extra)
        save_checkpoint(model, checkpoint_path, extra=extra)

    return history


def fit_and_evaluate(
    model: torch.nn.Module,
    train_loader,
    val_loader,
    test_loader,
    *,
    epochs: int = 30,
    lr: float = 1e-3,
    patience: int = 8,
    device: str | torch.device = "cpu",
    checkpoint_path: Path | str | None = None,
    checkpoint_meta: dict | None = None,
) -> dict:
    """Load-or-train, then predict val + test.

    If checkpoint_path exists, loads weights (and validates arch_name
    matches checkpoint_meta["arch_name"]). Otherwise trains and saves
    with checkpoint_meta embedded.
    """
    ckpt = Path(checkpoint_path) if checkpoint_path else None

    if ckpt is not None and ckpt.exists():
        extra = load_checkpoint(model, ckpt, device=device)
        expected_arch = (checkpoint_meta or {}).get("arch_name")
        actual_arch = extra.get("arch_name")
        if expected_arch and actual_arch and expected_arch != actual_arch:
            raise ValueError(
                f"checkpoint {ckpt.name} was saved with arch={actual_arch!r} "
                f"but MODEL_PLAN specifies arch={expected_arch!r}. "
                f"Delete the checkpoint or change MODEL_PLAN."
            )
        model.to(device)
        history = None
    else:
        history = train_model(
            model, train_loader, val_loader,
            epochs=epochs, lr=lr, patience=patience,
            device=device, checkpoint_path=ckpt,
            checkpoint_extra=checkpoint_meta,
        )

    val_pred = evaluate.predict(model, val_loader, device)
    test_pred = evaluate.predict(model, test_loader, device)

    return {
        "val_ic":    evaluate.mean_ic(val_pred),
        "test_ic":   evaluate.mean_ic(test_pred),
        "val_rmse":  evaluate.rmse(val_pred),
        "test_rmse": evaluate.rmse(test_pred),
        "params":    sum(p.numel() for p in model.parameters()),
        "val_pred":  val_pred,
        "test_pred": test_pred,
        "history":   history,
    }


def save_checkpoint(
    model: torch.nn.Module,
    path: Path | str,
    *,
    extra: dict | None = None,
) -> None:
    payload = {"state_dict": model.state_dict()}
    if extra is not None:
        payload["extra"] = extra
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(
    model: torch.nn.Module,
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
) -> dict:
    """Load weights in-place; return the extra metadata dict."""
    device = torch.device(device) if isinstance(device, str) else device
    payload = torch.load(path, map_location=device)
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    return payload.get("extra", {})


def rebuild_and_load(
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
) -> tuple[torch.nn.Module, dict]:
    """Reconstruct an architecture from checkpoint metadata and load weights.

    Requires the checkpoint to have been saved with `checkpoint_meta`
    carrying (arch_name, input_dim). Older checkpoints without this
    metadata raise with a clear message.
    """
    device = torch.device(device) if isinstance(device, str) else device
    payload = torch.load(path, map_location=device)
    extra = payload.get("extra", {})
    arch_name = extra.get("arch_name")
    input_dim = extra.get("input_dim")
    if not arch_name or not input_dim:
        raise ValueError(
            f"checkpoint lacks arch metadata ({list(extra.keys())}); "
            f"train with checkpoint_meta= to enable rebuild."
        )
    model = arch.build(arch_name, input_dim, **extra.get("arch_kwargs", {}))
    model.to(device)
    model.load_state_dict(payload["state_dict"])
    return model, extra


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _train_epoch(model, loader, opt, device) -> float:
    model.train()
    total_loss = 0.0
    total_mask = 0
    for batch in loader:
        x = batch["X"].to(device)
        y = batch["y"].to(device)
        m = batch["mask"].to(device)
        opt.zero_grad()
        pred = model(x)
        # y has NaN where mask=False; replace with 0 so loss is finite,
        # then zero out masked rows via multiply. Fixes the NaN-weights bug.
        y_safe = torch.nan_to_num(y, nan=0.0)
        loss_per = (pred - y_safe) ** 2
        mask_f = m.float()
        n = mask_f.sum()
        if n.item() == 0:
            continue
        loss = (loss_per * mask_f).sum() / n
        loss.backward()
        opt.step()
        total_loss += float(loss.item()) * int(n.item())
        total_mask += int(n.item())
    return total_loss / max(total_mask, 1)


def _eval_epoch(model, loader, device) -> tuple[float, float]:
    pred_df = evaluate.predict(model, loader, device)
    masked = pred_df[pred_df["mask"]]
    if masked.empty:
        return float("nan"), float("nan")
    val_loss = float(((masked["pred"] - masked["y"]) ** 2).mean())
    val_ic = evaluate.mean_ic(pred_df)
    return val_loss, val_ic