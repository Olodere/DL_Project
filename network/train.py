"""Training loop for forecaster models.

Checkpoints store {state_dict, extra} where extra carries
(arch_name, arch_kwargs, input_dim, history). This lets
rebuild_and_load reconstruct the architecture without any
out-of-band knowledge.
"""
from __future__ import annotations

from pathlib import Path

import torch
from tqdm.auto import tqdm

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
    verbose: bool = False,
) -> dict:
    device = torch.device(device) if isinstance(device, str) else device
    model.to(device)
    if hasattr(model, "optimizer_param_groups"):
        opt = torch.optim.Adam(
            model.optimizer_param_groups(lr)
        )
    else:
        opt = torch.optim.Adam(
            model.parameters(),
            lr=lr,
        )
    history = {"train_loss": [], "val_loss": [], "val_ic": []}
    best_val = float("inf")
    best_state: dict | None = None
    best_epoch = -1
    epochs_no_improve = 0

    epoch_bar = tqdm(
        range(epochs),
        desc="epochs",
        unit="ep",
        disable=not verbose,
        leave=True,
    )
    for epoch in epoch_bar:
        train_loss = _train_epoch(
            model, train_loader, opt, device, verbose=verbose
        )
        val_loss, val_ic = _eval_epoch(model, val_loader, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_ic"].append(val_ic)

        if verbose:
            epoch_bar.set_postfix(
                train=f"{train_loss:.5f}",
                val=f"{val_loss:.5f}",
                ic=f"{val_ic:.4f}",
                best=best_epoch,
            )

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
                if verbose:
                    epoch_bar.set_description("epochs (early stop)")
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
    verbose: bool = False,
) -> dict:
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
        if verbose:
            print(f"  loaded {ckpt.name}")
    else:
        history = train_model(
            model, train_loader, val_loader,
            epochs=epochs, lr=lr, patience=patience,
            device=device, checkpoint_path=ckpt,
            checkpoint_extra=checkpoint_meta,
            verbose=verbose,
        )

    if verbose:
        _predict_label = tqdm(
            [("val", val_loader), ("test", test_loader)],
            desc="predict",
            unit="split",
            leave=False,
        )
    else:
        _predict_label = [("val", val_loader), ("test", test_loader)]

    preds = {}
    for split, loader in _predict_label:
        if verbose and hasattr(_predict_label, "set_description"):
            _predict_label.set_description(f"predict: {split}")
        preds[split] = evaluate.predict(model, loader, device)

    val_pred = preds["val"]
    test_pred = preds["test"]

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

def _train_epoch(model, loader, opt, device, *, verbose: bool = False) -> float:
    model.train()
    total_loss = 0.0
    total_mask = 0
    it = tqdm(
        loader,
        desc="  batches",
        unit="b",
        leave=False,
        disable=not verbose,
        mininterval=0.5,
    )
    for batch in it:
        x = batch["X"].to(device)
        y = batch["y"].to(device)
        m = batch["mask"].to(device)
        opt.zero_grad()
        pred = model(x)
        # y has NaN where mask=False; replace with 0 so loss is finite,
        # then zero out masked rows via multiply.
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
        if verbose and total_mask > 0:
            it.set_postfix(loss=f"{total_loss / total_mask:.5f}")
    return total_loss / max(total_mask, 1)


def _eval_epoch(model, loader, device) -> tuple[float, float]:
    pred_df = evaluate.predict(model, loader, device)
    masked = pred_df[pred_df["mask"]]
    if masked.empty:
        return float("nan"), float("nan")
    val_loss = float(((masked["pred"] - masked["y"]) ** 2).mean())
    val_ic = evaluate.mean_ic(pred_df)
    return val_loss, val_ic