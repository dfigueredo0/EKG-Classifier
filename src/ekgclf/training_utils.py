"""Training helpers shared by train.py, train_dann.py and the other entry points."""
from __future__ import annotations

import contextlib
import importlib.util

import numpy as np
import torch
from torch.utils.data import DataLoader

from ekgclf.models.losses import BCEWithLogitsSmooth, FocalLossMultiLabel
from ekgclf.models.resnet1d import ResNet1D
from ekgclf.settings import ModelConfig


def _has_torch_cuda() -> bool:
    try:
        return torch.cuda.is_available()
    except Exception:
        return False


def _has_directml() -> bool:
    return importlib.util.find_spec("torch_directml") is not None


def select_device(device: str | None = None) -> torch.device:
    """Explicit `device` string (unless None/"auto"), else cuda if available, else cpu."""
    if device and device.lower() != "auto":
        return torch.device(device)
    return torch.device("cuda" if _has_torch_cuda() else "cpu")


def setup_accelerator(cfg):
    """
    Returns:
      device: torch.device or torch_directml device
      autocast_ctx: context manager for AMP autocast (no-op if backend missing)
      scaler: torch.amp.GradScaler, or None when AMP is unavailable
      notes: string describing backend
    """
    if _has_torch_cuda():  # NVIDIA CUDA or AMD ROCm (HIP) — both surface as torch.cuda
        device = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass
        use_amp = bool(cfg.trainer.amp and torch.cuda.is_available())
        scaler = torch.amp.GradScaler(enabled=use_amp)
        autocast_ctx = torch.amp.autocast(device_type="cuda", enabled=use_amp)
        return device, autocast_ctx, scaler, "torch.cuda (CUDA/ROCm)"
    if _has_directml():  # Windows fallback for AMD via DirectML
        import torch_directml
        return torch_directml.device(), contextlib.nullcontext(), None, "torch-directml (DirectML)"
    return torch.device("cpu"), contextlib.nullcontext(), None, "CPU"


def to_device(x, device):
    # non_blocking only when the destination is a cuda device
    non_blocking = isinstance(device, torch.device) and device.type == "cuda"
    if hasattr(x, "to"):
        return x.to(device, non_blocking=non_blocking)
    return x


def build_resnet1d(cfg_m: ModelConfig) -> ResNet1D:
    return ResNet1D(
        in_channels=cfg_m.model["in_channels"],
        base_channels=cfg_m.model["base_channels"],
        blocks=tuple(cfg_m.model["blocks"]),
        kernel_size=cfg_m.model["kernel_size"],
        stride=cfg_m.model["stride"],
        downsample=cfg_m.model["downsample"],
        dropout=cfg_m.model["dropout"],
    )


def get_loss(loss_cfg, pos_weight: torch.Tensor | None):
    if loss_cfg.get("focal_gamma"):
        return FocalLossMultiLabel(float(loss_cfg.get("focal_gamma", None)), pos_weight)
    smoothing = loss_cfg.get("label_smoothing", loss_cfg.get("laplace_smoothing", 0.0))
    return BCEWithLogitsSmooth(smoothing, pos_weight)


def compute_class_weights(index: list[dict], labels_map: dict[str, int]) -> torch.Tensor:
    counts = np.zeros(len(labels_map), dtype=np.int64)
    for meta in index:
        for lab in meta["labels"]:
            if lab in labels_map:
                counts[labels_map[lab]] += 1
    total = max(1, len(index))
    pos_freq = counts / total
    # inverse freq with floor
    weights = 1.0 / np.clip(pos_freq, 1e-3, None)
    return torch.tensor(weights, dtype=torch.float32)


def make_fast_loaders(ds_train, ds_val, train_bs, eval_bs, pin=True, num_workers=8):
    """High-throughput DataLoaders; worker-only options are set only when num_workers > 0."""
    common = {"num_workers": num_workers, "pin_memory": pin, "drop_last": False}
    if num_workers > 0:
        common.update(persistent_workers=True, prefetch_factor=4)
    dl_train = DataLoader(ds_train, batch_size=train_bs, shuffle=True, **common)
    dl_val = DataLoader(ds_val, batch_size=eval_bs, shuffle=False, **common)
    return dl_train, dl_val
