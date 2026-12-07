"""Helpers shared by the training, evaluation and inference entry points.

One copy of device selection, accelerator setup, loss/class-weight builders,
the ResNet1D feature extractor builder and the DataLoader factory, so
``train.py``, ``train_dann.py`` and friends cannot drift apart.
"""
from __future__ import annotations

import contextlib
import importlib.util

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from ekgclf.models.losses import BCEWithLogitsSmooth, FocalLossMultiLabel
from ekgclf.models.resnet1d import ResNet1D
from ekgclf.settings import ModelConfig


def _has_torch_cuda() -> bool:
    return torch.cuda.is_available()


def _has_directml() -> bool:
    return importlib.util.find_spec("torch_directml") is not None


def select_device(device: str | None = None, *, tune: bool = False) -> torch.device:
    """Return ``device`` if given (and not ``"auto"``), else CUDA when available, else CPU.

    With ``tune=True`` and CUDA picked automatically, enable cuDNN benchmarking
    and high-precision (TF32) float32 matmuls.
    """
    if device and device.lower() != "auto":
        return torch.device(device)
    if not _has_torch_cuda():
        return torch.device("cpu")
    if tune:
        torch.backends.cudnn.benchmark = True
        with contextlib.suppress(Exception):
            torch.set_float32_matmul_precision("high")
    return torch.device("cuda")


def setup_accelerator(cfg):
    """
    Returns:
      device: torch.device or torch_directml device
      autocast_ctx: context manager for AMP autocast (no-op if backend missing)
      scaler: torch.amp.GradScaler or dummy (None) when AMP off
      notes: string describing backend
    """
    if _has_torch_cuda():  # NVIDIA CUDA or AMD ROCm (HIP) — both surface as torch.cuda
        # Backend perf toggles (safe on ROCm; TF32 will be ignored on AMD)
        device = select_device(tune=True)
        with contextlib.suppress(Exception):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        use_amp = bool(cfg.trainer.amp and torch.cuda.is_available())
        scaler = torch.amp.GradScaler(enabled=use_amp)
        autocast_ctx = torch.amp.autocast(device_type="cuda", enabled=use_amp)
        return device, autocast_ctx, scaler, "torch.cuda (CUDA/ROCm)"
    if _has_directml():  # Windows fallback for AMD via DirectML
        import torch_directml

        # AMP not supported via torch-directml
        return torch_directml.device(), contextlib.nullcontext(), None, "torch-directml (DirectML)"
    return torch.device("cpu"), contextlib.nullcontext(), None, "CPU"


def to_device(x, device):
    # Use non_blocking only when the destination is torch.cuda device
    non_blocking = isinstance(device, torch.device) and device.type == "cuda"
    if hasattr(x, "to"):
        return x.to(device, non_blocking=non_blocking)
    return x


def build_feature_extractor(cfg_m: ModelConfig) -> ResNet1D:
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


def config_num_workers(cfg, default: int) -> int:
    """DataLoader worker count from ``data.num_workers``, then ``io.num_workers``, else ``default``."""
    for key in ("data.num_workers", "io.num_workers"):
        value = OmegaConf.select(cfg, key, default=None)
        if value is not None:
            return int(value)
    return default


def make_fast_loaders(ds_train, ds_val, train_bs, eval_bs, num_workers: int, pin: bool = True):
    """Build the (shuffled) train and (ordered) validation DataLoaders.

    Worker-only options (``persistent_workers``, ``prefetch_factor``) are set
    only when ``num_workers > 0``; DataLoader rejects them otherwise.
    """
    common = {"num_workers": num_workers, "pin_memory": pin, "drop_last": False}
    if num_workers > 0:
        common.update(persistent_workers=True, prefetch_factor=4)
    dl_train = DataLoader(ds_train, batch_size=train_bs, shuffle=True, **common)
    dl_val = DataLoader(ds_val, batch_size=eval_bs, shuffle=False, **common)
    return dl_train, dl_val
