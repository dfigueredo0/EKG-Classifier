from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

from ekgclf.calibration import TemperatureScaler
from ekgclf.data.splitter import SplitIndices, load_index, split_index
from ekgclf.metrics import auroc_per_label, expected_calibration_error, f1_per_label
from ekgclf.settings import setup_logging
from ekgclf.training_utils import select_device

LOGGER = logging.getLogger("ekgclf.eval")

class EvalDataset(Dataset):
    def __init__(self, index, labels_map):
        self.index = index
        self.labels_map = labels_map
        self.num_labels = len(labels_map)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i: int):
        meta = self.index[i]
        x = np.load(meta["npz"])["signals"]
        x = torch.from_numpy(x).float().transpose(0, 1)
        y = torch.zeros(self.num_labels, dtype=torch.float32)
        for lab in meta["labels"]:
            if lab in self.labels_map:
                y[self.labels_map[lab]] = 1.0
        return x, y

def predict_logits(model: torch.nn.Module, dl: DataLoader) -> tuple[torch.Tensor, torch.Tensor]:
    """Logits and targets for every batch of ``dl``."""
    ys, logits_acc = [], []
    with torch.no_grad():
        for xb, yb in dl:
            logits_acc.append(model(xb))
            ys.append(yb)
    return torch.cat(logits_acc, dim=0), torch.cat(ys, dim=0)

def require_nonempty_splits(splits: SplitIndices) -> None:
    """Raise if the validation or test split is empty: eval fits on one and reports on the other."""
    for name in ("val", "test"):
        if not getattr(splits, name):
            raise ValueError(
                f"The {name} split is empty: the processed index has too few patients "
                f"for the configured train/val/test fractions."
            )

def per_label_f1_thresholds(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Per-label threshold on a 0.05..0.95 grid maximizing F1 on (y_true, probs).

    A label with no positives in ``y_true`` keeps 0.5: every threshold scores F1 = 0 there.
    """
    grid = np.linspace(0.05, 0.95, 19)
    thr = np.full(probs.shape[1], 0.5)
    for i in range(probs.shape[1]):
        if not y_true[:, i].any():
            continue
        best_f = -1.0
        for t in grid:
            f = f1_score(y_true[:, i], (probs[:, i] >= t).astype(int), zero_division=0)
            if f > best_f:
                best_f, thr[i] = f, t
    return thr

def summary_metrics(y_true: np.ndarray, probs: np.ndarray, y_pred: np.ndarray, ece: float) -> dict[str, float]:
    """The scalar metrics eval writes to ``reports/metrics.json``; macro F1 as in eval_dann."""
    f1 = f1_per_label(y_true, y_pred)
    return {
        "macro_auroc": auroc_per_label(y_true, probs)["macro"],
        "micro_f1": f1["micro"],
        "macro_f1": f1["macro"],
        "ece": ece,
    }

def calibrate_and_threshold(
    logits_val: torch.Tensor,
    y_val: torch.Tensor,
    logits_test: torch.Tensor,
    *,
    calibration_method: str,
    threshold_mode: str,
    fixed_values: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit calibration and thresholds on validation; return test probabilities and predictions.

    Takes no test labels, so nothing here can be fitted on test.
    ``calibration_method``: 'temperature' scales the logits; anything else leaves them.
    ``threshold_mode``: 'fixed' uses ``fixed_values[0]`` (0.5 if None, ValueError if empty);
    'per_label_opt_f1' or 'optimal' fits per-label F1 thresholds on validation;
    anything else uses 0.5.
    """
    if calibration_method == "temperature":
        scaler = TemperatureScaler()
        scaler.fit(logits_val, y_val)
        scaler.eval()
        with torch.no_grad():
            logits_val = scaler(logits_val)
            logits_test = scaler(logits_test)

    probs_val = torch.sigmoid(logits_val).numpy()
    probs = torch.sigmoid(logits_test).numpy()

    if threshold_mode == "fixed":
        if fixed_values is None:
            fixed_values = [0.5]
        if len(fixed_values) == 0:
            raise ValueError("threshold mode 'fixed' needs at least one value in fixed_values")
        thr = float(fixed_values[0])
    elif threshold_mode in ("per_label_opt_f1", "optimal"):
        thr = per_label_f1_thresholds(y_val.numpy(), probs_val)
    else:
        thr = 0.5
    return probs, (probs >= thr).astype(int)

@hydra.main(version_base=None, config_path="../../configs", config_name="eval")
def main(cfg: DictConfig):
    CFG_ROOT = Path(get_original_cwd())

    REPORTS_DIR = Path("reports")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    
    from ekgclf.settings import DataConfig, ModelConfig, load_yaml
    data_cfg = DataConfig(**load_yaml(CFG_ROOT / "configs" / "data.yaml"))
    model_cfg = ModelConfig(**load_yaml(CFG_ROOT / "configs" / "model.yaml"))

    CKPT_PATH = Path(cfg.eval.checkpoint_dir) / "best.pt"
    
    setup_logging(CFG_ROOT / "configs" / "logging.yaml")
    LOGGER.info("Eval config: %s", OmegaConf.to_yaml(cfg))

    # Same index and patient split as training: calibrate on val, report on test.
    # Checked before the checkpoint load so a thin split fails with its own message.
    index = load_index(data_cfg.paths.processed)
    sp = split_index(index, data_cfg.split)
    require_nonempty_splits(sp)

    # Load checkpoint
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    labels_map = ckpt["labels_map"]
    num_labels = len(labels_map)

    pin = select_device().type == "cuda"

    def make_loader(idxs):
        ds = EvalDataset([index[i] for i in idxs], labels_map)
        return ds, DataLoader(ds, batch_size=cfg.eval.batch_size, shuffle=False, num_workers=4, pin_memory=pin)

    _, dl_val = make_loader(sp.val)
    ds, dl = make_loader(sp.test)

    # Rebuild model and load weights
    from ekgclf.models.head_multilabel import MultiLabelHead
    from ekgclf.models.resnet1d import ResNet1D

    body = ResNet1D(in_channels=model_cfg.model["in_channels"], base_channels=model_cfg.model["base_channels"], blocks=tuple(model_cfg.model["blocks"]), kernel_size=model_cfg.model["kernel_size"], stride=model_cfg.model["stride"], 
                    downsample=model_cfg.model["downsample"], dropout=model_cfg.model["dropout"],)
    head = MultiLabelHead(256, num_labels)
    model = torch.nn.Sequential(body, head)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    logits_val_t, y_val_t = predict_logits(model, dl_val)
    logits_t, y_true_t = predict_logits(model, dl)

    # Calibration and thresholds are fitted on val, applied to test
    probs, y_pred = calibrate_and_threshold(
        logits_val_t,
        y_val_t,
        logits_t,
        calibration_method=cfg.eval.calibration.method,
        threshold_mode=cfg.eval.thresholds.mode,
        fixed_values=cfg.eval.thresholds.get("fixed_values"),
    )
    y_true = y_true_t.numpy()

    class_names = getattr(ds, "CLASS_NAMES", None)
    if not class_names:
        class_names = [None for i in range(y_true.shape[1])]
        for name, idx in labels_map.items():
            if 0 <= idx < num_labels:
                class_names[idx] = name
        if any(n is None for n in class_names):
            class_names = [f"class_{i}" for i in range(y_true.shape[1])]
            
    cm_cfg = getattr(cfg.eval, "cm", {})
    include_labels = set(cm_cfg.get("include_labels", []) or [])
    top_k = int(cm_cfg.get("top_k_by_support", 25))
    min_support = int(cm_cfg.get("min_support", 0))        
    
    support = y_true.sum(axis=0)  
    
    selected = []
    if include_labels:
        name_to_idx = {name: i for i, name in enumerate(class_names)}
        for name in include_labels:
            if name in name_to_idx:
                selected.append(name_to_idx[name])

    # add top-K by support
    remaining = [i for i in range(len(class_names)) if i not in selected]
    remaining.sort(key=lambda i: support[i], reverse=True)
    selected.extend(remaining[:max(0, top_k - len(selected))])

    # drop below min_support
    selected = [i for i in selected if support[i] >= min_support]
    # keep stable order by support
    selected.sort(key=lambda i: support[i], reverse=True)

    if len(selected) == 0:
        selected = list(range(min(len(class_names), 20)))  # hard fallback

    sel_names = [class_names[i] for i in selected]
    
    y_true_argmax = y_true.argmax(axis=1)
    y_pred_argmax = probs.argmax(axis=1)
    sel_set = set(selected)
    m = np.array([t in sel_set and p in sel_set for t, p in zip(y_true_argmax, y_pred_argmax)])
    y_true_sel = y_true_argmax[m]
    y_pred_sel = y_pred_argmax[m]
    
    remap = {old: new for new, old in enumerate(selected)}
    y_true_sel = np.vectorize(remap.get)(y_true_sel)
    y_pred_sel = np.vectorize(remap.get)(y_pred_sel)

    cm_raw = confusion_matrix(y_true_sel, y_pred_sel, labels=list(range(len(selected))))
    
    # Row-normalized (each row sums to 1; handle divide-by-zero safely)
    row_sums = cm_raw.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_raw, np.maximum(row_sums, 1), where=row_sums>0)

    with open(REPORTS_DIR / "confusion_matrix_raw.json", "w", encoding="utf-8") as f:
        json.dump({"labels": sel_names, "matrix": cm_raw.tolist()}, f, indent=2)
    with open(REPORTS_DIR / "confusion_matrix_norm.json", "w", encoding="utf-8") as f:
        json.dump({"labels": sel_names, "matrix": cm_norm.tolist()}, f, indent=2)
    
    # does not reflect multilabel co-occurrence; it’s a single-label proxy; for full multilabel views later, add per-class binary confusion matrices (one-vs-rest) and stack them in a grid.
    plots_dir = REPORTS_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))
    im = plt.imshow(cm_norm, interpolation="nearest")  # normalized for readability
    plt.title("Confusion Matrix (argmax, row-normalized)")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    tick_marks = np.arange(len(sel_names))
    plt.xticks(tick_marks, sel_names, rotation=45, ha="right", fontsize=8)
    plt.yticks(tick_marks, sel_names, fontsize=8)
    plt.gcf().set_size_inches(10, 8)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(plots_dir / "confusion_matrix.png", dpi=160)
    plt.close()
        
    np.save(REPORTS_DIR / "y_true.npy", y_true)
    np.save(REPORTS_DIR / "y_prob.npy", probs)
    np.save(REPORTS_DIR / "y_pred.npy", y_pred)
    
    with open(REPORTS_DIR / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)
    
    ece = expected_calibration_error(y_true, probs, n_bins=cfg.eval.calibration.ece_bins)

    out = summary_metrics(y_true, probs, y_pred, ece)
    Path("reports").mkdir(parents=True, exist_ok=True)
    with open("reports/metrics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    LOGGER.info("Eval: %s", out)

if __name__ == "__main__":
    main()
