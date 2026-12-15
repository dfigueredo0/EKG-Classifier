import numpy as np
import torch
from omegaconf import OmegaConf

from ekgclf.eval import fit_postprocess


def _logits(probs):
    p = torch.tensor(probs, dtype=torch.float32).unsqueeze(1)
    return torch.log(p / (1 - p))


def test_thresholds_learned_on_val_decide_test_predictions():
    eval_cfg = OmegaConf.create({
        "thresholds": {"mode": "optimal", "fixed_values": [0.5]},
        "calibration": {"method": "none"},
    })
    # On val the label is positive at p=0.6 and negative at p=0.4: the first
    # F1-optimal threshold on the 0.05 grid is 0.45.
    val_logits = _logits([0.6, 0.6, 0.4, 0.4])
    val_y = torch.tensor([[1.0], [1.0], [0.0], [0.0]])

    post = fit_postprocess(val_logits, val_y, eval_cfg)
    probs, y_pred = post(_logits([0.5, 0.42]))

    np.testing.assert_allclose(probs[:, 0], [0.5, 0.42], atol=1e-6)
    assert y_pred[:, 0].tolist() == [1, 0]


def test_temperature_fitted_on_val_rescales_test_logits():
    eval_cfg = OmegaConf.create({
        "thresholds": {"mode": "fixed", "fixed_values": [0.5]},
        "calibration": {"method": "temperature"},
    })
    # Overconfident val logits with half of them wrong: the fitted temperature is > 1,
    # so a confident test logit comes out less confident.
    val_logits = torch.tensor([[4.0], [4.0], [-4.0], [-4.0]])
    val_y = torch.tensor([[1.0], [0.0], [0.0], [1.0]])

    post = fit_postprocess(val_logits, val_y, eval_cfg)
    probs, _ = post(torch.tensor([[4.0]]))

    assert probs[0, 0] < torch.sigmoid(torch.tensor(4.0)).item() - 0.1
