import json
from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir

from ekgclf import train_dann

REPO = Path(__file__).resolve().parents[1]


def _write_index(proc: Path, source: str, n: int, rng) -> None:
    items = []
    for i in range(n):
        npz = proc / f"{source}_{i}.npz"
        np.savez(npz, signals=rng.standard_normal((256, 12)).astype(np.float32))
        items.append(
            {
                "npz": str(npz),
                "patient_id": f"{source}{i}",
                "labels": ["A", "B"] if i % 2 else ["A"],
            }
        )
    (proc / f"{source}_index.json").write_text(json.dumps(items))


def test_one_epoch_run_writes_checkpoint_and_plots(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    proc = tmp_path / "processed"
    proc.mkdir()
    _write_index(proc, "ptbxl", 90, rng)
    _write_index(proc, "mitbih", 30, rng)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ckpt_dir = tmp_path / "ckpt"
    monkeypatch.chdir(run_dir)  # "reports/" is written relative to cwd
    monkeypatch.setenv("PROCESSED", str(proc))
    monkeypatch.setattr(train_dann, "get_original_cwd", lambda: str(REPO))
    overrides = [
        "trainer.epochs=1",
        "trainer.batch_size=8",
        f"trainer.checkpoint_dir={ckpt_dir}",
        "data.num_workers=0",
        "mlflow.enable=false",
    ]
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        cfg = compose("train_dann", overrides=overrides)

    train_dann.main.__wrapped__(cfg)

    assert (ckpt_dir / "best_dann.pt").is_file()
    plots = run_dir / "reports" / "dann_plots"
    assert (plots / "loss.png").is_file()
    assert (plots / "dom_loss.png").is_file()
