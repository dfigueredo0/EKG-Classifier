"""End-to-end smoke test: a 1-epoch train_dann run on a tiny synthetic processed index."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_index(proc_dir: Path, name: str, source: str, n_patients: int, rng) -> None:
    entries = []
    for p in range(n_patients):
        # Two records per patient with complementary labels, so whichever patient
        # lands in val gives every label both classes and AUROC is defined.
        for r, labels in enumerate((["A"], ["B"])):
            npz = proc_dir / f"{source}_{p}_{r}.npz"
            np.savez(npz, signals=rng.standard_normal((256, 12)).astype(np.float32))
            entries.append(
                {"npz": str(npz), "labels": labels, "patient_id": str(p), "source": source}
            )
    (proc_dir / name).write_text(json.dumps(entries))


def test_train_dann_one_epoch(tmp_path: Path):
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir()
    rng = np.random.default_rng(0)
    _write_index(proc_dir, "ptbxl_index.json", "ptbxl", 8, rng)
    _write_index(proc_dir, "mitbih_index.json", "mitbih", 2, rng)

    run_dir = tmp_path / "run"
    ckpt_dir = tmp_path / "ckpt"
    env = {**os.environ, "PROCESSED": str(proc_dir)}
    cmd = [
        sys.executable, "-m", "ekgclf.train_dann",
        "trainer.epochs=1",
        "trainer.batch_size=8",
        f"trainer.checkpoint_dir={ckpt_dir}",
        "data.num_workers=0",
        "mlflow.enable=false",
        f"hydra.run.dir={run_dir}",
        "hydra.job.chdir=true",
    ]
    proc = subprocess.run(cmd, check=False, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-4000:]

    assert (ckpt_dir / "best_dann.pt").is_file()
    plots = run_dir / "reports" / "dann_plots"
    assert (plots / "loss.png").is_file()
    assert (plots / "dom_loss.png").is_file()
    history = json.loads((run_dir / "reports" / "history_dann.json").read_text())
    assert all(len(v) == 1 for v in history.values())
