import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_processed_index(proc_dir: Path, n_patients: int = 20) -> None:
    """Tiny PTB-XL-style index: two 12-lead records per patient, labels A and B,
    so any patient-level val split has both classes and AUROC is defined."""
    rng = np.random.default_rng(0)
    index = []
    for p in range(n_patients):
        for r, label in enumerate(("A", "B")):
            npz = proc_dir / f"p{p}_r{r}.npz"
            np.savez(npz, signals=rng.standard_normal((256, 12)).astype(np.float32))
            index.append({"npz": str(npz), "labels": [label], "patient_id": p})
    (proc_dir / "ptbxl_index.json").write_text(json.dumps(index))


def test_one_epoch_run_writes_checkpoint_and_plots(tmp_path: Path):
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir()
    _write_processed_index(proc_dir)
    run_dir = tmp_path / "run"
    ckpt_dir = tmp_path / "ckpt"

    result = subprocess.run(
        [
            sys.executable, "-m", "ekgclf.train_dann",
            "trainer.epochs=1",
            "trainer.batch_size=8",
            "data.num_workers=0",
            f"trainer.checkpoint_dir={ckpt_dir}",
            "mlflow.enable=false",
            f"hydra.run.dir={run_dir}",
            "hydra.job.chdir=true",
        ],
        check=False,  # assert on returncode below so stderr shows in the failure
        cwd=REPO_ROOT,
        env={**os.environ, "PROCESSED": str(proc_dir)},
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr[-3000:]
    assert (ckpt_dir / "best_dann.pt").is_file()
    plots = run_dir / "reports" / "dann_plots"
    assert (plots / "loss.png").is_file()
    assert (plots / "domain_loss.png").is_file()
