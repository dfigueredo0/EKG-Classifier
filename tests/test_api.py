import numpy as np
import torch
from fastapi.testclient import TestClient

from ekgclf.models.head_multilabel import MultiLabelHead
from ekgclf.models.resnet1d import ResNet1D


def test_predict_endpoint(tmp_path, monkeypatch):
    labels_map = {"X": 0, "Y": 1, "Z": 2}
    model = torch.nn.Sequential(ResNet1D(), MultiLabelHead(256, len(labels_map)))
    path = tmp_path / "best.pt"
    torch.save({"epoch": 0, "model": model.state_dict(), "labels_map": labels_map}, path)
    monkeypatch.setenv("MODEL_CHECKPOINT", str(path))

    from ekgclf.api.app import app

    with TestClient(app) as client:
        sig = np.random.randn(1000, 12).astype(np.float32).tolist()
        r = client.post("/predict", json={"signal": sig})
    assert r.status_code == 200
    body = r.json()
    assert set(body["probabilities"]) == set(labels_map)
    assert isinstance(body["abstain"], bool)


def test_committed_checkpoint_loads():
    from ekgclf.inference import InferenceEngine

    eng = InferenceEngine("checkpoints/best.pt")
    assert len(eng.labels_map) == 80
