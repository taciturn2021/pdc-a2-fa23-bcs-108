"""Local smoke test: python app/test_local.py"""
import io
import json
import os
import sys
import tempfile

import torch
import torchvision
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
tmp = tempfile.mkdtemp()
os.environ["MODEL_PATH"] = os.path.join(tmp, "model.pt")
os.environ["METRICS_PATH"] = os.path.join(tmp, "metrics.json")

classes = [f"class_{i:03d}" for i in range(101)]
m = torchvision.models.resnet50(weights=None)
m.fc = torch.nn.Linear(2048, 101)
torch.save({"arch": "resnet50", "classes": classes, "img_size": 224, "eval_resize": 256,
            "state_dict": {k: v.cpu() for k, v in m.state_dict().items()}}, os.environ["MODEL_PATH"])
with open(os.environ["METRICS_PATH"], "w") as f:
    json.dump({"extra": 1, "student_id": "FA23-BCS-108", "accuracy": 0.8123, "model_version": "build-17",
               "trained_on_batch": "none", "gpus": 2, "train_minutes": 58.4}, f)

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

with TestClient(app) as c:
    r = c.get("/accuracy")
    assert r.status_code == 200
    assert list(r.json().keys()) == ["accuracy", "model_version", "trained_on_batch", "gpus",
                                     "train_minutes", "student_id"], r.json()
    assert r.json()["accuracy"] == 0.8123

    buf = io.BytesIO()
    Image.new("RGB", (300, 200), (200, 100, 50)).save(buf, "JPEG")
    r = c.post("/predict", files={"image": ("a.jpg", buf.getvalue(), "image/jpeg")})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["label"] in classes and 0 <= j["confidence"] <= 1, j

    assert 400 <= c.post("/predict").status_code < 500
    r = c.post("/predict", files={"image": ("a.jpg", b"notanimage", "image/jpeg")})
    assert r.status_code == 400

    r = c.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "model_loaded": True, "num_classes": 101}
    assert c.get("/").status_code == 200
print("ALL OK")
