"""FastAPI serving app for the Food-101 ResNet-50 classifier."""
import io
import json
import logging
import os
from contextlib import asynccontextmanager

import torch
import torchvision
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, ImageFile
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

log = logging.getLogger("uvicorn.error")

MODEL_PATH = os.environ.get("MODEL_PATH", "/app/model/model.pt")
METRICS_PATH = os.environ.get("METRICS_PATH", "/app/model/metrics.json")
METRIC_KEYS = ["accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"]

STATE = {}


def read_metrics():
    with open(os.environ.get("METRICS_PATH", METRICS_PATH)) as f:
        raw = json.load(f)
    return {k: raw.get(k) for k in METRIC_KEYS}


def load_model():
    path = os.environ.get("MODEL_PATH", MODEL_PATH)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    classes = list(ckpt["classes"])
    model = torchvision.models.resnet50(weights=None)
    model.fc = torch.nn.Linear(2048, len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    img_size = int(ckpt.get("img_size", 224))
    eval_resize = int(ckpt.get("eval_resize", 256))
    STATE["model"] = model
    STATE["classes"] = classes
    STATE["transform"] = transforms.Compose([
        transforms.Resize(eval_resize),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


@asynccontextmanager
async def lifespan(app: FastAPI):
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    load_model()
    try:
        metrics = read_metrics()
    except Exception as e:  # keep serving even if metrics are unreadable
        metrics = {"error": str(e)}
    log.info("Model loaded: %d classes; metrics=%s", len(STATE["classes"]), metrics)
    yield


app = FastAPI(title="Food-101 classifier", lifespan=lifespan)


def bad_request(msg):
    return JSONResponse(status_code=400, content={"error": msg})


@app.get("/")
def root():
    try:
        version = read_metrics().get("model_version")
    except Exception:
        version = None
    return {
        "service": "food-101 resnet50 classifier",
        "endpoints": ["GET /", "GET /health", "GET /accuracy", "POST /predict"],
        "model_version": version,
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in STATE, "num_classes": len(STATE.get("classes", []))}


@app.get("/accuracy")
def accuracy():
    try:
        return read_metrics()
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"cannot read metrics: {e}"})


@app.post("/predict")
def predict(image: UploadFile = File(...)):
    try:
        data = image.file.read()
        if not data:
            return bad_request("empty image upload")
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        return bad_request("could not decode image")
    try:
        x = STATE["transform"](img).unsqueeze(0)
    except Exception:
        return bad_request("could not process image")
    with torch.inference_mode():
        probs = torch.softmax(STATE["model"](x), dim=1)[0]
        conf, idx = probs.max(0)
    return {"label": STATE["classes"][int(idx)], "confidence": round(float(conf), 4)}
