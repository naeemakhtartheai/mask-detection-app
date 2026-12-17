"""API tests with the real model: run `pytest -q` from backend/."""
import io
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
from app import app  # noqa: E402


@pytest.fixture()
def client():
    return app.test_client()


def _png(color=(120, 160, 200), size=(320, 240)):
    buf = io.BytesIO()
    Image.fromarray(np.full((size[1], size[0], 3), color, np.uint8)).save(buf, format="PNG")
    buf.seek(0)
    return buf


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json["status"] == "ok"


def test_predict_returns_structured_result(client):
    r = client.post("/predict", data={"image": (_png(), "x.png")}, content_type="multipart/form-data")
    assert r.status_code == 200
    body = r.json
    assert body["prediction"] in ("Mask", "No Mask")
    assert 0 <= body["confidence"] <= 1
    assert body["mode"] == "whole_image"  # a flat color has no face
    assert body["width"] == 320 and body["height"] == 240 and len(body["faces"]) == 1


def test_missing_image(client):
    assert client.post("/predict").status_code == 400


def test_not_an_image(client):
    r = client.post("/predict", data={"image": (io.BytesIO(b"hello"), "a.txt")}, content_type="multipart/form-data")
    assert r.status_code == 400
