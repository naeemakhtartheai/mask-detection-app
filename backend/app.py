"""Mask Detection API.

Finds faces in an uploaded photo, classifies each one as Mask / No Mask with a
MobileNetV2-based model, and returns a box, label and confidence per face.
Falls back to classifying the whole image when no face is found.
"""
import os
import time

import cv2
import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS
from tensorflow.keras.models import load_model

app = Flask(__name__)
CORS(app)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "mask_detector_model.h5")
CLASS_NAMES = ["Mask", "No Mask"]
MAX_UPLOAD_MB = 10
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

model = load_model(MODEL_PATH)
face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Optional: log predictions to Firestore when a service-account key is present.
db = None
if os.path.exists(os.path.join(os.path.dirname(__file__), "firebase_config.json")):
    try:
        import firebase_admin
        from firebase_admin import credentials, firestore

        if not firebase_admin._apps:
            firebase_admin.initialize_app(
                credentials.Certificate(os.path.join(os.path.dirname(__file__), "firebase_config.json")))
        db = firestore.client()
    except Exception as e:  # logging is optional; never block predictions
        print("Firestore disabled:", e)


def classify(rgb_crops):
    """Classify a list of RGB crops; returns [(label, confidence)]."""
    # The model rescales internally, so it takes raw RGB pixels (0-255).
    batch = np.stack([cv2.resize(c, (224, 224)) for c in rgb_crops]).astype("float32")
    probs = model.predict(batch, verbose=0)
    return [(CLASS_NAMES[int(p.argmax())], float(p.max())) for p in probs]


def detect_faces(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    min_side = max(40, int(min(h, w) * 0.08))
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side))
    boxes = []
    for (x, y, fw, fh) in faces:
        # pad the box: masks sit low on the face, and the model was trained on looser crops
        px, py = int(fw * 0.15), int(fh * 0.2)
        x0, y0 = max(0, x - px), max(0, y - py)
        x1, y1 = min(w, x + fw + px), min(h, y + fh + py)
        boxes.append([int(x0), int(y0), int(x1 - x0), int(y1 - y0)])
    return boxes


@app.get("/health")
def health():
    return jsonify(status="ok", model="MobileNetV2 mask classifier", classes=CLASS_NAMES)


@app.post("/predict")
def predict():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify(error="No image uploaded"), 400

    data = np.frombuffer(file.read(), np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        return jsonify(error="Could not read that file as an image"), 400
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]

    start = time.perf_counter()
    boxes = detect_faces(rgb)
    if boxes:
        crops = [rgb[y:y + bh, x:x + bw] for x, y, bw, bh in boxes]
        results = classify(crops)
        faces = [{"box": b, "label": lab, "confidence": round(conf, 4)} for b, (lab, conf) in zip(boxes, results)]
        mode = "faces"
    else:
        lab, conf = classify([rgb])[0]
        faces = [{"box": [0, 0, w, h], "label": lab, "confidence": round(conf, 4)}]
        mode = "whole_image"
    latency = round((time.perf_counter() - start) * 1000)

    # Overall verdict: "No Mask" if anyone is unmasked
    overall = "No Mask" if any(f["label"] == "No Mask" for f in faces) else "Mask"
    top = max(faces, key=lambda f: f["confidence"] if f["label"] == overall else -1)

    if db is not None:
        try:
            db.collection("predictions").add({"prediction": overall, "faces": len(faces), "mode": mode})
        except Exception as e:
            print("Firestore write failed:", e)

    return jsonify(prediction=overall, confidence=top["confidence"], faces=faces, mode=mode,
                   width=w, height=h, latency_ms=latency)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f"Image is larger than {MAX_UPLOAD_MB} MB"), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
