# Mask Detection App · MaskSense

**MaskSense**: a full-stack computer vision app that finds every face in a photo or webcam frame and tells you, face by face, whether a mask is worn, with a confidence score, in well under a second.

![MaskSense](docs/screenshot.png)

## Highlights

- **Face-by-face detection:** OpenCV locates each face, and a fine-tuned MobileNetV2 classifies each one. Group photos work.
- **Upload or webcam:** drag and drop a photo, or capture a frame from your camera.
- **Clear results:** colored boxes with labels, an overall verdict, confidence, face count, masked/unmasked ratio, and inference time.
- **Recent history:** click back through your last six analyses.
- **Health check:** the header shows whether the model API is online.

## Model

MobileNetV2 (ImageNet weights, frozen) with a new classification head, trained with `training/train.py` on the open
[Face-Mask-Detection dataset](https://github.com/chandrikadeb7/Face-Mask-Detection) (MIT, 4,095 images).

| Metric (20% held-out, 818 images) | Value |
|---|---|
| Accuracy | 99.5% |
| Mask precision / recall | 99.8% / 99.3% |
| No-mask precision / recall | 99.3% / 99.8% |

Part of that dataset uses digitally added masks, so expect lower accuracy on real-world photos than these numbers suggest.

## Architecture

```mermaid
flowchart LR
    U[React UI<br/>upload or webcam] -- POST /predict --> F[Flask API]
    F --> D[OpenCV face detector]
    D --> C[MobileNetV2 classifier<br/>per face]
    C --> F
    F -- boxes, labels, confidence --> U
    F -. optional .-> DB[(Firestore)]
```

| Path | Role |
|---|---|
| `backend/app.py` | Flask API: `/predict` and `/health` |
| `backend/mask_detector_model.h5` | Trained classifier (Keras 3) |
| `training/train.py` | Reproducible training script; writes `training/metrics.json` |
| `frontend/src/App.js` | React UI: upload, webcam, results, history |

## Setup

Requires Python 3.10–3.12 and [Node.js](https://nodejs.org) 18 or newer.

**Windows (one click):** double-click `run.bat`. It installs everything, starts the API in its own window and opens the web app.

**macOS / Linux:** `./run.sh`

**Manual:**

```bash
cd backend
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py                                      # API on http://127.0.0.1:5000
```

```bash
cd frontend
npm install
npm start                                          # app on http://localhost:3000
```

> Install into a fresh virtual environment. The model needs TensorFlow 2.16+ (Keras 3), and the face detector needs OpenCV 4.x.

Set `REACT_APP_API_URL` to point the UI at another API address. Firestore logging turns on only if `backend/firebase_config.json` exists (it is git-ignored).

## Tests

```bash
cd backend && pip install pytest && pytest -q      # API tests with the real model
cd frontend && npm test                             # UI test
```

## API

`POST /predict` with form field `image`:

```json
{
  "prediction": "No Mask",
  "confidence": 0.998,
  "faces": [{"box": [120, 80, 210, 240], "label": "No Mask", "confidence": 0.998}],
  "mode": "faces",
  "width": 640, "height": 480, "latency_ms": 120
}
```

`mode` is `whole_image` when no face is found and the whole image was classified. `GET /health` reports model status.

## Limitations

- The Haar-cascade face detector misses faces that are small, turned sideways or heavily occluded. Those photos fall back to whole-image classification.
- Two classes only: an incorrectly worn mask (e.g. below the nose) isn't treated separately.
- Accuracy on real photos is lower than the held-out score above.

## Retrain

```bash
python training/train.py --data path/to/dataset --out backend/mask_detector_model.h5
```

## License

MIT
