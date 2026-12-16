# Mask Detection App

A full-stack computer vision app: upload a photo and a fine-tuned **MobileNetV2** model predicts **Mask** or **No Mask**. A Flask API serves the model, a React UI handles upload and preview, and each prediction is logged to Firebase Firestore.

## Architecture

```mermaid
flowchart LR
    U[React UI<br/>upload + preview] -- multipart POST /predict --> F[Flask API]
    F --> P[Preprocess<br/>224×224, scale 0-1]
    P --> M[MobileNetV2 classifier<br/>Keras .h5]
    M --> F
    F -- prediction --> U
    F -. optional .-> DB[(Firestore<br/>predictions)]
```

| Path | Role |
|---|---|
| `backend/app.py` | Flask API: `/predict` loads the image, runs the model, logs to Firestore |
| `backend/mask_detector_model.h5` | Trained MobileNetV2-based classifier |
| `frontend/src/components/UploadForm.js` | Upload form, image preview, result display |

## Setup

Requires Python 3.8–3.11 (TensorFlow 2.13) and Node.js 18+.

**Backend**

```bash
git clone https://github.com/naeemakhtartheai/mask-detection-app.git
cd mask-detection-app/backend
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py                                      # http://127.0.0.1:5000
```

Firestore logging is optional. To turn it on, put a Firebase service-account key at `backend/firebase_config.json` (git-ignored). Without it the API still returns predictions.

**Frontend** (new terminal)

```bash
cd mask-detection-app/frontend
npm install
npm start                                          # http://localhost:3000
```

## API

`POST /predict` with form field `image`

```json
{ "prediction": "Mask" }
```

## Tech

TensorFlow / Keras · MobileNetV2 · Flask · React · Axios · Firebase Firestore

## Limitations

- Classifies the whole image; there is no face detector, so photos with several people or small faces are unreliable.
- Training data, notebook, and accuracy metrics are not yet in the repo.
- The API URL is hard-coded to `127.0.0.1:5000` in the frontend.

## Roadmap

- Add face detection so each face is classified separately
- Publish the training notebook and evaluation metrics
- Webcam mode for real-time detection

## License

MIT
