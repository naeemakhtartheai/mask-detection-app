import React, { useCallback, useEffect, useRef, useState } from 'react';
import axios from 'axios';
import './App.css';

const API = process.env.REACT_APP_API_URL || 'http://127.0.0.1:5000';

function pct(v) {
  return `${Math.round(v * 100)}%`;
}

function ApiStatus() {
  const [ok, setOk] = useState(null);
  useEffect(() => {
    axios.get(`${API}/health`).then(() => setOk(true)).catch(() => setOk(false));
  }, []);
  const label = ok === null ? 'Checking API…' : ok ? 'Model online' : 'API offline';
  return <span className={`status ${ok ? 'on' : ok === false ? 'off' : ''}`}><i />{label}</span>;
}

function Dropzone({ onFile }) {
  const [drag, setDrag] = useState(false);
  const input = useRef(null);
  const pick = (files) => files && files[0] && onFile(files[0]);
  return (
    <div
      className={`dropzone ${drag ? 'drag' : ''}`}
      onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
      onDragLeave={() => setDrag(false)}
      onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files); }}
      onClick={() => input.current.click()}
      role="button"
      tabIndex={0}
    >
      <div className="dz-icon">⬆</div>
      <p><b>Drop a photo here</b> or click to browse</p>
      <small>JPG or PNG · up to 10 MB · group photos welcome</small>
      <input ref={input} type="file" accept="image/*" hidden onChange={(e) => pick(e.target.files)} />
    </div>
  );
}

function Camera({ onFile }) {
  const video = useRef(null);
  const [error, setError] = useState('');
  useEffect(() => {
    let stream;
    navigator.mediaDevices?.getUserMedia({ video: { facingMode: 'user' } })
      .then((s) => { stream = s; video.current.srcObject = s; })
      .catch(() => setError('Camera not available. Check browser permissions.'));
    return () => stream && stream.getTracks().forEach((t) => t.stop());
  }, []);
  const snap = () => {
    const v = video.current;
    const c = document.createElement('canvas');
    c.width = v.videoWidth; c.height = v.videoHeight;
    c.getContext('2d').drawImage(v, 0, 0);
    c.toBlob((b) => onFile(new File([b], 'camera.jpg', { type: 'image/jpeg' })), 'image/jpeg', 0.92);
  };
  return (
    <div className="camera">
      {error ? <p className="muted">{error}</p> : <video ref={video} autoPlay playsInline muted />}
      {!error && <button className="primary" onClick={snap}>Capture & analyze</button>}
    </div>
  );
}

function ResultView({ preview, result }) {
  const { faces, width, height, prediction, confidence, latency_ms: ms, mode } = result;
  const masked = faces.filter((f) => f.label === 'Mask').length;
  const ok = prediction === 'Mask';
  return (
    <div className="result">
      <div className="stage">
      <div className="frame">
        <img src={preview} alt="Analyzed" />
        {mode === 'faces' && faces.map((f, i) => (
          <div
            key={i}
            className={`box ${f.label === 'Mask' ? 'ok' : 'bad'}`}
            style={{
              left: `${(f.box[0] / width) * 100}%`, top: `${(f.box[1] / height) * 100}%`,
              width: `${(f.box[2] / width) * 100}%`, height: `${(f.box[3] / height) * 100}%`,
            }}
          >
            <span>{f.label} · {pct(f.confidence)}</span>
          </div>
        ))}
      </div>
      </div>
      <div className="verdict">
        <div className={`badge ${ok ? 'ok' : 'bad'}`}>{ok ? '✓ Mask detected' : '✕ No mask'}</div>
        <div className="kpis">
          <div><small>Confidence</small><b>{pct(confidence)}</b></div>
          <div><small>Faces</small><b>{mode === 'faces' ? faces.length : '—'}</b></div>
          <div><small>Masked</small><b>{mode === 'faces' ? `${masked}/${faces.length}` : '—'}</b></div>
          <div><small>Inference</small><b>{ms} ms</b></div>
        </div>
        <div className="bar"><div className={ok ? 'ok' : 'bad'} style={{ width: pct(confidence) }} /></div>
        {mode === 'whole_image' && (
          <p className="muted">No face was found, so the whole image was classified. Close-up, front-facing photos work best.</p>
        )}
      </div>
    </div>
  );
}

export default function App() {
  const [tab, setTab] = useState('upload');
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [history, setHistory] = useState([]);

  const analyze = useCallback(async (file) => {
    if (!file.type.startsWith('image/')) { setError('Please choose an image file.'); return; }
    const url = URL.createObjectURL(file);
    setPreview(url); setResult(null); setError(''); setLoading(true);
    const form = new FormData();
    form.append('image', file);
    try {
      const { data } = await axios.post(`${API}/predict`, form);
      setResult(data);
      setHistory((h) => [{ url, data }, ...h].slice(0, 6));
    } catch (e) {
      setError(e.response?.data?.error || 'Could not reach the model API. Is the backend running?');
    } finally {
      setLoading(false);
    }
  }, []);

  return (
    <div className="app">
      <header>
        <div className="brand"><span className="logo">◉</span> MaskSense</div>
        <ApiStatus />
      </header>

      <section className="hero">
        <h1>Instant face mask detection, <em>face by face.</em></h1>
        <p>Drop in a photo or use your camera. Every face is located, checked by a fine-tuned MobileNetV2 model,
          and labelled with a confidence score, in well under a second.</p>
      </section>

      <main>
        <div className="panel input">
          <div className="tabs">
            <button className={tab === 'upload' ? 'active' : ''} onClick={() => setTab('upload')}>Upload</button>
            <button className={tab === 'camera' ? 'active' : ''} onClick={() => setTab('camera')}>Camera</button>
          </div>
          {tab === 'upload' ? <Dropzone onFile={analyze} /> : <Camera onFile={analyze} />}
          <ul className="how">
            <li><b>1</b> Faces are found with OpenCV</li>
            <li><b>2</b> Each face is classified by MobileNetV2</li>
            <li><b>3</b> Results come back with boxes and confidence</li>
          </ul>
        </div>

        <div className="panel output">
          {loading && <div className="loading"><div className="spinner" />Analyzing…</div>}
          {error && <div className="error">{error}</div>}
          {!loading && result && <ResultView preview={preview} result={result} />}
          {!loading && !result && !error && (
            <div className="empty"><div className="dz-icon">◎</div><p>Your results will appear here.</p></div>
          )}
        </div>
      </main>

      {history.length > 0 && (
        <section className="history">
          <h3>Recent</h3>
          <div className="thumbs">
            {history.map((h, i) => (
              <button key={i} onClick={() => { setPreview(h.url); setResult(h.data); }}>
                <img src={h.url} alt="" />
                <span className={h.data.prediction === 'Mask' ? 'ok' : 'bad'}>{h.data.prediction}</span>
              </button>
            ))}
          </div>
        </section>
      )}

      <footer>Built by Muhammad Naeem Akhtar · TensorFlow · Flask · React</footer>
    </div>
  );
}
