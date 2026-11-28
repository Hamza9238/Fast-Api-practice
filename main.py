from pathlib import Path
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).parent / "model.joblib"

app = FastAPI(
    title="Iris Species Prediction API",
    description="FastAPI ML microservice containerized with Docker and deployed to the cloud.",
    version="1.0.0",
)

model_bundle = None


def load_model_bundle():
    global model_bundle
    if not MODEL_PATH.exists():
        from train import train_and_save_model
        train_and_save_model(str(MODEL_PATH))
    model_bundle = joblib.load(MODEL_PATH)


load_model_bundle()


class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., gt=0, description="Sepal length in cm")
    sepal_width: float = Field(..., gt=0, description="Sepal width in cm")
    petal_length: float = Field(..., gt=0, description="Petal length in cm")
    petal_width: float = Field(..., gt=0, description="Petal width in cm")

    model_config = {
        "json_schema_extra": {
            "example": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            }
        }
    }


class PredictionResponse(BaseModel):
    prediction: int
    species: str
    probabilities: dict[str, float]


INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Iris Species Predictor — MLOps FastAPI</title>
  <style>
    :root {
      --bg: #0b1120;
      --surface: #111827;
      --surface-2: #1e293b;
      --border: rgba(148, 163, 184, 0.16);
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-2: #818cf8;
      --success: #34d399;
      --danger: #fb7185;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      background:
        radial-gradient(circle at 15% 15%, rgba(56, 189, 248, 0.14), transparent 35%),
        radial-gradient(circle at 85% 20%, rgba(129, 140, 248, 0.14), transparent 35%),
        var(--bg);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      align-items: center;
      padding: 2rem 1rem 3rem;
      line-height: 1.5;
    }

    .container {
      width: 100%;
      max-width: 960px;
    }

    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 1rem;
      margin-bottom: 2rem;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 0.75rem;
    }

    .logo {
      width: 44px;
      height: 44px;
      border-radius: 12px;
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      display: grid;
      place-items: center;
      font-size: 1.35rem;
      box-shadow: 0 8px 24px rgba(56, 189, 248, 0.25);
    }

    h1 {
      font-size: 1.45rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }

    .subtitle {
      font-size: 0.88rem;
      color: var(--muted);
    }

    .nav-links {
      display: flex;
      gap: 0.65rem;
      flex-wrap: wrap;
    }

    .pill-link {
      text-decoration: none;
      color: var(--text);
      background: var(--surface);
      border: 1px solid var(--border);
      padding: 0.5rem 0.9rem;
      border-radius: 999px;
      font-size: 0.85rem;
      font-weight: 500;
      transition: all 0.2s ease;
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
    }

    .pill-link:hover {
      border-color: var(--accent);
      background: var(--surface-2);
      transform: translateY(-1px);
    }

    .status-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--success);
      box-shadow: 0 0 8px var(--success);
    }

    .grid {
      display: grid;
      grid-template-columns: 1.1fr 0.9fr;
      gap: 1.5rem;
    }

    @media (max-width: 780px) {
      .grid { grid-template-columns: 1fr; }
    }

    .card {
      background: rgba(17, 24, 39, 0.86);
      backdrop-filter: blur(12px);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 1.5rem;
      box-shadow: 0 20px 45px rgba(0, 0, 0, 0.35);
    }

    .card-title {
      font-size: 1.05rem;
      font-weight: 600;
      margin-bottom: 0.35rem;
    }

    .card-desc {
      font-size: 0.85rem;
      color: var(--muted);
      margin-bottom: 1.25rem;
    }

    .presets {
      display: flex;
      gap: 0.5rem;
      flex-wrap: wrap;
      margin-bottom: 1.35rem;
    }

    .preset-btn {
      background: var(--surface-2);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 0.4rem 0.75rem;
      border-radius: 10px;
      font-size: 0.8rem;
      font-weight: 500;
      cursor: pointer;
      transition: all 0.18s ease;
    }

    .preset-btn:hover {
      border-color: var(--accent);
      color: var(--accent);
    }

    .field {
      margin-bottom: 1.1rem;
    }

    .field-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 0.45rem;
    }

    label {
      font-size: 0.88rem;
      font-weight: 500;
      color: #e2e8f0;
    }

    .unit {
      font-size: 0.78rem;
      color: var(--muted);
    }

    .input-row {
      display: grid;
      grid-template-columns: 1fr 84px;
      gap: 0.75rem;
      align-items: center;
    }

    input[type="range"] {
      width: 100%;
      accent-color: var(--accent);
      cursor: pointer;
    }

    input[type="number"] {
      width: 100%;
      background: #0f172a;
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 10px;
      padding: 0.45rem 0.6rem;
      font-size: 0.9rem;
      text-align: center;
      outline: none;
      transition: border-color 0.2s;
    }

    input[type="number"]:focus {
      border-color: var(--accent);
    }

    .submit-btn {
      width: 100%;
      margin-top: 0.6rem;
      padding: 0.85rem 1.2rem;
      border: none;
      border-radius: 12px;
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      color: #0b1120;
      font-size: 0.96rem;
      font-weight: 700;
      cursor: pointer;
      transition: transform 0.15s ease, box-shadow 0.2s ease, opacity 0.2s;
      box-shadow: 0 10px 24px rgba(56, 189, 248, 0.24);
    }

    .submit-btn:hover {
      transform: translateY(-1px);
      box-shadow: 0 14px 28px rgba(56, 189, 248, 0.32);
    }

    .submit-btn:disabled {
      opacity: 0.65;
      cursor: wait;
    }

    .result-box {
      background: #0f172a;
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.25rem;
      margin-bottom: 1.25rem;
      text-align: center;
    }

    .result-label {
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
      margin-bottom: 0.35rem;
    }

    .species-name {
      font-size: 2rem;
      font-weight: 800;
      text-transform: capitalize;
      background: linear-gradient(135deg, #38bdf8, #a78bfa);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      margin-bottom: 0.35rem;
    }

    .meta-badges {
      display: flex;
      justify-content: center;
      gap: 0.5rem;
      flex-wrap: wrap;
      margin-top: 0.5rem;
    }

    .badge {
      font-size: 0.76rem;
      font-weight: 600;
      padding: 0.25rem 0.65rem;
      border-radius: 999px;
      background: rgba(52, 211, 153, 0.14);
      color: var(--success);
      border: 1px solid rgba(52, 211, 153, 0.3);
    }

    .badge.info {
      background: rgba(56, 189, 248, 0.14);
      color: var(--accent);
      border-color: rgba(56, 189, 248, 0.3);
    }

    .badge.error {
      background: rgba(251, 113, 133, 0.14);
      color: var(--danger);
      border-color: rgba(251, 113, 133, 0.3);
    }

    .probs {
      display: flex;
      flex-direction: column;
      gap: 0.85rem;
      margin-bottom: 1.25rem;
    }

    .prob-row {
      display: flex;
      flex-direction: column;
      gap: 0.3rem;
    }

    .prob-meta {
      display: flex;
      justify-content: space-between;
      font-size: 0.85rem;
    }

    .prob-name {
      text-transform: capitalize;
      font-weight: 500;
    }

    .prob-val {
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }

    .bar-bg {
      height: 9px;
      background: #1e293b;
      border-radius: 999px;
      overflow: hidden;
    }

    .bar-fill {
      height: 100%;
      width: 0%;
      border-radius: 999px;
      background: linear-gradient(90deg, var(--accent), var(--accent-2));
      transition: width 0.4s cubic-bezier(0.22, 1, 0.36, 1);
    }

    .json-label {
      font-size: 0.78rem;
      color: var(--muted);
      margin-bottom: 0.4rem;
      display: flex;
      justify-content: space-between;
    }

    pre {
      background: #020617;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 0.9rem;
      font-size: 0.8rem;
      color: #cbd5e1;
      overflow-x: auto;
      font-family: 'Fira Code', 'Cascadia Code', Consolas, monospace;
    }

    footer {
      margin-top: 2rem;
      text-align: center;
      font-size: 0.82rem;
      color: var(--muted);
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="brand">
        <div class="logo">🌸</div>
        <div>
          <h1>Iris Species Predictor</h1>
          <div class="subtitle">RandomForestClassifier · FastAPI · Docker</div>
        </div>
      </div>
      <nav class="nav-links">
        <a class="pill-link" href="/health" target="_blank">
          <span class="status-dot"></span> API Health
        </a>
        <a class="pill-link" href="/docs" target="_blank">
          Swagger Docs ↗
        </a>
      </nav>
    </header>

    <main class="grid">
      <section class="card">
        <div class="card-title">Input Measurements</div>
        <div class="card-desc">Adjust the flower features or choose a sample preset to run live inference via <code>POST /predict</code>.</div>

        <div class="presets">
          <button type="button" class="preset-btn" onclick="applyPreset(5.1, 3.5, 1.4, 0.2)">Setosa Sample</button>
          <button type="button" class="preset-btn" onclick="applyPreset(6.0, 2.9, 4.5, 1.5)">Versicolor Sample</button>
          <button type="button" class="preset-btn" onclick="applyPreset(6.7, 3.1, 5.6, 2.4)">Virginica Sample</button>
        </div>

        <form id="predict-form">
          <div class="field">
            <div class="field-header">
              <label for="sepal_length">Sepal Length</label>
              <span class="unit">cm (4.0 – 8.0)</span>
            </div>
            <div class="input-row">
              <input type="range" id="sepal_length_range" min="4.0" max="8.0" step="0.1" value="5.1" />
              <input type="number" id="sepal_length" min="0.1" max="15" step="0.1" value="5.1" required />
            </div>
          </div>

          <div class="field">
            <div class="field-header">
              <label for="sepal_width">Sepal Width</label>
              <span class="unit">cm (2.0 – 4.5)</span>
            </div>
            <div class="input-row">
              <input type="range" id="sepal_width_range" min="2.0" max="4.5" step="0.1" value="3.5" />
              <input type="number" id="sepal_width" min="0.1" max="15" step="0.1" value="3.5" required />
            </div>
          </div>

          <div class="field">
            <div class="field-header">
              <label for="petal_length">Petal Length</label>
              <span class="unit">cm (1.0 – 7.0)</span>
            </div>
            <div class="input-row">
              <input type="range" id="petal_length_range" min="1.0" max="7.0" step="0.1" value="1.4" />
              <input type="number" id="petal_length" min="0.1" max="15" step="0.1" value="1.4" required />
            </div>
          </div>

          <div class="field">
            <div class="field-header">
              <label for="petal_width">Petal Width</label>
              <span class="unit">cm (0.1 – 2.5)</span>
            </div>
            <div class="input-row">
              <input type="range" id="petal_width_range" min="0.1" max="2.5" step="0.1" value="0.2" />
              <input type="number" id="petal_width" min="0.1" max="15" step="0.1" value="0.2" required />
            </div>
          </div>

          <button type="submit" class="submit-btn" id="submit-btn">Predict Species</button>
        </form>
      </section>

      <section class="card">
        <div class="card-title">Prediction Result</div>
        <div class="card-desc">Live response returned by the containerized FastAPI model.</div>

        <div class="result-box">
          <div class="result-label">Predicted Species</div>
          <div class="species-name" id="species-name">—</div>
          <div class="meta-badges" id="meta-badges">
            <span class="badge info">Ready</span>
          </div>
        </div>

        <div class="probs" id="probs-container">
          <div class="prob-row">
            <div class="prob-meta"><span class="prob-name">setosa</span><span class="prob-val" id="prob-setosa">0.0%</span></div>
            <div class="bar-bg"><div class="bar-fill" id="bar-setosa"></div></div>
          </div>
          <div class="prob-row">
            <div class="prob-meta"><span class="prob-name">versicolor</span><span class="prob-val" id="prob-versicolor">0.0%</span></div>
            <div class="bar-bg"><div class="bar-fill" id="bar-versicolor"></div></div>
          </div>
          <div class="prob-row">
            <div class="prob-meta"><span class="prob-name">virginica</span><span class="prob-val" id="prob-virginica">0.0%</span></div>
            <div class="bar-bg"><div class="bar-fill" id="bar-virginica"></div></div>
          </div>
        </div>

        <div class="json-label">
          <span>Raw JSON Response</span>
          <span id="latency-label"></span>
        </div>
        <pre id="json-output">{ "status": "Click Predict Species to test /predict" }</pre>
      </section>
    </main>

    <footer>
      MLOps FastAPI Microservice · Endpoint: <code>POST /predict</code> · Interactive API Docs: <code>/docs</code>
    </footer>
  </div>

  <script>
    const fields = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width'];

    fields.forEach((id) => {
      const range = document.getElementById(id + '_range');
      const num = document.getElementById(id);
      range.addEventListener('input', () => { num.value = range.value; });
      num.addEventListener('input', () => { range.value = num.value; });
    });

    function applyPreset(sl, sw, pl, pw) {
      const vals = { sepal_length: sl, sepal_width: sw, petal_length: pl, petal_width: pw };
      fields.forEach((id) => {
        document.getElementById(id).value = vals[id];
        document.getElementById(id + '_range').value = vals[id];
      });
      runPrediction();
    }

    async function runPrediction() {
      const btn = document.getElementById('submit-btn');
      const badges = document.getElementById('meta-badges');
      const jsonOut = document.getElementById('json-output');
      const latencyLabel = document.getElementById('latency-label');

      const payload = {
        sepal_length: parseFloat(document.getElementById('sepal_length').value),
        sepal_width: parseFloat(document.getElementById('sepal_width').value),
        petal_length: parseFloat(document.getElementById('petal_length').value),
        petal_width: parseFloat(document.getElementById('petal_width').value),
      };

      btn.disabled = true;
      btn.textContent = 'Predicting...';
      const t0 = performance.now();

      try {
        const res = await fetch('/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        const elapsed = Math.round(performance.now() - t0);
        const data = await res.json();

        latencyLabel.textContent = `${elapsed} ms`;
        jsonOut.textContent = JSON.stringify(data, null, 2);

        if (!res.ok) {
          document.getElementById('species-name').textContent = 'Error';
          badges.innerHTML = `<span class="badge error">HTTP ${res.status}</span>`;
          return;
        }

        const confidence = ((data.probabilities[data.species] || 0) * 100).toFixed(1);
        document.getElementById('species-name').textContent = `Iris ${data.species}`;
        badges.innerHTML = `
          <span class="badge">HTTP ${res.status} OK</span>
          <span class="badge info">Class #${data.prediction}</span>
          <span class="badge info">${confidence}% confidence</span>
        `;

        ['setosa', 'versicolor', 'virginica'].forEach((cls) => {
          const p = (data.probabilities[cls] || 0) * 100;
          document.getElementById('prob-' + cls).textContent = `${p.toFixed(1)}%`;
          document.getElementById('bar-' + cls).style.width = `${p}%`;
        });
      } catch (err) {
        document.getElementById('species-name').textContent = 'Offline';
        badges.innerHTML = `<span class="badge error">Request Failed</span>`;
        jsonOut.textContent = String(err);
      } finally {
        btn.disabled = false;
        btn.textContent = 'Predict Species';
      }
    }

    document.getElementById('predict-form').addEventListener('submit', (e) => {
      e.preventDefault();
      runPrediction();
    });

    // Run an initial prediction on load
    window.addEventListener('DOMContentLoaded', runPrediction);
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def root():
    return HTMLResponse(content=INDEX_HTML)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model_bundle is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: IrisFeatures):
    if model_bundle is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    model = model_bundle["model"]
    target_names = model_bundle["target_names"]

    X = np.array(
        [[
            features.sepal_length,
            features.sepal_width,
            features.petal_length,
            features.petal_width,
        ]]
    )
    pred_idx = int(model.predict(X)[0])
    probs = model.predict_proba(X)[0]

    return PredictionResponse(
        prediction=pred_idx,
        species=target_names[pred_idx],
        probabilities={
            name: round(float(prob), 4)
            for name, prob in zip(target_names, probs)
        },
    )
