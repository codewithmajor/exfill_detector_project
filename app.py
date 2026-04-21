"""
app.py
-------
Flask web dashboard for the Hybrid Exfiltration Detector.

Features:
- Upload CSV → Run inference → Display results
- Real-time detection feed (via SocketIO)
- ROC curve, confusion matrix, traffic graphs
- Detection history table
- Model performance metrics

Run:
    pip install flask flask-socketio eventlet
    python app.py
    → Open http://localhost:5000
"""

import os
import sys
import json
import time
import threading
import logging
import numpy as np
import pandas as pd
import torch
import joblib
from io import StringIO
from flask import Flask, render_template_string, request, jsonify, redirect, url_for
from flask_socketio import SocketIO, emit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.hybrid_model import build_model
from utils.preprocessing import prepare_data

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Flask App ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["SECRET_KEY"] = "exfil-detector-2024"
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# ── Global state ──────────────────────────────────────────────────────────────
MODEL = None
SCALER = None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INPUT_DIM = 30
DETECTION_HISTORY = []
LOCK = threading.Lock()


def load_model_if_available():
    global MODEL, SCALER, INPUT_DIM
    ckpt_path   = "models/checkpoints/best_model.pt"
    scaler_path = "models/scaler.pkl"

    if os.path.exists(ckpt_path):
        try:
            ckpt = torch.load(ckpt_path, map_location=DEVICE)
            cfg  = ckpt.get("model_config", {})
            cfg["dropout"] = 0.0
            INPUT_DIM = ckpt.get("input_dim", 30)
            if "input_dim" not in cfg:
                cfg["input_dim"] = INPUT_DIM
            MODEL = build_model(cfg).to(DEVICE)
            MODEL.load_state_dict(ckpt["model_state"])
            MODEL.eval()
            logger.info("Model loaded successfully.")
        except Exception as e:
            logger.warning(f"Could not load model: {e}. Using untrained model.")
            MODEL = build_model({"input_dim": INPUT_DIM, "dropout": 0.0}).to(DEVICE)
            MODEL.eval()
    else:
        logger.warning("No checkpoint found. Using untrained model for demo.")
        MODEL = build_model({"input_dim": INPUT_DIM, "dropout": 0.0}).to(DEVICE)
        MODEL.eval()

    if os.path.exists(scaler_path):
        SCALER = joblib.load(scaler_path)


load_model_if_available()


# ── HTML Template ─────────────────────────────────────────────────────────────

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ExfilGuard — Hybrid AI Threat Detection</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.6.0/socket.io.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.0/chart.umd.min.js"></script>
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Syne:wght@400;700;800&display=swap');

  :root{
    --bg:#060a0f; --surface:#0d1117; --surface2:#161b22; --border:#21262d;
    --text:#e6edf3; --muted:#7d8590; --primary:#58a6ff; --danger:#f85149;
    --warning:#d29922; --success:#3fb950; --accent:#bc8cff;
    --glow:rgba(88,166,255,.15);
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:var(--bg);color:var(--text);font-family:'Syne',sans-serif;min-height:100vh}
  a{color:var(--primary);text-decoration:none}

  /* Layout */
  .header{background:var(--surface);border-bottom:1px solid var(--border);
    padding:1rem 2rem;display:flex;align-items:center;gap:1rem;position:sticky;top:0;z-index:100}
  .logo{font-size:1.4rem;font-weight:800;color:var(--primary);letter-spacing:.05em}
  .logo span{color:var(--danger)}
  .status-dot{width:10px;height:10px;border-radius:50%;background:var(--success);
    box-shadow:0 0 8px var(--success);animation:pulse 2s infinite}
  @keyframes pulse{0%,100%{opacity:1}50%{opacity:.5}}
  .nav{margin-left:auto;display:flex;gap:2rem;font-size:.9rem;color:var(--muted)}
  .nav span{cursor:pointer;transition:.2s} .nav span:hover{color:var(--primary)}

  .container{max-width:1400px;margin:0 auto;padding:2rem}
  .grid-3{display:grid;grid-template-columns:repeat(3,1fr);gap:1.5rem;margin-bottom:2rem}
  .grid-2{display:grid;grid-template-columns:repeat(2,1fr);gap:1.5rem;margin-bottom:2rem}

  /* Cards */
  .card{background:var(--surface);border:1px solid var(--border);border-radius:12px;
    padding:1.5rem;transition:.2s}
  .card:hover{border-color:var(--primary);box-shadow:0 0 20px var(--glow)}
  .card-title{font-size:.75rem;color:var(--muted);text-transform:uppercase;
    letter-spacing:.1em;margin-bottom:.5rem}
  .card-value{font-size:2.2rem;font-weight:800;color:var(--text)}
  .card-sub{font-size:.8rem;color:var(--muted);margin-top:.3rem}
  .card-danger .card-value{color:var(--danger)}
  .card-success .card-value{color:var(--success)}
  .card-primary .card-value{color:var(--primary)}
  .card-warning .card-value{color:var(--warning)}

  /* Alert feed */
  .alert-feed{background:var(--surface);border:1px solid var(--border);border-radius:12px;
    padding:1.5rem;margin-bottom:2rem}
  .alert-feed h3{font-size:1rem;font-weight:700;margin-bottom:1rem;
    display:flex;align-items:center;gap:.5rem}
  .alert-item{background:var(--surface2);border:1px solid var(--border);border-radius:8px;
    padding:.75rem 1rem;margin-bottom:.5rem;display:grid;
    grid-template-columns:auto auto 1fr auto auto;gap:1rem;align-items:center;
    font-size:.85rem;font-family:'JetBrains Mono',monospace}
  .badge{padding:.2rem .6rem;border-radius:4px;font-size:.7rem;font-weight:600;text-transform:uppercase}
  .badge-high{background:rgba(248,81,73,.15);color:var(--danger);border:1px solid var(--danger)}
  .badge-medium{background:rgba(210,153,34,.15);color:var(--warning);border:1px solid var(--warning)}
  .badge-ok{background:rgba(63,185,80,.15);color:var(--success);border:1px solid var(--success)}
  .score-bar{height:6px;border-radius:3px;background:var(--border)}
  .score-fill{height:100%;border-radius:3px;transition:.3s}

  /* Upload section */
  .upload-section{background:var(--surface);border:2px dashed var(--border);border-radius:12px;
    padding:2.5rem;text-align:center;margin-bottom:2rem;cursor:pointer;transition:.2s}
  .upload-section:hover{border-color:var(--primary);background:rgba(88,166,255,.03)}
  .upload-section h3{font-size:1.1rem;margin-bottom:.5rem}
  .upload-section p{color:var(--muted);font-size:.85rem}
  input[type=file]{display:none}
  .btn{padding:.6rem 1.5rem;border:none;border-radius:8px;cursor:pointer;font-family:inherit;
    font-size:.9rem;font-weight:600;transition:.2s}
  .btn-primary{background:var(--primary);color:#000}
  .btn-primary:hover{background:#79b8ff}
  .btn-danger{background:var(--danger);color:#fff}
  .btn-sm{padding:.3rem .8rem;font-size:.8rem}

  /* Results table */
  table{width:100%;border-collapse:collapse;font-size:.85rem;font-family:'JetBrains Mono',monospace}
  th{background:var(--surface2);color:var(--muted);text-transform:uppercase;
    font-size:.7rem;letter-spacing:.08em;padding:.75rem 1rem;text-align:left;border-bottom:1px solid var(--border)}
  td{padding:.7rem 1rem;border-bottom:1px solid var(--border)}
  tr:hover td{background:var(--surface2)}

  /* Charts */
  .chart-container{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:1.5rem}
  .chart-container h3{font-size:.9rem;color:var(--muted);margin-bottom:1rem;
    text-transform:uppercase;letter-spacing:.08em}

  /* Loader */
  .loader{display:none;width:36px;height:36px;border:3px solid var(--border);
    border-top-color:var(--primary);border-radius:50%;animation:spin 1s linear infinite;margin:0 auto}
  @keyframes spin{to{transform:rotate(360deg)}}
  .hidden{display:none}

  /* Metrics grid */
  .metrics-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin-bottom:2rem}
  .metric-card{background:var(--surface2);border:1px solid var(--border);border-radius:8px;
    padding:1rem;text-align:center}
  .metric-val{font-size:1.6rem;font-weight:800;color:var(--primary)}
  .metric-lbl{font-size:.7rem;color:var(--muted);text-transform:uppercase;letter-spacing:.05em}

  @media(max-width:768px){
    .grid-3,.grid-2,.metrics-grid{grid-template-columns:1fr}
    .alert-item{grid-template-columns:1fr 1fr}
  }
</style>
</head>
<body>

<header class="header">
  <div class="logo">Exfil<span>Guard</span></div>
  <div class="status-dot"></div>
  <span style="font-size:.8rem;color:var(--muted)">HYBRID AI ACTIVE</span>
  <nav class="nav">
    <span onclick="scrollTo(0,0)">Dashboard</span>
    <span onclick="document.getElementById('upload-sec').scrollIntoView()">Upload</span>
    <span onclick="document.getElementById('history-sec').scrollIntoView()">History</span>
  </nav>
</header>

<div class="container">

  <!-- KPI Cards -->
  <div class="grid-3">
    <div class="card card-primary">
      <div class="card-title">Flows Analyzed</div>
      <div class="card-value" id="kpi-flows">0</div>
      <div class="card-sub">Since session start</div>
    </div>
    <div class="card card-danger">
      <div class="card-title">Alerts Generated</div>
      <div class="card-value" id="kpi-alerts">0</div>
      <div class="card-sub">Exfiltration detected</div>
    </div>
    <div class="card card-success">
      <div class="card-title">Model AUC</div>
      <div class="card-value" id="kpi-auc">{{ auc }}</div>
      <div class="card-sub">Validation set performance</div>
    </div>
  </div>

  <!-- Alert Feed -->
  <div class="alert-feed" id="alert-feed">
    <h3>🛡 Live Detection Feed <span style="color:var(--muted);font-size:.8rem;font-weight:400">(auto-updates)</span></h3>
    <div id="alert-list">
      <div style="color:var(--muted);text-align:center;padding:2rem;font-size:.9rem">
        Upload a CSV file or start real-time capture to begin detection...
      </div>
    </div>
  </div>

  <!-- Charts -->
  <div class="grid-2">
    <div class="chart-container">
      <h3>Confidence Score Distribution</h3>
      <canvas id="scoreChart" height="200"></canvas>
    </div>
    <div class="chart-container">
      <h3>Detection Timeline</h3>
      <canvas id="timelineChart" height="200"></canvas>
    </div>
  </div>

  <!-- Upload Section -->
  <div id="upload-sec" class="upload-section" onclick="document.getElementById('file-input').click()">
    <input type="file" id="file-input" accept=".csv" onchange="handleUpload(this)">
    <div style="font-size:2.5rem;margin-bottom:1rem">📤</div>
    <h3>Upload Network Flow CSV</h3>
    <p>Supports CICIDS2017, CIC-DNS-Exfiltration, or any CSV with network features</p>
    <br>
    <button class="btn btn-primary" onclick="event.stopPropagation()">Choose File</button>
  </div>

  <div id="loading" style="text-align:center;padding:2rem;display:none">
    <div class="loader" style="display:block"></div>
    <p style="color:var(--muted);margin-top:1rem">Running inference...</p>
  </div>

  <!-- Results -->
  <div id="results-sec" style="display:none">
    <h2 style="margin-bottom:1.5rem;font-size:1.3rem">Detection Results</h2>
    <div class="metrics-grid" id="results-metrics"></div>
    <div class="card">
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>Verdict</th>
            <th>Confidence</th>
            <th>Score</th>
            <th>Top Feature</th>
          </tr>
        </thead>
        <tbody id="results-table"></tbody>
      </table>
    </div>
  </div>

  <!-- History -->
  <div id="history-sec" style="margin-top:3rem">
    <h2 style="margin-bottom:1.5rem;font-size:1.3rem">Detection History</h2>
    <div class="card">
      <table id="history-table">
        <thead>
          <tr><th>Time</th><th>Source</th><th>Score</th><th>Verdict</th></tr>
        </thead>
        <tbody id="history-body">
          <tr><td colspan="4" style="text-align:center;color:var(--muted)">No history yet</td></tr>
        </tbody>
      </table>
    </div>
  </div>

</div>

<script>
const socket = io();
let scoreData = [];
let timelineLabels = [];
let timelineAttacks = [];
let timelineBenign  = [];
let totalFlows  = 0;
let totalAlerts = 0;

// Charts
const scoreCtx = document.getElementById('scoreChart').getContext('2d');
const scoreChart = new Chart(scoreCtx, {
  type: 'bar',
  data: {
    labels: ['0.0-0.1','0.1-0.2','0.2-0.3','0.3-0.4','0.4-0.5','0.5-0.6','0.6-0.7','0.7-0.8','0.8-0.9','0.9-1.0'],
    datasets: [{
      label: 'Flows',
      data: new Array(10).fill(0),
      backgroundColor: (ctx) => {
        const i = ctx.dataIndex;
        return i >= 5 ? 'rgba(248,81,73,0.7)' : 'rgba(88,166,255,0.6)';
      },
      borderRadius: 4,
    }]
  },
  options: {
    responsive: true,
    plugins: { legend: { display: false } },
    scales: {
      x: { ticks: { color: '#7d8590' }, grid: { color: '#21262d' } },
      y: { ticks: { color: '#7d8590' }, grid: { color: '#21262d' } }
    }
  }
});

const tlCtx = document.getElementById('timelineChart').getContext('2d');
const tlChart = new Chart(tlCtx, {
  type: 'line',
  data: {
    labels: [],
    datasets: [
      { label: 'Attacks', data: [], borderColor: '#f85149', tension: .4, fill: true,
        backgroundColor: 'rgba(248,81,73,0.1)' },
      { label: 'Benign',  data: [], borderColor: '#3fb950', tension: .4, fill: true,
        backgroundColor: 'rgba(63,185,80,0.08)' },
    ]
  },
  options: {
    responsive: true,
    plugins: { legend: { labels: { color: '#7d8590' } } },
    scales: {
      x: { ticks: { color: '#7d8590' }, grid: { color: '#21262d' } },
      y: { ticks: { color: '#7d8590' }, grid: { color: '#21262d' } }
    }
  }
});

socket.on('new_alert', (data) => {
  totalAlerts++;
  totalFlows++;
  document.getElementById('kpi-flows').textContent = totalFlows.toLocaleString();
  document.getElementById('kpi-alerts').textContent = totalAlerts.toLocaleString();
  addAlertToFeed(data);
  addToHistory(data);
  updateCharts(data);
});

function addAlertToFeed(a) {
  const list = document.getElementById('alert-list');
  const old = list.querySelector('.empty-msg');
  if (old) old.remove();

  const score = (a.score * 100).toFixed(1);
  const severity = a.score >= 0.8 ? 'HIGH' : a.score >= 0.5 ? 'MEDIUM' : 'LOW';
  const badgeClass = a.score >= 0.8 ? 'badge-high' : a.score >= 0.5 ? 'badge-medium' : 'badge-ok';
  const fillColor = a.score >= 0.8 ? '#f85149' : a.score >= 0.5 ? '#d29922' : '#3fb950';

  const div = document.createElement('div');
  div.className = 'alert-item';
  div.style.borderLeft = `3px solid ${fillColor}`;
  div.innerHTML = `
    <span class="badge ${badgeClass}">${severity}</span>
    <span>${new Date().toLocaleTimeString()}</span>
    <span>${a.src_ip || 'N/A'} → ${a.dst_ip || 'N/A'}</span>
    <span>${score}%</span>
    <div style="width:80px">
      <div class="score-bar">
        <div class="score-fill" style="width:${score}%;background:${fillColor}"></div>
      </div>
    </div>
  `;
  list.prepend(div);
  if (list.children.length > 50) list.lastChild.remove();
}

function addToHistory(a) {
  const body = document.getElementById('history-body');
  const empty = body.querySelector('td[colspan]');
  if (empty) empty.parentElement.remove();

  const score = (a.score * 100).toFixed(1);
  const row = body.insertRow(0);
  row.innerHTML = `
    <td>${new Date().toLocaleTimeString()}</td>
    <td>${a.src_ip || 'CSV Upload'}</td>
    <td>${score}%</td>
    <td><span class="badge ${a.score >= 0.5 ? 'badge-high' : 'badge-ok'}">${a.score >= 0.5 ? 'ATTACK' : 'BENIGN'}</span></td>
  `;
}

function updateCharts(a) {
  scoreData.push(a.score);
  const bins = new Array(10).fill(0);
  scoreData.forEach(s => {
    const idx = Math.min(Math.floor(s * 10), 9);
    bins[idx]++;
  });
  scoreChart.data.datasets[0].data = bins;
  scoreChart.update('none');

  const t = new Date().toLocaleTimeString();
  if (timelineLabels.length === 0 || timelineLabels[timelineLabels.length-1] !== t) {
    timelineLabels.push(t);
    timelineAttacks.push(0);
    timelineBenign.push(0);
    if (timelineLabels.length > 20) {
      timelineLabels.shift(); timelineAttacks.shift(); timelineBenign.shift();
    }
  }
  if (a.score >= 0.5) timelineAttacks[timelineAttacks.length-1]++;
  else timelineBenign[timelineBenign.length-1]++;
  tlChart.data.labels = timelineLabels;
  tlChart.data.datasets[0].data = timelineAttacks;
  tlChart.data.datasets[1].data = timelineBenign;
  tlChart.update('none');
}

async function handleUpload(input) {
  const file = input.files[0];
  if (!file) return;

  document.getElementById('loading').style.display = 'block';
  document.getElementById('results-sec').style.display = 'none';

  const formData = new FormData();
  formData.append('file', file);

  try {
    const resp = await fetch('/predict', { method: 'POST', body: formData });
    const data = await resp.json();
    if (data.error) { alert('Error: ' + data.error); return; }
    displayResults(data);
  } catch(e) {
    alert('Upload failed: ' + e.message);
  } finally {
    document.getElementById('loading').style.display = 'none';
  }
}

function displayResults(data) {
  const sec = document.getElementById('results-sec');
  sec.style.display = 'block';
  sec.scrollIntoView({ behavior: 'smooth' });

  const mGrid = document.getElementById('results-metrics');
  mGrid.innerHTML = `
    <div class="metric-card">
      <div class="metric-val">${data.total}</div>
      <div class="metric-lbl">Total Flows</div>
    </div>
    <div class="metric-card">
      <div class="metric-val" style="color:var(--danger)">${data.attacks}</div>
      <div class="metric-lbl">Attacks</div>
    </div>
    <div class="metric-card">
      <div class="metric-val" style="color:var(--success)">${data.benign}</div>
      <div class="metric-lbl">Benign</div>
    </div>
    <div class="metric-card">
      <div class="metric-val" style="color:var(--warning)">${(data.attack_ratio*100).toFixed(1)}%</div>
      <div class="metric-lbl">Attack Ratio</div>
    </div>
  `;

  const tbody = document.getElementById('results-table');
  tbody.innerHTML = '';
  data.predictions.slice(0, 200).forEach((p, i) => {
    const score = (p.score * 100).toFixed(1);
    const isAtk = p.score >= 0.5;
    const row = tbody.insertRow();
    row.innerHTML = `
      <td>${i+1}</td>
      <td><span class="badge ${isAtk ? 'badge-high' : 'badge-ok'}">${isAtk ? 'ATTACK' : 'BENIGN'}</span></td>
      <td>${score}%</td>
      <td>
        <div class="score-bar" style="width:120px">
          <div class="score-fill" style="width:${score}%;background:${isAtk ? '#f85149' : '#3fb950'}"></div>
        </div>
      </td>
      <td style="color:var(--muted)">${p.top_feature || '—'}</td>
    `;
    if (isAtk) {
      socket.emit('manual_alert', { score: p.score, src_ip: 'CSV Upload', dst_ip: 'N/A' });
    }
  });

  totalFlows  += data.total;
  totalAlerts += data.attacks;
  document.getElementById('kpi-flows').textContent  = totalFlows.toLocaleString();
  document.getElementById('kpi-alerts').textContent = totalAlerts.toLocaleString();
}

socket.on('manual_alert', (data) => {
  addAlertToFeed(data);
  addToHistory(data);
  updateCharts(data);
});
</script>
</body>
</html>
"""


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    # Load saved AUC if available
    auc_val = "N/A"
    metrics_path = "results/metrics.json"
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path) as f:
                m = json.load(f)
            auc_val = f"{m.get('roc_auc', 0):.4f}"
        except Exception:
            pass
    return render_template_string(HTML_TEMPLATE, auc=auc_val)


@app.route("/predict", methods=["POST"])
def predict():
    """Handle CSV upload and run batch inference."""
    if MODEL is None:
        return jsonify({"error": "Model not loaded"}), 500

    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    f = request.files["file"]
    if not f.filename.endswith(".csv"):
        return jsonify({"error": "Only CSV files supported"}), 400

    try:
        content = f.read().decode("utf-8", errors="replace")
        df = pd.read_csv(StringIO(content))

        # Prepare features
        label_col = next((c for c in df.columns
                          if c.lower() in ["label", "class", "attack"]), None)
        feat_cols = [c for c in df.columns if c != label_col]
        feat_df   = df[feat_cols].select_dtypes(include=[np.number])

        X = feat_df.fillna(0).values.astype(np.float32)

        # Adjust dims
        if X.shape[1] < INPUT_DIM:
            X = np.pad(X, ((0, 0), (0, INPUT_DIM - X.shape[1])))
        elif X.shape[1] > INPUT_DIM:
            X = X[:, :INPUT_DIM]

        # Scale
        if SCALER:
            X = SCALER.transform(X)
        X = np.clip(X, -10, 10)

        # Batch inference
        from torch.utils.data import DataLoader, TensorDataset
        dataset = TensorDataset(torch.tensor(X, dtype=torch.float32))
        loader  = DataLoader(dataset, batch_size=512, shuffle=False)

        all_probs = []
        MODEL.eval()
        with torch.no_grad():
            for (batch,) in loader:
                batch = batch.to(DEVICE)
                logits = MODEL(batch)
                probs  = torch.sigmoid(logits.squeeze(1)).cpu().numpy()
                all_probs.extend(probs.tolist())

        probs = np.array(all_probs)
        preds = (probs >= 0.5).astype(int)
        attacks = int(preds.sum())
        benign  = len(preds) - attacks

        # Top feature per prediction
        feat_names = list(feat_df.columns)[:INPUT_DIM]
        top_features = []
        for i in range(len(probs)):
            if i < len(X):
                top_idx = int(np.argmax(np.abs(X[i])))
                name = feat_names[top_idx] if top_idx < len(feat_names) else f"feat_{top_idx}"
                top_features.append(name)
            else:
                top_features.append(None)

        predictions = [
            {"score": float(p), "top_feature": t}
            for p, t in zip(probs.tolist(), top_features)
        ]

        # Broadcast high-confidence attacks via SocketIO
        for pred in predictions:
            if pred["score"] >= 0.5:
                socketio.emit("new_alert", {
                    "score":   pred["score"],
                    "src_ip":  "CSV Upload",
                    "dst_ip":  "N/A",
                })

        with LOCK:
            DETECTION_HISTORY.append({
                "timestamp":  time.time(),
                "source":     "csv_upload",
                "total":      len(probs),
                "attacks":    attacks,
                "benign":     benign,
            })

        return jsonify({
            "total":        len(probs),
            "attacks":      attacks,
            "benign":       benign,
            "attack_ratio": attacks / max(len(probs), 1),
            "predictions":  predictions[:500],  # cap to 500 for response size
        })

    except Exception as e:
        logger.exception("Prediction error")
        return jsonify({"error": str(e)}), 500


@app.route("/api/metrics")
def api_metrics():
    """Return current model metrics as JSON."""
    metrics_path = "results/metrics.json"
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            return jsonify(json.load(f))
    return jsonify({"error": "No metrics available. Run train.py first."}), 404


@app.route("/api/history")
def api_history():
    with LOCK:
        return jsonify(DETECTION_HISTORY[-50:])


@socketio.on("connect")
def on_connect():
    logger.info("Client connected")


@socketio.on("manual_alert")
def on_manual_alert(data):
    emit("new_alert", data, broadcast=True)


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    print(f"\n🛡  ExfilGuard Dashboard starting on http://localhost:{args.port}\n")
    socketio.run(app, host=args.host, port=args.port, debug=args.debug, allow_unsafe_werkzeug=True)
