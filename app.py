"""Lightweight local web dashboard for Student Performance & Risk Predictor."""

from __future__ import annotations

import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src.config import FEATURE_SPECS, METADATA_PATH
from src.predict import StudentRiskPredictor

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Student Performance & Risk Predictor</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --low: #22c55e;
      --med: #f59e0b;
      --high: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg); color: var(--text); padding: 24px;
    }
    .container { max-width: 1120px; margin: 0 auto; }
    header { margin-bottom: 24px; }
    h1 { margin: 0 0 6px; font-size: 1.75rem; }
    .subtitle { color: var(--muted); margin: 0; font-size: 0.95rem; }
    .grid { display: grid; grid-template-columns: 1.25fr 1fr; gap: 20px; }
    @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 12px; padding: 20px;
    }
    .card h2 { margin: 0 0 16px; font-size: 1.1rem; color: var(--accent); }
    .form-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; }
    @media (max-width: 600px) { .form-grid { grid-template-columns: 1fr; } }
    label { display: block; font-size: 0.82rem; color: var(--muted); margin-bottom: 5px; }
    input, select {
      width: 100%; padding: 8px 10px; border-radius: 8px;
      border: 1px solid var(--border); background: #0f172a; color: var(--text);
      font-size: 0.92rem;
    }
    .btn-row { display: flex; gap: 10px; margin-top: 18px; }
    button {
      padding: 10px 16px; border-radius: 8px; border: none; cursor: pointer;
      font-weight: 600; font-size: 0.92rem;
    }
    .btn-primary { background: var(--accent); color: #0f172a; flex: 1; }
    .btn-secondary { background: #334155; color: var(--text); }
    .score-box {
      display: flex; align-items: baseline; justify-content: space-between;
      padding: 16px; border-radius: 10px; background: #0f172a; margin-bottom: 16px;
    }
    .score-val { font-size: 2.3rem; font-weight: 700; }
    .badge {
      padding: 5px 12px; border-radius: 999px; font-weight: 700; font-size: 0.85rem;
    }
    .badge-Low { background: rgba(34,197,94,0.18); color: var(--low); border: 1px solid var(--low); }
    .badge-Medium { background: rgba(245,158,11,0.18); color: var(--med); border: 1px solid var(--med); }
    .badge-High { background: rgba(239,68,68,0.18); color: var(--high); border: 1px solid var(--high); }
    .bar-wrap { margin-bottom: 10px; }
    .bar-head { display: flex; justify-content: space-between; font-size: 0.85rem; margin-bottom: 4px; }
    .bar-track { height: 8px; background: #0f172a; border-radius: 999px; overflow: hidden; }
    .bar-fill { height: 100%; transition: width 0.25s ease; }
    ul { margin: 8px 0 0; padding-left: 18px; color: var(--muted); font-size: 0.9rem; }
    li { margin-bottom: 5px; }
    .meta { margin-top: 16px; font-size: 0.8rem; color: var(--muted); border-top: 1px solid var(--border); padding-top: 12px; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Student Performance &amp; Risk Predictor</h1>
      <p class="subtitle">Predict expected final exam score and academic risk level with actionable intervention recommendations.</p>
    </header>

    <div class="grid">
      <div class="card">
        <h2>Student Profile Inputs</h2>
        <form id="predictForm">
          <div class="form-grid" id="formFields"></div>
          <div class="btn-row">
            <button type="submit" class="btn-primary">Predict Performance &amp; Risk</button>
            <button type="button" class="btn-secondary" id="atRiskPreset">Load At-Risk Sample</button>
            <button type="button" class="btn-secondary" id="strongPreset">Load Strong Sample</button>
          </div>
        </form>
      </div>

      <div class="card">
        <h2>Prediction Results</h2>
        <div class="score-box">
          <div>
            <div style="font-size:0.8rem;color:var(--muted)">Predicted Final Score</div>
            <div class="score-val" id="scoreVal">--</div>
          </div>
          <div style="text-align:right">
            <div style="font-size:0.8rem;color:var(--muted);margin-bottom:6px">Risk Level</div>
            <span class="badge badge-Low" id="riskBadge">--</span>
          </div>
        </div>

        <div id="probBars"></div>

        <h3 style="font-size:0.95rem;margin:16px 0 4px;">Key Risk Factors</h3>
        <ul id="factorsList"></ul>

        <h3 style="font-size:0.95rem;margin:16px 0 4px;">Recommended Actions</h3>
        <ul id="recsList"></ul>

        <div class="meta" id="modelMeta"></div>
      </div>
    </div>
  </div>

  <script>
    const SPECS = __FEATURE_SPECS__;
    const META = __MODEL_META__;

    const formFields = document.getElementById("formFields");
    for (const [key, spec] of Object.entries(SPECS)) {
      const wrap = document.createElement("div");
      const label = document.createElement("label");
      label.textContent = spec.label;
      label.htmlFor = key;
      wrap.appendChild(label);

      if (spec.choices) {
        const sel = document.createElement("select");
        sel.id = key; sel.name = key;
        for (const ch of spec.choices) {
          const opt = document.createElement("option");
          opt.value = ch; opt.textContent = ch;
          if (ch === spec.default) opt.selected = true;
          sel.appendChild(opt);
        }
        wrap.appendChild(sel);
      } else {
        const inp = document.createElement("input");
        inp.type = "number"; inp.id = key; inp.name = key;
        inp.min = spec.min; inp.max = spec.max;
        inp.step = Number.isInteger(spec.default) ? "1" : "0.1";
        inp.value = spec.default;
        wrap.appendChild(inp);
      }
      formFields.appendChild(wrap);
    }

    if (META.regression && META.classification) {
      document.getElementById("modelMeta").textContent =
        `Models: ${META.regression.selected_model} (R2=${META.regression.test_r2}, RMSE=${META.regression.test_rmse}) | ` +
        `${META.classification.selected_model} (Acc=${META.classification.test_accuracy}, Macro-F1=${META.classification.test_f1_macro})`;
    }

    function setFormValues(vals) {
      for (const [k, v] of Object.entries(vals)) {
        const el = document.getElementById(k);
        if (el) el.value = v;
      }
    }

    document.getElementById("atRiskPreset").onclick = () => {
      setFormValues({
        attendance_rate: 56, study_hours_per_week: 5, previous_gpa: 2.05,
        midterm_score: 48, assignment_completion_rate: 55, quiz_average: 50,
        lms_logins_per_week: 3, sleep_hours_per_night: 5.2, missed_deadlines: 5,
        tutoring_support: "No", internet_access: "Limited", extracurricular_load: "High"
      });
      runPredict();
    };

    document.getElementById("strongPreset").onclick = () => {
      setFormValues({
        attendance_rate: 94, study_hours_per_week: 20, previous_gpa: 3.65,
        midterm_score: 88, assignment_completion_rate: 96, quiz_average: 86,
        lms_logins_per_week: 14, sleep_hours_per_night: 7.5, missed_deadlines: 0,
        tutoring_support: "Yes", internet_access: "Reliable", extracurricular_load: "Low"
      });
      runPredict();
    };

    async function runPredict() {
      const payload = {};
      for (const key of Object.keys(SPECS)) {
        payload[key] = document.getElementById(key).value;
      }
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const data = await res.json();

      document.getElementById("scoreVal").textContent =
        `${data.predicted_final_score}% (${data.predicted_grade})`;
      const badge = document.getElementById("riskBadge");
      badge.textContent = `${data.risk_level} Risk`;
      badge.className = `badge badge-${data.risk_level}`;

      const colors = { Low: "var(--low)", Medium: "var(--med)", High: "var(--high)" };
      const probBars = document.getElementById("probBars");
      probBars.innerHTML = "";
      for (const label of ["Low", "Medium", "High"]) {
        const pct = Math.round((data.risk_probabilities[label] || 0) * 100);
        probBars.innerHTML += `
          <div class="bar-wrap">
            <div class="bar-head"><span>${label} Risk Probability</span><span>${pct}%</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${colors[label]}"></div></div>
          </div>`;
      }

      document.getElementById("factorsList").innerHTML =
        data.key_risk_factors.map(f => `<li>${f}</li>`).join("");
      document.getElementById("recsList").innerHTML =
        data.recommendations.map(r => `<li>${r}</li>`).join("");
    }

    document.getElementById("predictForm").onsubmit = (e) => {
      e.preventDefault();
      runPredict();
    };

    runPredict();
  </script>
</body>
</html>
"""


def serve_dashboard(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True) -> None:
    """Start the local HTTP dashboard server."""
    predictor = StudentRiskPredictor()
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8")) if Path(METADATA_PATH).exists() else {}
    rendered_html = (
        HTML_PAGE.replace("__FEATURE_SPECS__", json.dumps(FEATURE_SPECS))
        .replace("__MODEL_META__", json.dumps(metadata))
        .encode("utf-8")
    )

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(rendered_html)))
                self.end_headers()
                self.wfile.write(rendered_html)
            else:
                self.send_error(404, "Not Found")

        def do_POST(self):
            if self.path == "/api/predict":
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                payload = json.loads(body.decode("utf-8"))
                result = predictor.predict_one(payload)
                resp = json.dumps(result).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
            else:
                self.send_error(404, "Not Found")

        def log_message(self, format, *args):
            return

    url = f"http://{host}:{port}"
    print(f"Student Performance & Risk Dashboard running at {url} (Press Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    server = ThreadingHTTPServer((host, port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server...")
        server.server_close()


if __name__ == "__main__":
    serve_dashboard()
