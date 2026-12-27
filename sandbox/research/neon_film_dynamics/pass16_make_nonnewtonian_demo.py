"""Pass 16C: Generate standalone interactive HTML5 Canvas Research Demo
(`outputs_v2/Afterimage-nonnewtonian-decoded-demo.html`) from `outputs_v2/pass16_demo_bundle.json`.
Clearly labeled as a research visualization (separate from shipping upload UI), showcasing ALL 5
physics families on real decoded 1280x800 frontal H.264 MP4s with ALL 4 counterfactual queries each.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs_v2")

HTML_TMPL = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Afterimage Research Demo — Real Decoded H.264 Non-Newtonian Physics & Browser-JS M1+Drag</title>
<style>
  :root {
    --bg: #0b1020; --panel: #121a30; --panel2: #182342; --border: #273459;
    --text: #e6ecff; --muted: #9aa7cc; --ok: #10b981; --bad: #ef4444;
    --js: #38bdf8; --or: #f59e0b; --ship: #94a3b8; --gt: #22c55e;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 16px 20px 28px; }
  .banner { background: #1e293b; border: 1px solid #334155; border-left: 4px solid #38bdf8; border-radius: 8px; padding: 10px 14px; font-size: 12.5px; color: #cbd5e1; margin-bottom: 14px; }
  .banner strong { color: #f8fafc; }
  h1 { margin: 0 0 4px; font-size: 20px; font-weight: 700; }
  .sub { margin: 0 0 12px; font-size: 13px; color: var(--muted); }
  .tabs { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
  .tabs button {
    background: var(--panel); color: var(--text); border: 1px solid var(--border);
    padding: 7px 12px; border-radius: 7px; font-size: 12.5px; font-weight: 600; cursor: pointer;
  }
  .tabs button.active { background: #1d4ed8; border-color: #60a5fa; color: #fff; }
  .grid { display: grid; grid-template-columns: 656px 1fr; gap: 16px; align-items: start; }
  @media (max-width: 1020px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
  canvas { width: 640px; height: 400px; max-width: 100%; border-radius: 7px; display: block; background: #020617; border: 1px solid #1e293b; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 10px; font-size: 12.5px; }
  .controls button { background: var(--panel2); color: var(--text); border: 1px solid var(--border); padding: 5px 10px; border-radius: 6px; cursor: pointer; font-weight: 600; }
  .controls input[type=range] { flex: 1; min-width: 140px; accent-color: #38bdf8; }
  .toggles { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 8px; font-size: 12px; color: var(--muted); }
  .toggles label { display: inline-flex; align-items: center; gap: 5px; cursor: pointer; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 6px; }
  th, td { text-align: left; padding: 6px 7px; border-bottom: 1px solid #1e293b; }
  th { color: var(--muted); font-weight: 600; font-size: 11.5px; }
  .pill { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 700; }
  .pill.ok { background: rgba(16,185,129,0.18); color: #34d399; border: 1px solid rgba(16,185,129,0.45); }
  .pill.bad { background: rgba(239,68,68,0.16); color: #f87171; border: 1px solid rgba(239,68,68,0.4); }
  .kv { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 8px; font-size: 12px; }
  .kv div { background: var(--panel2); border-radius: 6px; padding: 6px 8px; }
  .kv span { display: block; color: var(--muted); font-size: 11px; }
  .kv strong { font-size: 13px; }
  .note { font-size: 11.5px; color: var(--muted); margin-top: 10px; line-height: 1.45; }
</style>
</head>
<body>
<div class="wrap">
  <div class="banner">
    <strong>Research Visualization (Synthetic Decoded 1280×800 H.264 Video — Distinct from Shipping Upload UI):</strong>
    Every trajectory below comes directly from our unified Pass 16 unwarped-frontal benchmark (40 real H.264 MP4s decoded through FFmpeg + shipping <code>watch()</code>, zero GT tracks/geometry, zero neural training). All 4 counterfactual queries per course are shown transparently, including misses. Metric: <strong>within 30 mm while visible, up to 4 s</strong>.
  </div>
  <h1>Afterimage · Real Decoded H.264 Non-Newtonian Physics &amp; Pure-JS Browser M1+Drag</h1>
  <p class="sub" id="summaryLine"></p>

  <div class="tabs" id="lawTabs"></div>
  <div class="tabs" id="queryTabs"></div>

  <div class="grid">
    <div class="card">
      <canvas id="cv" width="640" height="400"></canvas>
      <div class="controls">
        <button id="playBtn">Pause</button>
        <input id="timeSlider" type="range" min="0" max="120" value="0" />
        <span id="timeLabel" style="min-width:56px;text-align:right;font-variant-numeric:tabular-nums;">0.00 s</span>
      </div>
      <div class="toggles" id="layerToggles">
        <label><input type="checkbox" id="chkGt" checked /> <span class="dot" style="background:var(--gt)"></span> Ground Truth</label>
        <label><input type="checkbox" id="chkShip" checked /> <span class="dot" style="background:var(--ship)"></span> Shipping learnFilm</label>
        <label><input type="checkbox" id="chkJs" checked /> <span class="dot" style="background:var(--js)"></span> Pure-JS M1+Drag</label>
        <label><input type="checkbox" id="chkOr" checked /> <span class="dot" style="background:var(--or)"></span> Stage-B Oracle</label>
        <label><input type="checkbox" id="chkSnap" checked /> Phase-0 Snapped Planks</label>
        <label><input type="checkbox" id="chkDemo1" /> Demo-1 Decoded Track</label>
      </div>
    </div>

    <div class="card">
      <h3 style="margin:0 0 6px;font-size:15px;" id="caseTitle"></h3>
      <div id="lawDesc" style="font-size:12.5px;color:var(--muted);margin-bottom:8px;"></div>
      <table>
        <thead>
          <tr><th>Method (Same Decoded H.264 Clips)</th><th>Peak Error</th><th>Verdict (≤30 mm)</th></tr>
        </thead>
        <tbody id="metricsBody"></tbody>
      </table>
      <div class="kv" id="jsParams"></div>
      <div class="note" id="honestNote"></div>
    </div>
  </div>
</div>

<script>
const BUNDLE = __BUNDLE_JSON__;
const LAW_LABELS = {
  L0_constant: ['L0 Constant (Control)', 'Standard Newtonian constant restitution (negative control — verifying zero false drag).'],
  L1_softening: ['L1 Viscoelastic Softening', 'Restitution decays sharply with impact speed (e_eff = e * exp(-0.55*|vn|)) + compliant slip.'],
  L5_hardening: ['L5 Rate Hardening', 'Opposite-slope law: restitution increases with impact speed + high tangential bite.'],
  L2_threshold_spin: ['L2 Threshold + Spin (Unseen)', 'Sharp nonlinear dead-bounce-to-lively threshold at 1.05 m/s + spin-coupled tangential kick.'],
  L4_air_drag: ['L4 Free-Flight Air Drag', 'Strong quadratic aerodynamic drag F_drag = -0.35*|v|*v between contacts (separate from contact callbacks).'],
};

let curCaseIdx = 0, curQIdx = 0, frameIdx = 0, playing = true, lastTs = 0;
const imgCache = new Map();
const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');

const ov = BUNDLE.summary.overall_all_5_families.methods;
const nn = BUNDLE.summary.non_newtonian_only_4_families;
document.getElementById('summaryLine').textContent =
  `Full Benchmark (40 decoded H.264 MP4s, N=80): Shipping ${(100*ov.Shipping_learnFilm_Strict_2Film.pass30).toFixed(1)}% (${ov.Shipping_learnFilm_Strict_2Film.median_peak_mm}mm) · ` +
  `Pure-JS M1+Drag ${(100*ov.P16_BrowserJS_M1_Drag.pass30).toFixed(1)}% (${ov.P16_BrowserJS_M1_Drag.median_peak_mm}mm, median ${BUNDLE.summary.latency_ms.BrowserJS_M1_Drag_median_ms}ms!) · ` +
  `Stage-B Oracle ${(100*ov.P16_PyTorch_Oracle.pass30).toFixed(1)}% (${ov.P16_PyTorch_Oracle.median_peak_mm}mm) · ` +
  `Non-Newt Headroom ${nn.headroom_Oracle_vs_PyTorch_M1_pp >= 0 ? '+' : ''}${nn.headroom_Oracle_vs_PyTorch_M1_pp.toFixed(1)} pp`;

function getImg(c) {
  if (!imgCache.has(c.law)) {
    const im = new Image();
    im.src = c.bg_data_uri;
    imgCache.set(c.law, im);
  }
  return imgCache.get(c.law);
}

function renderTabs() {
  const lt = document.getElementById('lawTabs');
  lt.innerHTML = '';
  BUNDLE.cases.forEach((c, idx) => {
    const b = document.createElement('button');
    b.textContent = `${LAW_LABELS[c.law][0]} (s${c.seed})`;
    if (idx === curCaseIdx) b.classList.add('active');
    b.onclick = () => { curCaseIdx = idx; curQIdx = 0; frameIdx = 0; renderTabs(); renderInfo(); draw(); };
    lt.appendChild(b);
  });

  const qt = document.getElementById('queryTabs');
  qt.innerHTML = '';
  const cs = BUNDLE.cases[curCaseIdx];
  cs.queries.forEach((q, idx) => {
    const b = document.createElement('button');
    const okOr = q.metrics.P16_PyTorch_Oracle.pass30 ? '✓' : '×';
    b.textContent = `Q${idx + 1}: ${q.label} [${okOr}]`;
    if (idx === curQIdx) b.classList.add('active');
    b.onclick = () => { curQIdx = idx; frameIdx = 0; renderTabs(); renderInfo(); draw(); };
    qt.appendChild(b);
  });
}

function renderInfo() {
  const cs = BUNDLE.cases[curCaseIdx];
  const q = cs.queries[curQIdx];
  const maxF = Math.max(1, (q.uv_true ? q.uv_true.length : 1) - 1);
  const sl = document.getElementById('timeSlider');
  sl.max = String(maxF);
  if (frameIdx > maxF) frameIdx = 0;
  sl.value = String(frameIdx);

  document.getElementById('caseTitle').textContent = `${LAW_LABELS[cs.law][0]} · Seed ${cs.seed} · ${q.label}`;
  document.getElementById('lawDesc').textContent = LAW_LABELS[cs.law][1];

  const rows = [
    ['Shipping learnFilm + Verifier v3.2', q.metrics.Shipping_learnFilm_Strict_2Film, '#94a3b8'],
    ['Pure-JS Browser M1 + Drag (v1.1)', q.metrics.P16_BrowserJS_M1_Drag, '#38bdf8'],
    ['PyTorch Pass-13/16 M1', q.metrics.P16_PyTorch_M1, '#818cf8'],
    ['Stage-B Oracle (Decoded H.264)', q.metrics.P16_PyTorch_Oracle, '#f59e0b'],
  ];
  const tb = document.getElementById('metricsBody');
  tb.innerHTML = rows.map(([name, m, col]) => {
    const pk = m.peak_mm !== null ? `${m.peak_mm.toFixed(1)} mm` : 'N/A';
    const cls = m.pass30 ? 'ok' : 'bad';
    const lbl = m.pass30 ? 'PASS ≤30mm' : 'MISS >30mm';
    return `<tr><td><span class="dot" style="background:${col};margin-right:6px;"></span>${name}</td><td><strong>${pk}</strong></td><td><span class="pill ${cls}">${lbl}</span></td></tr>`;
  }).join('');

  const jf = cs.js_fit;
  const dur = q.metrics.P16_PyTorch_Oracle.scored_duration_s;
  document.getElementById('jsParams').innerHTML = jf ? `
    <div><span>Pure-JS Fit Latency (V8)</span><strong>${jf.fitMs.toFixed(1)} ms (${jf.nEvals} evals)</strong></div>
    <div><span>Scored Visible Duration</span><strong>${dur.toFixed(2)} s (up to 4 s)</strong></div>
    <div><span>Fitted Free-Flight c_drag</span><strong>${jf.params.cDrag.toFixed(3)} m⁻¹</strong></div>
    <div><span>Fitted Contact (α_vn, β_slip)</span><strong>(${jf.params.alphaVn.toFixed(2)}, ${jf.params.betaSlip.toFixed(2)})</strong></div>
  ` : '';

  document.getElementById('honestNote').textContent =
    `All trajectories are scored in true 3D meters on y=0 over the visible window (${dur.toFixed(2)} s). ` +
    `Scale (${cs.scale_px_per_m} px/m) comes strictly from a 60×40 cm reference card width without warping the frontal frame.`;
}

function drawPoly(pts, color, dashed, width, curF) {
  if (!pts || pts.length < 2) return;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  if (dashed) ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
  ctx.stroke();
  const idx = Math.min(curF, pts.length - 1);
  ctx.setLineDash([]);
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(pts[idx][0], pts[idx][1], 5.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = '#020617';
  ctx.lineWidth = 1.4;
  ctx.stroke();
  ctx.restore();
}

function draw() {
  const cs = BUNDLE.cases[curCaseIdx];
  const q = cs.queries[curQIdx];
  ctx.clearRect(0, 0, 640, 400);
  const im = getImg(cs);
  if (im.complete) ctx.drawImage(im, 0, 0, 640, 400);

  if (document.getElementById('chkSnap').checked && cs.snapped_surfs) {
    ctx.save();
    // Raw visual plankAt centerlines (faint red dashed) vs Phase-0 snapped centerlines (bright cyan)
    if (cs.raw_surfs) {
      ctx.strokeStyle = 'rgba(248, 113, 113, 0.55)';
      ctx.lineWidth = 1.5; ctx.setLineDash([3, 3]);
      for (const s of cs.raw_surfs.slice(0, -1)) {
        ctx.beginPath(); ctx.moveTo(s.a[0], s.a[1]); ctx.lineTo(s.b[0], s.b[1]); ctx.stroke();
      }
    }
    ctx.setLineDash([]); ctx.strokeStyle = 'rgba(56, 189, 248, 0.75)'; ctx.lineWidth = 2.0;
    for (const s of cs.snapped_surfs.slice(0, -1)) {
      ctx.beginPath(); ctx.moveTo(s.a[0], s.a[1]); ctx.lineTo(s.b[0], s.b[1]); ctx.stroke();
    }
    ctx.restore();
  }

  if (q.moved_ends) {
    ctx.save();
    ctx.strokeStyle = '#facc15'; ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(q.moved_ends.new[0][0], q.moved_ends.new[0][1]);
    ctx.lineTo(q.moved_ends.new[1][0], q.moved_ends.new[1][1]);
    ctx.stroke();
    ctx.restore();
  }

  if (document.getElementById('chkDemo1').checked && cs.demo1_track_uv) {
    ctx.save(); ctx.fillStyle = 'rgba(255,255,255,0.45)';
    for (const p of cs.demo1_track_uv) { ctx.beginPath(); ctx.arc(p[0], p[1], 2.0, 0, Math.PI * 2); ctx.fill(); }
    ctx.restore();
  }

  if (document.getElementById('chkShip').checked) drawPoly(q.uv_shipping, '#94a3b8', true, 2.0, frameIdx);
  if (document.getElementById('chkJs').checked) drawPoly(q.uv_browser_js, '#38bdf8', false, 2.4, frameIdx);
  if (document.getElementById('chkOr').checked) drawPoly(q.uv_oracle, '#f59e0b', false, 2.4, frameIdx);
  if (document.getElementById('chkGt').checked) drawPoly(q.uv_true, '#22c55e', false, 2.8, frameIdx);

  document.getElementById('timeLabel').textContent = `${((frameIdx * 2) / 60).toFixed(2)} s`;
  document.getElementById('timeSlider').value = String(frameIdx);
}

document.getElementById('playBtn').onclick = () => {
  playing = !playing;
  document.getElementById('playBtn').textContent = playing ? 'Pause' : 'Play';
};
document.getElementById('timeSlider').oninput = (e) => {
  playing = false;
  document.getElementById('playBtn').textContent = 'Play';
  frameIdx = Number(e.target.value);
  draw();
};
document.querySelectorAll('#layerToggles input').forEach(el => { el.onchange = () => draw(); });

function tick(ts) {
  if (playing && ts - lastTs > 55) {
    lastTs = ts;
    const q = BUNDLE.cases[curCaseIdx].queries[curQIdx];
    const maxF = Math.max(1, (q.uv_true ? q.uv_true.length : 1) - 1);
    frameIdx = (frameIdx + 1) % (maxF + 1);
    draw();
  }
  requestAnimationFrame(tick);
}

renderTabs();
renderInfo();
draw();
requestAnimationFrame(tick);
</script>
</body>
</html>
"""


def main():
    bundle = json.load(open(os.path.join(OUT, "pass16_demo_bundle.json"), encoding="utf-8"))
    html = HTML_TMPL.replace("__BUNDLE_JSON__", json.dumps(bundle))
    out_path = os.path.join(OUT, "Afterimage-nonnewtonian-decoded-demo.html")
    open(out_path, "w", encoding="utf-8").write(html)
    print(f"Wrote {out_path} ({len(html) // 1024} KB, {len(bundle['cases'])} physics-family cases)", flush=True)


if __name__ == "__main__":
    main()
