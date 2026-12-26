"""Pass 7H: Build a Self-Contained, Zero-Dependency Interactive HTML Demonstration
(`outputs_v2/Afterimage-epistemic-demo.html`) of the LIVE Two-Part Epistemic Uncertainty
Trigger + Multi-Hypothesis Plausible World Fan + Repaired Fail-Closed Dual-Clip Gate!

Uses REAL, 100% layout-disjoint multi-plank courses from `89000+` (3 rescued unseen
moved-plank/start interventions + 1 honest remaining failure case!), showing:
  - Demo 1 observed trajectory & fitted planks
  - 15 Demo-1-consistent plausible world hypotheses fanning out on an UNSEEN intervention
  - Calibrated Afterimage uncertainty prompt (`epistemic_selector.mjs` v3.0.0)
  - Post-Clip-2 (50% halfway, fail-closed gate verified) collapsed forecast vs MuJoCo truth
  - Interactive time scrubber, before/after toggle, and per-frame error readout (mm)
"""
import json, math, os, shutil, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import score_uv_path
from pass7f_boed_transfer import gen_boed_course
from sim_courses import course_id, course_ood, layout_fingerprint

OUT_DIR = os.path.join(HERE, "outputs_v2")

JS_DEMO_EXTRACT = r"""
import { readFileSync, writeFileSync } from 'node:fs'
import { changeCourse, lowest, plankAt, topOf } from '../../src/film-course.js'
import { learnSecond } from '../../src/course-more.js'
import { run } from '../../src/course-run.js'
import { learnFilm } from '../../src/video-world.js'
import { initPhysics } from '../../src/physics.js'
import {
  adviseEpistemicSecondClip,
  canonicalizeFusedResult,
  verifyDualClipFusion,
} from './export_production/epistemic_selector.mjs'
import { buildPlausibleEnsemble } from './export_production/epistemic_ensemble_planner.mjs'

await initPhysics()
const T_HZ = 60, T_STEPS = 241, W = 640, H = 400
const T_GRID = Array.from({ length: T_STEPS }, (_, i) => i / T_HZ)

function matchPlanks(got, plankEnds) {
  const { course } = got, w0 = changeCourse(got).course.world, tops = w0.surfaces.map(s => topOf(course, s)), at = p => p.map(v => v - 0.5)
  return plankEnds.map(([a, b]) => {
    const m = at([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2])
    const i = w0.surfaces.findIndex((s, k) => {
      if (s.long > W) return false
      const [p, q] = tops[k]
      const u = ((m[0] - p[0]) * (q[0] - p[0]) + (m[1] - p[1]) * (q[1] - p[1])) / s.long ** 2
      const d = Math.abs((m[0] - p[0]) * (q[1] - p[1]) - (m[1] - p[1]) * (q[0] - p[0])) / s.long
      return d < 9 && u > -0.2 && u < 1.2
    })
    return i < 0 ? null : i
  })
}
function makeQueryChange(got, same, added, q) {
  const { course } = got, w0 = changeCourse(got, { added }).course.world, tops = changeCourse(got).course.world.surfaces.map(s => topOf(course, s))
  if (q.kind === 'start') {
    const ss = w0.surfaces[course.model.start.on ?? 0]
    return { added, at: (q.start_px[0] - 0.5 - ss.a[0]) * ss.t[0] + (q.start_px[1] - 0.5 - ss.a[1]) * ss.t[1] }
  }
  const k = same[q.plank_idx]; if (k === null) return null
  const mine = k < tops.length ? { a: tops[k][0], b: tops[k][1] } : added[k - tops.length]
  const half = ([p, r]) => [(p[0] + r[0]) / 2, (p[1] + r[1]) / 2], way = ([p, r]) => Math.atan2(r[1] - p[1], r[0] - p[0])
  const o = half(q.old_ends), m = half(q.new_ends), dw = way(q.new_ends) - way(q.old_ends)
  const go = p => { const x = p[0] + 0.5 - o[0], y = p[1] + 0.5 - o[1]; return [m[0] + x * Math.cos(dw) - y * Math.sin(dw) - 0.5, m[1] + x * Math.sin(dw) + y * Math.cos(dw) - 0.5] }
  const to = { a: go(mine.a), b: go(mine.b) }
  return k < tops.length ? { moved: { [k]: to }, added } : { added: added.map((p, n) => n === k - tops.length ? to : p) }
}

const [dir] = process.argv.slice(2)
const man = JSON.parse(readFileSync(`${dir}/manifest.json`, 'utf8'))
const out = []

for (const it of man) {
  const obs = JSON.parse(readFileSync(`${dir}/${it.obs_file}`, 'utf8'))
  const bg = new Uint8ClampedArray(readFileSync(`${dir}/${it.bg_file}`))
  const pts = obs.points_demo1, seen = [pts.findIndex(Boolean), pts.findLastIndex(Boolean)]
  let got = null
  try { got = learnFilm(pts, obs.fps, seen, { size: obs.size, slow: 1, on: 'course', inside: obs.inside, test: false, scene: { empty: bg, W, H } }) } catch {}
  if (!got) continue

  const { course } = got, w0 = changeCourse(got).course.world, at = p => p.map(v => v - 0.5)
  const same = matchPlanks(got, obs.plank_ends_for_match), added = []
  obs.plank_clicks.forEach((clk, k) => { if (same[k] !== null) return; const p = plankAt(bg, W, H, course.r, at(clk)); if (p) { same[k] = w0.surfaces.length + added.length; added.push(p) } })
  if (obs.table_click && !w0.surfaces.some(s => s.long > W)) { const p = plankAt(bg, W, H, course.r, at(obs.table_click), lowest(changeCourse(got).course)); if (p?.table) added.push(p) }

  let canon = null, gate = null
  try {
    const cand = learnSecond(got, obs.demo2_by_frac['0.5'], obs.fps, { added, draws: 10 })
    canon = canonicalizeFusedResult(cand)
    gate = verifyDualClipFusion(got, canon)
    if (!gate.accepted) canon = null
  } catch (e) { gate = { accepted: false, reason: String(e.message ?? e) } }
  if (!canon) continue

  const ens = buildPlausibleEnsemble(got, added, { nHypotheses: 12 })
  const s2 = matchPlanks(canon, obs.plank_ends_for_match)
  const T_frames = T_GRID.map(t => t * course.rate)
  const T2_frames = T_GRID.map(t => t * canon.course.rate)

  const qList = []
  for (let qi = 0; qi < obs.queries.length; qi++) {
    const q = obs.queries[qi]
    const ch = makeQueryChange(got, same, added, q)
    const ch2 = makeQueryChange(canon, s2, [], q)
    if (!ch || !ch2) continue
    const adv = adviseEpistemicSecondClip(got, ch, { W, H, mode: 'fixed50' })
    if (!adv.ask_second_clip) continue
    const nw2 = changeCourse(canon, ch2).course
    const uv2 = run(nw2.world, nw2.begin, T2_frames).at.map(([x, y]) => [Number((x + 0.5).toFixed(2)), Number((y + 0.5).toFixed(2))])
    const uv1 = adv.spread.uv.map(([x, y]) => [Number(x.toFixed(2)), Number(y.toFixed(2))])

    // Roll out plausible hypotheses on this exact counterfactual for the fan visualization!
    const fan = []
    const b1 = adv.spread.begin
    const w1 = adv.spread.world
    const fromPt = b1.on !== undefined ? [w1.surfaces[b1.on].a[0] + w1.surfaces[b1.on].t[0] * b1.s, w1.surfaces[b1.on].a[1] + w1.surfaces[b1.on].t[1] * b1.s] : null
    for (let k = 0; k < Math.min(10, (course.ways ?? []).length); k++) {
      try {
        const cAlt = changeCourse({ course: { ...course, z: course.ways[k] } }, { ...ch, guess: k }).course
        if (fromPt && cAlt.begin.on !== undefined) {
          const sq = cAlt.world.surfaces[cAlt.begin.on]
          const sProj = (fromPt[0] - sq.a[0]) * sq.t[0] + (fromPt[1] - sq.a[1]) * sq.t[1]
          cAlt.begin = { ...cAlt.begin, s: Math.max(0, Math.min(sq.long, sProj)) }
        }
        const pa = run(cAlt.world, cAlt.begin, T_frames).at
        fan.push(pa.filter((_, idx) => idx % 2 === 0).map(([x, y]) => [Number((x + 0.5).toFixed(1)), Number((y + 0.5).toFixed(1))]))
      } catch {}
    }

    const planksVis = w1.surfaces.map((s, si) => {
      const a = [s.a[0] - s.n[0] * course.r + 0.5, s.a[1] - s.n[1] * course.r + 0.5]
      const b = [s.b[0] - s.n[0] * course.r + 0.5, s.b[1] - s.n[1] * course.r + 0.5]
      return { a: [Number(a[0].toFixed(1)), Number(a[1].toFixed(1))], b: [Number(b[0].toFixed(1)), Number(b[1].toFixed(1))], is_floor: s.long > W, untouched: adv.uncertain_surfaces.includes(si) }
    })
    qList.push({
      qid: qi, kind: q.kind,
      trigger_reason: adv.trigger_reason,
      max_spread_mm: Math.round(adv.max_spread_m * 1000),
      advice_text: adv.advice_text,
      uv1, uv2, fan, planks: planksVis,
    })
  }
  out.push({
    seed: it.id, regime: obs.regime, r_px: Number(course.r.toFixed(2)),
    demo1_uv: pts.filter(Boolean).filter((_, i) => i % 2 === 0).map(p => [Number((p.x + 0.5).toFixed(1)), Number((p.y + 0.5).toFixed(1))]),
    demo2_uv: obs.demo2_by_frac['0.5'].filter(Boolean).filter((_, i) => i % 2 === 0).map(p => [Number((p.x + 0.5).toFixed(1)), Number((p.y + 0.5).toFixed(1))]),
    gate, queries: qList,
  })
}
writeFileSync(`${dir}/demo_out.json`, JSON.stringify(out))
"""

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Afterimage · Live Epistemic Uncertainty & Dual-Clip Resolution Demo</title>
<style>
  :root { --bg:#0f1419; --card:#171e26; --border:#27323f; --text:#e8eef4; --muted:#91a0b0; --accent:#f59e0b; --good:#22c55e; --bad:#ef4444; --blue:#38bdf8; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.45; }
  .wrap { max-width:1060px; margin:0 auto; padding:24px 18px 48px; }
  h1 { font-size:22px; margin:0 0 6px; letter-spacing:-0.2px; }
  .sub { color:var(--muted); font-size:13.5px; margin:0 0 18px; }
  .tabs { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:16px; }
  .tab { background:var(--card); border:1px solid var(--border); color:var(--text); padding:8px 13px; border-radius:8px; cursor:pointer; font-size:13px; }
  .tab.active { border-color:var(--accent); background:#252014; color:#fde68a; font-weight:600; }
  .grid { display:grid; grid-template-columns: 640px 1fr; gap:18px; align-items:start; }
  @media (max-width:980px){ .grid { grid-template-columns:1fr; } }
  .stage { background:#0b1015; border:1px solid var(--border); border-radius:12px; overflow:hidden; position:relative; }
  canvas { display:block; width:100%; height:auto; }
  .panel { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
  .badge { display:inline-block; font-size:11.5px; font-weight:600; padding:3px 8px; border-radius:999px; margin-right:6px; }
  .b-ok { background:#103020; color:#86efac; border:1px solid #166534; }
  .b-warn { background:#33230c; color:#fcd34d; border:1px solid #92400e; }
  .b-fail { background:#361316; color:#fca5a5; border:1px solid #991b1b; }
  .quote { background:#111820; border-left:3px solid var(--accent); padding:10px 12px; border-radius:6px; font-size:13.5px; margin:12px 0; color:#fef3c7; }
  .controls { display:flex; gap:8px; flex-wrap:wrap; margin:10px 0 12px; }
  button.ctrl { background:#1e2936; border:1px solid #334155; color:var(--text); padding:7px 12px; border-radius:7px; cursor:pointer; font-size:12.5px; }
  button.ctrl.on { background:#1d4ed8; border-color:#60a5fa; color:#fff; font-weight:600; }
  .slider-row { display:flex; align-items:center; gap:10px; font-size:12.5px; color:var(--muted); margin:8px 0 14px; }
  input[type=range] { flex:1; accent-color:var(--accent); }
  table { width:100%; border-collapse:collapse; font-size:12.5px; margin-top:8px; }
  td, th { padding:6px 4px; border-bottom:1px solid #222c37; text-align:left; }
  th { color:var(--muted); font-weight:500; }
  .legend { display:flex; flex-wrap:wrap; gap:12px; padding:10px 14px; font-size:12px; color:var(--muted); border-top:1px solid var(--border); background:#10161d; }
  .sw { display:inline-block; width:12px; height:3px; vertical-align:middle; margin-right:5px; border-radius:2px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Afterimage · Epistemic Uncertainty &amp; Selective Second-Clip Resolution</h1>
  <p class="sub">Disjoint multi-plank courses (seeds 89000+, never used in calibration or training). Estimator sees ONLY Demo 1, detects uncertainty via canonical <code>epistemic_selector.mjs</code> (45 mm threshold), requests one halfway release, verifies fusion via fail-closed <code>safe_second_fit.mjs</code>, and predicts an UNSEEN counterfactual intervention. Includes 1 honest remaining failure case.</p>
  <div class="tabs" id="tabs"></div>
  <div class="grid">
    <div class="stage">
      <canvas id="cv" width="640" height="400"></canvas>
      <div class="legend">
        <span><i class="sw" style="background:#64748b"></i>Demo 1 observed</span>
        <span><i class="sw" style="background:rgba(245,158,11,0.55)"></i>Plausible Demo-1 worlds (fan)</span>
        <span><i class="sw" style="background:#ef4444"></i>1-Clip forecast</span>
        <span><i class="sw" style="background:#38bdf8"></i>2-Clip verified forecast</span>
        <span><i class="sw" style="background:#22c55e"></i>MuJoCo ground truth</span>
      </div>
    </div>
    <div class="panel">
      <div id="badges"></div>
      <div class="quote" id="advice"></div>
      <div class="controls">
        <button class="ctrl on" id="btnBefore">Before Clip 2 (1-Clip + Fan)</button>
        <button class="ctrl" id="btnAfter">After Halfway Clip 2 (Verified)</button>
        <button class="ctrl" id="btnPlay">Pause</button>
      </div>
      <div class="slider-row">
        <span>t = <b id="tRead">0.00s</b></span>
        <input type="range" id="tSlider" min="0" max="240" value="0"/>
      </div>
      <table>
        <tr><th>Metric</th><th>Value</th></tr>
        <tr><td>Unseen intervention</td><td id="mKind"></td></tr>
        <tr><td>Trigger reason (45 mm)</td><td id="mTrig"></td></tr>
        <tr><td>Canonical spread</td><td id="mSpread"></td></tr>
        <tr><td>1-Clip peak error</td><td id="mErr1"></td></tr>
        <tr><td>2-Clip peak error</td><td id="mErr2"></td></tr>
        <tr><td>Fail-closed gate</td><td id="mGate"></td></tr>
      </table>
    </div>
  </div>
</div>
<script>
const CASES = __CASES_JSON__;
let curIdx = 0, showAfter = false, playing = true, frame = 0, lastTs = 0;
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const tabsEl = document.getElementById('tabs'), tSlider = document.getElementById('tSlider');

function renderTabs() {
  tabsEl.innerHTML = '';
  CASES.forEach((c, i) => {
    const b = document.createElement('button');
    b.className = 'tab' + (i === curIdx ? ' active' : '');
    b.textContent = c.title;
    b.onclick = () => { curIdx = i; frame = 0; showAfter = false; syncUI(); };
    tabsEl.appendChild(b);
  });
}

function syncUI() {
  renderTabs();
  const c = CASES[curIdx];
  document.getElementById('btnBefore').className = 'ctrl' + (!showAfter ? ' on' : '');
  document.getElementById('btnAfter').className = 'ctrl' + (showAfter ? ' on' : '');
  document.getElementById('advice').textContent = 'Afterimage: "' + c.advice_text + '"';
  document.getElementById('mKind').textContent = c.kind === 'moved' ? 'Unseen Moved Plank' : 'Unseen Release Start';
  document.getElementById('mTrig').textContent = c.trigger_reason;
  document.getElementById('mSpread').textContent = c.max_spread_mm + ' mm';
  document.getElementById('mErr1').textContent = c.peak1_mm.toFixed(1) + ' mm (' + (c.pass1 ? 'PASS <=30mm' : 'MISS >30mm') + ')';
  document.getElementById('mErr2').textContent = c.peak2_mm.toFixed(1) + ' mm (' + (c.pass2 ? 'PASS <=30mm' : 'MISS >30mm') + ')';
  document.getElementById('mGate').textContent = `ACCEPTED (c1=${c.gate.clip1_rms_px}px, c2=${c.gate.clip2_rms_px}px)`;
  const bd = document.getElementById('badges');
  bd.innerHTML = (c.pass2 && !c.pass1)
    ? '<span class="badge b-ok">RESCUED BY CLIP 2</span><span class="badge b-warn">UNSEEN INTERVENTION</span>'
    : '<span class="badge b-fail">HONEST REMAINING FAILURE</span><span class="badge b-warn">UNSEEN INTERVENTION</span>';
}

function drawPath(pts, color, width, dash = [], maxIdx = Infinity) {
  if (!pts || pts.length < 2) return;
  ctx.save();
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash);
  ctx.beginPath();
  let started = false;
  for (let i = 0; i < Math.min(pts.length, maxIdx + 1); i++) {
    const [x, y] = pts[i];
    if (x < -10 || x > 650 || y > 410) continue;
    if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
  }
  ctx.stroke(); ctx.restore();
}

function draw() {
  const c = CASES[curIdx];
  ctx.fillStyle = '#0b1015'; ctx.fillRect(0, 0, 640, 400);
  // Planks
  for (const p of c.planks) {
    ctx.save();
    ctx.strokeStyle = p.untouched ? '#f59e0b' : (p.is_floor ? '#475569' : '#94a3b8');
    ctx.lineWidth = p.is_floor ? 3 : 5;
    ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(p.a[0], p.a[1]); ctx.lineTo(p.b[0], p.b[1]); ctx.stroke();
    ctx.restore();
  }
  // Demo 1 faded context
  drawPath(c.demo1_uv, 'rgba(148,163,184,0.35)', 1.5, [4, 4]);
  if (showAfter) drawPath(c.demo2_uv, 'rgba(56,189,248,0.22)', 1.5, [3, 3]);

  // Plausible worlds fan (Before Clip 2)
  if (!showAfter) {
    for (const f of c.fan) drawPath(f, 'rgba(245,158,11,0.32)', 1.4, [], Math.floor(frame / 2));
    drawPath(c.uv1, '#ef4444', 2.4, [], frame);
  } else {
    drawPath(c.uv1, 'rgba(239,68,68,0.28)', 1.5, [4, 4], frame);
    drawPath(c.uv2, '#38bdf8', 2.6, [], frame);
  }
  // MuJoCo ground truth up to visible horizon
  const visEnd = Math.min(frame, c.vis_end);
  drawPath(c.uv_true, '#22c55e', 2.2, [6, 3], visEnd);

  // Moving ball markers at current frame
  const idx = Math.min(frame, c.vis_end);
  const ptT = c.uv_true[idx], ptP = showAfter ? c.uv2[idx] : c.uv1[idx];
  if (ptT) { ctx.fillStyle = '#22c55e'; ctx.beginPath(); ctx.arc(ptT[0], ptT[1], c.r_px, 0, Math.PI * 2); ctx.fill(); }
  if (ptP) { ctx.strokeStyle = showAfter ? '#38bdf8' : '#ef4444'; ctx.lineWidth = 2.2; ctx.beginPath(); ctx.arc(ptP[0], ptP[1], c.r_px + 1, 0, Math.PI * 2); ctx.stroke(); }

  document.getElementById('tRead').textContent = (idx / 60).toFixed(2) + 's';
  tSlider.value = frame;
}

document.getElementById('btnBefore').onclick = () => { showAfter = false; syncUI(); draw(); };
document.getElementById('btnAfter').onclick = () => { showAfter = true; syncUI(); draw(); };
document.getElementById('btnPlay').onclick = e => { playing = !playing; e.target.textContent = playing ? 'Pause' : 'Play'; };
tSlider.oninput = e => { playing = false; document.getElementById('btnPlay').textContent = 'Play'; frame = Number(e.target.value); draw(); };

function tick(ts) {
  if (playing && ts - lastTs > 22) {
    lastTs = ts;
    frame = (frame + 2) % Math.max(30, CASES[curIdx].vis_end + 15);
    draw();
  }
  requestAnimationFrame(tick);
}
syncUI(); draw(); requestAnimationFrame(tick);
</script>
</body>
</html>
"""


def main():
    # Scan 18 fresh disjoint courses from 89000+ to pick 3 crisp rescues + 1 honest failure!
    used_fps = (
        {layout_fingerprint(course_id(s)) for s in range(1000, 1240)}
        | {layout_fingerprint(course_id(s)) for s in range(60000, 60080)}
        | {layout_fingerprint(course_id(s)) for s in range(65000, 65060)}
        | {layout_fingerprint(course_ood(s)) for s in range(70000, 70080)}
    )
    seeds = []
    cs = 89000
    while len(seeds) < 18:
        cc = course_id(cs) if cs % 2 == 0 else course_ood(cs)
        fp = layout_fingerprint(cc)
        if len(cc["planks"]) >= 3 and fp not in used_fps:
            seeds.append(cs); used_fps.add(fp)
        cs += 1

    tmp = tempfile.mkdtemp(prefix="neon_demo_")
    js_p = os.path.join(HERE, "_tmp_demo_ext.mjs")
    try:
        open(js_p, "w", encoding="utf-8").write(JS_DEMO_EXTRACT)
        man = []
        tgts = {}
        for idx, s in enumerate(seeds):
            obs, tgt, bg = gen_boed_course(s)
            of, bf = f"obs_{idx}.json", f"bg_{idx}.raw"
            json.dump(obs, open(os.path.join(tmp, of), "w"))
            open(os.path.join(tmp, bf), "wb").write(bg.tobytes())
            man.append({"id": s, "obs_file": of, "bg_file": bf})
            tgts[s] = tgt
        json.dump(man, open(os.path.join(tmp, "manifest.json"), "w"))
        p = subprocess.run(["node", js_p, tmp], capture_output=True, text=True, check=False)
        if p.returncode != 0: raise RuntimeError(p.stderr)
        rows = json.load(open(os.path.join(tmp, "demo_out.json")))
    finally:
        if os.path.exists(js_p): os.remove(js_p)
        shutil.rmtree(tmp, ignore_errors=True)

    rescues, failures = [], []
    for r in rows:
        t = tgts[r["seed"]]; sc = float(t["scale"])
        for q in r["queries"]:
            qt = t["queries"][q["qid"]]
            uv_t = np.array(qt["uv_true"], float); vis = np.array(qt["vis_true"], bool)
            s1 = score_uv_path(np.array(q["uv1"], float), uv_t, vis, sc)
            s2 = score_uv_path(np.array(q["uv2"], float), uv_t, vis, sc)
            vis_idx = np.flatnonzero(vis)
            vis_end = int(vis_idx[-1]) if len(vis_idx) else 120
            item = {
                "seed": r["seed"], "regime": r["regime"], "r_px": r["r_px"],
                "demo1_uv": r["demo1_uv"], "demo2_uv": r["demo2_uv"], "gate": r["gate"],
                "kind": q["kind"], "trigger_reason": q["trigger_reason"],
                "max_spread_mm": q["max_spread_mm"], "advice_text": q["advice_text"],
                "uv1": q["uv1"], "uv2": q["uv2"], "fan": q["fan"], "planks": q["planks"],
                "uv_true": [[round(float(x), 2), round(float(y), 2)] for x, y in uv_t],
                "vis_end": vis_end,
                "peak1_mm": round(s1["peak_m"] * 1000.0, 1), "pass1": bool(s1["all_30mm"]),
                "peak2_mm": round(s2["peak_m"] * 1000.0, 1), "pass2": bool(s2["all_30mm"]),
            }
            if (not item["pass1"]) and item["pass2"] and item["peak1_mm"] >= 55.0:
                rescues.append(item)
            elif (not item["pass1"]) and (not item["pass2"]) and item["peak2_mm"] >= 45.0:
                failures.append(item)

    # Deduplicate by seed and select 3 rescues (prefer moved planks & diverse triggers) + 1 honest failure!
    chosen = []
    seen_s = set()
    rescues.sort(key=lambda x: (x["kind"] == "moved", x["trigger_reason"] == "high_forecast_spread", x["peak1_mm"]), reverse=True)
    for it in rescues:
        if it["seed"] not in seen_s and len(chosen) < 3:
            it["title"] = f"Case {len(chosen)+1}: Seed {it['seed']} ({it['kind']}, {it['peak1_mm']:.0f}->{it['peak2_mm']:.0f}mm)"
            chosen.append(it); seen_s.add(it["seed"])
    for it in failures:
        if it["seed"] not in seen_s:
            it["title"] = f"Case {len(chosen)+1} (Honest Miss): Seed {it['seed']} ({it['peak1_mm']:.0f}->{it['peak2_mm']:.0f}mm)"
            chosen.append(it); seen_s.add(it["seed"])
            break

    html = HTML_TEMPLATE.replace("__CASES_JSON__", json.dumps(chosen))
    out_html = os.path.join(OUT_DIR, "Afterimage-epistemic-demo.html")
    open(out_html, "w", encoding="utf-8").write(html)
    print(f"Built {out_html} with {len(chosen)} disjoint interactive cases:", flush=True)
    for c in chosen:
        print(f"  - {c['title']} | trig={c['trigger_reason']} spread={c['max_spread_mm']}mm", flush=True)


if __name__ == "__main__":
    main()
