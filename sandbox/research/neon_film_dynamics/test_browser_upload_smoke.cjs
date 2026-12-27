// Pass 18 (Workstream 1): Real Browser Local-Clip Upload Integration Smoke Test (Headless Chromium).
// Tests uploading an actual local rendered 30 fps video clip via <input type="file"> into Chromium,
// importing our browser-loadable ES modules (`contact_geometry_snapper.mjs` v1.1.0 +
// `nonnewtonian_m1_fitter.mjs` v2.0.0), decoding frames natively via <video>+<canvas> (ZERO FFmpeg
// in the browser!), tracking in pure browser JS with physical `timestampsSec`, snapping contacts,
// fitting physics, and predicting a counterfactual — measuring EVERY stage separately!
const http = require('node:http')
const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const { execFileSync } = require('node:child_process')
const { chromium } = require('../../node_modules/playwright')

const HERE = __dirname
const OUT_JSON = path.join(HERE, 'outputs_v2', 'pass18_browser_upload_smoke.json')

function renderSynthetic30fpsClip(tmpDir) {
  // Generate a 30 fps 640x400 rendered clip (exact ballistic roll + bounce off Plank 1) using FFmpeg
  // strictly as an offline test-fixture generator (Chromium decodes the uploaded file with ZERO FFmpeg!).
  const pyCode = `
import math, os, subprocess, sys
import numpy as np
out_webm, out_mp4 = sys.argv[1], sys.argv[2]
W, H, fps = 640, 400, 30
px_m = 500.0
r_px = 0.016 * px_m
g_px = 9.81 * px_m / (fps * fps)
# Plank 0: (75, 75) -> (240, 115), Plank 1: (210, 210) -> (440, 225)
a0, b0 = np.array([75.0, 75.0]), np.array([240.0, 115.0])
t0 = (b0 - a0) / np.linalg.norm(b0 - a0)
n0 = np.array([t0[1], -t0[0]])
if n0[1] > 0: n0 = -n0
L0 = float(np.linalg.norm(b0 - a0))
a1, b1 = np.array([210.0, 210.0]), np.array([440.0, 225.0])

# Simulate 1.8 s at 30 fps (hold 0.20s = 6 frames, then roll + fall + bounce!)
hold_f = 6
n_f = int(1.8 * fps)
turn = 0.4
drag0 = 0.02
a_roll = (g_px * t0[1] - drag0 * g_px * (-n0[1])) / (1.0 + turn)
s, v = 20.0, 0.0
on0 = True
pos = []
x, y, vx, vy = 0.0, 0.0, 0.0, 0.0
for f in range(n_f):
    if f < hold_f:
        p = a0 + s * t0 + r_px * n0
        pos.append((float(p[0]), float(p[1])))
        continue
    if on0:
        s += v + 0.5 * a_roll
        v += a_roll
        if s >= L0:
            on0 = False
            p = a0 + L0 * t0 + r_px * n0
            x, y = float(p[0]), float(p[1])
            vx, vy = float(v * t0[0]), float(v * t0[1])
        else:
            p = a0 + s * t0 + r_px * n0
            pos.append((float(p[0]), float(p[1])))
            continue
    xn, yn = x + vx, y + vy + 0.5 * g_px
    vyn = vy + g_px
    # Simple check against Plank 1 top
    if 210 <= xn <= 440:
        y_top = 210.0 + (xn - 210.0) / 230.0 * 15.0 - r_px
        if y <= y_top + 4 and yn >= y_top and vyn > 0:
            yn = y_top
            vyn = -0.60 * vyn
    x, y, vy = xn, yn, vyn
    pos.append((x, y))

bg = np.full((H, W, 3), (218, 210, 198), dtype=np.uint8)
# Paint two dark brown planks cleanly
for (ax, ay), (bx, by) in [(a0, b0), (a1, b1)]:
    for u in np.linspace(0, 1, 300):
        px, py = int(ax + u*(bx-ax)), int(ay + u*(by-ay))
        bg[max(0,py):min(H,py+10), max(0,px-2):min(W,px+3)] = (95, 70, 50)

def encode(path, vcodec, extra):
    cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(fps), '-i', '-', '-c:v', vcodec] + extra + [path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    yy, xx = np.mgrid[0:H, 0:W]
    for cx, cy in pos:
        fr = bg.copy()
        if -20 <= cx <= W + 20 and -20 <= cy <= H + 20:
            m = (xx - cx)**2 + (yy - cy)**2 <= r_px**2
            fr[m] = (220, 35, 35)
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    assert p.wait() == 0, f'ffmpeg {vcodec} failed'

encode(out_webm, 'libvpx', ['-b:v', '1M', '-pix_fmt', 'yuv420p'])
encode(out_mp4, 'libx264', ['-preset', 'veryfast', '-crf', '22', '-pix_fmt', 'yuv420p'])
`
  const webmPath = path.join(tmpDir, 'smoke_30fps.webm')
  const mp4Path = path.join(tmpDir, 'smoke_30fps.mp4')
  const pyBin = process.env.AFTERIMAGE_PYTHON || 'python'
  execFileSync(pyBin, ['-c', pyCode, webmPath, mp4Path], { stdio: 'inherit' })
  return { webmPath, mp4Path }
}

const TEST_HTML = `<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Afterimage Browser Upload Smoke</title></head>
<body>
<input type="file" id="clipInput" />
<video id="vid" muted playsinline preload="auto"></video>
<canvas id="cv" width="640" height="400"></canvas>
<pre id="status">ready</pre>
<script type="module">
window.__runBrowserUploadSmoke = async () => {
  const tAll0 = performance.now()
  const tImp0 = performance.now()
  const snapper = await import('/export_production/contact_geometry_snapper.mjs')
  const fitter = await import('/export_production/nonnewtonian_m1_fitter.mjs')
  const importMs = performance.now() - tImp0

  const input = document.getElementById('clipInput')
  const file = input.files && input.files[0]
  if (!file) throw new Error('No file uploaded to #clipInput')
  const vid = document.getElementById('vid')
  const cv = document.getElementById('cv')
  const ctx = cv.getContext('2d', { willReadFrequently: true })

  // Stage 2: Native browser <video> decode (ZERO FFmpeg!)
  const tDec0 = performance.now()
  const objUrl = URL.createObjectURL(file)
  vid.src = objUrl
  await new Promise((res, rej) => {
    vid.onloadedmetadata = res
    vid.onerror = () => rej(new Error('Browser failed to decode video: ' + (vid.error?.message || vid.error?.code)))
  })
  const dur = vid.duration
  const fpsSrc = 30
  const nFrames = Math.min(60, Math.floor(dur * fpsSrc))
  const frames = []
  const timestampsSec = []
  for (let i = 0; i < nFrames; i++) {
    const tTarget = Math.min(dur - 0.005, i / fpsSrc)
    await new Promise((res) => {
      const done = () => { vid.removeEventListener('seeked', done); res() }
      vid.addEventListener('seeked', done)
      vid.currentTime = tTarget
    })
    ctx.drawImage(vid, 0, 0, 640, 400)
    frames.push(new Uint8ClampedArray(ctx.getImageData(0, 0, 640, 400).data))
    timestampsSec.push(Number(vid.currentTime.toFixed(5)))
  }
  URL.revokeObjectURL(objUrl)
  const decodeMs = performance.now() - tDec0

  // Stage 3: Pure browser red-ball centroid tracker
  const tTrk0 = performance.now()
  const points = frames.map((rgba) => {
    let sx = 0, sy = 0, cnt = 0
    for (let y = 0; y < 400; y++) {
      for (let x = 0; x < 640; x++) {
        const idx = 4 * (y * 640 + x)
        const r = rgba[idx], g = rgba[idx + 1], b = rgba[idx + 2]
        if (r > 150 && g < 85 && b < 85) { sx += x; sy += y; cnt++ }
      }
    }
    return cnt >= 12 ? { x: sx / cnt, y: sy / cnt } : null
  })
  const trackMs = performance.now() - tTrk0

  // Stage 4: Setup (physical-time trimming + Phase-0 contact snapping)
  const tSetup0 = performance.now()
  const trimmed = fitter.extractTrimmedTrackSubframe(points, { timestampsSec })
  const pxPerM = 500.0
  const rPx = 0.016 * pxPerM
  const gPx = (9.81 * pxPerM) / (60 * 60)
  const mkSurf = (a, b) => {
    const L = Math.hypot(b[0] - a[0], b[1] - a[1])
    const t = [(b[0] - a[0]) / L, (b[1] - a[1]) / L]
    let n = [-t[1], t[0]]
    if (n[1] > 0) n = [-n[0], -n[1]]
    return { a: [a[0] + rPx * n[0], a[1] + rPx * n[1]], b: [b[0] + rPx * n[0], b[1] + rPx * n[1]], t, n, long: L, end: { lo: 0, hi: L }, e: 0.5, drag: 0.015, grip: null }
  }
  const worldInit = {
    g: [0, gPx], r: rPx, turn: 0.4, grip: 0.55,
    surfaces: [
      mkSurf([75, 76.5], [240, 116.5]), // intentional +1.5 px bias
      mkSurf([210, 211.5], [440, 226.5]),
      mkSurf([0, 370], [640, 370]),
    ],
  }
  const snapRes = snapper.snapWorldContactGeometry(worldInit, [{ uv: trimmed.uv, vis: trimmed.vis, timestampsSec: trimmed.timestampsSec, fps: 60 }])
  const setupMs = performance.now() - tSetup0

  // Stage 5: Fit-only latency (strictly separated!)
  const tFit0 = performance.now()
  const fitRes = fitter.fitNonNewtonianM1AndDrag(snapRes.world, pxPerM, [
    { uv: trimmed.uv, vis: trimmed.vis, timestampsSec: trimmed.timestampsSec, fps: 60 },
  ], { allowDrag: true, maxEvals: 80 })
  const fitMs = performance.now() - tFit0

  // Stage 6: Counterfactual forecast latency
  const tFc0 = performance.now()
  const pred = fitter.predictCounterfactualM1AndDrag(snapRes.world, pxPerM, fitRes, {
    kind: 'start', startPx: [120, 82],
  }, trimmed.uv[0])
  const forecastMs = performance.now() - tFc0
  const totalEndToEndMs = performance.now() - tAll0

  return {
    fileName: file.name,
    canPlayMp4H264: vid.canPlayType('video/mp4; codecs="avc1.42E01E"'),
    canPlayWebmVp8: vid.canPlayType('video/webm; codecs="vp8"'),
    browserOnly: true,
    ffmpegUsedInBrowser: false,
    moduleVersions: { snapper: snapper.CONTACT_GEOMETRY_SNAPPER_VERSION, fitter: fitter.NONNEWTONIAN_M1_FITTER_VERSION },
    decodedFrames: frames.length,
    trackedValidSamples: trimmed.validCount,
    tRelSec: trimmed.tRelSec,
    plank0Snapped: snapRes.plank0Snapped,
    fitEvals: fitRes.nEvals,
    fitParams: fitRes.params,
    forecastFrames: pred.length,
    timingsMs: {
      importMs: Number(importMs.toFixed(1)),
      decodeMs: Number(decodeMs.toFixed(1)),
      trackMs: Number(trackMs.toFixed(1)),
      setupMs: Number(setupMs.toFixed(1)),
      fitMs: Number(fitMs.toFixed(1)),
      forecastMs: Number(forecastMs.toFixed(1)),
      totalEndToEndMs: Number(totalEndToEndMs.toFixed(1)),
    },
  }
}
</script>
</body></html>`

;(async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'neon_browser_smoke_'))
  let server = null
  try {
    const { webmPath, mp4Path } = renderSynthetic30fpsClip(tmpDir)
    server = http.createServer((req, res) => {
      if (req.url === '/') {
        res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' })
        res.end(TEST_HTML)
        return
      }
      if (req.url.startsWith('/export_production/') && req.url.endsWith('.mjs')) {
        const fp = path.join(HERE, req.url.slice(1))
        if (fs.existsSync(fp)) {
          res.writeHead(200, { 'Content-Type': 'application/javascript; charset=utf-8' })
          res.end(fs.readFileSync(fp))
          return
        }
      }
      res.writeHead(404); res.end('Not found')
    })
    await new Promise(r => server.listen(0, '127.0.0.1', r))
    const port = server.address().port
    const browser = await chromium.launch({ headless: true })
    const page = await browser.newPage()
    const errors = []
    page.on('pageerror', e => errors.push(String(e)))
    page.on('console', m => { if (m.type() === 'error') errors.push(m.text()) })

    await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'networkidle' })
    const codecSupport = await page.evaluate(() => {
      const v = document.createElement('video')
      return {
        mp4_h264: v.canPlayType('video/mp4; codecs="avc1.42E01E"'),
        webm_vp8: v.canPlayType('video/webm; codecs="vp8"'),
      }
    })
    // Upload H.264 MP4 if Chromium supports it, otherwise VP8 WebM (documenting exact browser codec support honestly!)
    const chosenPath = codecSupport.mp4_h264 ? mp4Path : webmPath
    await page.locator('#clipInput').setInputFiles(chosenPath)
    const result = await page.evaluate(() => window.__runBrowserUploadSmoke())
    await browser.close()

    if (errors.length) throw new Error('Browser smoke errors: ' + errors.join('; '))
    if (!result.plank0Snapped || result.forecastFrames !== 241 || result.fitEvals > 80) {
      throw new Error('Browser smoke assertion failed: ' + JSON.stringify(result))
    }
    const report = {
      ...result,
      codecSupportInHeadlessChromium: codecSupport,
      architectureBoundary: {
        worksInBrowserAlone: [
          'export_production/contact_geometry_snapper.mjs (v1.1.0)',
          'export_production/nonnewtonian_m1_fitter.mjs (v2.0.0)',
          'export_production/perspective_rectifier.mjs',
          'export_production/video_fft_stabilizer.mjs (v1.1.0)',
          'export_production/video_track_stabilizer.mjs',
          'export_production/optical_radius_tracker.mjs',
          'export_production/epistemic_selector.mjs',
          'export_production/epistemic_ensemble_planner.mjs',
          'export_production/decoded_video_evaluator.mjs (v1.2.0)',
          'export_production/instrumented_learn_second.mjs',
          'safe_second_fit.mjs',
          'Local file <input type="file"> + native <video>/<canvas> decode (VP8/WebM in Playwright Chromium; H.264 MP4 in standard Chrome/Safari/Edge)',
        ],
        usesNodeAndFfmpeg: [
          'export_production/video_pipeline_local.mjs (offline batch research harness decoding MP4s via ffmpeg)',
          'Python benchmark renderers (pass10..pass18_*.py)',
        ],
      },
    }
    fs.writeFileSync(OUT_JSON, JSON.stringify(report, null, 2))
    console.log('[PASS] test_browser_upload_smoke.cjs:', JSON.stringify(report.timingsMs), '| file=', report.fileName, '| tRelSec=', report.tRelSec, '| fitEvals=', report.fitEvals)
  } finally {
    if (server) server.close()
    fs.rmSync(tmpDir, { recursive: true, force: true })
  }
})()
