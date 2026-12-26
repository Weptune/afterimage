// "Learn from a video": follow one thing in an ordinary film, work out what it is like, and ask what if.
import { $, escape, icon } from './ui.js'
import { watch } from './track.js'
import { canAim, sayReach } from './film-aim.js'
import { changeCourse, lowest, plankAt, sayStory, sureFor, topOf } from './film-course.js'
import { getsTo, comesTo, placeOff, placeOn } from './film-track.js'
import { intact, judgeTry, sayTry, writeDown } from './film-try.js'
import { lineUp } from './line-up.js'
import { pointAt } from './film-test.js'
import { asScene, change, freePart, fromPicture, halves, kindOf, predictAll, readMotion, toPicture } from './video-world.js'

import doublePendulum from '../samples/double-pendulum.webm'
import emptyCan from '../samples/empty-can.webm'
import fullCan from '../samples/full-can.webm'
import planks from '../samples/planks.webm'
import ramp from '../samples/ramp.webm'
import rod from '../samples/ball-on-a-rod.webm'
import twoBalls from '../samples/two-balls.webm'

const CAN = { shape: 'Can', size: 6.6, slow: '8' }
const SAMPLES = { planks: [planks, { shape: 'Ball', size: 2.6, slow: '1' }], ramp: [ramp, { shape: 'Ball', size: 4, slow: '1' }], arms: [doublePendulum, { shape: 'Ball', size: '', slow: '4', bar: true, seeds: { i: 0, x: 294, y: 187 } }], full: [fullCan, CAN], empty: [emptyCan, CAN], rod: [rod, { shape: 'Ball', size: '', slow: '4' }], two: [twoBalls, { shape: 'Ball', size: 1.2, slow: '8', seeds: [{ i: 0, x: 108, y: 224 }, { i: 0, x: 270, y: 224 }] }] }
const WIDE = 640, MOST = 1200, COLOR = { real: '#0b7a63', found: '#e2632b', next: '#426cf4' }
const speak = v => v < .01 ? (1000 * v).toFixed(v < .002 ? 1 : 0) + ' mm' : v < 1 ? (100 * v).toFixed(v < .1 ? 1 : 0) + ' cm' : v.toFixed(2) + ' m'
const choice = (name, list) => `<div class="fmChoice" role="group" aria-label="${name}">${list.map(([v, t]) => `<button type="button" data-${name}="${v}" aria-pressed="false">${t}</button>`).join('')}</div>`
const template = `
<div class="fmTop"><h2>Learn from a video</h2><button type="button" class="fmClose" aria-label="Close">${'<i></i>'}</button></div>
<div class="fmBody">
  <div class="fmStage"><canvas></canvas>
    <div class="fmDrop"><b>Choose a video of something moving</b><p>Film it from the side, with the camera in one place: something thrown or bounced, rolling down a slope, swinging on a string, bobbing on a spring, two balls that run into each other, a ball that rolls down a ramp and out over the table, a ball that falls from plank to plank, or two arms joined end to end.</p><button type="button" class="primary fmPick">Choose a video</button><p class="fmNote">It stays on this computer.</p><p class="fmNote fmSample">No video? Try one of ours: <button type="button" data-sample="full">a full can rolling</button>, <button type="button" data-sample="empty">an empty can</button>, <button type="button" data-sample="two">two steel balls</button>, <button type="button" data-sample="rod">a ball on a rod</button>, <button type="button" data-sample="arms">a double pendulum</button>. Or two that a computer drew: <button type="button" data-sample="ramp">a ball on a ramp</button>, <button type="button" data-sample="planks">a ball on planks</button>.</p></div>
    <div class="fmBusy" hidden><progress max="1"></progress><span></span></div></div>
  <aside>
    <section class="fmThing" hidden><h3>What is it?</h3>${choice('shape', [['Ball', 'Ball'], ['Can', 'Can'], ['Box', 'Block']])}
      <label class="fmLine"><span>Where is it?</span><select class="fmOn"><option value="air">In the air</option><option value="surface">On a surface</option><option value="swing">On a string</option><option value="spring">On a spring</option><option value="meet">On a table</option><option value="track">Down a ramp, then level</option><option value="course">Over planks and a table</option><option value="arms">The last of two arms</option></select></label>
      <button type="button" class="outline fmAlso"></button>
      <label class="fmLine"><span class="fmWide">Width (cm)</span><input class="fmSize" type="number" min=".5" max="500" step=".1"></label>
      <label class="fmLine fmFill" hidden><span>The ball is</span><select class="fmInside"><option value="">I don’t know</option><option value="solid">solid</option><option value="hollow">hollow, a thin shell</option></select></label>
      <label class="fmLine"><span>Slow motion</span><select class="fmSlow"><option value="1">No</option><option value="2">2 times</option><option value="4">4 times</option><option value="8">8 times</option><option value="">I don’t know</option></select></label>
      <label class="fmCheck"><input type="checkbox" class="fmTest" checked><span>Learn from the first half only, then test it on the rest</span></label>
      <p class="fmNote fmHint"></p>
      <button type="button" class="primary fmGo">Learn from this</button></section>
    <section class="fmFound" hidden><h3>What it learned</h3><div class="fmSays"></div><p class="fmScore"></p></section>
    <section class="fmIf" hidden><h3>What if…</h3><p class="fmThen"></p><div class="fmKnobs"></div><p class="fmNote fmDrag" hidden>Drag a plank in the picture, or one of its ends, or the ball along the first plank. A plank that the ball never touched has to be added first: click it. The same goes for the table, where the ball would land.</p><button type="button" class="outline fmPlank" hidden>Add a plank</button><button type="button" class="outline fmUndo" hidden>Put the planks back</button><button type="button" class="outline fmAim">Make it get somewhere</button><div class="fmTry" hidden><button type="button" class="outline fmKeep">Keep this prediction</button><button type="button" class="outline fmReal">Open the film of the real try</button><p class="fmNote">Film the try from the same place. Keep the prediction first if you want to show that it was made before.</p></div></section>
    <section class="fmJudge" hidden><h3>The real try</h3><p class="fmVerdict"></p><button type="button" class="outline fmBack">Back to the first film</button></section>
    <section class="fmLast" hidden><button type="button" class="dark fmOpen">Open it as a world</button></section>
    <p class="fmStatus" role="status"></p>
  </aside>
</div>
<div class="fmPlay" hidden><button type="button" class="outline fmRun"></button><div class="fmTime"><div class="fmSpan"></div><input type="range" min="0" step="1" value="0" aria-label="Time"></div><select class="fmSpeed" aria-label="Speed"><option value=".25">0.25×</option><option value=".5">0.5×</option><option value="1" selected>1×</option></select><button type="button" class="outline fmFrom" title="Leave out everything before this moment">Start here</button><button type="button" class="outline fmTo" title="Leave out everything after this moment">End here</button><button type="button" class="outline fmOther">Other video</button></div>
<input type="file" accept="video/*,.mp4,.mov,.webm,.mkv,.json" hidden>`

const topOfAll = course => { const now = changeCourse({ course }).course; return now.world.surfaces.map(s => topOf(now, s)) }
export class FilmPanel {
  constructor({ worker, close, open }, file) {
    Object.assign(this, { makeWorker: worker, whenClosed: close, openWorld: open })
    this.host = $('film'); this.host.innerHTML = template; this.abort = new AbortController(); this.job = 0
    const q = this.q = s => this.host.querySelector(s), on = (n, e, f) => n.addEventListener(e, f, { signal: this.abort.signal })
    q('.fmClose').innerHTML = icon('X'); this.canvas = q('canvas'); this.pen = this.canvas.getContext('2d')
    on(q('.fmClose'), 'click', () => this.host.close()); on(this.host, 'close', () => this.free())
    for (const s of ['.fmPick', '.fmOther']) on(q(s), 'click', () => { this.wantTry = false; q('input[type=file]').click() })
    on(q('.fmReal'), 'click', () => { this.wantTry = true; q('input[type=file]').click() }); on(q('.fmKeep'), 'click', () => this.keep()); on(q('.fmBack'), 'click', () => this.back())
    on(q('input[type=file]'), 'change', e => { const f = e.target.files[0]; e.target.value = ''; if (f) this.take(f) })
    on(this.host, 'dragover', e => e.preventDefault())
    on(this.host, 'drop', e => { e.preventDefault(); e.stopPropagation(); const f = e.dataTransfer.files[0]; if (f) this.take(f) })
    for (const b of this.host.querySelectorAll('[data-sample]')) on(b, 'click', () => { const [film, known] = SAMPLES[b.dataset.sample]; this.load(new Blob([Uint8Array.from(atob(film), c => c.charCodeAt(0))], { type: 'video/webm' }), known) })
    for (const b of this.host.querySelectorAll('[data-shape]')) on(b, 'click', () => { this.shape = b.dataset.shape; if (this.shape === 'Can' && !q('.fmSize').value) q('.fmSize').value = 6.6; this.setup() })
    for (const s of ['.fmSize', '.fmSlow', '.fmTest']) on(q(s), 'change', () => this.setup())
    on(q('.fmOn'), 'change', () => { this.chosen = true; this.place() })
    on(q('.fmSpeed'), 'change', () => { if (this.video) this.video.playbackRate = Number(q('.fmSpeed').value) })
    on(q('.fmGo'), 'click', () => this.learn())
    on(q('.fmOpen'), 'click', () => { const w = asScene(this.got.v, this.got); this.host.close(); this.openWorld(w) })
    on(q('.fmRun'), 'click', () => this.play(!this.playing))
    on(q('.fmTime input'), 'input', () => { this.play(false); this.seek(Number(q('.fmTime input').value)) })
    on(q('.fmFrom'), 'click', () => this.trim(0)); on(q('.fmTo'), 'click', () => this.trim(1))
    on(this.canvas, 'click', e => this.repick(e)); on(q('.fmAlso'), 'click', () => this.also()); on(q('.fmAim'), 'click', () => this.aim(!this.aiming))
    on(this.canvas, 'pointerdown', e => this.grab(e)); on(this.canvas, 'pointermove', e => this.haul(e)); for (const s of ['pointerup', 'pointercancel']) on(this.canvas, s, () => { this.hand = null })
    on(q('.fmPlank'), 'click', () => this.plank()); on(q('.fmUndo'), 'click', () => { this.planks = null; this.what() })
    if (!this.host.open) this.host.showModal()
    this.setup(); if (file) this.load(file)
  }
  status(text = '') { this.q('.fmStatus').textContent = text }
  busy(text, part) { const b = this.q('.fmBusy'); b.hidden = !text; if (!text) return; b.children[1].textContent = text; if (part === undefined) b.children[0].removeAttribute('value'); else b.children[0].value = part }
  // ---------- the film ----------
  async load(file, known = null) {
    const job = ++this.job; this.play(false); this.reset(); this.q('.fmDrop').hidden = true; this.busy('Opening the video…')
    try {
      if (this.url) URL.revokeObjectURL(this.url)
      const v = this.video = document.createElement('video'); v.muted = v.playsInline = true; v.preload = 'auto'; v.src = this.url = URL.createObjectURL(file)
      await new Promise((ok, no) => { v.onloadeddata = ok; v.onerror = () => no(Error('This browser cannot play this video. Save it as an MP4 (H.264) or WebM and try again.')) })
      if (job !== this.job) return
      if (!Number.isFinite(v.duration)) { v.currentTime = 1e9; await new Promise(ok => { v.onseeked = ok }) }
      this.fps = await this.rate(); this.count = Math.max(1, Math.round(v.duration * this.fps))
      if (this.count > MOST) throw Error(`This video is too long: ${Math.round(v.duration)} seconds. Cut it down to the few seconds in which the thing moves.`)
      this.W = WIDE; this.H = Math.round(WIDE * v.videoHeight / v.videoWidth / 2) * 2
      const k = Math.min(1, 1280 / v.videoWidth); this.canvas.width = Math.round(v.videoWidth * k); this.canvas.height = Math.round(v.videoHeight * k)
      this.small = Object.assign(document.createElement('canvas'), { width: this.W, height: this.H }).getContext('2d', { willReadFrequently: true })
      this.q('.fmPlay').hidden = false; this.q('.fmTime input').max = this.count - 1; this.q('.fmRun').innerHTML = icon('Play') + 'Play'
      if (known) { this.shape = known.shape; this.q('.fmSize').value = known.size; this.q('.fmSlow').value = known.slow; this.bar = !!known.bar }
      await this.track(known?.seeds ?? null, job)
    } catch (e) { if (job === this.job && e.message !== 'stopped') { this.busy(); this.q('.fmDrop').hidden = !!this.count; this.status(e.message) } }
  }
  // The same pictures at the size of the film itself, for a second look at something small.
  sharp() {
    const k = Math.min(1280, this.video.videoWidth) / this.W; if (k < 1.3) return null; const w = Math.round(this.W * k), h = Math.round(this.H * k), pen = Object.assign(document.createElement('canvas'), { width: w, height: h }).getContext('2d', { willReadFrequently: true })
    return { k, frame: async i => { await this.go(i); pen.drawImage(this.video, 0, 0, w, h); return pen.getImageData(0, 0, w, h).data } }
  }
  // Pictures a second. A browser does not say, and on a busy computer it skips some while it plays. So go to moments where
  // something moves: the slowest rate at which one picture never changes halfway through is the right one.
  async rate() {
    const v = this.video, small = Object.assign(document.createElement('canvas'), { width: 160, height: Math.max(2, Math.round(160 * v.videoHeight / v.videoWidth)) }), pen = small.getContext('2d', { willReadFrequently: true })
    const see = async t => { if (Math.abs(v.currentTime - t) > 1e-6) await new Promise(ok => { v.onseeked = () => ok(); v.currentTime = t }); pen.drawImage(v, 0, 0, small.width, small.height); return pen.getImageData(0, 0, small.width, small.height).data }
    const same = async (a, b) => { const p = await see(a), q = await see(b); return p.every((x, i) => x === q[i]) }, moves = []
    for (let k = 1; k < 24 && moves.length < 4; k++) { const t = v.duration * ((k * .382) % 1) * .85; if (!await same(t, t + .1)) moves.push(t) }
    if (moves.length > 2) for (const f of [10, 12, 15, 20, 23.976, 24, 25, 29.97, 30, 48, 50, 59.94, 60, 90, 100, 119.88, 120, 240]) { let good = true; for (const t of moves) { const n = Math.floor(t * f); for (let k = 0; k < 3 && good; k++) good = await same((n + k + .15) / f, (n + k + .85) / f); if (!good) break } if (good) return f }
    return this.ratePlayed()
  }
  // Films from a phone do not always have pictures at even times. Then play a moment and look at the time between them.
  async ratePlayed() {
    const v = this.video; if (!v.requestVideoFrameCallback) return 30
    const at = []; v.currentTime = 0; v.playbackRate = .5
    await new Promise(done => { const stop = setTimeout(done, 1500), next = (_, m) => { at.push(m.mediaTime); if (at.length > 14) { clearTimeout(stop); done() } else v.requestVideoFrameCallback(next) }; v.requestVideoFrameCallback(next); v.play().catch(done) })
    v.pause(); v.playbackRate = 1
    const gaps = at.slice(1).map((t, i) => t - at[i]).filter(g => g > .003).sort((a, b) => a - b), gap = gaps[Math.floor(gaps.length / 5)]
    if (!gap) return 30
    const f = 1 / gap; return [24, 25, 30, 48, 50, 60, 90, 100, 120, 240].find(n => Math.abs(n - f) < .04 * n) ?? f
  }
  go(i) { const v = this.video, t = Math.min(v.duration - 1e-3, (i + .5) / this.fps); return Math.abs(v.currentTime - t) < 1e-6 ? Promise.resolve() : new Promise(ok => { v.onseeked = () => ok(); v.currentTime = t }) }
  // Going to a moment of a video is slow, and following something looks at every picture several times. So keep them, small,
  // as long as they fit in 450 MB: in full colour, or else in 16 bits.
  async frame(i) {
    const { W, H } = this, n = W * H, kept = this.kept ??= { list: [], deep: this.count * n * 3 < 4.5e8, any: this.count * n * 2 < 4.5e8 }, old = kept.list[i]
    if (old) {
      const out = new Uint8ClampedArray(4 * n)
      if (kept.deep) for (let k = 0, a = 0, b = 0; k < n; k++, a += 4, b += 3) { out[a] = old[b]; out[a + 1] = old[b + 1]; out[a + 2] = old[b + 2]; out[a + 3] = 255 }
      else for (let k = 0, a = 0; k < n; k++, a += 4) { const v = old[k]; out[a] = (v >> 11) * 255 / 31; out[a + 1] = (v >> 5 & 63) * 255 / 63; out[a + 2] = (v & 31) * 255 / 31; out[a + 3] = 255 }
      return out
    }
    await this.go(i); this.small.drawImage(this.video, 0, 0, W, H); const all = this.small.getImageData(0, 0, W, H).data
    if (kept.any) {
      const small = kept.deep ? new Uint8Array(3 * n) : new Uint16Array(n); kept.list[i] = small
      if (kept.deep) for (let k = 0, a = 0, b = 0; k < n; k++, a += 4, b += 3) { small[b] = all[a]; small[b + 1] = all[a + 1]; small[b + 2] = all[a + 2] }
      else for (let k = 0, a = 0; k < n; k++, a += 4) small[k] = Math.round(all[a] * 31 / 255) << 11 | Math.round(all[a + 1] * 63 / 255) << 5 | Math.round(all[a + 2] * 31 / 255)
    }
    return all
  }
  async track(seed, job = ++this.job) {
    this.adding = this.trimmed = false
    this.clearLearned(); this.busy('Looking for what moves…', 0)
    const got = await watch(async i => { if (job !== this.job) throw Error('stopped'); return this.frame(i) }, this.count, this.W, this.H, { sharp: this.sharp(), at: seed, bar: this.bar, tell: (p, doing) => this.busy({ look: 'Looking for what moves…', hold: 'Holding the camera still…' }[doing] ?? 'Following it…', p) })
    if (job !== this.job) return
    this.ready = true
    if (!got.points) { this.busy(); await this.seek(0); return this.status('I could not tell what to follow. Go to a moment where it stands out and click it.') }
    this.empty = got.moves ? null : got.empty ?? null; this.points = got.points; this.others = got.others ?? []; this.moves = got.moves ?? null; this.busy()
    try {
      const all = [this.points, ...this.others], seen = [Math.max(...all.map(t => t.findIndex(Boolean))), Math.min(...all.map(t => t.findLastIndex(Boolean)))]
      this.kind = this.bar ? 'arms' : kindOf(all, seen); if (!this.kind && all.length > 1) this.kind = 'meet'
      if (this.kind) { this.range = seen; if (this.kind === 'spring' && !this.shape) this.shape = 'Box' } else { this.range = freePart(this.points); this.motion = readMotion(this.points, this.range) }
      this.q('.fmOn').value = this.kind ?? (this.motion.straight ? 'surface' : 'air')
      this.q('.fmThing').hidden = false; this.setup(); this.status()
    } catch (e) { this.status(e.message) }
    await this.seek(this.range?.[0] ?? 0); this.play(true)
  }
  // Where in the film a pointer is, in the pixels of the picture that was learned from.
  spot(e) { const b = this.canvas.getBoundingClientRect(), k = Math.min(b.width / this.W, b.height / this.H), x = (e.clientX - b.left - (b.width - k * this.W) / 2) / k, y = (e.clientY - b.top - (b.height - k * this.H) / 2) / k; return { at: this.held([x - .5, y - .5], Math.round(this.at ?? 0), true), near: 13 / k } }
  // The planks as they are now, those that were moved or added included.
  planksNow() { const { course } = changeCourse(this.got, this.planks ?? {}); return course.world.surfaces.map((s, k) => ({ k, ends: topOf(course, s), long: s.long })) }
  grab(e) {
    this.dragged = false; if (this.got?.v.kind !== 'course' || this.aiming || this.placing || e.button) return; const { at: [x, y], near } = this.spot(e), now = change(this.got.v, this.got, this.changed ?? {}).course, b = now.begin, q = now.world.surfaces[b.on]
    if (q && Math.hypot(q.a[0] + b.s * q.t[0] - x, q.a[1] + b.s * q.t[1] - y) < Math.max(near, now.r + 3)) this.hand = { ball: true }
    else { let best = null; for (const { k, ends: [a, c], long } of this.planksNow()) { if (long > this.W) continue; const u = Math.max(0, Math.min(1, ((x - a[0]) * (c[0] - a[0]) + (y - a[1]) * (c[1] - a[1])) / long ** 2)), d = Math.hypot(a[0] + u * (c[0] - a[0]) - x, a[1] + u * (c[1] - a[1]) - y); if (d < near && (!best || d < best.d)) best = { d, k, a, c, from: [x, y], part: u * long < Math.max(near, .15 * long) ? 'a' : (1 - u) * long < Math.max(near, .15 * long) ? 'b' : null } } if (!best) return; this.hand = best }
    this.dragged = true; this.canvas.setPointerCapture(e.pointerId); this.play(false); e.preventDefault()
  }
  haul(e) {
    const h = this.hand; if (!h) { if (this.got?.v.kind === 'course' && !this.aiming) { const { at: [x, y], near } = this.spot(e); this.canvas.style.cursor = this.planksNow().some(({ ends: [a, c], long }) => long < this.W && Math.abs((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / long < near && Math.min(a[0], c[0]) - near < x && x < Math.max(a[0], c[0]) + near) ? 'grab' : '' } return }
    const { at: [x, y] } = this.spot(e)
    if (h.ball) {
      const { course } = changeCourse(this.got, this.planks ?? {}), { begin: b, world: w, px } = course, q = w.surfaces[b.on], s = (x - q.a[0]) * q.t[0] + (y - q.a[1]) * q.t[1], n = this.q('[data-key=higher]'); n.value = (b.s - s) * (q.t[1] >= 0 ? 1 : -1) / px * 100; n.oninput()
    } else {
      const dx = x - h.from[0], dy = y - h.from[1], go = (p, on) => on ? [p[0] + dx, p[1] + dy] : [...p], to = { a: go(h.a, h.part !== 'b'), b: go(h.c, h.part !== 'a') }; if (Math.hypot(to.b[0] - to.a[0], to.b[1] - to.a[1]) < 12) return
      const n = this.got.course.model.S.length, moved = { ...this.planks?.moved }, added = [...this.planks?.added ?? []]; if (h.k < n) moved[h.k] = to; else added[h.k - n] = to; this.planks = { moved, added }; this.what()
    }
  }
  // One more: a plank that is in the picture but that the ball never touched, or a new one where there is nothing. It bounces and holds back like the others do on average.
  plank(p = null) {
    const b = this.q('.fmPlank'), wait = !p && !this.placing; this.placing = wait; b.setAttribute('aria-pressed', String(wait)); b.textContent = wait ? 'Click it, or an empty place' : 'Add a plank'; if (!p) { if (wait) { this.aim(false); this.play(false) } return }
    const { course } = this.got, found = this.empty && plankAt(this.empty, this.W, this.H, course.r, p, lowest(changeCourse(this.got).course)), l = this.W * .1, to = found ?? { a: [p[0] - l, p[1] - .14 * l], b: [p[0] + l, p[1] + .14 * l] }; this.planks = { moved: {}, ...this.planks, added: [...this.planks?.added ?? [], to] }; this.what()
    if (found) this.q('.fmThen').textContent = `${found.table ? 'That is the table' : 'That is a plank'}. ${this.q('.fmThen').textContent}`
  }
  async repick(e) {
    if (!this.ready || !this.count || this.dragged) return
    const b = this.canvas.getBoundingClientRect(), i = Math.round(this.at ?? 0), k = Math.min(b.width / this.W, b.height / this.H), x = (e.clientX - b.left - (b.width - k * this.W) / 2) / k, y = (e.clientY - b.top - (b.height - k * this.H) / 2) / k
    if (x < 0 || y < 0 || x >= this.W || y >= this.H) return
    if (this.placing) return this.plank(this.held([x - .5, y - .5], i, true))
    if (this.aiming) return this.reach(this.held([x - .5, y - .5], i, true))
    // A second thing: go on from where the first one is in this picture.
    const p = this.points?.[i], seeds = this.adding && p ? [{ i, x: p.x, y: p.y, r: p.r }, { i, x, y }] : { i, x, y }
    this.play(false); try { await this.track(seeds); await this.verdict() } catch (err) { if (err.message !== 'stopped') { this.busy(); this.status(err.message) } }
  }
  // An arm is followed in another way than a ball: by its colour and the way it lies. So it has to be clicked again.
  async place() {
    const arms = this.q('.fmOn').value === 'arms', was = !!this.bar; this.bar = arms; if (arms) { this.others = []; this.points = null; this.adding = false }
    if (!arms && was) { try { await this.track(null) } catch (e) { if (e.message !== 'stopped') { this.busy(); this.status(e.message) } } return }
    this.setup(); if (arms) { this.play(false); this.status('Now click the middle of the last arm, in a picture where all of it can be seen.') }
  }
  // The question the other way round: click a place, and it works out what would have to change to get there.
  aim(on) {
    this.aiming = on; const b = this.q('.fmAim'), v = this.got?.v; b.setAttribute('aria-pressed', String(on)); b.textContent = on ? v?.kind === 'track' && this.got.track.rail.end !== undefined ? 'Click the opening of the cup' : 'Click where in the picture' : v?.kind === 'meet' ? 'Make ball 2 stop somewhere' : v?.kind === 'course' ? 'Let it go so that it gets somewhere' : v?.kind === 'swing' ? 'Break the string so that it lands somewhere' : v?.kind === 'track' ? this.got.track.rail.end === undefined ? 'Make it stop somewhere' : 'Make it fall into a cup' : 'Make it get somewhere'
    if (on) { this.play(false); this.q('.fmThen').textContent = '' }
  }
  // A prediction that was kept, a film of the try, or just a film.
  async take(file) {
    if (/\.json$/i.test(file.name)) { try { const p = JSON.parse(await file.text()); if (!await intact(p)) throw Error('This prediction was changed after it was made, or it is another kind of file.'); this.promise = p; this.reset(); this.q('.fmDrop').hidden = false; return this.status(`A prediction from ${new Date(p.made).toLocaleString()}. Now open the film of the real try.`) } catch (e) { return this.status(e.message) } }
    if (this.wantTry && this.asked) { this.promise = await writeDown({ ...this.asked, picture: this.view() }); this.first = this.file }
    this.wantTry = false; this.file = file; if (this.promise) return this.tryOut(file); return this.load(file)
  }
  // The first picture of the film, small, to see later whether the camera is still in the same place.
  view() { const c = Object.assign(document.createElement('canvas'), { width: this.W, height: this.H }), f = this.kept?.list[0]; if (!f) return null; const d = c.getContext('2d').createImageData(this.W, this.H), o = d.data; if (this.kept.deep) for (let k = 0, a = 0, b = 0; b < f.length; k++, a += 4, b += 3) { o[a] = f[b]; o[a + 1] = f[b + 1]; o[a + 2] = f[b + 2]; o[a + 3] = 255 } else for (let k = 0, a = 0; k < f.length; k++, a += 4) { o[a] = (f[k] >> 11) * 255 / 31; o[a + 1] = (f[k] >> 5 & 63) * 255 / 63; o[a + 2] = (f[k] & 31) * 255 / 31; o[a + 3] = 255 } c.getContext('2d').putImageData(d, 0, 0); return c.toDataURL('image/jpeg', .85) }
  async keep() {
    if (!this.asked) return; const p = await writeDown({ ...this.asked, picture: this.view() }), a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([JSON.stringify(p, null, 1)], { type: 'application/json' })); a.download = 'afterimage-prediction.json'; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000)
    this.status(`Kept. It is dated ${new Date(p.made).toLocaleTimeString()}, and any later change to it shows.`)
  }
  back() { this.promise = this.judged = null; this.q('.fmOther').textContent = 'Other video'; this.q('.fmJudge').hidden = true; if (this.first) { this.file = this.first; this.load(this.first) } else { this.reset(); this.q('.fmDrop').hidden = false } }
  async tryOut(file) {
    const promise = this.promise; await this.load(file); if (promise === this.promise) await this.verdict()
  }
  async verdict() {
    const { promise } = this; if (!promise || !this.points) return
    this.play(false); for (const s of ['.fmThing', '.fmFound', '.fmIf', '.fmLast']) this.q(s).hidden = true; this.q('.fmOther').textContent = 'Another try'
    // Hold it to the first film, in case the camera moved a little in between.
    let line = null
    if (promise.picture && promise.W === this.W && promise.H === this.H) { const img = new Image(); img.src = promise.picture; await img.decode(); const c = Object.assign(document.createElement('canvas'), { width: this.W, height: this.H }).getContext('2d', { willReadFrequently: true }); c.drawImage(img, 0, 0); line = lineUp(c.getImageData(0, 0, this.W, this.H).data, await this.frame(0), this.W, this.H) }
    const sure = !!line, { back, to, grown } = line ?? { back: p => p, to: p => p, grown: 1 }
    const j = judgeTry(promise, this.points.map(back)); this.q('.fmJudge').hidden = false
    if (!j) { this.q('.fmVerdict').textContent = 'I could not follow the ball in this film. Click it in a picture where it stands out.'; return }
    this.judged = { ...j, places: Object.fromEntries(Object.entries(j.places).map(([n, p]) => [n, p && to(p)])), wide: promise.within * grown }
    this.q('.fmVerdict').textContent = `${sayTry(j)} The prediction was made ${new Date(promise.made).toLocaleString()}.${sure ? '' : ' I could not tell whether the camera was still in the same place.'}`
    this.draw(); this.play(true)
  }
  async reach(p) {
    const { v } = this.got, spot = fromPicture(v, p), w = this.makeWorker(), job = this.job; this.aim(false); this.target = p; this.q('.fmThen').textContent = 'Trying out ways to get there…'; this.draw()
    try {
      const way = (await new Promise((ok, no) => { w.onerror = () => no(Error('Something went wrong while working it out.')); w.onmessage = ({ data }) => data.error ? no(Error(data.error)) : data.learned && ok(data.learned); w.postMessage({ learn: { op: 'aim', film: { v, got: { world: this.got.world, vel: this.got.vel, track: this.got.track, course: this.got.course, planks: this.planks }, spot } } }) })).way
      if (job !== this.job || !this.got) return
      for (const n of this.q('.fmKnobs').querySelectorAll('[data-key]')) { n.value = n.dataset.key in way.changes ? way.changes[n.dataset.key] * (n.dataset.key === 'higher' ? 100 : 1) : n.dataset.was; n.oninput(null, true) }
      this.what(way.works || v.kind !== 'track' && v.kind !== 'course' ? way.changes : {}); this.target = p; this.q('.fmThen').textContent = sayReach(v, way)
      if (v.kind === 'track' && way.works) { this.target = way.down ? placeOff(this.got.track.rail, [way.goal, way.down]) : placeOn(this.got.track.rail, way.goal); this.asked = { track: this.got.track, answer: way.answer, goal: way.goal, down: way.down, W: this.W, H: this.H }; this.q('.fmTry').hidden = false }
      await this.seek(v.frames[0]); this.play(true)
    } catch (e) { if (job === this.job) this.q('.fmThen').textContent = e.message } finally { w.terminate() }
  }
  // A place in this picture, held to the first one if a hand moved the camera, or the other way.
  held([x, y], i, back = false) { const [a, b, c, d] = this.moves?.[Math.min(this.moves.length - 1, Math.max(0, i))] ?? [1, 0, 0, 0]; if (!back) return [a * x - b * y + c, b * x + a * y + d]; const k = a * a + b * b; return [(a * (x - c) + b * (y - d)) / k, (a * (y - d) - b * (x - c)) / k] }
  also() {
    if (this.others?.length) { const i = this.range[0], p = this.points[i]; this.others = []; return p && this.track({ i, x: p.x, y: p.y }).catch(e => { this.busy(); this.status(e.message) }) }
    this.adding = !this.adding; this.play(false); if (this.adding && !this.points[Math.round(this.at ?? 0)]) this.seek(this.range[0]); this.setup()
    this.status(this.adding ? 'Now click the second thing in the picture.' : '')
  }
  // Leave out a part, such as the hand that was still holding it.
  trim(end) {
    if (!this.points) return
    const r = [...this.range ?? [0, this.count - 1]], now = Math.round(this.at ?? 0); r[end] = now
    try { if (r[1] - r[0] < 8) throw Error('That leaves too little of the video.'); if (!this.kind) this.motion = readMotion(this.points, r); this.range = r; if (!end) this.trimmed = true; this.q('.fmThing').hidden = false; this.setup(); this.status(end ? 'It ends here now.' : 'It starts here now.') } catch (e) { this.status(e.message) }
  }
  // ---------- learning ----------
  reset() { this.points = this.range = this.motion = this.moves = this.kind = this.judged = null; this.others = []; this.adding = this.bar = this.chosen = this.trimmed = false; this.kept = null; this.ready = false; this.count = 0; this.shape = null; for (const s of ['.fmThing', '.fmPlay']) this.q(s).hidden = true; this.q('.fmSize').value = this.q('.fmInside').value = ''; this.clearLearned(); this.status() }
  clearLearned() { this.got = this.paths = this.target = this.planks = this.hand = null; this.aiming = false; for (const s of ['.fmFound', '.fmIf', '.fmLast', '.fmTry', '.fmJudge']) this.q(s).hidden = true; this.q('.fmSpan').style.display = 'none' }
  setup() {
    this.shape ??= 'Ball'; this.clearLearned()
    for (const b of this.host.querySelectorAll('[data-shape]')) b.setAttribute('aria-pressed', String(b.dataset.shape === this.shape))
    const on = this.q('.fmOn').value, two = this.others?.length > 0, arms = on === 'arms', falls = on === 'air' || on === 'swing' || on === 'track' || on === 'course' || arms, size = this.q('.fmSize'), slow = this.q('.fmSlow').value, wide = Number(size.value) > 0; size.placeholder = falls ? 'Not needed' : 'Needed'
    for (const o of this.q('.fmOn').options) o.hidden = o.disabled = two ? !['swing', 'meet'].includes(o.value) : o.value === 'meet'
    this.q('.fmChoice').hidden = two || arms || on === 'swing' || on === 'track' || on === 'course'; this.q('.fmAlso').hidden = arms; this.q('.fmFill').hidden = on !== 'course'; this.q('.fmWide').textContent = arms ? 'Its length (cm)' : 'Width (cm)'; this.q('.fmAlso').textContent = two ? 'Follow only one thing' : this.adding ? 'Click it in the picture' : 'Follow a second thing too'; this.q('.fmAlso').setAttribute('aria-pressed', String(!!this.adding))
    const lacks = !wide && (!falls || !slow), what = on === 'spring' ? 'On a spring' : on === 'meet' ? 'On a table' : 'On a surface'
    this.q('.fmHint').textContent = !falls && !wide ? `${what}, only you can say how big ${two ? 'the first thing' : 'it'} is.` : !falls && !slow ? `${what}, only you can say how slowed down the film is.` : lacks ? arms ? 'Give its length or the slow motion. From one I can work out the other.' : 'Give the width or the slow motion. From one I can work out the other.' : ''
    this.q('.fmGo').disabled = !this.points || lacks || !falls && !slow; this.draw()
  }
  async learn() {
    const go = this.q('.fmGo'), test = this.q('.fmTest').checked, w = this.makeWorker(), job = ++this.job; go.disabled = true; this.status('Working it out…')
    const { cut } = halves([this.points, ...this.others ?? []], this.range, this.chosen ? this.q('.fmOn').value : null), options = { shape: this.shape, on: this.q('.fmOn').value, auto: !this.chosen, size: Number(this.q('.fmSize').value) / 100 || null, slow: Number(this.q('.fmSlow').value) || null, test, cut, trimmed: !!this.trimmed, bottom: this.H, others: this.others, inside: this.q('.fmOn').value === 'course' && this.q('.fmInside').value || null, scene: this.empty && { empty: this.empty, W: this.W, H: this.H } }
    try {
      // For the test, follow it once more in a film that ends in the middle. Otherwise what comes later would help.
      if (test && cut !== null) { [options.prefix, options.early] = await this.firstHalf(cut, job); if (job !== this.job) return; this.status('Working it out…') }
      const got = await new Promise((ok, no) => { w.onerror = () => no(Error('Something went wrong while working it out.')); w.onmessage = ({ data }) => { if (data.filmPart) return this.status(`Working it out… ${Math.round(100 * data.filmPart)}%`); if (data.error) no(Error(data.error)); else if (data.learned) ok(data.learned) }; w.postMessage({ learn: { op: 'film', film: { points: this.points, fps: this.fps, range: this.range, options } } }) })
      if (job !== this.job) return
      this.got = got; this.status(); this.results()
    } catch (e) { if (job === this.job) this.status(e.message) } finally { w.terminate(); go.disabled = false }
  }
  // The tracks of the first half, from a tracker that sees nothing else. Which thing is meant is the only thing it is told.
  async firstHalf(cut, job) {
    const all = [this.points, ...this.others ?? []], at = pointAt(all, this.range[0], cut)?.map(({ i, x, y }) => { const [p, q] = this.held([x, y], i); return { i, x: p, y: q } })
    if (!at) return [[[]], null]
    const got = await watch(async i => { if (job !== this.job) throw Error('stopped'); return this.frame(i) }, cut + 1, this.W, this.H, { sharp: this.sharp(), at: all.length > 1 ? at : at[0], bar: this.bar, tell: p => this.status(`Following the first half on its own… ${Math.round(100 * p)}%`) }).catch(e => { if (e.message === 'stopped') throw e; return {} })
    return [[got.points ?? [], ...got.others ?? []], got.empty && !got.moves ? { empty: got.empty, W: this.W, H: this.H } : null]
  }
  // Where everything is in each picture of the film, from the first one it was learned from. In pixels.
  inPictures(world) {
    const { v } = this.got, first = v.frames[0], times = []; for (let i = first + 1; i < this.count; i++) times.push(this.worldTime(i))
    // On a course it may take longer than in the film before it has come to rest.
    if (v.kind === 'course' && world !== this.got) for (let i = 1, t = times.at(-1) ?? 0; i < 5 * v.rate; i++) times.push(t + i / v.rate)
    return { first, paths: predictAll(v, world, times).map((path, n) => path.map((p, k) => { const q = toPicture(v, p, times[k], n); return v.kind === 'arms' ? [...q, ...toPicture(v, [p[3], p[4]])] : q })) }
  }
  results() {
    const { v, says } = this.got, name = v.world.items[0].name.toLowerCase(), list = [...v.notes, ...says.map(s => s.replace(/^(Can|Ball|Box) (?!\d)/, (_, n) => 'The ' + n.toLowerCase().replace('box', 'block') + ' '))]
    if (!says.length && !v.kind) list.push(`Gravity and how it left explain all of it.`)
    this.q('.fmSays').innerHTML = list.map(s => `<p>${escape(s)}</p>`).join('')
    const c = this.got.test
    this.q('.fmScore').innerHTML = !c ? `It matches the film to within ${speak(this.got.off)}.` : c.failed ? `<b>Test:</b> from the first half alone it could not have told. ${escape(c.failed)}` : v.kind === 'arms' ? this.armScore(c) : `<b>Test:</b> ${v.kind === 'track' && this.got.track.rail.end !== undefined ? `it learned from the part on the table, was told where the table ends, and predicted the fall of ${speak(c.ahead)} without seeing it.` : `it learned from the first half and predicted the other ${speak(c.ahead)} without seeing them.`} It was off by <b>${speak(c.mean)}</b> on average, ${speak(c.most)} at most.${c.unseen > .1 * (c.unseen + c.pictures) ? ` In ${c.unseen} pictures of that part nothing could be compared.` : ''}`
    const good = c && !c.failed; this.paths = { found: good ? { first: c.first, paths: c.paths } : this.inPictures(this.got), next: null }
    const s = this.q('.fmSpan'), k = i => 100 * i / (this.count - 1), from = good ? c.first : v.frames[0], to = good ? c.cut : v.frames[v.learned - 1]; this.split = to; s.style.display = ''; s.style.left = k(from) + '%'; s.style.width = k(to - from) + '%'; s.title = good ? 'The part it learned from before the test' : 'The part it learned from'
    for (const c of ['.fmFound', '.fmIf', '.fmLast']) this.q(c).hidden = false
    this.knobs(name)
    this.q('aside').scrollTop = this.q('.fmFound').offsetTop - this.q('aside').offsetTop
    this.seek(v.frames[0]).then(() => this.play(true))
  }
  // Two arms are never the same twice. After some time nobody can say where they will be, so say how long it could be right.
  armScore(c) {
    const s = x => x < .095 ? (100 * x).toFixed(0) + ' hundredths of a second' : x.toFixed(1) + ' s'
    const k = c.kept[25], left = c.left; return `<b>Test:</b> it learned from the first half and predicted the rest without seeing it. The prediction stayed with the film for ${k.lost ? `<b>${s(k.until)}</b> of the ${s(left)} that were left.` : `all of the <b>${s(left)}</b> that were left.`} ${c.expected === null ? 'It could not say beforehand for how long.' : `It had expected ${s(Math.min(c.expected, left))}.`} Small differences grow quickly in arms like these.`
  }
  knobs(name) {
    const { v, world } = this.got, thing = world.items[0], list = []
    const slide = (key, text, min, max, step, value, unit) => list.push(`<label class="fmKnob"><span>${text}</span><output></output><input type="range" data-key="${key}" data-unit="${unit}" min="${min}" max="${max}" step="${step}" value="${value}"></label>`), pick = (key, text, all, value) => list.push(`<label class="fmLine"><span>${text}</span><select data-key="${key}">${all.map(([x, t]) => `<option value="${x}"${x === value ? ' selected' : ''}>${t}</option>`).join('')}</select></label>`)
    const two = v.count > 1
    if (v.kind === 'swing') {
      slide('length', two ? 'The strings were longer' : 'The string were longer', .3, 2, .05, 1, '×'); if (two) { slide('heavy', 'Ball 1 were heavier', .1, 10, .1, 1, '×'); slide('bounce', 'They bounced off more', 0, 1, .02, Number(thing.bounce.toFixed(2)), '') }
      slide('cut', two ? 'The first string broke after' : 'The string broke after', 0, Number(v.times.at(-1).toFixed(2)), .01, Number(v.times.at(-1).toFixed(2)), ' s')
    } else if (v.kind === 'arms') { slide('turn1', 'The first arm started further round', -90, 90, 1, 0, '°'); slide('turn2', 'The last arm started further round', -90, 90, 1, 0, '°'); slide('length', 'The last arm were longer', .4, 1.6, .05, 1, '×'); slide('heavy', 'The last arm were heavier', .1, 5, .1, 1, '×')
    } else if (v.kind === 'track') { const up = this.got.track, most = (up.rail.at[up.rail.first] - up.from[0]) / up.px * 100; slide('higher', 'It were let go higher up', -Math.floor(.9 * most), Math.ceil(.6 * most), .5, 0, ' cm'); slide('table', 'The table held it back more', .3, 4, .1, 1, '×')
    } else if (v.kind === 'course') {
      const { world: w, begin: b } = changeCourse(this.got).course, { course } = this.got, q = b.on === undefined ? null : w.surfaces[b.on]
      if (q) { const down = q.t[1] >= 0, up = (down ? b.s : q.long - b.s) / course.px * 100, low = (down ? q.long - b.s : b.s) / course.px * 100; slide('higher', 'It were let go higher up', -Math.floor(low), Math.ceil(Math.max(1, up)), .5, 0, ' cm') }
      slide('bounce', 'It bounced better', .3, 1.8, .05, 1, '×'); slide('drag', 'Everything held it back more', .2, 5, .1, 1, '×')
    } else if (v.kind === 'spring') { slide('heavy', 'It were heavier', .2, 5, .1, 1, '×'); slide('stiff', 'The spring were stiffer', .2, 5, .1, 1, '×') }
    else if (v.kind === 'meet') { slide('heavy', 'Ball 1 were heavier', .1, 10, .1, 1, '×'); slide('speed', 'Ball 1 were faster', .05, 3, .01, 1, '×'); slide('bounce', 'They bounced off more', 0, 1, .02, Number(thing.bounce.toFixed(2)), '') }
    else if (v.straight) {
      slide('tilt', 'The slope were steeper', -Math.floor(Math.abs(v.slope)), Math.floor(75 - Math.abs(v.slope)), 1, 0, '°')
      if (thing.kind !== 'Box') pick('spread', 'It were', [['', 'as it is'], ['1', 'solid'], [thing.kind === 'Ball' ? '1.67' : '2', 'hollow'], ['.05', 'full of liquid']], '')
      else slide('grip', 'It gripped', 0, 1, .02, Number(thing.friction.toFixed(2)), '')
    } else {
      slide('speed', 'It left faster', .25, 3, .01, 1, '×'); slide('aim', 'It were aimed higher', -70, 70, 1, 0, '°')
      if (v.hits.length) slide('bounce', 'It bounced more', 0, 1, .02, Number(thing.bounce.toFixed(2)), '')
    }
    if (v.kind !== 'meet') pick('gravity', 'This were', [['', 'Earth'], ['1.62', 'the Moon'], ['3.72', 'Mars'], ['24.8', 'Jupiter']], '')
    const box = this.q('.fmKnobs'); box.innerHTML = list.join('')
    const say = n => { const o = n.closest('label').querySelector('output'), x = Number(n.value); if (o) o.textContent = (n.dataset.unit === '°' && x > 0 ? '+' : '') + n.value + n.dataset.unit }
    for (const n of box.querySelectorAll('[data-key]')) { n.dataset.was = n.value; say(n); n.oninput = (e, quiet) => { say(n); if (!quiet) this.what() } }
    this.q('.fmAim').hidden = !canAim(v); this.target = null; this.planks = null; if (this.placing) this.plank(); for (const s of ['.fmDrag', '.fmPlank']) this.q(s).hidden = v.kind !== 'course'; this.q('.fmUndo').hidden = true; this.aim(false)
    this.q('.fmThen').textContent = ''
  }
  what(exact = null) {
    this.target = null; this.asked = null; this.q('.fmTry').hidden = true; const c = { ...exact }; if (!exact) for (const n of this.q('.fmKnobs').querySelectorAll('[data-key]')) if (n.value !== n.dataset.was) c[n.dataset.key] = Number(n.value) / (n.dataset.key === 'higher' ? 100 : 1)
    const { v } = this.got; if (v.kind === 'course' && this.planks) Object.assign(c, this.planks); this.changed = c; this.paths.next = Object.keys(c).length ? this.inPictures(change(v, this.got, c)) : null
    const out = this.paths.next?.paths.some(a => a.filter(([x, y]) => x < 0 || y < 0 || x > this.W || y > this.H).length > .15 * a.length)
    this.q('.fmThen').textContent = this.paths.next ? `The blue one${v.count > 1 ? 's are' : ' is'} what would happen.${out ? ' Part of it is outside the picture.' : ''}` : ''
    if (v.kind === 'track' && this.paths.next) {
      const was = this.got.track, { track } = change(v, this.got, c), foot = track.rail.at[track.rail.first], down = was.fallen ?? 0, cm = s => (s / was.px * 100).toFixed(0), ends = t => comesTo(t.rail, t.m, ...t.from), a = ends(was), b = ends(track)
      const say = (t, e) => e.left && down ? `is ${cm(getsTo(t.rail, t.m, t.from[0], down) - t.rail.end)} cm from the edge when it is down` : `stops ${cm(e.s - foot)} cm from the foot of the ramp`
      this.q('.fmThen').textContent = `The blue one is what would happen: it ${say(track, b)} instead of ${!!a.left === !!b.left ? cm(a.left && down ? getsTo(was.rail, was.m, was.from[0], down) - was.rail.end : a.s - foot) + ' cm' : 'what the film shows'}.`
    }
    if (v.kind === 'course') { this.q('.fmUndo').hidden = !this.planks; if (this.paths.next) {
      // How far ahead this can be trusted: solid as long as everything that explains the film agrees, dashed after that.
      const story = sayStory(this.got, change(v, this.got, c), [this.W, this.H]), sure = sureFor(this.got, c), n = this.paths.next, first = v.frames[0], k = sure === Infinity ? Infinity : Math.max(0, Math.round((sure - this.worldTime(first)) * v.rate) - 1); n.sure = k; const shown = n.paths[0].findIndex(([x, y]) => x < 0 || y < 0 || x > this.W || y > this.H), all = k >= (shown < 0 ? n.paths[0].length : shown)
      this.q('.fmThen').textContent = `The blue one is what would happen. ${story} ${all ? 'I am fairly sure of this.' : `I am fairly sure of the first ${sure.toFixed(1)} s, up to where the line is dashed.`}`
    } }
    if (exact) return
    if (!this.playing) this.draw(); else if (this.at < v.frames[0]) this.seek(v.frames[0])
  }
  // ---------- on screen ----------
  worldTime(i) { const { v } = this.got, k = v.frames.findIndex(f => f >= i); if (k < 0) return v.times.at(-1) + (i - v.frames.at(-1)) / v.rate; if (!k) return (i - v.frames[0]) / v.rate; const a = v.frames[k - 1], b = v.frames[k]; return v.times[k - 1] + (v.times[k] - v.times[k - 1]) * (i - a) / (b - a) }
  draw() {
    const { pen, canvas, video } = this; if (!video || !this.count) return
    const i = this.at ?? 0, K = canvas.width / this.W, now = Math.round(i); pen.setTransform(1, 0, 0, 1, 0, 0); pen.drawImage(video, 0, 0, canvas.width, canvas.height); pen.translate(.5 * K, .5 * K) // places count from the middle of a pixel
    // A hand moved the camera: put what is drawn where this picture has it.
    const held = p => this.held(p, now)
    const path = (points, color, width, dash = []) => { if (points.length < 2) return; for (const [c, w] of [['#ffffffb0', width + 2.5], [color, width]]) { pen.beginPath(); pen.strokeStyle = c; pen.lineWidth = w * K; pen.lineJoin = pen.lineCap = 'round'; pen.setLineDash(c === color ? dash.map(d => d * K) : []); points.map(held).forEach(([x, y], k) => k ? pen.lineTo(x * K, y * K) : pen.moveTo(x * K, y * K)); pen.stroke() } pen.setLineDash([]) }
    const disc = (p, r, color, fill) => { const [x, y] = held(p); pen.beginPath(); pen.arc(x * K, y * K, r * K, 0, 7); if (fill) { pen.fillStyle = color + '66'; pen.fill() } pen.lineWidth = 2.2 * K; pen.strokeStyle = color; pen.stroke() }
    const all = this.points ? [this.points, ...this.others ?? []] : [], seen = all.map(points => points.map((p, k) => p && this.range && k >= this.range[0] && k <= Math.min(now, this.range[1]) ? [p.x, p.y] : null).filter(Boolean))
    if (this.paths) {
      const { v } = this.got, t = this.worldTime(i), r = n => v.r?.[n] ?? v.size / 2 * v.px, where = ({ first }) => i - first - 1
      // Things that go back and forth would soon cover the picture with their own path. Show the last moment of it.
      const tail = v.kind && v.kind !== 'meet' && v.kind !== 'course' ? Math.round((v.kind === 'arms' ? .5 : .6) / (v.swings || 1) * v.rate) : Infinity, last = (a, to) => a.slice(Math.max(0, tail < a.length ? to - tail : 0), Math.max(0, tail < a.length ? to + 1 : a.length))
      // Between two pictures, in between.
      const now = (a, k) => { const u = Math.max(0, Math.min(a.length - 1, k)), p = a[Math.floor(u)], q = a[Math.ceil(u)]; return p.map((x, j) => x + (q[j] - x) * (u % 1)) }
      if (v.kind === 'arms') this.arms(i, last, now, path, seen[0], tail)
      else {
        // What it hangs on, until it breaks.
        const tie = (n, to, color) => { const l = v.world.systems?.links?.[n]; if (!v.kind || !l || this.changed?.cut !== undefined && !n && t > this.changed.cut) return; const [x, y] = held(toPicture(v, v.world.items.find(o => o.id === l.a).pos, 0, n)), [p, q] = held(to); pen.beginPath(); pen.moveTo(x * K, y * K); pen.lineTo(p * K, q * K); pen.lineWidth = 1.6 * K; pen.strokeStyle = color; pen.stroke() }
        const N = this.paths.next, F = this.paths.found
        // What it rolls on and knocks against, as it was seen and as it would be.
        if (v.kind === 'course') { const was = topOfAll(this.got.course), now = this.planks ? this.planksNow().map(p => p.ends) : []; was.forEach((ends, k) => path(ends, this.planks?.moved?.[k] ? '#8b8f98' : COLOR.found, 2)); now.forEach((ends, k) => { if (k < was.length && !this.planks.moved?.[k]) return; path(ends, COLOR.next, 4) }); for (const { ends, long } of this.planksNow()) if (long < this.W) for (const p of ends) disc(p, 2.4, COLOR.next, true) }
        N?.paths.forEach((a, n) => { const s = N.sure ?? Infinity; path(last(a, Math.floor(where(N))).slice(0, s === Infinity ? undefined : s + 1), COLOR.next, 2.2); if (s < a.length) path(a.slice(s), COLOR.next, 1.6, [3, 5]); if (where(N) >= -1) { const p = now(a, where(N)); tie(n, p, COLOR.next); disc(p, r(n), COLOR.next, true) } })
        F.paths.forEach((a, n) => {
          const k = Math.floor(where(F)); if (tail < a.length) { if (i > this.split) path(last(a, k), COLOR.found, 2, [5, 6]) } else path(a.slice(Math.max(0, this.split - F.first - 1)), COLOR.found, 2, [5, 6])
          path(tail < a.length ? seen[n].slice(-tail) : seen[n], COLOR.real, 2.4); if (where(F) >= -1) disc(now(a, where(F)), r(n), COLOR.found, false)
        })
      }
      if (this.asked) { const { track, answer } = this.asked, [x, y] = held(placeOn(track.rail, answer.s)); this.zone(this.target, answer.spread, held); pen.setLineDash([5 * K, 4 * K]); pen.beginPath(); pen.arc(x * K, y * K, (r(0) + 3) * K, 0, 7); pen.lineWidth = 2.4 * K; pen.strokeStyle = COLOR.next; pen.stroke(); pen.setLineDash([]) }
      if (this.target) { const [x, y] = held(this.target).map(q => q * K); for (const [c, w] of [['#fff', 5], [COLOR.next, 2.6]]) { pen.strokeStyle = c; pen.lineWidth = w * K; pen.beginPath(); pen.moveTo(x - 9 * K, y); pen.lineTo(x + 9 * K, y); pen.moveTo(x, y - 9 * K); pen.lineTo(x, y + 9 * K); pen.stroke() } }
    } else if (this.judged) {
      const { places: q, wide } = this.judged, mark = (p, color, dash) => { pen.setLineDash(dash ? [5 * K, 4 * K] : []); disc(p, this.points.find(Boolean).r, color, false); pen.setLineDash([]) }
      this.zone(q.goal, wide); mark(q.let_go, COLOR.next, true); mark(q.goal, COLOR.next, true); path(seen[0], COLOR.real, 2.4); const p = this.points[now]; if (p) disc([p.x, p.y], p.r, COLOR.real, false)
    } else all.forEach((points, n) => { path(seen[n], COLOR.real, 2.4); const p = points[now]; if (p) disc([p.x, p.y], p.r, COLOR.real, false) })
  }
  // Both arms as they are thought to lie, over the film.
  arms(i, last, now, path, seen, tail) {
    const { pen, canvas } = this, { v, test } = this.got, c = test && !test.failed ? test : null, K = canvas.width / this.W, w = c?.v ?? v, held = p => this.held(p, Math.round(i))
    const draw = ({ first, paths: [a] }, view, color, solid) => {
      const p = now(a, i - first - 1), at = (x, y) => held([x, y]).map(q => q * K), o = at(...toPicture(view, [0, view.view.high])), e = at(p[2], p[3]), m = at(p[0], p[1]), k = 1 + view.long * K / Math.max(1, Math.hypot(m[0] - e[0], m[1] - e[1])), end = [0, 1].map(j => e[j] + (m[j] - e[j]) * k)
      for (const [ink, wide] of [['#ffffffc0', 6], [color, 3]]) { pen.strokeStyle = ink; pen.lineWidth = wide * K; pen.lineCap = pen.lineJoin = 'round'; pen.setLineDash(solid ? [] : [7 * K, 6 * K]); pen.beginPath(); pen.moveTo(...o); pen.lineTo(...e); pen.lineTo(...end); pen.stroke() }
      pen.setLineDash([]); for (const q of [o, e]) { pen.beginPath(); pen.arc(...q, 4 * K, 0, 7); pen.fillStyle = '#fff'; pen.fill(); pen.lineWidth = 2 * K; pen.strokeStyle = color; pen.stroke() }
    }
    const F = this.paths.found, N = this.paths.next, line = (s, color, ...how) => path(last(s.paths[0].map(p => [p[0], p[1]]), Math.floor(i - s.first - 1)), color, ...how)
    path(seen.slice(-tail), COLOR.real, 2.4); if (i > F.first) {
      if (i > this.split) line(F, COLOR.found, 2, [5, 6])
      // Beyond the time for which it is sure, only a dashed guess.
      draw(F, w, COLOR.found, !c || c.sure !== null && i < Math.max(c.cut, c.sure))
    }
    if (N && i > N.first) { line(N, COLOR.next, 2.2); draw(N, v, COLOR.next, true) }
  }
  // Where it should stop, give or take.
  zone(p, wide, held = q => q) { if (!wide) return; const { pen, canvas } = this, K = canvas.width / this.W, [x, y] = held(p), h = 16; pen.fillStyle = '#426cf433'; pen.fillRect((x - wide) * K, (y - h) * K, 2 * wide * K, 2 * h * K); pen.fillStyle = '#426cf4cc'; for (const s of [-1, 1]) pen.fillRect((x + s * wide) * K - 1.2 * K, (y - h) * K, 2.4 * K, 2 * h * K) }
  async seek(i) { this.at = i; const job = this.seeking = (this.seeking ?? 0) + 1; await this.go(i); if (job !== this.seeking || !this.video) return; this.q('.fmTime input').value = i; this.draw() }
  play(on) {
    this.playing = on; const v = this.video, b = this.q('.fmRun'); if (b) b.innerHTML = icon(on ? 'Pause' : 'Play') + (on ? 'Pause' : 'Play')
    v?.pause(); cancelAnimationFrame(this.raf); if (!on || !v || !this.count) return
    const from = Math.max(0, (this.range?.[0] ?? 0) - 6), loop = async () => {
      if (!this.playing || v !== this.video) return
      this.at = Math.min(this.count - 1, v.currentTime * this.fps - .5); this.q('.fmTime input').value = this.at; this.draw()
      if (v.ended || v.currentTime >= v.duration - .5 / this.fps) { v.pause(); await new Promise(ok => setTimeout(ok, 900)); if (!this.playing || v !== this.video) return; await this.seek(from); await v.play().catch(() => {}) }
      this.raf = requestAnimationFrame(loop)
    }
    v.playbackRate = Number(this.q('.fmSpeed').value)
    ;(async () => { if (v.currentTime >= v.duration - .05) await this.seek(from); await v.play().catch(() => {}); loop() })()
  }
  free() { if (this.gone) return; this.gone = true; this.job++; this.playing = false; cancelAnimationFrame(this.raf); this.abort.abort(); this.video?.pause(); this.video = this.kept = null; if (this.url) URL.revokeObjectURL(this.url); if (this.host.open) this.host.close(); this.host.innerHTML = ''; this.whenClosed() }
}
