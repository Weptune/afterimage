// "Learn this world": show Afterimage what really happened, see what explains it, and put that into the world.
import * as T from 'three'
import { Line2 } from 'three/addons/lines/Line2.js'
import { LineGeometry } from 'three/addons/lines/LineGeometry.js'
import { LineMaterial } from 'three/addons/lines/LineMaterial.js'
import { $, escape, icon } from './ui.js'
import { applyPose } from './world.js'
import { bare } from './physics.js'
import { prepare } from './plan-search.js'
import { simulate } from './branches.js'
import { drawEffects } from './effects.js'
import { describe, KINDS, mystery, readRecording, roughness, Runner, withCause } from './learn.js'

const SECONDS = 2, HZ = 30, COLOR = { real: 0x0b7a63, expected: 0x8a93a3, found: 0xe2632b, next: 0x426cf4 }
const speak = v => v < .01 ? (1000 * v).toFixed(0) + ' mm' : v < 1 ? (100 * v).toFixed(v < .1 ? 1 : 0) + ' cm' : v.toFixed(2) + ' m'
const heading = ([x, , z]) => { const a = Math.round((Math.atan2(z, x) * 180 / Math.PI + 360) % 360); return a + '°' }
const template = `
<section class="lnHead"><h2>Learn this world</h2>
  <p>Show Afterimage what really happened after a throw. It works out what is different here and puts it into the world.</p></section>
<section>
  <label class="lnRow">Thrown thing<select class="lnActor"></select></label>
  <div class="lnPair"><button type="button" class="primary lnMystery">Hide something</button><button type="button" class="outline lnOpen">Open a recording</button></div>
  <button type="button" class="outline lnFilm">Use a video</button>
  <input type="file" class="lnFile" accept=".json" hidden>
  <p class="lnNote lnStart">“Hide something” puts a secret into this scene, such as wind or a magnet, and throws the ball. See if Afterimage can find it.</p>
</section>
<section class="lnSeen" hidden><h3>What happened</h3><p class="lnGap"></p>
  <button type="button" class="primary lnGo">Work out why</button>
  <div class="lnBusy" hidden><progress max="1"></progress><span></span></div></section>
<section class="lnFound" hidden><h3>What explains it</h3><div class="lnList"></div><p class="lnNote lnUnsure"></p>
  <div class="lnPair"><button type="button" class="dark lnApply">Put it in the world</button><button type="button" class="outline lnTell"></button></div>
  <p class="lnNote lnTellNote"></p></section>
<section class="lnAsk" hidden><h3>Ask for something here</h3>
  <form class="lnForm"><input class="lnGoal" maxlength="320" spellcheck="false" aria-label="Goal"><button class="primary">Find</button></form><p class="lnAnswer"></p></section>
<section class="lnSecret" hidden><button type="button" class="outline lnReveal">Show what was hidden</button><p class="lnTruth"></p></section>
<p class="lnStatus" role="status"></p>`

function line(points, color, { dashed = false, width = 3.4, opacity = 1 } = {}) {
  const geometry = new LineGeometry().setPositions(points.flat()), size = new T.Box3().setFromPoints(points.map(p => new T.Vector3(...p))).getSize(new T.Vector3()).length()
  const material = new LineMaterial({ color, linewidth: width, dashed, dashSize: size / 45, gapSize: size / 60, transparent: true, opacity, depthTest: false, depthWrite: false, fog: false })
  const l = new Line2(geometry, material); l.computeLineDistances(); l.renderOrder = 20
  return l
}

export class LearnPanel {
  constructor(app, world, selected, { close, replace, worker, film }) {
    Object.assign(this, { app, world, close, replace, makeWorker: worker })
    document.body.classList.add('learning')
    this.host = $('learnPanel'); this.host.innerHTML = template
    this.root = new T.Group(); app.scene.add(this.root)
    this.abort = new AbortController(); this.job = 0; this.clips = []; this.speed = 1
    app.select(null, 'select', true); app.showCollider(null)
    const q = this.q = s => this.host.querySelector(s), on = (n, e, f) => n.addEventListener(e, f, { signal: this.abort.signal })
    this.movers = world.items.map((o, i) => i).filter(i => world.items[i].dynamic)
    const chosen = world.items.findIndex(o => o.id === selected), round = this.movers.find(i => world.items[i].kind === 'Ball' || app.assets.get(world.items[i].asset)?.round)
    q('.lnActor').replaceChildren(...this.movers.map(i => new Option(world.items[i].name + ' · #' + (i + 1), String(i))))
    q('.lnActor').value = String(this.movers.includes(chosen) ? chosen : round ?? this.movers[0])
    on(q('.lnActor'), 'change', () => this.clear())
    on(q('.lnMystery'), 'click', () => this.hide())
    on(q('.lnFilm'), 'click', () => film())
    on(q('.lnOpen'), 'click', () => q('.lnFile').click())
    on(q('.lnFile'), 'change', e => { const f = e.target.files[0]; e.target.value = ''; if (f) this.open(f) })
    on(q('.lnGo'), 'click', () => this.learn())
    on(q('.lnApply'), 'click', () => this.apply())
    on(q('.lnTell'), 'click', () => this.tell())
    on(q('.lnReveal'), 'click', () => this.reveal())
    on(q('.lnForm'), 'submit', e => { e.preventDefault(); this.ask() })
    on($('learnExit'), 'click', () => this.close())
    on($('learnPlay'), 'click', () => this.play(!this.raf))
    on($('learnScrub'), 'input', () => { this.play(false); this.seek(Number($('learnScrub').value)) })
    for (const b of $('learnLegend').querySelectorAll('button')) on(b, 'click', () => this.show(b.dataset.show))
    this.clear()
  }
  get actor() { return Number(this.q('.lnActor').value) }
  status(text = '', bad = false) { const n = this.q('.lnStatus'); n.textContent = text; n.classList.toggle('bad', bad) }
  clear() {
    this.job++; this.stopWorker(); this.play(false); this.wipe(); this.clips = []; this.secret = this.answer = null; this.reel = {}; this.showing = this.picked = this.shown = null
    for (const s of ['.lnSeen', '.lnFound', '.lnAsk', '.lnSecret']) this.q(s).hidden = true
    this.q('.lnTruth').textContent = this.q('.lnAnswer').textContent = ''; $('learnLegend').hidden = $('learnTransport').hidden = true
    this.pose(this.world.items.map(o => null)); this.status()
  }
  wipe() { for (const n of [...this.root.children]) { n.traverse(m => { m.geometry?.dispose(); m.material?.dispose() }); this.root.remove(n) } this.app.dirty = true }
  // A throw of ordinary strength, towards the middle of the other things.
  throwOut(i) {
    const o = this.world.items[i], rest = this.world.items.filter((p, k) => k !== i && Math.max(...p.size) < 30), c = [0, 2].map(k => rest.length ? rest.reduce((n, p) => n + p.pos[k], 0) / rest.length : o.pos[k] + (k ? 0 : 3))
    if (Math.hypot(...o.vel ?? [0, 0, 0]) > .5) return o.vel.map(Number)
    let d = [c[0] - o.pos[0], c[1] - o.pos[2]], far = Math.hypot(...d); if (far < .05) { d = [1, 0]; far = 1 }
    const v = Math.min(9, Math.max(.8, 1.9 * Math.sqrt(9.81 * .3 * far)))
    return [v * d[0] / far, .28 * v, v * d[1] / far].map(x => Number(x.toFixed(2)))
  }
  film(truth, launch) {
    const times = Array.from({ length: SECONDS * HZ }, (_, i) => (i + 1) / HZ), clip = { launch, times, bodies: [launch.body, ...this.movers.filter(i => i !== launch.body)] }, runner = new Runner(this.app.assets)
    const real = runner.run(truth, clip), path = real[0].reduce((n, p, i) => i ? n + Math.hypot(...p.map((v, k) => v - real[0][i - 1][k])) : 0, 0), noise = Math.min(.003, .0008 * path), shake = () => noise * Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random())
    clip.tracks = real.map(t => t.map(p => p.map(v => v + shake()))); clip.noise = Math.max(2e-4, roughness(clip))
    return clip
  }
  reelOf(world, launch, seconds = SECONDS) {
    const frozen = prepare(world, launch.body, null, this.app.assets), row = simulate(frozen, { id: 1, vel: launch.vel }, Math.max(1, Math.ceil(seconds)), true)
    return { poses: row.poses, dynamic: frozen.dynamic.map(d => d[0]), path: Array.from({ length: Math.min(row.path.length / 3, Math.round(seconds * 30) + 1) }, (_, i) => [...row.path.subarray(3 * i, 3 * i + 3)]), frames: Math.round(seconds * 60) + 1 }
  }
  hide() {
    this.clear()
    const body = this.actor, launch = { body, vel: this.throwOut(body) }, runner = new Runner(this.app.assets), clip = { launch, times: [.5, 1, 1.5, 2], bodies: [body] }, usual = runner.run(this.world, clip)[0]
    // Hide something that makes a difference the eye can see.
    for (let k = 0; k < 24; k++) {
      const cause = mystery(this.world, body, launch.vel, Number(this.host.dataset.seed ?? Math.floor(Math.random() * 1e9)) + k)
      let far = 0, path = 0; try { const real = runner.run(withCause(this.world, cause, body), clip)[0]; far = Math.max(...real.map((p, i) => Math.hypot(...p.map((v, j) => v - usual[i][j])))); path = Math.hypot(...usual[3].map((v, j) => v - this.world.items[body].pos[j])) } catch { continue }
      if (far > .06 * path && far > .01) { this.secret = cause; break }
    }
    if (!this.secret) return this.status('Nothing I can hide here would show up in this throw. Choose another thing to throw.', true)
    this.evidence(this.film(withCause(this.world, this.secret, body), launch))
    this.q('.lnSecret').hidden = false
  }
  async open(file) {
    try {
      if (file.size > 8 * 1024 ** 2) throw Error('Recordings are limited to 8 MB.')
      const clip = readRecording(JSON.parse(await file.text()), this.world)
      if (!clip.launch) throw Error('This recording does not say what was thrown and how fast.')
      this.clear(); this.q('.lnActor').value = String(clip.launch.body); this.evidence(clip)
    } catch (e) { this.status(e instanceof SyntaxError ? 'This file is not a recording Afterimage can read.' : e.message, true) }
  }
  evidence(clip) {
    this.clips.push(clip); this.launch = clip.launch
    const last = clip.times.at(-1), expected = this.expected = this.reelOf(this.world, clip.launch, last), name = this.world.items[clip.launch.body].name
    this.reel = { real: { clip, path: [this.world.items[clip.launch.body].pos, ...clip.tracks[0].filter(Boolean)], frames: Math.round(last * 60) + 1 }, expected }
    const run = new Runner(this.app.assets).run(this.world, clip)[0], far = clip.tracks[0].map((p, i) => p ? Math.hypot(...p.map((v, k) => v - run[i][k])) : 0), end = far.at(-1), most = Math.max(...far)
    this.q('.lnSeen').hidden = false; this.q('.lnFound').hidden = this.q('.lnAsk').hidden = true
    this.q('.lnGap').innerHTML = most < 4 * clip.noise ? `<b>${escape(name)}</b> went where I expected. Nothing looks unusual in this throw.` : `<b>${escape(name)}</b> ended up <b>${speak(end)}</b> from where I expected.`
    this.q('.lnGo').hidden = false; this.q('.lnGo').textContent = this.clips.length > 1 ? 'Work it out from both throws' : 'Work out why'
    $('learnLegend').hidden = $('learnTransport').hidden = false
    this.draw(); this.show('real'); this.frame(); this.play(true); this.status()
  }
  // Paths, and a mark for each hidden thing in the explanation on show.
  draw() {
    this.wipe()
    const r = this.reel
    if (r.expected) this.root.add(line(r.expected.path, COLOR.expected, { dashed: true, width: 2.6 }))
    if (r.found) this.root.add(line(r.found.path, COLOR.found, { width: 4.4, opacity: .85 }))
    if (r.real) this.root.add(line(r.real.path, COLOR.real, { width: 3 }))
    if (r.answer) this.root.add(line(r.answer.path, COLOR.next, { width: 4 }))
    if (this.picked) this.marks(this.picked.cause, COLOR.found)
    if (this.shown) this.marks(this.shown, COLOR.real)
    for (const k of ['real', 'expected', 'found', 'answer']) $('learnLegend').querySelector(`[data-show=${k}]`).hidden = !r[k]
    this.app.dirty = true
  }
  marks(cause, color) {
    const path = this.reel.real?.path ?? this.reel.expected.path, box = new T.Box3().setFromPoints(path.map(p => new T.Vector3(...p))), L = Math.max(.05, box.getSize(new T.Vector3()).length()), solid = (g, opacity = .9) => { const m = new T.Mesh(g, new T.MeshBasicMaterial({ color, transparent: true, opacity, depthTest: opacity < .5, depthWrite: false, fog: false })); m.renderOrder = 18; return m }
    const arrow = (from, dir, long) => { const g = new T.Group(), d = new T.Vector3(...dir).normalize(), a = solid(new T.CylinderGeometry(long * .035, long * .035, long * .7, 12)), b = solid(new T.ConeGeometry(long * .11, long * .3, 16)); a.position.y = long * .35; b.position.y = long * .85; g.add(a, b); g.position.set(...from); g.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), d); return g }
    const at = f => path[Math.min(path.length - 1, Math.floor(f * path.length))]
    for (const { kind, p, on } of cause) {
      if (kind === 'wind' || kind === 'gravity') for (const f of [.15, .45, .75]) { const q = at(f); this.root.add(arrow([q[0], q[1] + .05 * L, q[2]], kind === 'wind' ? [p[0], 0, p[1]] : [0, p[0] > 0 ? -1 : 1, 0], .16 * L)) }
      if (kind === 'zone') {
        const h = .16 * L, g = new T.BoxGeometry(Math.min(p[2], 2 * L), h, Math.min(p[3], 2 * L)), m = solid(g, .16), e = new T.LineSegments(new T.EdgesGeometry(g), new T.LineBasicMaterial({ color, transparent: true, opacity: .8 }))
        m.position.set(p[0], h / 2 + .002, p[1]); e.position.copy(m.position); this.root.add(m, e, arrow([p[0], h * .6, p[1]], [p[4], p[5], p[6]], .18 * L))
      }
      if (kind === 'magnet' || kind === 'tether') {
        const c = p.slice(0, 3), m = solid(new T.SphereGeometry(.022 * L, 24, 16)); m.position.set(...c); this.root.add(m)
        for (const k of [1, 2, 3]) { const ring = solid(new T.TorusGeometry(.045 * L * k, .003 * L, 8, 48), .75 - .18 * k); ring.position.set(...c); ring.rotation.x = Math.PI / 2; this.root.add(ring) }
      }
      if (on !== undefined && kind !== 'tether') {
        const o = this.world.items[on], r = Math.max(o.size[0], o.size[2]) * .75, ring = solid(new T.TorusGeometry(r, Math.max(.0025 * L, r * .04), 10, 56)); ring.position.set(o.pos[0], o.pos[1] - o.size[1] / 2 + .01 * L, o.pos[2]); ring.rotation.x = Math.PI / 2; this.root.add(ring)
      }
    }
  }
  frame() {
    const box = new T.Box3(); for (const r of Object.values(this.reel)) for (const p of r?.path ?? []) box.expandByPoint(new T.Vector3(...p))
    if (this.picked) for (const { kind, p } of this.picked.cause) if (kind === 'magnet') box.expandByPoint(new T.Vector3(...p.slice(0, 3)))
    const size = Math.max(.1, box.getSize(new T.Vector3()).length()), c = box.getCenter(new T.Vector3()), d = new T.Vector3(.35, .75, 1).normalize()
    this.app.controls.target.copy(c); this.app.camera.position.copy(c).addScaledVector(d, size * 1.55); this.app.controls.update(); this.app.dirty = true
  }
  show(which) {
    if (!this.reel[which]) which = 'real'
    this.showing = which
    for (const b of $('learnLegend').querySelectorAll('button')) b.setAttribute('aria-pressed', String(b.dataset.show === which))
    $('learnScrub').max = String(this.reel[which].frames - 1); this.seek(Math.min(this.at ?? 0, this.reel[which].frames - 1))
  }
  pose(list) { this.world.items.forEach((o, i) => { const v = this.app.views.get(o.id); if (!v) return; applyPose(v, o); if (list[i]) { v.position.set(...list[i].slice(0, 3)); if (list[i].length > 3) v.quaternion.set(...list[i].slice(3)) } }); this.app.dirty = true }
  seek(n) {
    this.at = n; const r = this.reel[this.showing], list = []
    if (r?.poses) r.dynamic.forEach((i, k) => { const o = 7 * (Math.min(Math.round(n), r.poses.length / 7 / r.dynamic.length - 1) * r.dynamic.length + k); list[i] = [...r.poses.subarray(o, o + 7)] })
    else if (r) {
      // A recording has places but no turning. Between two samples, go in a straight line.
      const t = n / 60, { times, bodies, tracks } = r.clip, j = times.findIndex(x => x >= t), b = j < 0 ? times.length - 1 : j, a = Math.max(0, b - 1)
      bodies.forEach((i, k) => { const start = this.world.items[i].pos, q = tracks[k][b], p = b ? tracks[k][a] : start; if (!q || !p) return; const from = b ? times[a] : 0, f = Math.min(1, Math.max(0, (t - from) / Math.max(1e-6, times[b] - from))); list[i] = p.map((v, x) => v + f * (q[x] - v)) })
    }
    this.pose(list); $('learnScrub').value = String(Math.round(n)); $('learnTime').textContent = (n / 60).toFixed(2) + ' s'
  }
  play(on) {
    cancelAnimationFrame(this.raf); this.raf = 0; $('learnPlay').innerHTML = icon(on ? 'Pause' : 'Play') + (on ? 'Pause' : 'Play')
    if (!on || !this.reel?.[this.showing]) return
    let last = performance.now(); if (this.at >= this.reel[this.showing].frames - 1) this.at = 0
    const step = now => { this.at += (now - last) * .06 * this.speed; last = now; const end = this.reel[this.showing].frames - 1; if (this.at >= end) { this.seek(end); this.hold = (this.hold ?? 0) + 1; if (this.hold > 40) { this.hold = 0; this.at = 0 } } else this.seek(this.at); this.raf = requestAnimationFrame(step) }
    this.raf = requestAnimationFrame(step)
  }
  stopWorker() { this.busy?.terminate(); this.busy = null }
  send(message, tell) {
    this.stopWorker(); const w = this.busy = this.makeWorker(), job = ++this.job
    return new Promise((done, fail) => {
      w.onerror = e => { e.preventDefault?.(); if (job === this.job) fail(Error('Something went wrong while working it out.')) }
      w.onmessage = ({ data }) => { if (job !== this.job) return; if (data.learnProgress) return tell?.(data.learnProgress); this.stopWorker(); data.error ? fail(Error(data.error)) : done(data.learned) }
      w.postMessage({ learn: { world: this.world, assets: bare(this.app.assets), clips: this.clips, ...message } })
    })
  }
  async learn() {
    const busy = this.q('.lnBusy'), go = this.q('.lnGo'); go.hidden = true; busy.hidden = false; busy.children[0].removeAttribute('value'); busy.children[1].textContent = 'Looking at where it went wrong…'
    try {
      const got = this.result = await this.send({ op: 'explain', from: this.result && this.clips.length > 1 ? this.result.found.map(f => f.cause) : [] }, p => { busy.children[1].textContent = 'Trying ' + KINDS[p.kind].title.toLowerCase().replace(/^thrown/, 'a throw') + '…'; busy.children[0].value = p.part })
      busy.hidden = true; this.results(got)
    } catch (e) { busy.hidden = true; go.hidden = false; this.status(e.message, true) }
  }
  results({ found, ways, push, explained, usual, messy, unclear }) {
    const list = this.q('.lnList'); this.q('.lnFound').hidden = false; this.q('.lnAsk').hidden = !!unclear
    list.replaceChildren(...found.map((f, n) => {
      const b = document.createElement('button'), says = describe(this.world, f.cause, this.launch.body); b.type = 'button'; b.className = 'lnItem'
      b.innerHTML = `<b>${unclear ? 'Not clear yet' : n ? 'Also fits' : 'Fits best'}</b>${(unclear ? ['Something is different, but it only shows after things start knocking into each other. A throw that stays clear of them would show what it is.'] : says).map(s => `<span>${escape(s)}</span>`).join('')}`
      b.onclick = () => this.pick(f, b); return b
    }))
    const extra = ways.filter(w => !w.main), names = { zone: 'how large the area is', magnet: 'exactly how strong the magnet is', tether: 'exactly how the spring is set' }
    const open = [...new Set(extra.map(w => names[w.kind] ?? KINDS[w.kind].title.toLowerCase().replace(/^a |^the /, 'the size of the ')))]
    this.ways = ways; this.push = push
    this.q('.lnUnsure').textContent = unclear ? '' : (messy ? 'This explains the flight up to the first knock. After that, too much is moving to be sure. ' : '') + (usual ? '' : !explained ? 'This is the closest I can get. Part of what happened is still unexplained.' : found.length > 1 ? 'More than one explanation fits what was seen.' : open.length ? 'Not settled by this throw: ' + open.slice(0, 2).join(' and ') + '.' : 'Nothing else I tried comes close.')
    const tell = this.q('.lnTell'); tell.hidden = !push || push.tells < .05; tell.textContent = unclear ? (this.secret ? 'Throw it somewhere clearer' : 'Which throw would show it?') : this.secret ? 'Settle it with one more throw' : 'Which throw would settle it?'; this.q('.lnTellNote').textContent = ''
    this.q('.lnApply').disabled = !found[0].cause.length
    if (!this.q('.lnGoal').value) this.q('.lnGoal').value = this.example()
    this.pick(found[0], list.firstChild); this.frame()
  }
  example() {
    const a = this.launch.body, seen = new Map(); for (const o of this.world.items) seen.set(o.name, (seen.get(o.name) ?? 0) + 1)
    const o = this.world.items.filter((p, i) => i !== a && seen.get(p.name) === 1 && !/floor|ground|room/i.test(p.name)).sort((p, q) => q.dynamic - p.dynamic)[0]
    return o ? 'Hit the ' + o.name.toLowerCase() : 'Travel at least 2 m'
  }
  pick(f, button) {
    this.picked = f; for (const b of this.q('.lnList').children) b.setAttribute('aria-pressed', String(b === button))
    this.reel.found = this.reelOf(withCause(this.world, f.cause, this.launch.body), this.launch, this.clips.at(-1).times.at(-1)); this.reel.answer = null
    this.draw(); this.show('found'); if (!this.raf) this.play(true)
  }
  tell() {
    const { vel } = this.push, name = this.world.items[this.launch.body].name
    if (this.secret) { const launch = { body: this.launch.body, vel }; this.picked = null; this.reel.found = null; return this.evidence(this.film(withCause(this.world, this.secret, launch.body), launch)) }
    this.q('.lnTellNote').textContent = `Throw ${name} at ${Math.hypot(vel[0], vel[2]).toFixed(1)} m/s towards ${heading(vel)}${vel[1] > .1 ? ', and ' + vel[1].toFixed(1) + ' m/s upwards' : ''}. Record it and open that recording here.`
  }
  // The world with the finding in it, as an ordinary scene.
  learned() {
    const w = structuredClone(withCause(this.world, this.picked.cause, this.launch.body)); for (const k of ['fields', 'magnets', 'water', 'links', 'pushes']) for (const r of w.systems[k] ?? []) if (/^found-/.test(r.id)) r.id = 'found-' + crypto.randomUUID().slice(0, 8)
    if (Object.values(w.systems).every(a => !a.length)) delete w.systems; else drawEffects(w)
    w.items[this.launch.body].vel = [...this.launch.vel]; return w
  }
  apply() { const w = this.learned(), id = this.world.items[this.launch.body].id; this.close(); this.replace(w, id) }
  async ask() {
    const box = this.q('.lnAnswer'), text = this.q('.lnGoal').value.trim(); if (!text) return
    box.className = 'lnAnswer'; box.textContent = 'Looking for a throw that works…'
    try {
      const a = await this.send({ op: 'plan', ways: this.ways, goal: text, actor: this.launch.body })
      if (!a.best) { box.textContent = 'I found no throw that does this here.'; box.classList.add('bad'); return }
      const { vel, works } = a.best, n = works.length, k = works.filter(Boolean).length
      box.innerHTML = `Throw at <b>${Math.hypot(vel[0], vel[2]).toFixed(1)} m/s</b> towards ${heading(vel)}${vel[1] > .1 ? ', ' + vel[1].toFixed(1) + ' m/s up' : ''}. ` + (n === 1 ? 'It works at all three physics step sizes.' : k === n ? `It works in all ${n} versions of this world that fit what was seen.` : `It works in ${k} of the ${n} versions of this world that fit. One more throw could settle which is real.`)
      let note = ''
      if (this.secret) note = a.truth === undefined ? '' : ''
      this.reel.answer = this.reelOf(withCause(this.world, (this.secret ?? this.picked.cause), this.launch.body), { body: this.launch.body, vel }, 4); this.draw(); this.at = 0; this.show('answer'); this.play(true)
      if (this.secret) box.innerHTML += ' The blue path is that throw in the world with the real secret in it.' + note
    } catch (e) { box.textContent = e.message; box.classList.add('bad') }
  }
  reveal() { this.shown = this.secret; this.q('.lnTruth').textContent = describe(this.world, this.secret, this.launch.body).join(' '); this.draw() }
  free() {
    this.job++; this.stopWorker(); this.play(false); this.abort.abort(); this.wipe(); this.app.scene.remove(this.root); this.pose([]); this.host.innerHTML = ''; document.body.classList.remove('learning')
  }
}
