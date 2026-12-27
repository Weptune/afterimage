// What to do with an explanation: how sure it is, a launch that works either way, and the push that would settle it.
import { KINDS, Runner, mismatch, scaleOf, stepOf, weigh, withCause } from './learn.js'
import { halton, simulate } from './branches.js'
import { prepare } from './plan-search.js'
import { automaticLimits, planner } from './planner.js'
import { LaunchSearch, notCovered, standIn } from './world-model.js'

const SOFT = 12, cost = r => { let s = 0; for (const v of r) s += SOFT * SOFT * Math.log1p(v * v / (SOFT * SOFT)); return s / 2 }
const clamp = (v, a, b) => v < a ? a : v > b ? b : v

// Other values that fit the recording just as well. One path across a windy patch says nothing about how wide the
// patch is, so the patch is also tried narrower and wider. Returns [{ cause, chance, note }], best first.
export function alternatives(world, clips, found, assets = new Map(), { most = 7 } = {}) {
  const runner = new Runner(assets), thrown = clips[0].bodies[0], list = clips.map(c => weigh(world, c)), S = scaleOf(world, list[0])
  const value = cause => { try { return cost(mismatch(runner, withCause(world, cause, thrown), list)) } catch { return Infinity } }
  const out = []
  for (const f of found.slice(0, 3)) {
    out.push({ cause: f.cause, chance: f.chance, main: true })
    const base = value(f.cause)
    f.cause.forEach((c, n) => c.p.forEach((v, k) => {
      const K = KINDS[c.kind], edge = c.kind === 'zone' && (k === 2 || k === 3)
      for (const side of [-1, 1]) for (const far of edge ? [6, 3] : [4, 2]) {
        const p = [...c.p]
        // A patch keeps its place when it is made wider: the far edges move, the near ones were seen.
        p[k] = clamp(edge ? v * (side > 0 ? 1 + far / 3 : 1 / (1 + far / 2)) : v + side * far * stepOf(c, k, S), K.lo[k], K.hi[k])
        if (Math.abs(p[k] - v) < .2 * stepOf(c, k, S)) continue
        const cause = f.cause.map((q, i) => i === n ? { ...q, p } : q), e = value(cause)
        if (e < base + 2) { out.push({ cause, chance: f.chance * .5 * Math.exp(base - e), kind: c.kind, name: k }); break }
      }
    }))
  }
  out.sort((a, b) => !!b.main - !!a.main || b.chance - a.chance)
  const kept = out.slice(0, most), all = kept.reduce((n, c) => n + c.chance, 0)
  return kept.map(c => ({ ...c, chance: c.chance / all }))
}

// Search as the app does in the likeliest world, and keep the first launch that also works in the others.
export function planEither(world, options, actor, goal, assets = new Map(), { budget = 128, seconds = 4, want = 10, clip = null } = {}) {
  const thrown = clip?.bodies[0] ?? actor, worlds = options.map(o => withCause(world, o.cause, thrown)), froze = worlds.map(w => ({ ...prepare(w, actor, goal, assets), goal }))
  const pass = (i, vel, n) => { try { return simulate(froze[i], { id: 1, vel }, seconds, false, n).score.pass } catch { return false } }, sure = (i, vel) => [1, 2, 4].every(n => pass(i, vel, n))
  const w = worlds[0], p = { count: budget, seconds, ...automaticLimits(w, goal, seconds) }, stand = standIn(w, assets, goal, actor)
  const search = notCovered(stand?.world ?? w, goal) ? null : new LaunchSearch(w, actor, goal, p, { net: null, trust: null, standIn: stand }), plain = search ? null : planner(w, goal, p)
  const rows = []; let best = null, seen = 0
  for (let round = 0; rows.length < budget && seen < want; round++) {
    if (!search && round > 2) break
    const batch = search ? search.next(4, rows) : plain(round, rows)
    if (!batch.length) break
    for (const a of batch) {
      if (rows.length >= budget || seen >= want) break
      const r = { ...simulate(froze[0], a, seconds), id: a.id, vel: a.vel }, good = r.score.pass && sure(0, a.vel)
      rows.push(r.score.pass && !good ? { ...r, score: { ...r.score, pass: false, loss: Math.max(.05, r.score.loss) } } : r)
      if (!good) continue
      seen++
      const works = options.map((o, i) => i === 0 || sure(i, a.vel)), chance = options.reduce((n, o, i) => n + (works[i] ? o.chance : 0), 0)
      if (!best || chance > best.chance + 1e-9) best = { vel: a.vel, chance, works, tries: rows.length }
      if (works.every(Boolean)) return best
    }
  }
  return best
}

// The push whose result differs most between the explanations that are left. Gentle ones win a tie.
export function tellingPush(world, options, clip, assets = new Map(), { tries = 36, seconds = 2 } = {}) {
  if (options.length < 2) return null
  const me = clip.bodies[0], fast = Math.max(2, Math.hypot(clip.launch.vel[0], clip.launch.vel[2])), times = Array.from({ length: 10 }, (_, i) => (i + 1) * seconds / 10), worlds = options.map(o => withCause(world, o.cause, me))
  const runners = new Runner(assets), sigma = Math.max(.004, 2 * clip.noise); let best = null
  for (let n = 1; n <= tries; n++) {
    const speed = fast * (.5 + halton(n, 2)), a = 2 * Math.PI * halton(n, 3), vel = [speed * Math.cos(a), Math.min(2.5, .6 * fast) * halton(n, 5), speed * Math.sin(a)].map(v => Number(v.toFixed(2)))
    const c = { launch: { body: me, vel }, times, bodies: clip.bodies }
    let tracks; try { tracks = worlds.map(w => runners.run(w, c)) } catch { continue }
    let score = 0, all = 0
    for (let i = 0; i < worlds.length; i++) for (let j = i + 1; j < worlds.length; j++) {
      let d = 0, m = 0
      tracks[i].forEach((t, k) => t.forEach((p, q) => { d += Math.min(.25, p.reduce((s, v, x) => s + (v - tracks[j][k][q][x]) ** 2, 0)); m++ }))
      // Seen clearly once it is well above the noise. Beyond that, larger does not help.
      const see = 1 - Math.exp(-d / m / (3 * sigma) ** 2), both = options[i].chance * options[j].chance
      score += both * see; all += both
    }
    const value = score / all - .004 * speed
    if (!best || value > best.value) best = { vel, value, tells: score / all }
  }
  return best
}

// A throw that stays clear of everything that can move, for as long as possible. What it shows is easy to read.
export function clearPush(world, clip, assets = new Map(), { tries = 96, seconds = 2, where = null } = {}) {
  const me = clip.bodies[0], o = world.items[me], fast = Math.max(1, Math.hypot(clip.launch.vel[0], clip.launch.vel[2])), runner = new Runner(assets), times = Array.from({ length: 20 }, (_, i) => (i + 1) * seconds / 20); let best = null
  for (let n = 1; n <= tries; n++) {
    const speed = fast * (.6 + .6 * halton(n, 2)), a = 2 * Math.PI * halton(n, 3), vel = [speed * Math.cos(a), .6 * fast * halton(n, 5), speed * Math.sin(a)].map(v => Number(v.toFixed(2))), c = { launch: { body: me, vel }, times, bodies: [me] }
    let path; try { path = runner.run(world, c)[0] } catch { continue }
    const free = weigh(world, { ...c, tracks: [path], noise: .001 }).knock / times.length
    // It should go through the place where the difference showed, and have clear time left after that.
    const gap = path.map(p => where ? Math.hypot(...p.map((v, k) => v - where[k])) : 0), at = gap.indexOf(Math.min(...gap)), long = Math.max(.05, Math.hypot(...path.at(-1).map((v, k) => v - o.pos[k]))), value = free + 1.2 * Math.exp(-4 * gap[at] / long) - (free * path.length < at + 5 ? .5 : 0)
    if (free > .35 && (!best || value > best.value)) best = { vel, value, tells: 1, clear: true }
  }
  return best
}
