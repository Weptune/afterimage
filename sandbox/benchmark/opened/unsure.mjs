// Does an answer survive when the guessed weights, friction and bounce are wrong? See UNSURE-PROTOCOL.md.
import { compileScenario } from '../../src/scenario.js'
import { prepare } from '../../src/plan-search.js'
import { automaticLimits, planner } from '../../src/planner.js'
import { simulate } from '../../src/branches.js'
import { LaunchSearch, notCovered, standIn } from '../../src/world-model.js'

export const RATIOS = [2.212, 6.39, 1.586, 6.607, .5351, .9729, 3.119, .9492, .9138, 3.327, 1.149, .9721, 1.427, 1.344, .3224, 1.097]
export const CONDITIONS = ['nudge', 'weight', 'friction', 'bounce', 'all']
const random = seed => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296 }

// The same scene with the values it might really have.
export function redraw(scene, actor, condition, seed) {
  const next = random(seed), world = structuredClone(scene)
  world.items.forEach((o, i) => {
    // Always take the same three numbers, so that conditions share their draws.
    const a = next(), b = next(), c = next()
    if (i === actor && o.kind === 'Ball' && !o.asset) return
    if (condition === 'nudge') o.mass *= .98 + .04 * a
    if (condition === 'weight' || condition === 'all') o.mass = Math.min(10000, Math.max(.001, o.mass / RATIOS[Math.floor(a * RATIOS.length)]))
    if (condition === 'friction' || condition === 'all') o.friction = Math.min(1, o.friction * 2 ** (2 * b - 1))
    if (condition === 'bounce' || condition === 'all') o.bounce = .5 * c
  })
  return world
}

// Launches that hold at all three rates, in the order the app would find them.
export function candidates(scene, assets, actor, goal, { budget = 128, want = 6, seconds = 4 } = {}) {
  const frozen = { ...prepare(scene, actor, goal, assets), goal }, rows = [], found = [], range = automaticLimits(scene, goal, seconds)
  const holds = vel => [2, 4].every(n => simulate(frozen, { id: 1, vel }, seconds, false, n).score.pass)
  const p = { count: budget, seconds, ...range }, stand = standIn(scene, assets, goal, actor), search = notCovered(stand?.world ?? scene, goal) ? null : new LaunchSearch(scene, actor, goal, p, { net: null, trust: null, standIn: stand }), plain = search ? null : planner(scene, goal, p)
  for (let round = 0; rows.length < budget && found.length < want; round++) {
    if (!search && round > 2) break
    const batch = search ? search.next(4, rows) : plain(round, rows)
    if (!batch.length) break
    for (const a of batch) {
      if (rows.length >= budget || found.length >= want) break
      const r = { ...simulate(frozen, a, seconds), id: a.id, vel: a.vel }, sure = r.score.pass && holds(a.vel)
      rows.push(r.score.pass && !sure ? { ...r, score: { ...r.score, pass: false, loss: Math.max(.05, r.score.loss) } } : r)
      if (sure) found.push({ vel: a.vel, tries: rows.length })
    }
  }
  return found
}

export function study(scene, assets, actor, text, seed, { draws = 32, pick = 16, seconds = 4 } = {}) {
  const goal = compileScenario(text, { engine: 'rapier', world: scene, actor }).goal, t = performance.now(), list = candidates(scene, assets, actor, goal)
  if (!list.length) return { goal: text, solved: false }
  const at = (condition, n) => { const w = redraw(scene, actor, condition, seed + 7919 * n); return { w, frozen: { ...prepare(w, actor, goal, assets), goal } } }
  const works = ({ frozen }, vel) => [1, 2, 4].every(n => simulate(frozen, { id: 1, vel }, seconds, false, n).score.pass)
  const out = { goal: text, solved: true, tries: list[0].tries, launches: list.length, first: {}, steady: {}, chosen: {}, informed: {} }
  for (const condition of CONDITIONS) {
    let best = 0
    const full = condition === 'weight' || condition === 'all'
    if (full && list.length > 1) {
      const score = list.map(() => 0)
      for (let n = 0; n < pick; n++) { const d = at(condition, 1000 + n); list.forEach((c, i) => { score[i] += simulate(d.frozen, { id: 1, vel: c.vel }, seconds).score.pass ? 1 : 0 }) }
      best = score.indexOf(Math.max(...score))
    }
    const first = [], steady = [], informed = []
    for (let n = 0; n < draws; n++) {
      const d = at(condition, n), a = works(d, list[0].vel)
      first.push(+a)
      if (!full) continue
      const b = best ? works(d, list[best].vel) : a
      steady.push(+b)
      informed.push(+(a || b || list.some((c, i) => i && i !== best && works(d, c.vel)) || candidates(d.w, assets, actor, goal, { want: 1 }).length > 0))
    }
    out.first[condition] = first.join('')
    if (full) { out.steady[condition] = steady.join(''); out.informed[condition] = informed.join(''); out.chosen[condition] = best }
  }
  return { ...out, ms: Math.round(performance.now() - t) }
}
