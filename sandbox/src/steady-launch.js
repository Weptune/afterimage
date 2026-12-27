// When a model is opened, its weights, grip and bounce are guesses. Does the launch that was found depend on them? Try it in
// worlds in which the guesses are wrong, and look for another launch that holds in more of them.
import { compileScenario } from './scenario.js'
import { prepare } from './plan-search.js'
import { automaticLimits, planner } from './planner.js'
import { simulate } from './branches.js'
import { LaunchSearch, notCovered, standIn } from './world-model.js'

// How far such guesses were off for 16 scanned products with a known weight (guess divided by truth).
const RATIOS = [2.212, 6.39, 1.586, 6.607, .5351, .9729, 3.119, .9492, .9138, 3.327, 1.149, .9721, 1.427, 1.344, .3224, 1.097]
const random = seed => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296 }
// The same scene as it might really be. A ball that Afterimage added itself is known.
export function redraw(scene, actor, seed) {
  const next = random(seed), world = structuredClone(scene)
  world.items.forEach((o, i) => { const a = next(), b = next(), c = next(); if (i === actor && o.kind === 'Ball' && !o.asset) return; o.mass = Math.min(10000, Math.max(.001, o.mass / RATIOS[Math.floor(a * RATIOS.length)])); o.friction = Math.min(1, o.friction * 2 ** (2 * b - 1)); o.bounce = .5 * c })
  return world
}
// Returns { draws, first, best } where best is { vel, holds } or null when nothing holds in more worlds than the first.
export function steadier(scene, assets, actor, text, vel, { draws = 12, want = 5, budget = 96, seconds = 4, patience = 25000, tell = () => {} } = {}) {
  const goal = compileScenario(text, { engine: 'rapier', world: scene, actor }).goal, began = Date.now(), worlds = [], pass = (f, v, n = 1) => { try { return simulate(f, { id: 1, vel: v }, seconds, false, n).score.pass } catch { return false } }
  for (let n = 0; n < draws; n++) worlds.push({ ...prepare(redraw(scene, actor, 9001 + 7919 * n), actor, goal, assets), goal })
  const holds = v => worlds.reduce((n, f) => n + pass(f, v), 0), first = holds(vel); let best = null; tell(.2)
  if (first >= draws - 1) return { draws, first, best }
  const own = { ...prepare(scene, actor, goal, assets), goal }, p = { count: budget, seconds, ...automaticLimits(scene, goal, seconds) }, stand = standIn(scene, assets, goal, actor), search = notCovered(stand?.world ?? scene, goal) ? null : new LaunchSearch(scene, actor, goal, p, { net: null, trust: null, standIn: stand }), plain = search ? null : planner(scene, goal, p), rows = []
  let found = 0
  for (let round = 0; rows.length < budget && found < want && Date.now() - began < patience; round++) {
    if (!search && round > 2) break
    const batch = search ? search.next(4, rows) : plain(round, rows); if (!batch.length) break
    for (const a of batch) {
      if (rows.length >= budget || found >= want || Date.now() - began > patience) break
      const r = { ...simulate(own, a, seconds), id: a.id, vel: a.vel }, sure = r.score.pass && pass(own, a.vel, 2) && pass(own, a.vel, 4)
      rows.push(r.score.pass && !sure ? { ...r, score: { ...r.score, pass: false, loss: Math.max(.05, r.score.loss) } } : r); tell(.2 + .8 * Math.max(rows.length / budget, found / want))
      if (!sure) continue
      found++; const n = holds(a.vel); if (n > Math.max(first + 1, best?.holds ?? 0)) best = { vel: [...a.vel], holds: n }
      if (best?.holds === draws) return { draws, first, best }
    }
  }
  return { draws, first, best }
}
