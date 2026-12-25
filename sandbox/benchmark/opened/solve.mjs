// Search one goal the way "Find one" does, and count the tries until a launch holds at all three rates.
import { compileScenario } from '../../src/scenario.js'
import { prepare } from '../../src/plan-search.js'
import { automaticLimits, planner } from '../../src/planner.js'
import { simulate } from '../../src/branches.js'
import { LaunchSearch, notCovered, standIn } from '../../src/world-model.js'

export async function solve(scene, assets, actor, text, budget = 128, seconds = 4, order = 'auto') {
  let goal
  try { goal = compileScenario(text, { engine: 'rapier', world: scene, actor }).goal } catch (e) { return { solved: false, why: 'not understood: ' + e.message.slice(0, 120), tries: 0, ms: 0 } }
  const frozen = { ...prepare(scene, actor, goal, assets), goal }, t = performance.now(), rows = [], holds = vel => [2, 4].every(n => simulate(frozen, { id: 1, vel }, seconds, false, n).score.pass)
  const done = (vel, by) => ({ solved: !!vel, by, tries: rows.length, passed: rows.filter(r => r.score.pass).length, ...(vel ? { vel: vel.map(v => Number(v.toFixed(3))) } : { why: rows.some(r => r.score.pass) ? 'none held at all rates' : 'no launch worked' }), ms: Math.round(performance.now() - t) })
  const range = automaticLimits(scene, goal, seconds)
  if (order !== 'planner') {
    const stand = standIn(scene, assets, goal, actor)
    if (!notCovered(stand?.world ?? scene, goal)) {
      const search = new LaunchSearch(scene, actor, goal, { count: budget, seconds, ...range }, { net: null, trust: null, standIn: stand, ...(order === 'forecast' ? { after: Infinity } : {}) })
      while (rows.length < budget) {
        const batch = search.next(4, rows)
        if (!batch.length) break
        for (const a of batch) {
          const r = { ...simulate(frozen, a, seconds), id: a.id, vel: a.vel }, sure = r.score.pass && holds(a.vel)
          // One that only works at one rate is no better than a miss.
          rows.push(r.score.pass && !sure ? { ...r, score: { ...r.score, pass: false, loss: Math.max(.05, r.score.loss) }, once: true } : r)
          if (sure) return done(a.vel, 'forecast')
        }
      }
      return done(null, 'forecast')
    }
  }
  const next = planner(scene, goal, { count: budget, seconds, ...range })
  for (let round = 0; round < 3 && rows.length < budget; round++) {
    const batch = next(round, rows)
    if (!batch.length) break
    for (const a of batch) {
      const r = { ...simulate(frozen, a, seconds), id: a.id, vel: a.vel }
      rows.push(r)
      if (r.score.pass && holds(a.vel)) return done(a.vel, 'planner')
    }
  }
  return done(null, 'planner')
}
