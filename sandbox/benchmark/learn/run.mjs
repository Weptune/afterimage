// Does one short recording of an unfamiliar room help with goals nobody has tried in it?
//   node benchmark/learn/run.mjs FIRST COUNT [--out file.json] [--noise 0.003] [--seconds 2] [--no-goals]
import { writeFileSync } from 'node:fs'
import { initPhysics } from '../../src/physics.js'
import { KINDS, Runner, describe, explain, roughness, withCause } from '../../src/learn.js'
import { simulate } from '../../src/branches.js'
import { prepare } from '../../src/plan-search.js'
import { compileScenario } from '../../src/scenario.js'
import { solve } from '../opened/solve.mjs'
import { alternatives, planEither, tellingPush } from '../../src/learn-plan.js'
import { hiddenWorld, normal, random } from './worlds.mjs'

const [first, count, ...rest] = process.argv.slice(2), flag = n => { const i = rest.indexOf('--' + n); return i < 0 ? null : rest[i + 1] }
const noise = Number(flag('noise') ?? .003), seconds = Number(flag('seconds') ?? 2), rows = []
await initPhysics()
const SHOW = ['default', 'fitted', 'learned', 'either', ...rest.includes('--second') ? ['chance', 'telling'] : [], 'truth']
const ORDINARY = ['weight', 'friction', 'bounce', 'roll', 'gravity']
const mid = a => { const s = [...a].sort((x, y) => x - y); return s.length ? s[s.length >> 1] : null }

// Does this launch do it in the real room, at all three rates?
export function holds(world, text, vel) {
  const goal = compileScenario(text, { engine: 'rapier', world, actor: 0 }).goal, frozen = { ...prepare(world, 0, goal), goal }
  return [1, 2, 4].every(n => simulate(frozen, { id: 1, vel }, 4, false, n).score.pass)
}
function goals(world, seed) {
  const next = random(seed * 31 + 9), a = world.items.slice(1).map(o => 'the ' + o.name.toLowerCase()), pick = () => a.splice(Math.floor(next() * a.length), 1)[0], [x, y, z] = [pick(), pick(), pick()]
  return [`Hit ${x} without touching ${y}`, `Finish within 30 cm of ${y}`, `Hit ${z}`]
}
for (let seed = Number(first); seed < Number(first) + Number(count); seed++) {
  const { world, cause, launch, later } = hiddenWorld(seed), truth = withCause(world, cause), runner = new Runner(), shake = normal(random(seed * 101)), times = Array.from({ length: Math.round(30 * seconds) }, (_, i) => (i + 1) / 30)
  const bodies = world.items.map((o, i) => i).filter(i => world.items[i].dynamic), clip = { launch: { body: 0, vel: launch }, times, bodies }, real = runner.run(truth, clip), usual = runner.run(world, clip)
  clip.tracks = real.map(t => t.map(p => p.map(v => v + noise * shake()))); clip.noise = roughness(clip)
  const shift = Math.max(...real.map((t, k) => Math.hypot(...t.at(-1).map((v, j) => v - usual[k].at(-1)[j])))), t = performance.now()
  const got = await explain(world, [clip]), took = performance.now() - t, learned = withCause(world, got.found[0].cause)
  const plain = await explain(world, [clip], new Map(), { only: ORDINARY }), fitted = withCause(world, plain.found[0].cause)
  // Film one more push: the one that tells the explanations apart, or a random one.
  const film = vel => { const c = { launch: { body: 0, vel }, times, bodies }; c.tracks = runner.run(truth, c).map(t => t.map(p => p.map(v => v + noise * shake()))); c.noise = roughness(c); return c }
  const ways = alternatives(world, [clip], got.found), telling = rest.includes('--second') ? tellingPush(world, ways, clip) : null, second = {}
  if (rest.includes('--second')) for (const [name, vel] of [['telling', telling?.vel], ['chance', later[0]]]) {
    if (!vel) { second[name] = { found: got.found, ways, world: learned }; continue }
    const c = [clip, film(vel)], g = await explain(world, c, new Map(), { from: got.found.map(f => f.cause) })
    second[name] = { found: g.found, ways: alternatives(world, c, g.found), world: withCause(world, g.found[0].cause) }
  }
  // How far off is the ball at the end of launches nobody has seen?
  const miss = w => mid(later.map(vel => { const c = { launch: { body: 0, vel }, times: [1, 2, 3], bodies: [0] }, a = runner.run(truth, c)[0][2], b = runner.run(w, c)[0][2]; return Math.hypot(...a.map((v, k) => v - b[k])) }))
  const row = { seed, cause, shift, ms: Math.round(took), explained: got.explained, off: got.found[0].off, before: got.before, found: got.found.map(f => ({ cause: f.cause, chance: f.chance })), plain: plain.found[0].cause, miss: { default: miss(world), fitted: miss(fitted), learned: miss(learned), ...Object.fromEntries(Object.entries(second).map(([k, v]) => [k, miss(v.world)])) }, ways: ways.length, push: telling, second: Object.fromEntries(Object.entries(second).map(([k, v]) => [k, { cause: v.found[0].cause, ways: v.ways.length }])), goals: [] }
  if (!rest.includes('--no-goals')) for (const text of goals(world, seed)) {
    const g = { goal: text }
    for (const [name, w] of [['default', world], ['fitted', fitted], ['learned', learned], ['truth', truth]]) {
      const s = await solve(w, new Map(), 0, text, 96); g[name] = s.solved && (name === 'truth' || holds(truth, text, s.vel))
    }
    const either = (w, name) => { const goal = compileScenario(text, { engine: 'rapier', world, actor: 0 }).goal, b = planEither(world, w, 0, goal, new Map(), { budget: 96, clip }); g[name] = !!b && holds(truth, text, b.vel); g[name + 'Sure'] = b?.chance ?? 0 }
    either(ways, 'either')
    for (const [name, v] of Object.entries(second)) either(v.ways, name)
    row.goals.push(g)
  }
  rows.push(row)
  console.log(seed, cause.map(c => c.kind).join('+') || 'nothing', '| found', got.found.slice(0, 2).map(f => (f.cause.map(c => c.kind).join('+') || 'nothing') + ' ' + f.chance.toFixed(2)).join(', '), '| shift', shift.toFixed(2), 'm | miss', Object.values(row.miss).map(v => v.toFixed(2)).join(' '), '|', (took / 1000).toFixed(1), 's |', row.goals.map(g => SHOW.map(k => g[k] ? 'Y' : '.').join('')).join(' '))
  if (flag('out')) writeFileSync(flag('out'), JSON.stringify(rows, null, 1) + '\n')
}
const all = rows.flatMap(r => r.goals), total = k => all.filter(g => g[k]).length
console.log(`\n${rows.length} rooms, ${all.length} goals, one launch each. Solved: ` + SHOW.map(k => k + ' ' + total(k)).join(', '))
console.log('Median miss on new launches: ' + Object.keys(rows[0].miss).map(k => k + ' ' + (100 * mid(rows.map(r => r.miss[k]))).toFixed(1) + ' cm').join(', '))
