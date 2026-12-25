// Effects: springs, ropes, joints with limits and motors. Each check runs at 120,
// 240 and 480 Hz and is compared with the formula from a textbook where there is one.
// Usage: node effects.test.mjs [section ...]
import assert from 'node:assert/strict'
import { initPhysics } from './src/physics.js'
import { Simulation } from './src/runtime.js'
import { createView, make, sample } from './src/world.js'
import { emptySystems, removeBody } from './src/systems.js'
import { effectInterventions, keepEffects } from './src/effects.js'
import { freeze, simulate, checkSensitivity, sameOutcome } from './src/branches.js'
import { automaticLimits, planner, bestFirst } from './src/planner.js'
import { compileScenario } from './src/scenario.js'
import { compileScene } from './src/scene-ir.js'
import { validate, serialize, deserialize } from './src/document.js'
import { serializeWorld, readWorld, project } from './src/interchange.js'
import { localSceneWriter, detectUnsupportedPhysics, buildAiAssistantPrompt } from './src/scene-writers.js'
import { EFFECT_SCENES } from './src/scene-examples-effects.js'

await initPhysics()
const none = new Map(), rates = [1, 2, 4]
const viewsOf = w => new Map(w.items.map(o => [o.id, createView(o, none)]))
const fixed = (id, pos, size, o = {}) => make('Box', pos, { id, name: id, size, dynamic: false, ...o })
const box = (id, pos, size, o = {}) => fixed(id, pos, size, { dynamic: true, ...o })
const ball = (id, pos, d, o = {}) => make('Ball', pos, { id, name: id, size: [d, d, d], ...o })
const lab = (items, systems, o = {}) => ({ ...sample('empty'), floor: false, ...o, items, systems: { ...emptySystems(), ...systems } })
const turnZ = p => 2 * Math.atan2(p[5], p[6])

function freezeWorld(world, actor) {
  const sim = new Simulation(world, none, viewsOf(world))
  try { return structuredClone(freeze(sim, world, actor)) } finally { sim.free() }
}
// Runs one launch. at(t, k) is the pose of the k-th moving body.
function run(world, actor, vel, seconds, rate = 1) {
  const frozen = freezeWorld(world, actor), n = frozen.dynamic.length
  const row = simulate(frozen, { id: 1, vel }, seconds, true, rate)
  return { row, at: (t, k = 0) => { const f = (Math.round(t * 60) * n + k) * 7; return row.poses.subarray(f, f + 7) } }
}
const near = (value, exact, tol, what) => {
  assert(Math.abs(value - exact) <= tol, `${what}: got ${value}, expected ${exact} ± ${tol}`)
  return value
}
const show = (what, values, exact) => console.log(`  ${what}: ${values.map(v => +v.toFixed(4)).join(' / ')}${exact === undefined ? '' : ` (formula ${+exact.toFixed(4)})`}`)
// Mean time between upward crossings of a level.
function period(ys, level) {
  const t = []
  for (let i = 1; i < ys.length; i++) if (ys[i - 1] < level && ys[i] >= level) t.push((i - 1 + (level - ys[i - 1]) / (ys[i] - ys[i - 1])) / 60)
  return (t.at(-1) - t[0]) / (t.length - 1)
}

// Play, scrub back and freeze halfway must all land on the same poses.
function replays(world, actor, vel, seconds, what) {
  world = structuredClone(world)
  world.items[actor].vel = vel
  const sim = new Simulation(world, none, viewsOf(world))
  try {
    const frozen = structuredClone(freeze(sim, world, actor)), n = frozen.dynamic.length
    const row = simulate(frozen, { id: 1, vel }, seconds, true)
    assert(sameOutcome(row, simulate(frozen, { id: 1, vel }, seconds, true)), what + ': repeat differs')
    const half = seconds * 30
    let middle, launch
    for (let f = 1; f <= seconds * 60; f++) {
      sim.step()
      for (const [j, [i]] of frozen.dynamic.entries()) {
        assert.deepEqual(sim.frames[f].slice(i * 13, i * 13 + 7), row.poses.slice((f * n + j) * 7, (f * n + j) * 7 + 7), `${what}: live play and replay differ at frame ${f}`)
      }
      if (f === half) {
        middle = structuredClone(freeze(sim, world, actor))
        const v = sim.bodies.get(world.items[actor].id).linvel()
        launch = [v.x, v.y, v.z]
      }
    }
    const rest = simulate(middle, { id: 1, vel: launch }, seconds / 2, true)
    assert.deepEqual([...rest.end], [...row.end], what + ': freezing halfway changed the ending')
    const last = sim.frames.at(-1)
    sim.seek(half)
    for (let f = half; f < seconds * 60; f++) sim.step()
    // A rewind keeps poses and effect state but not Rapier's contact history, with or
    // without effects, so a tumbling body may come to rest a little elsewhere.
    const again = sim.frames.at(-1)
    for (let i = 0; i < last.length; i += 13) {
      const off = Math.hypot(last[i] - again[i], last[i + 1] - again[i + 1], last[i + 2] - again[i + 2])
      assert(off < .1, `${what}: rewind moved the ending by ${off} m`)
    }
  } finally { sim.free() }
}

async function roundTrip(world, what) {
  const saved = (await deserialize(new Blob([await serialize(world, none)]))).scene
  assert.deepEqual(saved.systems, world.systems, what + ': save and load')
  const shared = await readWorld(JSON.parse(await serializeWorld(world, none)))
  assert.deepEqual(project(shared.world, shared.assets).systems, world.systems, what + ': .aiworld')
  const vel = [1, 1, 0], actor = world.items.findIndex(o => o.dynamic)
  assert.equal(run(saved, actor, vel, 1).row.checksum, run(world, actor, vel, 1).row.checksum, what + ': saved world plays differently')
}

// The search a person gets: 255 launches, then the same launch at all three rates.
function solve(id, { min = 1 } = {}) {
  const scene = compileScene(EFFECT_SCENES.find(s => s.id === id).spec)
  const { world, actor, goal, goalChecks, seconds } = scene
  const frozen = freezeWorld(world, actor)
  frozen.goal = compileScenario(goal, { engine: 'rapier', world, actor, ...(goalChecks ? { goalChecks } : {}) }).goal
  const next = planner(world, frozen.goal, { count: 256, seconds, ...automaticLimits(world, frozen.goal, seconds) })
  const rows = []
  for (let round = 0; round < 3; round++) for (const a of next(round, rows)) rows.push(simulate(frozen, a, seconds))
  const passing = rows.slice(1).filter(r => r.score.pass).sort(bestFirst)
  let stable = null, tried = 0
  for (const r of passing.slice(0, 10)) {
    tried++
    if (checkSensitivity(frozen, simulate(frozen, r, seconds, true), seconds).every(t => !t.goalChanged)) { stable = r; break }
  }
  console.log(`  ${id}: ${passing.length}/255 launches reach the goal, launch ${tried} holds at 120/240/480 Hz: ${Boolean(stable)}`)
  assert(passing.length >= min && stable, id + ' has no launch that holds at every rate')
  const still = simulate(frozen, { id: 0, vel: [0, 0, 0] }, seconds)
  assert(!still.score.pass, id + ' is met without any launch')
  return { ...scene, frozen, row: stable, still }
}
const intervene = (world, id) => {
  const w = structuredClone(world), found = effectInterventions(world).find(i => i.id === id)
  assert(found, 'No what-if named ' + id + ' among ' + effectInterventions(world).map(i => i.id))
  const result = found.apply(w)
  assert(result.ok && !result.noOp && result.summary, id)
  validate(w, none)
  return w
}
const sections = {}

sections.links = async () => {
  const spring = (damping = 0) => lab([ball('m', [0, 3, 0], .3, { mass: 2 }), fixed('top', [0, 5, 0], [.2, .2, .2])], {
    links: [{ id: 's', type: 'spring', a: 'm', b: 'top', anchorA: [0, 0, 0], anchorB: [0, 0, 0], stiffness: 50, restLength: 1.4, damping }] })
  const exact = 2 * Math.PI * Math.sqrt(2 / 50), level = 5 - 1.4 - 2 * 9.81 / 50
  show('spring period s', rates.map(r => {
    const { at } = run(spring(), 0, [0, 0, 0], 10, r), ys = Array.from({ length: 601 }, (_, f) => at(f / 60)[1])
    near(level - Math.min(...ys.slice(-90)), .2076, .002, 'undamped spring keeps its swing')
    return near(period(ys, level), exact, .001, 'spring period')
  }), exact)
  // m = 2, c = 4: decay rate c / 2m = 1, frequency sqrt(25 - 1).
  const w = Math.sqrt(24), damped = level - .20762 * Math.exp(-1) * (Math.cos(w) + Math.sin(w) / w)
  show('damped spring height at 1 s', rates.map(r => near(run(spring(4), 0, [0, 0, 0], 1, r).at(1)[1], damped, .004, 'damped spring')), damped)

  const L = 2, angle = .1
  const pendulum = lab([ball('m', [L * Math.sin(angle), 5 - L * Math.cos(angle), 0], .02, { mass: 2 }), fixed('top', [0, 5, 0], [.2, .2, .2])], {
    links: [{ id: 'r', type: 'rope', a: 'm', b: 'top', anchorA: [0, 0, 0], anchorB: [0, 0, 0], length: L }] })
  const swing = 2 * Math.PI * Math.sqrt(L / 9.81) * (1 + angle ** 2 / 16)
  show('rope pendulum period s', rates.map(r => {
    const { at } = run(pendulum, 0, [0, 0, 0], 10, r)
    const p = at(10)
    near(Math.hypot(p[0], p[1] - 5), L, .001, 'rope length')
    return near(period(Array.from({ length: 601 }, (_, f) => at(f / 60)[0]), 0), swing, .001, 'rope period')
  }), swing)
  // Slack: free fall until the rope is taut, then held at its length.
  const slack = structuredClone(pendulum)
  slack.items[0].pos = [0, 4.5, 0]
  show('slack rope: height at 0.4 s', rates.map(r => {
    const { at } = run(slack, 0, [0, 0, 0], 3, r)
    near(at(3)[1], 3, .002, 'slack rope catches')
    return near(at(.4)[1], 4.5 - .5 * 9.81 * .16, .03, 'slack rope falls freely')
  }), 4.5 - .5 * 9.81 * .16)

  const rod = (joint, gravity = 9.81) => lab([box('rod', [.5, 5, 0], [1, .1, .1], { mass: 3 }), fixed('post', [0, 5, 0], [.2, .2, .2])],
    { joints: [{ id: 'j', type: 'hinge', a: 'rod', b: 'post', anchorA: [-.5, 0, 0], anchorB: [0, 0, 0], ...(joint.type && joint.type !== 'hinge' && joint.type !== 'slider' ? {} : { axis: [0, 0, 1] }), ...joint }] }, { gravity })
  for (const own of [{}, { breakForce: 1e8 }]) {
    const name = own.breakForce ? 'breakable ' : ''
    show(name + 'hinge limit -30: rest angle', rates.map(r => near(turnZ(run(rod({ limits: [-Math.PI / 6, 1], ...own }), 0, [0, 0, 0], 3, r).at(3)) * 180 / Math.PI, -30, .1, 'limit')), -30)
    show(name + 'hinge motor rad/s', rates.map(r => {
      const { at } = run(rod({ motor: { speed: 2, maxForce: 10 }, ...own }, 0), 0, [0, 0, 0], 2, r)
      return near(turnZ(at(1.5)) - turnZ(at(.5)), 2, .003, 'motor speed')
    }), 2)
    const inertia = 3 * 1.01 / 12 + 3 * .25
    show(name + 'hinge motor, 0.5 N·m for 1 s: angle', rates.map(r => near(turnZ(run(rod({ motor: { speed: 20, maxForce: .5 }, ...own }, 0), 0, [0, 0, 0], 1, r).at(1)), .25 / inertia, .003, 'motor torque')), .25 / inertia)
    show(name + 'slider stops at 1.5 m', rates.map(r => {
      const p = run(rod({ type: 'slider', axis: [1, 0, 0], limits: [0, 1.5], motor: { speed: 1, maxForce: 50 }, ...own }), 0, [0, 0, 0], 3, r).at(3)
      near(p[1], 5, .002, 'slider carries weight')
      return near(p[0] - .5, 1.5, .002, 'slider limit')
    }), 1.5)
    rates.forEach(r => near(run(rod({ type: 'fixed', ...own }), 0, [0, 0, 0], 2, r).at(2)[1], 5, .002, 'fixed joint'))
  }

  const chained = compileScene({
    format: 'afterimage-scene', version: 1, name: 'Chain', actor: 'load', goal: 'Travel 1 m',
    parts: [{ id: 'beam', kind: 'box', pos: [0, 5, 0], size: [1, .2, .2] }, { id: 'load', kind: 'ball', pos: [0, 2.88, 0], radius: .22, dynamic: true, mass: 5 }],
    repeats: [{ kind: 'chain', id: 'chain', start: [0, 4.9, 0], from: 'beam', to: 'load', count: 6, linkLength: .3 }],
  }).world
  assert.equal(chained.systems.joints.length, 7)
  show('chain with a 5 kg load: height at 2 s', rates.map(r => near(run(chained, 1, [0, 0, 0], 2, r).at(2, 0)[1], 2.88, .012, 'chain')), 2.88)
  // The axis is given in world directions, also for parts that start turned.
  const turned = compileScene({
    format: 'afterimage-scene', version: 1, name: 'Turned', actor: 'arm', goal: 'Travel 1 m',
    parts: [{ id: 'arm', kind: 'box', pos: [0, 2, .6], rot: [0, 90, 0], size: [1, .1, .1], dynamic: true, expectMotion: true }, { id: 'post', kind: 'box', pos: [0, 2, 0], size: [.1, .1, .1] }],
    joints: [{ type: 'hinge', a: 'arm', b: 'post', pivot: [0, 2, 0], axis: [1, 0, 0], limits: [0, 45] }],
  })
  const low = run(turned.world, 0, [0, 0, 0], 3).at(3)
  near(Math.atan2(2 - low[1], low[2]) * 180 / Math.PI, 45, .3, 'turned hinge limit')

  const { world, row, frozen, actor } = solve('rope_wrecker')
  replays(world, actor, row.vel, 2, 'rope world')
  replays(chained, 1, [2, 0, 0], 2, 'chain')
  replays(spring(1), 0, [1, 0, 0], 2, 'spring')
  await roundTrip(world, 'rope world')
  await roundTrip(chained, 'chain')
  const cut = intervene(world, 'cut-links')
  const f = { ...freezeWorld(cut, actor), goal: frozen.goal }
  const end = simulate(f, row, 4, true).end
  assert(end[1] < .35, 'cutting the rope drops the ball')
  const without = structuredClone(world)
  removeBody(without, 'beam')
  assert.equal(without.systems.links.length, 0)
  assert(without.items.every(o => !o.detail), 'drawing notes go with the rope')

  await builds('A heavy ball hangs from a beam on a 2 m rope next to a stack of 3 crates. Move at least 2 crates.', w => w.systems.links.length === 1)
  await builds('A ball hangs on a 1.5 m long chain near a target. Hit the target.', w => w.systems.joints.length === 6)
  for (const [bad, why] of [
    [s => { s.links = [{ type: 'rope', a: 'beam', b: 'nothing' }] }, /two different parts/],
    [s => { s.links = [{ type: 'rope', a: 'ball', b: 'beam', length: 1 }] }, /ends start/],
    [s => { s.links = [{ type: 'elastic', a: 'ball', b: 'beam' }] }, /"rope" or "spring"/],
    [s => { s.joints = [{ type: 'fixed', a: 'ball', b: 'beam', motor: { speed: 1 } }] }, /hinge or a slider/],
    [s => { s.joints = [{ type: 'hinge', a: 'ball', b: 'beam', limits: [10, 40] }] }, /starting pose is 0/],
  ]) {
    const spec = structuredClone(EFFECT_SCENES[0].spec)
    bad(spec)
    assert.throws(() => compileScene(spec), why)
  }
}

sections.breaking = async () => {
  const hung = limit => lab([ball('m', [0, 3, 0], .3, { mass: 2 }), fixed('top', [0, 5, 0], [.2, .2, .2])],
    { links: [{ id: 'r', type: 'rope', a: 'm', b: 'top', anchorA: [0, 0, 0], anchorB: [0, 0, 0], length: 2, breakForce: limit }] })
  // 2 kg pulls with 19.62 N.
  for (const r of rates) {
    near(run(hung(20), 0, [0, 0, 0], 2, r).at(2)[1], 3, .001, 'rope above the load holds')
    assert(run(hung(19.2), 0, [0, 0, 0], 2, r).at(2)[1] < -10, 'rope below the load breaks')
  }
  // A 2 kg ball at 5 m/s meets a 300 N rope: it loses 300 N x 1/60 s = 5 N·s.
  const jerk = lab([ball('m', [1, 5, 0], .1, { mass: 2 }), fixed('top', [0, 5, 0], [.2, .2, .2])],
    { links: [{ id: 'r', type: 'rope', a: 'm', b: 'top', anchorA: [0, 0, 0], anchorB: [0, 0, 0], length: 2, breakForce: 300 }] }, { gravity: 0 })
  show('speed after snapping a 300 N rope', rates.map(r => {
    const { at } = run(jerk, 0, [5, 0, 0], 2, r)
    return near(at(2)[0] - at(1)[0], 2.5, .01, 'snap speed')
  }), 2.5)
  // A 3 kg arm loads its weld with 3 g x 0.5 m = 14.7 N·m.
  const arm = limit => lab([box('rod', [.5, 5, 0], [1, .1, .1], { mass: 3 }), fixed('post', [0, 5, 0], [.2, .2, .2])],
    { joints: [{ id: 'j', type: 'fixed', a: 'rod', b: 'post', anchorA: [-.5, 0, 0], anchorB: [0, 0, 0], breakTorque: limit }] })
  for (const r of rates) {
    near(run(arm(15), 0, [0, 0, 0], 2, r).at(2)[1], 5, .002, 'weld holds')
    assert(run(arm(14.2), 0, [0, 0, 0], 2, r).at(2)[1] < 0, 'weld breaks')
  }

  const { world, actor, row, frozen } = solve('snap_rope')
  show('break time s', rates.map(r => Number(simulate(frozen, row, 4, false, r).score.tests[0].detail.match(/at ([\d.]+) s/)[1])))
  replays(world, actor, row.vel, 2, 'snapped rope')
  await roundTrip(world, 'breakable rope')
  const strong = { ...freezeWorld(intervene(world, 'unbreakable'), actor), goal: frozen.goal }
  assert(!simulate(strong, row, 4).score.pass, 'an unbreakable rope must hold')
  assert(simulate({ ...freezeWorld(intervene(world, 'half-strength'), actor), goal: frozen.goal }, row, 4).score.pass)
  // Keeping a paused pose after the snap must not tie the rope again.
  const kept = structuredClone(world), sim = new Simulation(kept, none, viewsOf(kept))
  sim.bodies.get('ball').setLinvel({ x: row.vel[0], y: row.vel[1], z: row.vel[2] }, true)
  for (let i = 0; i < 180; i++) sim.step()
  const state = sim.motion.effects.capture()
  for (const o of kept.items) { const p = sim.bodies.get(o.id).translation(); o.pos = [p.x, p.y, p.z] }
  sim.free()
  assert(state.broken.crate_rope > 1)
  assert.throws(() => freezeWorld(kept, actor), /shorter than the gap/)
  keepEffects(kept, state)
  assert.equal(kept.systems.links.length, 0)
  freezeWorld(kept, actor)
  const parse = text => compileScenario(text, { engine: 'rapier', world, actor }).goal.rules[0]
  assert.deepEqual(parse('Break the rope within 3 seconds').deadline, 3)
  assert.equal(parse('Use the ball to snap the rope').kind, 'broken')
  assert.throws(() => parse('Break the crate'), /cannot shatter/)
  const never = structuredClone(EFFECT_SCENES.find(s => s.id === 'snap_rope').spec)
  delete never.parts[3].place.breakForce
  assert.throws(() => compileScene(never), /no break limit/)
  never.parts[3].place.breakForce = 40
  assert.throws(() => compileScene(never), /fell/, 'a rope weaker than its load fails the settle test')
}

sections.water = async () => {
  const sea = (item, more = {}, opts) => lab([item], { water: [{ id: 'w', center: [0, 0, 0], size: [40, 40, 40], density: 1000, ...more }] }, opts)
  // Water surface at y = 20. A floating body is under water by its density ratio.
  for (const [name, item, depth] of [
    ['box, density 400', box('b', [0, 20.3, 0], [1, 1, 1], { mass: 400 }), p => 20 - (p[1] - .5)],
    ['flat raft, density 700', box('b', [0, 20.1, 0], [2, .4, 1.4], { mass: 700 * 1.12 }), p => (20 - (p[1] - .2)) / .4],
  ]) show('share under water, ' + name, rates.map(r => near(depth(run(sea(item), 0, [0, 0, 0], 10, r).at(10)), Number(name.match(/\d+$/)[0]) / 1000, .006, name)), Number(name.match(/\d+$/)[0]) / 1000)
  // A half-density ball floats at its centre, an upright cylinder at its ratio.
  show('ball, density 500: centre above surface', rates.map(r => near(run(sea(ball('b', [0, 20.2, 0], .6, { mass: 500 * Math.PI * .216 / 6 })), 0, [0, 0, 0], 10, r).at(10)[1] - 20, 0, .003, 'ball')), 0)
  for (const kind of ['Cylinder', 'Cone', 'Ramp']) {
    const size = [.8, .6, .8], volume = { Cylinder: Math.PI * .16 * .6, Cone: Math.PI * .16 * .2, Ramp: .5 * .8 * .6 * .8 }[kind]
    const it = make(kind, [0, 20, 0], { id: 'b', name: kind, size, dynamic: true, mass: 500 * volume })
    const f = freezeWorld(sea(it), 0)
    f.goal = { actor: 0, rules: [{ kind: 'floats', subject: 0, water: { center: [0, 0, 0], size: [40, 40, 40] } }] }
    const t = simulate(f, { id: 1, vel: [0, 0, 0] }, 10).score.tests[0]
    assert(t.pass && Math.abs(parseInt(t.detail) - 50) <= 1, kind + ' of density 500 must float half under: ' + t.detail)
  }
  // Terminal speed: (ρ - ρw) V g = ½ ρw Cd A v².
  const R = .1, vt = Math.sqrt(2 * 1000 * (4 / 3 * R) * 9.81 / (1000 * .47))
  show('sinking ball, density 2000: speed', rates.map(r => {
    const { at } = run(sea(ball('b', [0, 15, 0], 2 * R, { mass: 2000 * 4 / 3 * Math.PI * R ** 3 })), 0, [0, 0, 0], 4, r)
    return near((at(3)[1] - at(4)[1]), vt, .024 / r, 'terminal speed')
  }), vt)
  // The first moments, before drag matters: a = g (1 - ρw / ρ).
  show('drop after 0.2 s without drag', rates.map(r => 15 - near(run(sea(ball('b', [0, 15, 0], .2, { mass: 2000 * 4 / 3 * Math.PI * 1e-3 }), { drag: 0 }), 0, [0, 0, 0], 1, r).at(.2)[1], 15 - .5 * 9.81 / 2 * .04, .006, 'free sinking')), .5 * 9.81 / 2 * .04)
  // Half-sunk 500 kg cube: the lag behind the current shrinks as U / (1 + k U t).
  const lag = .8 - .8 / (1 + .5 * 1000 * 1.05 * .5 / 500 * .8 * 9.5)
  show('raft in a 0.8 m/s current: speed at 9.5 s', rates.map(r => {
    const { at } = run(sea(box('b', [-8, 19.99, 0], [1, 1, 1], { mass: 500 }), { current: [.8, 0, 0] }), 0, [0, 0, 0], 10, r)
    return near(at(10)[0] - at(9)[0], lag, .03, 'current')
  }), lag)
  // Under water a hanging weight pulls less: (ρ - ρw) V g.
  const V = 4 / 3 * Math.PI * .008, wet = 3000 * V * 9.81 * 2 / 3
  const moored = limit => ({ ...sea(ball('b', [0, 10, 0], .4, { mass: 3000 * V })) })
  for (const [limit, holds] of [[wet * 1.02, true], [wet * .98, false]]) for (const r of rates) {
    const w = moored()
    w.items.push(fixed('top', [0, 12, 0], [.2, .2, .2]))
    w.systems.links = [{ id: 'r', type: 'rope', a: 'b', b: 'top', anchorA: [0, 0, 0], anchorB: [0, 0, 0], length: 2, breakForce: limit }]
    assert.equal(run(w, 0, [0, 0, 0], 2, r).at(2)[1] > 9.9, holds, 'weight under water')
  }

  const { world, actor, row, frozen } = solve('pool_float')
  replays(world, actor, row.vel, 4, 'pool')
  await roundTrip(world, 'pool')
  assert(!simulate({ ...freezeWorld(intervene(world, 'drain-water'), actor), goal: frozen.goal }, row, 4).score.pass, 'no water, no floating')
  const heavy = structuredClone(world)
  heavy.items[actor].mass *= 40
  const sunk = simulate({ ...freezeWorld(heavy, actor), goal: { actor, rules: [{ ...frozen.goal.rules[0], kind: 'sinks' }] } }, { id: 1, vel: [4.4, 6, 0] }, 6)
  assert(sunk.score.pass, 'a 2400 kg/m³ ball sinks: ' + sunk.score.tests[0].detail)
  const parse = text => compileScenario(text, { engine: 'rapier', world, actor }).goal
  for (const [text, kind, subject] of [['Make the crate sink', 'sinks', 1], ['Sink the wooden crate', 'sinks', 1], ['The beach ball floats', 'floats', 0], ['Finish floating', 'floats', 0], ['Use the ball to sink the crate', 'sinks', 1]]) {
    const g = parse(text)
    assert.deepEqual([g.rules[0].kind, g.rules[0].subject, g.actor], [kind, subject, 0], text)
  }
}

sections.surfaces = async () => {
  const flat = { friction: .4, bounce: 0 }
  const belt = lab([box('b', [-3, .75, 0], [.5, .5, .5], { mass: 3, ...flat }), fixed('belt', [0, .25, 0], [14, .5, 2], flat)],
    { surfaces: [{ id: 's', type: 'conveyor', part: 'belt', speed: 2, direction: [1, 0, 0] }] })
  show('crate on a 2 m/s belt: speed', rates.map(r => {
    const { at } = run(belt, 0, [0, 0, 0], 3, r)
    near(at(3)[1], .75, .001, 'the crate stays level')
    return near(at(3)[0] - at(2)[0], 2, .001, 'belt speed')
  }), 2)
  // While it slips, friction pulls it along at μ g.
  show('distance in the first 0.3 s', rates.map(r => near(run(belt, 0, [0, 0, 0], 1, r).at(.3)[0] + 3, .5 * .4 * 9.81 * .09, .001, 'belt grip')), .5 * .4 * 9.81 * .09)

  const drop = surface => lab([ball('b', [0, 2, 0], .4, { bounce: 0 }), fixed('pad', [0, .1, 0], [2, .2, 2])], { surfaces: [{ id: 's', part: 'pad', type: 'bouncy', ...surface }] })
  const rise = (w, r) => { const { at } = run(w, 0, [0, 0, 0], 3, r); return Math.max(...Array.from({ length: 40 }, (_, f) => at((38 + f) / 60)[1])) - .4 }
  show('6 m/s pad: height', rates.map(r => near(rise(drop({ launch: 6 }), r), 36 / 19.62, .06 / r, 'launch height')), 36 / 19.62)
  show('restitution 0.8: rebound share', rates.map(r => near(rise(drop({ restitution: .8 }), r) / 1.6, .64, .015, 'rebound')), .64)
  const ice = lab([box('b', [0, .7, 0], [.4, .4, .4], { friction: .9, bounce: 0 }), fixed('ice', [0, .25, 0], [40, .5, 2], { friction: .9 })], { surfaces: [{ id: 's', type: 'icy', part: 'ice', grip: .05 }] })
  show('3 m/s across ice (friction 0.05): distance in 2 s', rates.map(r => near(run(ice, 0, [3, 0, 0], 2, r).at(2)[0], 6 - .05 * 9.81 * 2, .003, 'ice')), 6 - .05 * 9.81 * 2)
  // A 1 kg plate on a sticky wall slips down unless μ F ≥ m g, so F ≥ 8.18 N at μ = 1.2.
  const wall = strength => lab([box('b', [.25, 3, 0], [.1, .5, .5], { bounce: 0 }), fixed('wall', [0, 3, 0], [.4, 6, 2])], { surfaces: [{ id: 's', type: 'sticky', part: 'wall', grip: 1.2, strength }] })
  show('sticky wall at 7.8 N: slip in 2 s', rates.map(r => 3 - near(run(wall(7.8), 0, [0, 0, 0], 2, r).at(2)[1], 3 - 2 * (9.81 - 1.2 * 7.8), .05, 'slip')), 2 * (9.81 - 1.2 * 7.8))
  for (const r of rates) near(run(wall(8.6), 0, [0, 0, 0], 2, r).at(2)[1], 3, .002, 'the plate sticks')

  const { world, actor, row, frozen } = solve('belt_and_pad')
  replays(world, actor, row.vel, 4, 'belt world')
  await roundTrip(world, 'belt world')
  for (const id of ['stop-belts', 'reverse-belts', 'plain-surfaces']) {
    const r = simulate({ ...freezeWorld(intervene(world, id), actor), goal: frozen.goal }, row, 6)
    console.log(`    ${id}: ${r.score.pass ? 'still works' : 'fails'}, ${r.score.tests.map(t => t.detail).join(', ')}`)
  }
  assert(!simulate({ ...freezeWorld(intervene(world, 'plain-surfaces'), actor), goal: frozen.goal }, row, 6).score.pass, 'the pad must matter')
  const moving = structuredClone(EFFECT_SCENES.find(s => s.id === 'belt_and_pad').spec)
  moving.surfaces[0].part = 'ball'
  assert.throws(() => compileScene(moving), /must be a fixed part/)
}

sections.magnets = async () => {
  // From rest at 3 m, energy gives v² = 2 S (1/r - 1/3) / m.
  const space = (falloff, strength, more = {}) => lab([ball('b', [3, 0, 0], .1, { mass: 2 })], { magnets: [{ id: 'm', center: [0, 0, 0], strength, range: 9, falloff, ...more }] }, { gravity: 0 })
  const passing = (w, r, x) => {
    const { at } = run(w, 0, [0, 0, 0], 4, r)
    let f = 0
    while (at(f / 60)[0] > x) f++
    return [at(f / 60)[0], (at((f - 1) / 60)[0] - at((f + 1) / 60)[0]) * 30]
  }
  show('inverse square pull: speed near 1 m, against the formula', rates.map(r => {
    const [x, v] = passing(space('inverse_square', 8), r, 1)
    return near(v / Math.sqrt(8 * (1 / x - 1 / 3)), 1, .004, 'inverse square')
  }), 1)
  show('constant pull: speed near 1 m, against the formula', rates.map(r => {
    const [x, v] = passing(space('constant', 3), r, 1)
    return near(v / Math.sqrt(3 * (3 - x)), 1, .004, 'constant')
  }), 1)
  assert(run(space('linear', -3), 0, [0, 0, 0], 2).at(2)[0] > 3.5, 'a negative strength pushes away')
  near(run(space('constant', 3, { range: 2.5 }), 0, [0, 0, 0], 2).at(2)[0], 3, 1e-6, 'nothing outside the range')
  // Two loose magnets pull each other equally: the centre of mass stays.
  const pair = lab([ball('a', [-1, 0, 0], .2, { mass: 1 }), ball('b', [1, 0, 0], .2, { mass: 3 })], { magnets: [{ id: 'm', part: 'a', strength: 2, range: 9, falloff: 'constant' }] }, { gravity: 0 })
  for (const r of rates) { const { at } = run(pair, 0, [0, 0, 0], 1, r); near(at(.8, 0)[0] + 3 * at(.8, 1)[0], 2, .001, 'equal and opposite') }

  const { world, actor, row, frozen } = solve('magnet_catch')
  replays(world, actor, row.vel, 2, 'magnet world')
  await roundTrip(world, 'magnet world')
  assert(!simulate({ ...freezeWorld(intervene(world, 'magnets-off'), actor), goal: frozen.goal }, row, 4).score.pass, 'the magnet must matter')
  intervene(world, 'magnets-flip')
}

sections.triggers = async () => {
  // A timer frees a held ball at t = 1 s: it falls ½ g (t - 1)².
  const timer = lab([ball('b', [0, 9, 0], .3), box('spare', [5, 0, 0], [.2, .2, .2])], { triggers: [{ id: 't', when: { type: 'time', at: 1 }, mode: 'once', do: [{ action: 'release', target: 'b' }] }] })
  show('ball released at 1 s: drop by 2 s', rates.map(r => {
    const { at } = run(timer, 1, [0, 0, 0], 2, r)
    near(at(1)[1], 9, 1e-6, 'held still before')
    return 9 - near(at(2)[1], 9 - .5 * 9.81, .05, 'released fall')
  }), .5 * 9.81)
  // Every kind of switch, by a ball crossing two zones, in both file orders.
  const zone = (x, id, act) => ({ id, when: { type: 'zone', body: 'b', center: [x, 0, 0], size: [.5, 2, 100] }, mode: 'once', do: act })
  const items = [ball('b', [0, 0, 0], .3, { mass: 1 }), box('w', [0, 3, 0], [.2, .2, .2]), fixed('top', [0, 4, 0], [.2, .2, .2])]
  const wired = lab(items, {
    fields: [{ id: 'wind', type: 'acceleration', enabled: false, center: [0, 0, 0], size: [100, 2, 100], acceleration: [0, 0, 4] }],
    links: [{ id: 'rope', type: 'rope', a: 'w', b: 'top', anchorA: [0, 0, 0], anchorB: [0, 0, 0], length: 1 }],
    triggers: [zone(2, 'one', [{ action: 'on', target: 'wind' }]), zone(4, 'two', [{ action: 'off', target: 'wind' }, { action: 'break', target: 'rope' }]), zone(4, 'three', [{ action: 'on', target: 'wind' }])],
  }, { gravity: 0 })
  const swapped = structuredClone(wired)
  swapped.systems.triggers.reverse()
  const first = run(wired, 0, [2, 0, 0], 4)
  assert.equal(first.row.checksum, run(swapped, 0, [2, 0, 0], 4).row.checksum, 'trigger order must not matter')
  // The wind blows from x = 1.75 to 3.75, which takes 1 s.
  show('speed after 1 s of switched wind (4 m/s²)', rates.map(r => {
    const { at } = run(wired, 0, [2, 0, 0], 4, r)
    return near(at(4)[2] - at(3)[2], 4, .04, 'switched wind')
  }), 4)
  // A toggle flips on each touch, not on every step of one.
  const flip = structuredClone(wired)
  flip.items[0].bounce = 1
  flip.items[2] = fixed('top', [3, 0, 0], [1, 2, 2], { bounce: 1 })
  flip.items.push(fixed('back', [-3, 0, 0], [1, 2, 2], { bounce: 1 }))
  Object.assign(flip.systems, { links: [], fields: [], surfaces: [{ id: 'pad', part: 'back', type: 'icy', grip: 0, on: false }],
    triggers: [{ id: 'one', when: { type: 'touch', body: 'b', target: 'top' }, mode: 'toggle', do: [{ action: 'toggle', target: 'pad' }] }] })
  const sim = new Simulation(flip, none, viewsOf(flip))
  sim.bodies.get('b').setLinvel({ x: 8, y: 0, z: 0 }, true)
  for (let i = 0; i < 200; i++) sim.step()
  const { fired, on } = sim.motion.effects.state
  assert(fired.one.count >= 2 && fired.one.count <= 5 && on.pad === (fired.one.count % 2 === 1), 'toggle count ' + JSON.stringify(fired))
  sim.free()
  replays(wired, 0, [2, 0, 0], 4, 'switches')

  const { world, actor, row, frozen } = solve('button_gate')
  show('button pressed at s', rates.map(r => Number(simulate(frozen, row, 4, false, r).score.tests[0].detail.match(/at ([\d.]+) s/)[1])))
  replays(world, actor, row.vel, 2, 'button world')
  await roundTrip(world, 'button world')
  assert(!simulate({ ...freezeWorld(intervene(world, 'triggers-off'), actor), goal: frozen.goal }, row, 4).score.tests[1].pass, 'without the button nothing opens')
  const without = structuredClone(world)
  removeBody(without, 'button')
  assert.equal(without.systems.triggers.length, 0)
  validate(without, none)
  const parse = text => compileScenario(text, { engine: 'rapier', world, actor }).goal.rules
  assert.equal(parse('Set off the button within 2 seconds')[0].deadline, 2)
  assert.equal(parse('Hit the button')[0].kind, 'hit')
  assert.deepEqual(parse('Hit the button and keep domino 1 upright for 3 seconds').map(r => r.kind), ['hit', 'stays'])
  assert.throws(() => parse('Press the target'), /Try|No match/)
  const stays = { actor, rules: parse('The dominoes stay up for 1 second') }
  const still = simulate({ ...frozen, goal: stays }, { id: 0, vel: [0, 0, 0] }, 4).score.tests[0]
  assert(still.pass && !simulate({ ...frozen, goal: { actor, rules: parse('Keep the dominoes standing for 4 seconds') } }, row, 4).score.pass, still.detail)
  for (const [bad, why] of [
    [t => { t.when = {} }, /needs one of/], [t => { t.do = [{ action: 'explode', target: 'heavy' }] }, /unsupported/],
    [t => { t.do = [{ action: 'on', target: 'ramp' }] }, /not the id/], [t => { t.do = [{ action: 'release', target: 'ball' }] }, /launch object/],
  ]) {
    const spec = structuredClone(EFFECT_SCENES.find(s => s.id === 'button_gate').spec)
    bad(spec.triggers[0])
    assert.throws(() => compileScene(spec), why)
  }
}

sections.goals = async () => {
  const { world, actor, row, frozen } = solve('tower_guard')
  assert.deepEqual(frozen.goal.rules.map(r => r.kind), ['hit', 'stays'])
  await roundTrip(world, 'tower world')
  const through = simulate(frozen, { id: 1, vel: [10, 5, 0] }, 4).score.tests[1]
  assert(!through.pass && /Tower block \d (tipped|dropped) at/.test(through.detail), 'a direct shot fells the tower: ' + through.detail)
  // Structured checks say the same thing as the sentence.
  const checks = [{ kind: 'hit', target: 'bell' }, { kind: 'stays', subjects: [1, 2, 3, 4].map(i => 'block_' + i), seconds: 4 }]
  const { goal } = compileScenario('', { engine: 'rapier', world, actor, goalChecks: checks })
  assert(simulate({ ...frozen, goal }, row, 4).score.pass)
}

sections.refusals = async () => {
  for (const [text, category, closest] of [
    ['A bucket of water spills over a table.', 'fluid_motion', /water volume/], ['Waves on the beach. A splash hits the ball.', 'fluid_motion', /float/],
    ['A silk curtain and a ball.', 'cloth_softbody', /rope/], ['Slice the box.', 'cutting', /joint/], ['Cut the log in half.', 'cutting', /joint/],
    ['Shatter the vase.', 'breakage_destruction', /joints that break/], ['A robot arm lifts a box.', 'actuated_machinery', /motors/], ['A candle melts.', 'thermal_phase', /wind/],
  ]) {
    const found = detectUnsupportedPhysics(text)
    assert.equal(found?.category, category, text)
    assert(!found.buildable && closest.test(found.closest) && found.reason.includes(found.closest), text)
  }
  for (const text of ['A boat floating on a lake.', 'A conveyor belt carries a crate.', 'Cut the rope.', 'A ball hangs from a long rope.', 'A magnet pulls a steel ball.']) {
    const found = detectUnsupportedPhysics(text)
    assert(!found || found.buildable && /assistant/.test(found.reason), text)
  }
  for (const text of ['A chain reaction of dominoes.', 'A ball and a short wall.', 'Roll the ball down the ramp.']) assert.equal(detectUnsupportedPhysics(text), null, text)
  const prompt = buildAiAssistantPrompt('A boat on a lake')
  for (const word of ['"water"', '"links"', '"surfaces"', '"magnets"', '"triggers"', 'breakForce', 'hanging_from', 'chain']) assert(prompt.includes(word), 'assistant instructions explain ' + word)
}

// Sentences the built-in writer must now turn into a working world.
async function builds(sentence, check) {
  const out = await localSceneWriter.generate(sentence, { runSettle: true, runRapierPreflight: true })
  assert(out.ok, sentence + ': ' + out.reason)
  assert(check(out.world), sentence + ': wrong world')
}

const wanted = process.argv.slice(2)
for (const [name, test] of Object.entries(sections)) {
  if (wanted.length && !wanted.includes(name)) continue
  const start = performance.now()
  console.log(name)
  await test()
  console.log(`  ${name} passed in ${((performance.now() - start) / 1000).toFixed(1)} s`)
}
console.log('Effects passed at 120, 240 and 480 Hz')

// The sentence, the scene, the goal and the checks of each example say the same thing.
{
  const { build } = await import('./engine.mjs')
  for (const { id, prompt, spec } of EFFECT_SCENES) {
    const r = await build(spec, prompt)
    if (!r.ok) throw Error(id + ' is not ready as supplied: ' + r.problems.map(p => p.measured ?? p.fix).join('; '))
  }
  console.log('Effects: every example is ready as supplied')
}
