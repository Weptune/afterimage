// Afterimage without a browser. Every step calls the module the app itself uses:
// the scene compiler, claims check, settle test (src/worker.js), planner, replays,
// what-if interventions and flip search. engine.test.mjs compares the results.
//
//   const {handle, ok, problems} = await build(scene, sentence)
//   const {works} = await search(handle, {launches: 256})
//   await whatIf(handle, works[0], {kind: 'gravity', value: 1.62})
//   await flip(handle, works[0], 'gravity')
import { LaunchSearch, notCovered, standIn } from './src/world-model.js'
import { existsSync } from 'node:fs'
import { initPhysics } from './src/physics.js'
import { Simulation } from './src/runtime.js'
import { createView } from './src/world.js'
import { buildPrompt } from './src/world-prompt.js'
import { preflightRapier, worldAABB } from './src/preflight.js'
import { freeze, simulate, checkSensitivity, sameOutcome, deviation } from './src/branches.js'
import { automaticLimits, levelPush, planner, bestFirst } from './src/planner.js'
import { compileScenario } from './src/scenario.js'
import { buildInterventions, prepareSingleIntervention, finalizeInterventionRun } from './src/counterfactual.js'
import { defaultFlipParams, applyParamValue, searchParameterFlips } from './src/flip-search.js'
import { computeParallelReplay } from './src/compare-replay.js'
import { missingPhysics } from './src/claims.js'
import { DEVICES } from './src/claims-read.js'
import { splitPromptSentences } from './src/coverage.js'
import { PART_KEYS } from './src/scene-ir.js'
import { isRestingOn } from './src/placements.js'
import { BUILTIN_GROUPS } from './src/scene-groups.js'
import { removeBody } from './src/systems.js'
import { serialize } from './src/document.js'
import { openModel } from './open-model.mjs'

export const RATES = [120, 240, 480]
export const LIMITS = {
  sentence: 1000,      // characters
  bytes: 200_000,      // of scene JSON
  depth: 12, nodes: 20_000,
  bodies: 150,
  list: 150,           // entries in any one list
  launches: 512,
  seconds: 10,         // simulated time of one launch
}

const assets = new Map() // filled only by openWorld, from a model file on this computer
const now = () => performance.now()
const round = (x, n = 3) => Number(Number(x).toFixed(n))
const cm = m => (m * 100).toFixed(1) + ' cm'
const list = a => a.join(', ')
const plural = (n, s) => n + ' ' + s + (n === 1 ? '' : 's')

let started
export const ready = () => started ??= start()
async function start() {
  await initPhysics()
  // The app runs the 2 s settle test inside src/worker.js. Load that same file and answer its messages here.
  globalThis.self ??= {}
  await import('./src/worker.js')
}
function appWorker(message) {
  return new Promise((resolve, reject) => {
    self.postMessage = data => data.error ? reject(Error(data.error)) : resolve(data)
    self.onmessage({ data: message })
  })
}

function withSim(world, use) {
  const sim = new Simulation(world, assets, new Map(world.items.map(o => [o.id, createView(o, assets)])))
  try { return use(sim) } finally { sim.free() }
}
function frozenWorld(world, actor, goal) {
  return withSim(world, sim => Object.assign(freeze(sim, world, actor), { goal }))
}
const passes = rows => rows.map(r => Boolean(r.score.pass))
const byRate = p => Object.fromEntries(RATES.map((hz, i) => [hz, p[i] ? 'works' : 'fails']))
const agree = p => p.every(x => x === p[0])

// ---------- untrusted input ----------

const POLLUTION = new Set(['__proto__', 'constructor', 'prototype'])
const PATHLIKE = /^\s*(?:[a-z]:[\\/]|\\\\|\/\w|\.\.?[\\/]|~[\\/])|\b(?:https?|file|ftp|data|blob|javascript|vbscript):\S/i
const SCRIPT = /<\s*\/?\s*(?:script|iframe|img|svg|object|embed|style|link|html|body)\b|\bon\w+\s*=\s*["']/i

// Returns a clean copy, or throws one sentence that names the field.
export function safeScene(scene) {
  let bytes
  try { bytes = Buffer.byteLength(typeof scene === 'string' ? scene : JSON.stringify(scene) ?? '') }
  catch { throw Error('The scene must be plain JSON.') }
  if (bytes > LIMITS.bytes) throw Error(`The scene is ${bytes} bytes. The limit is ${LIMITS.bytes}. Use repeats and groups instead of listing every part.`)
  if (typeof scene === 'string') {
    try { scene = JSON.parse(scene) } catch (e) { throw Error('The scene is not valid JSON: ' + e.message) }
  }
  if (!scene || typeof scene !== 'object' || Array.isArray(scene)) throw Error('The scene must be one JSON object with format "afterimage-scene".')
  let nodes = 0
  const walk = (v, path, depth) => {
    if (++nodes > LIMITS.nodes) throw Error(`The scene has more than ${LIMITS.nodes} values.`)
    if (depth > LIMITS.depth) throw Error(`${path} is nested more than ${LIMITS.depth} levels deep.`)
    if (typeof v === 'string') {
      if (v.length > 2000) throw Error(`${path} is ${v.length} characters long. The limit is 2000.`)
      if (PATHLIKE.test(v)) throw Error(`${path} looks like a file path or a link. Scenes hold only shapes and numbers, never files.`)
      if (SCRIPT.test(v)) throw Error(`${path} contains markup or script. Use plain words.`)
    } else if (Array.isArray(v)) {
      if (v.length > LIMITS.list) throw Error(`${path} has ${v.length} entries. The limit is ${LIMITS.list}.`)
      v.forEach((x, i) => walk(x, `${path}[${i}]`, depth + 1))
    } else if (v && typeof v === 'object') {
      for (const k of Object.keys(v)) {
        if (POLLUTION.has(k)) throw Error(`${path} uses the forbidden key "${k}".`)
        walk(v[k], path + '.' + k, depth + 1)
      }
    }
  }
  walk(scene, 'scene', 0)
  const bodies = countBodies(scene)
  if (bodies > LIMITS.bodies) throw Error(`The scene expands to about ${bodies} parts. The limit is ${LIMITS.bodies}. Lower a repeat count, or tell the user the count is too large to simulate here.`)
  return structuredClone(scene)
}

// Upper bound before anything is built, so a huge repeat costs nothing.
function countBodies(scene) {
  const n = x => Number.isFinite(x) ? Math.max(0, x) : 0
  const len = x => Array.isArray(x) ? x.length : 0
  let total = len(scene.parts)
  for (const r of Array.isArray(scene.repeats) ? scene.repeats : [])
    total += r?.kind === 'grid' ? n(r.rows) * n(r.cols) : r?.kind === 'triangle' ? n(r.rows) * (n(r.rows) + 1) / 2 : r?.kind === 'staircase' ? n(r.steps) : n(r?.count)
  for (const g of Array.isArray(scene.groups) ? scene.groups : [])
    total += Object.hasOwn(BUILTIN_GROUPS, g?.use ?? '') ? 9 + 3 * len(g.params?.partitions) : len(scene.definitions?.[g?.use]?.parts)
  return total
}

// The compiler ignores part fields it does not know. Say so, or a typo changes the physics silently.
function ignoredFields(scene) {
  const out = []
  const look = (p, label) => { for (const k of Object.keys(p ?? {})) if (!PART_KEYS.has(k)) out.push(`${label}.${k}`) }
  scene.parts?.forEach?.(p => look(p, p?.id ?? 'part'))
  scene.repeats?.forEach?.(r => look(r?.template, `${r?.id ?? 'repeat'}.template`))
  return out
}

// ---------- build ----------

// "Invalid rigid body in world." does not say which body or why. These are its causes.
function badBodies(scene) {
  const out = []
  const look = (p, id) => {
    if (!p || typeof p !== 'object') return
    const add = (field, measured, wanted) => out.push({ kind: 'part_value', part: id, field, measured, wanted, fix: `Set ${field} of "${id}" to ${wanted}.` })
    if (p.friction > 1) add('friction', p.friction, '0 to 1')
    const round = /^(cylinder|cone)$/i.test(p.kind ?? '')
    if (round && Array.isArray(p.size) && p.size[0] !== p.size[2]) add('size', p.size, 'equal x and z, such as [0.4, 1, 0.4], or use radius and height')
    if (p.dynamic !== undefined && typeof p.dynamic !== 'boolean') add('dynamic', p.dynamic, 'true or false')
    if (p.name !== undefined && typeof p.name !== 'string') add('name', p.name, 'a string')
  }
  scene.parts?.forEach?.((p, i) => look(p, p?.id ?? `parts[${i}]`))
  scene.repeats?.forEach?.((r, i) => look(r?.template, `${r?.id ?? `repeats[${i}]`}.template`))
  return out
}

// How far to move `a` so the bounding boxes separate, along the shortest way out.
function wayOut(a, b) {
  const p = worldAABB(a), q = worldAABB(b)
  const options = [0, 1, 2].flatMap(k => [
    { k, by: q.max[k] - p.min[k] },
    { k, by: q.min[k] - p.max[k] },
  ]).filter(o => !(o.k === 1 && o.by < 0)).sort((x, y) => Math.abs(x.by) - Math.abs(y.by))
  const { k, by } = options[0]
  return `Move "${a.id}" by ${by > 0 ? '+' : ''}${round(by + Math.sign(by) * .005)} m in ${'xyz'[k]}, or make one of them smaller.`
}
function overlapProblem(issue, world) {
  const find = name => world?.items.find(o => o.name === name)
  const a = find(issue.a), b = find(issue.b)
  const what = issue.kind === 'floor' ? 'is below the floor by ' : issue.kind === 'patrol_sweep_clearance' ? `hits "${b?.id ?? issue.b}" while moving, by ` : `overlaps "${b?.id ?? issue.b}" by `
  const fix = issue.kind === 'floor' ? `Raise "${a?.id ?? issue.a}" by ${round(issue.depth + .002)} m.`
    : issue.kind === 'patrol_sweep_clearance' ? 'Lower the mover\'s amplitude or move the still part out of its way.'
      : a && b ? wayOut(a.dynamic ? a : b, a.dynamic ? b : a) : 'Separate them, or place one with "place" instead of "pos".'
  return { kind: issue.kind === 'floor' ? 'below_floor' : 'overlap', part: a?.id ?? issue.a, measured: what + cm(issue.depth), wanted: 'at most 0.6 cm', fix }
}

function compileProblems(message, scene) {
  const over = message.match(/preflight failed: "(.+?)" overlaps "(.+?)" by ([\d.]+) cm \((\w+)\)/)
  if (over) return [overlapProblem({ a: over[1], b: over[2], depth: over[3] / 100, kind: over[4] })]
  if (/^Invalid rigid body|friction must be/.test(message)) {
    const found = badBodies(scene)
    if (found.length) return found
    if (/^Invalid/.test(message)) message += ' A size, mass, friction (0 to 1), bounce (0 to 1) or color is out of range.'
  }
  return [{ kind: /goal/i.test(message) ? 'goal' : 'scene', fix: message }]
}

// Reasons the claims check gives for scenes that are right but claimed in a way it cannot measure.
function claimFix(c, scene, actorId) {
  const why = re => c.reasons.some(r => re.test(r))
  // An opening's name wins over a group id, so {id: 'bucket', name: 'Bucket'} hides the group's parts.
  const hidden = (scene.groups ?? []).find(g => String(g?.params?.name ?? '').toLowerCase() === String(g?.id).toLowerCase())
  if (hidden && why(/no subject parts found/)) return `The id "${hidden.id}" also names the group's opening. Give the group another id, such as "${hidden.id}_group", and use that id in the claim.`
  if (c.partIds?.length > 1 && why(/bottom y=-?0\.0\d m.* not on floor/)) return 'Name only the lowest piece in this claim, such as the bottom. Pieces that sit against each other are not counted as on the floor.'
  if (/^(in_front_of|behind)$/.test(c.relation) && c.partIds?.[0] === actorId && why(/ not (in front of|behind) /)) return `Front and behind are measured from the launched object, so this check cannot measure where "${actorId}" itself stands. Try the claim the other way round if the phrase allows it. If nothing else is open, show the user this one and let them decide.`
  if (why(/^"on" was never measured/)) return 'Add "relation": "on" and "of". If "on" is not a placement here, as in "swings on a hinge", quote the words before and after it in two claims. "on" itself needs no claim.'
  if (why(/does not match these words/)) return 'Make the phrase longer, so that it includes the word that names the part, or give the part the name the user used.'
  return 'Change the scene so it is true, or correct the claim if it measures the wrong part. Never weaken the sentence.'
}

// Reads the report loosely: a claim is true, false, or one the checker says it could not check.
export const claimState = c => c.ok ? 'yes' : /not.?checked|unchecked/i.test(c.status ?? '') ? 'not checked' : 'no'
const reasonsOf = c => (c.reasons ?? []).map(r => typeof r === 'string' ? r : r?.text ?? r?.detail ?? JSON.stringify(r))

export function claimProblems(rep, scene, actorId) {
  const claims = rep.claims ?? [], words = [...new Set([...rep.uncoveredNumbers ?? [], ...rep.uncoveredWords ?? []])]
  if (!rep.hasClaims) return [{
    kind: 'no_claims', uncovered: words,
    fix: 'Add a "claims" list that quotes each phrase of the sentence and names the parts, count, size, distance or relation that satisfy it.',
  }]
  // Words the app cannot measure are passed on as notes. They are not faults in the scene.
  if (rep.state === 'partly_checked') return []
  const out = claims.filter(c => claimState(c) === 'no').map(c => ({
    kind: 'claim', phrase: c.phrase, parts: c.partIds?.slice(0, 6), measured: reasonsOf(c).join('; '),
    fix: claimFix({ ...c, reasons: reasonsOf(c) }, scene, actorId),
  }))
  if (words.length) out.push({ kind: 'uncovered', words, fix: 'Quote these words in a claim that measures them. If the scene has nothing for them, build it.' })
  // Never ready while the app itself holds the scene back.
  if (rep.hasUnbuilt && !out.length && !rep.goalContradictions?.length) out.push({
    kind: 'not_checked', words: claims.filter(c => claimState(c) === 'not checked').map(c => c.phrase), measured: rep.summary,
    fix: 'Afterimage could not check this. Show it to the user and let them decide.',
  })
  return out
}

async function settle(world, expectMotionIds) {
  const settleCheck = withSim(world, sim => ({
    bytes: sim.world.takeSnapshot(),
    allHandles: world.items.map(o => sim.bodies.get(o.id).handle),
    dynamic: world.items.flatMap((o, index) => {
      if (!o.dynamic) return []
      const b = sim.bodies.get(o.id), p = b.translation(), q = b.rotation()
      return [{ index, id: o.id, name: o.name, handle: b.handle, pos: [p.x, p.y, p.z], rot: [q.x, q.y, q.z, q.w] }]
    }),
    rules: sim.rules, expectMotionIds: [...expectMotionIds], seconds: 2,
  }))
  return (await appWorker({ settleCheck })).issues
}
const SETTLE_WANTED = { fell: 'under 15 cm', drifted: 'under 15 cm', tilted: 'under 25°', explode: 'no sudden motion' }
// A part can fall because what carries it tips.
function tippingSupport(world, id) {
  const part = world.items.find(o => o.id === id), hinged = new Set((world.systems?.joints ?? []).flatMap(j => [j.a, j.b]))
  return world.items.find(o => o !== part && o.dynamic && hinged.has(o.id) && !hinged.has(id) && isRestingOn(part, o))
}
function settleProblem(i, world) {
  const windy = world.systems?.fields.some(f => f.enabled), support = i.kind !== 'explode' && tippingSupport(world, i.id)
  const measured = i.kind === 'fell' ? 'fell ' + cm(i.drop) : i.kind === 'drifted' ? 'slid or rolled ' + cm(i.drift) : i.kind === 'tilted' ? `tipped ${i.tiltDeg.toFixed(1)}°` : 'flew apart'
  return {
    kind: 'settle', part: i.id, measured: measured + ' in 2 s before any launch', wanted: SETTLE_WANTED[i.kind],
    fix: support ? `"${i.id}" rests on "${support.id}", which turns on a joint and tips under it. Put a fixed part under that end of "${support.id}", almost touching, so that it stays level until the launch.`
      : windy && i.kind === 'drifted' ? `The wind may be what moves it. If the sentence asks for wind, set "expectMotion": true on "${i.id}" and tell the user it drifts.`
      : i.fix.replace(/^Part .*?\. /, '') + (i.kind === 'explode' ? '' : ` Set "expectMotion": true on "${i.id}" only if the sentence says it moves by itself.`),
  }
}

// ok is true only when the scene compiles, nothing overlaps, it stays at rest,
// every phrase of the sentence is measured true and the goal can be checked.
export async function build(scene, sentence) {
  await ready()
  sentence = String(sentence ?? '').trim()
  const fail = (problems, extra = {}) => ({ ok: false, handle: null, problems, claims: null, notes: [], ...extra })
  if (!sentence) return fail([{ kind: 'sentence', fix: "Pass the user's exact sentence. Without it nothing can be checked." }])
  if (sentence.length > LIMITS.sentence) return fail([{ kind: 'sentence', measured: sentence.length + ' characters', wanted: `at most ${LIMITS.sentence}`, fix: 'Ask the user for a shorter description. Do not shorten it yourself.' }])
  let spec
  try { spec = safeScene(scene) } catch (e) { return fail([{ kind: 'input', fix: e.message }]) }
  if (spec.refused === true) return fail([{ kind: 'refused', fix: 'You refused this scene: ' + String(spec.reason ?? '').slice(0, 300) + ' Tell the user.' }])
  if (spec.format !== 'afterimage-scene' || spec.version !== 1) return fail([{ kind: 'scene', field: 'format', measured: `${spec.format} v${spec.version}`, wanted: '"format": "afterimage-scene", "version": 1', fix: 'Set both fields.' }])

  let plan
  try { plan = buildPrompt(JSON.stringify(spec), undefined, { comparePrompt: sentence }) }
  catch (e) { return fail(compileProblems(e.message, spec)) }
  const { world, claimReport } = plan
  const overlaps = preflightRapier(world, { tol: .006 })
  if (overlaps.length) return fail(overlaps.slice(0, 12).map(i => overlapProblem(i, world)), { claims: claimReport })

  const problems = (await settle(world, plan.expectMotionIds)).slice(0, 12).map(i => settleProblem(i, world))
  problems.push(...claimProblems(claimReport, spec, world.items[plan.actor].id))
  const asked = splitPromptSentences(sentence).goalText
  for (const text of claimReport.goalContradictions ?? []) problems.push({
    kind: 'goal', measured: text,
    fix: /^Goal changed/.test(text) ? `Copy the user's goal word for word: "goal": ${JSON.stringify(asked)}.` : 'Change goal_checks so they test what the goal says. Never change the goal.',
  })
  if (plan.needsGoalChecks) problems.push({ kind: 'goal', measured: plan.goalError, fix: `Keep "goal" as it is and add "goal_checks" that test "${plan.goal}".` })
  const unsupported = missingPhysics(sentence)
  // Water, ropes, belts and magnets can be built. Say so when the scene has none.
  const absent = (claimReport.claims ?? []).filter(c => c.status === 'mismatch' && DEVICES.has(c.reasons?.[0]?.split(' ').at(-1)) && /^nothing in the scene/.test(c.reasons[0]))
  if (absent.length && !unsupported) problems.push({ kind: 'unsupported', phrase: absent[0].phrase, fix: `The sentence asks for "${absent[0].phrase}" and the scene has none that works. Afterimage can simulate it: add it to the scene, or tell the user what is missing. Do not stand in something else without their agreement.` })
  if (unsupported) problems.push({ kind: 'unsupported', fix: unsupported.reason + ' Tell the user. Do not stand in something else without their agreement.' })

  const notes = [...(claimReport.remarks ?? [])]
  for (const c of claimReport.unchecked ?? (claimReport.claims ?? []).filter(c => claimState(c) === 'not checked')) notes.push(`Not checked, tell the user: "${c.phrase}" ${reasonsOf(c).join('; ')}`.trim())
  if (!asked) notes.push(`The sentence has no separate goal sentence, so nothing confirms that the user wants "${plan.goal}". Ask them.`)
  const ignored = ignoredFields(spec)
  if (ignored.length) notes.push('Ignored unknown fields: ' + list(ignored.slice(0, 10)))
  const moving = world.items.filter(o => plan.expectMotionIds.has(o.id)).map(o => o.name)
  if (moving.length) notes.push('Allowed to move before the launch: ' + list(moving))
  const handle = {
    scene: spec, sentence, world, actor: plan.actor, goal: plan.goal, seconds: plan.seconds,
    goalChecks: plan.goalChecks ?? null, compiledGoal: plan.compiledGoal, lines: plan.lines,
  }
  return {
    ok: !problems.length, handle, problems, claims: claimReport, notes,
    assumptions: plan.assumptions, goal: plan.goal, checks: plan.lines, checksBy: plan.goalSource, seconds: plan.seconds,
  }
}

// ---------- search ----------

function heading([x, y, z]) {
  const flat = Math.hypot(x, z)
  return { speed: round(Math.hypot(x, y, z), 2), direction_deg: Math.round(Math.atan2(z, x) * 180 / Math.PI), up_deg: Math.round(Math.atan2(y, flat) * 180 / Math.PI) }
}
const contacts = (h, row) => row.hits.slice(0, 12).map(([i, tick]) => `${h.world.items[i].name} at ${(tick / 120).toFixed(2)} s`)
const tests = row => row.score.tests.map(t => ({ ok: Boolean(t.pass), detail: t.detail }))

// First moment two 30 Hz paths part by more than their own timestep error up to that moment.
// The app compares with the largest error of the whole run, which a late bounce can make metres wide.
function pathsPart(before, after) {
  const gap = (a, b, j) => Math.hypot(a.path[j] - b.path[j], a.path[j + 1] - b.path[j + 1], a.path[j + 2] - b.path[j + 2])
  let error = 0
  for (let j = 0; j < before[0].path.length; j += 3) {
    for (const [x, ...finer] of [before, after]) for (const y of finer) error = Math.max(error, gap(x, y, j))
    const apart = gap(before[0], after[0], j)
    if (apart > Math.max(.015, error * 1.5)) return { time: round(j / 90), apartCm: round(apart * 100, 1), errorCm: round(error * 100, 1) }
  }
  return null
}

function checked(h, frozen, row, seconds) {
  const full = simulate(frozen, { id: row.id, vel: row.vel }, seconds, true)
  if (!sameOutcome(row, full)) return null
  const trials = checkSensitivity(frozen, full, seconds)
  const p = [Boolean(full.score.pass), ...trials.map(t => Boolean(full.score.pass) !== t.goalChanged)]
  return {
    id: row.id, velocity: row.vel.map(v => round(v)), exact: [...row.vel], ...heading(row.vel), seconds,
    rates: p, confirmed: p.every(Boolean), tests: tests(full), contacts: contacts(h, full),
    drift: Math.max(...trials.map(t => t.drift)),
    varies: [...(trials.some(t => t.contactsChanged) ? ['contacts'] : []), ...(trials.some(t => t.movedChanged) ? ['which parts move'] : [])],
  }
}

// Forecast-ordered batches where supported, otherwise three guided rounds. Confirm at 120, 240 and 480 Hz.
// Stops early at the time limit, or after the round in which `enough` launches are confirmed.
export async function search(h, { launches = 256, seconds = h.seconds, limit = 600, keep = 3, enough = Infinity, onProgress = null } = {}) {
  await ready()
  if (!h.compiledGoal) throw Error(h.scene ? 'This world has no goal that can be checked. Add goal_checks and build it again.' : 'This world has no goal yet. Call open_model again with the same file and a goal.')
  if (!Number.isInteger(launches) || launches < 2 || launches > LIMITS.launches) throw Error(`launches is ${launches}. Use 2 to ${LIMITS.launches}.`)
  if (!Number.isInteger(seconds) || seconds < 1 || seconds > LIMITS.seconds) throw Error(`seconds is ${seconds}. Use a whole number from 1 to ${LIMITS.seconds}.`)
  const goal = h.compiledGoal, late = goal.rules.find(r => r.deadline > seconds)
  if (late) throw Error(`The goal has a ${late.deadline} s deadline. seconds is ${seconds}.`)
  const begin = now(), left = () => limit * 1000 - (now() - begin)
  const frozen = frozenWorld(h.world, h.actor, goal)
  const range = automaticLimits(h.world, goal, seconds)
  // A sentence that says roll, push or slide gets level pushes first, and throws only when none works.
  const level = levelPush(h.goal)
  if (level) range.down = range.up = 0
  const params = { count: launches, seconds, ...range }, stand = standIn(h.world, assets, goal, h.actor), ordered = !notCovered(stand?.world ?? h.world, goal)
  const next = ordered ? null : planner(h.world, goal, params)
  const rows = [], seen = new Map()
  const good = () => rows.filter(r => r.id && r.score.pass).sort(bestFirst)
  const confirm = () => {
    const sure = []
    for (const row of good().slice(0, 12)) {
      if (sure.length >= keep || left() < -5000) break
      if (!seen.has(row.id)) seen.set(row.id, checked(h, frozen, row, seconds))
      if (seen.get(row.id)?.confirmed) sure.push(seen.get(row.id))
    }
    return sure
  }
  let stopped = null
  // A fast forecast picks the next few launches where it covers the world. Rapier decides every one.
  const steady = r => seen.has(r.id) && !seen.get(r.id)?.confirmed ? { ...r, score: { ...r.score, pass: false } } : r
  if (ordered) {
    let half = level ? Math.ceil(launches / 2) : Infinity
    let order = new LaunchSearch(h.world, h.actor, goal, params, { net: null, trust: null, standIn: stand })
    rows.push(simulate(frozen, { id: 0, vel: [...h.world.items[h.actor].vel] }, seconds))
    while (rows.length < launches && !stopped) {
      if (rows.length >= half) {
        half = Infinity
        if (!confirm().length) {
          Object.assign(params, automaticLimits(h.world, goal, seconds)); Object.assign(range, params)
          const id = order.id
          order = new LaunchSearch(h.world, h.actor, goal, params, { net: null, trust: null, standIn: stand })
          order.id = id
        }
      }
      const batch = order.next(4, rows.map(steady)).slice(0, launches - rows.length)
      if (!batch.length) break
      let hit = false
      for (const a of batch) {
        const row = simulate(frozen, a, seconds)
        rows.push(row)
        hit ||= row.score.pass
        if (rows.length % 16 === 0) onProgress?.(rows.length, launches)
        if (left() < 0) { stopped = 'time limit'; break }
      }
      if (hit && !stopped && confirm().length >= enough) stopped = 'found enough'
    }
  }
  for (let r = 0; r < 3 && !stopped && !ordered; r++) {
    for (const a of next(r, rows)) {
      rows.push(simulate(frozen, a, seconds))
      if (rows.length % 16 === 0) onProgress?.(rows.length, launches)
      if (left() < 0) { stopped = 'time limit'; break }
    }
    if (!stopped && r < 2 && good().length && confirm().length >= enough) stopped = 'found enough'
  }
  const works = confirm(), passing = good()
  const best = rows.filter(r => r.id).sort(bestFirst)[0]
  const original = rows.find(r => r.id === 0)
  const result = {
    ok: works.length > 0, works, tried: rows.length - 1, planned: launches - 1, passed120: passing.length, stopped,
    fragile: [...seen.values()].filter(c => c && !c.confirmed), seconds,
    range: { speed: [range.min, range.max], up: [range.down, range.up] },
    withoutLaunch: Boolean(original?.score.pass), thrown: level && range.up > 0 && works.length > 0,
    ms: Math.round(now() - begin),
  }
  if (!works.length && best) result.closest = { id: best.id, velocity: best.vel.map(v => round(v)), ...heading(best.vel), tests: tests(best), contacts: contacts(h, best), works120: Boolean(best.score.pass) }
  return result
}

function action(launch) {
  const vel = launch?.exact ?? launch?.velocity ?? launch?.vel ?? launch
  if (!Array.isArray(vel) || vel.length !== 3 || !vel.every(v => Number.isFinite(v) && Math.abs(v) <= 1000)) throw Error('A launch is a velocity [x, y, z] in m/s, at most 1000 each way.')
  return { id: launch?.id ?? 1, vel: [...vel] }
}

// A world from a 3D model file, with what was guessed about it. The goal is optional: without one the answer
// lists what is in the scene and goals that fit it.
export async function openWorld({ file, goal, seconds = 4, ...options }, onProgress = null) {
  await ready()
  const m = await openModel(file, options, onProgress && ((n, of) => { if (of) onProgress(n, of) }))
  let compiled = null, goalError = null
  if (goal !== undefined) try { compiled = compileScenario(goal, { engine: 'rapier', world: m.scene, actor: m.actor }) } catch (e) { goalError = e.message }
  for (const [id, a] of m.assets) assets.set(id, a)
  return { handle: { scene: null, sentence: goal ?? '', world: m.scene, actor: m.actor, goal: goal ?? '', seconds: Math.max(seconds, ...(compiled?.goal.rules ?? []).map(r => Math.min(LIMITS.seconds, Math.ceil(r.deadline ?? 0)))), goalChecks: null, compiledGoal: compiled?.goal ?? null, lines: compiled?.lines ?? [] }, goalError, said: m.said, ideas: m.ideas, added: m.added }
}
export function forgetWorld(h) { for (const o of h.world.items) if (o.asset) assets.delete(o.asset) }
export const meshes = assets

// Play one launch at the three rates.
export async function replay(h, launch, { seconds = launch?.seconds ?? h.seconds } = {}) {
  await ready()
  const frozen = frozenWorld(h.world, h.actor, h.compiledGoal), a = action(launch)
  return checked(h, frozen, simulate(frozen, a, seconds), seconds)
}

// ---------- what if ----------

export const CHANGES = ['gravity', 'mass', 'friction', 'bounce', 'wind', 'move', 'remove']
const PRESETS = ['add-obstacle', 'remove-doorway', 'lock-pendulum', 'disable-fields', 'disable-agents']
export { PRESETS }

function partIndex(h, ref) {
  const items = h.world.items, key = String(ref ?? '').toLowerCase()
  let i = items.findIndex(o => o.id.toLowerCase() === key)
  if (i < 0) i = items.findIndex(o => o.name.toLowerCase() === key)
  if (i < 0) throw Error(`No part "${ref}". Parts: ${list(items.slice(0, 40).map(o => o.id))}.`)
  return i
}
const between = (v, lo, hi, what) => {
  if (typeof v !== 'number' || !Number.isFinite(v) || v < lo || v > hi) throw Error(`${what} is ${JSON.stringify(v) ?? 'missing'}. Use ${lo} to ${hi}.`)
  return v
}

// One change, written as the app's interventions are: {id, label, summary, apply(world)}.
function intervention(h, change) {
  const kind = change?.kind, { world, actor } = h
  if (PRESETS.includes(kind)) {
    const iv = buildInterventions(world, actor).find(x => x.id === kind)
    if (!iv) throw Error(`"${kind}" does not apply to this world. Available: ${list(CHANGES.concat(buildInterventions(world, actor).map(x => x.id).filter(x => PRESETS.includes(x))))}.`)
    return iv
  }
  if (!CHANGES.includes(kind)) throw Error(`change.kind is ${JSON.stringify(kind) ?? 'missing'}. Use one of: ${list(CHANGES.concat(PRESETS))}.`)
  // The app reads 'mass-set' as a new mass for the launched object, so other parts need another id.
  const own = change.part === undefined || partIndex(h, change.part) === actor
  const make = (label, summary, edit) => ({ id: kind === 'mass' ? (own ? 'mass-set' : 'mass-part') : kind, label, summary, apply: w => { edit(w); return { ok: true, summary, noOp: JSON.stringify(w) === JSON.stringify(world) } } })
  if (kind === 'move') {
    const i = partIndex(h, change.part), by = change.by
    if (!Array.isArray(by) || by.length !== 3) throw Error('change.by must be [x, y, z] in metres.')
    by.forEach((v, k) => between(v, -40, 40, `change.by[${k}]`))
    if ((world.systems?.joints ?? []).some(j => j.a === world.items[i].id || j.b === world.items[i].id)) throw Error(`"${world.items[i].id}" is attached by a joint. Move it by building the scene again.`)
    return make(`Move ${world.items[i].name}`, `moved by [${by}] m`, w => by.forEach((v, k) => { w.items[i].pos[k] = round(w.items[i].pos[k] + v, 4) }))
  }
  if (kind === 'remove') {
    const i = partIndex(h, change.part)
    if (i === actor) throw Error('The launched object cannot be removed.')
    return make(`Remove ${world.items[i].name}`, 'removed', w => removeBody(w, world.items[i].id))
  }
  if (change.part !== undefined && kind !== 'gravity' && kind !== 'wind') {
    const i = partIndex(h, change.part), o = world.items[i]
    const [key, lo, hi, unit] = { mass: ['mass', .01, 200, ' kg'], friction: ['friction', 0, 1, ''], bounce: ['bounce', 0, 1, ''] }[kind]
    if (kind === 'mass' && !o.dynamic) throw Error(`"${o.id}" is fixed, so its mass does nothing.`)
    between(change.value, lo, hi, 'change.value')
    return make(`${o.name} ${kind}`, `${o[key]}${unit} → ${change.value}${unit}`, w => { w.items[i][key] = change.value })
  }
  const p = defaultFlipParams(world, actor).find(x => x.id === kind)
  const [lo, hi] = { gravity: [0, 30], mass: [.05, 200], friction: [0, 3], bounce: [0, 2.5], wind: [0, 50] }[kind]
  between(change.value, lo, hi, 'change.value')
  return make(p.label, `${p.baseline} → ${change.value} ${p.unit}`, w => { const next = applyParamValue(world, actor, p, change.value); for (const k of Object.keys(w)) delete w[k]; Object.assign(w, next) })
}

export async function whatIf(h, launch, change) {
  await ready()
  const a = action(launch), seconds = launch?.seconds ?? h.seconds, iv = intervention(h, change)
  const base = frozenWorld(h.world, h.actor, h.compiledGoal)
  const before = [1, 2, 4].map(s => simulate(base, a, seconds, false, s)), was = passes(before)
  const prep = prepareSingleIntervention(h.world, h.actor, h.goal, { goal: h.compiledGoal }, iv, [], assets, preflightRapier(h.world, { tol: .005, assets }))
  const out = { change: iv.label + ': ' + (prep.done ? prep.result.summary : prep.summary), before: { rates: was, agrees: agree(was), tests: tests(before[0]), contacts: contacts(h, before[0]) } }
  if (prep.done) return { ...out, status: prep.result.status, possible: false, reason: prep.result.reason }
  const actor = prep.modWorld.items.findIndex(o => o.id === h.world.items[h.actor].id)
  if (h.goalChecks) {
    // Compiled rules hold part numbers, which shift when a part is removed. Checks name parts by id.
    try { prep.modFrozen.goal = compileScenario(h.goal, { engine: 'rapier', world: prep.modWorld, actor, goalChecks: h.goalChecks }).goal }
    catch (e) { return { ...out, status: 'INVALIDATED', possible: false, reason: 'The goal cannot be checked in the changed world: ' + e.message } }
  }
  const after = [1, 2, 4].map(s => simulate(prep.modFrozen, a, seconds, false, s)), is = passes(after)
  const done = finalizeInterventionRun(prep, was, {
    ratePass: is, pathShiftCm: round(deviation(before[0].path, after[0].path) * 100), survivedIds: [], tests0: tests(after[0]).map(t => ({ pass: t.ok, detail: t.detail })),
    origTouchedMovable: before[0].hits.some(([i]) => i !== h.actor && h.world.items[i].dynamic),
  })
  const same = change.kind === 'move' && h.world.items[partIndex(h, change.part)].name // already apart at the start
  const cmp = computeParallelReplay(h.world, prep.modWorld, h.actor, h.goal, a, seconds, assets)
  return {
    ...out, possible: true, status: done.status, noOp: done.noOp, noEffect: done.noEffectReason,
    after: { rates: is, agrees: agree(is), tests: tests(after[0]), contacts: contacts({ world: prep.modWorld }, after[0]) },
    agrees: agree(was) && agree(is), pathShiftCm: done.pathShiftCm,
    // Differences smaller than thresholdCm could come from the timestep alone.
    thresholdCm: round(cmp.thresholdM * 100, 1),
    launchedParts: pathsPart(before, after),
    firstDifference: cmp.firstDivergence && cmp.firstDivergence.bodyName !== same ? { time: cmp.firstDivergence.time, part: cmp.firstDivergence.bodyName, apartCm: round(cmp.firstDivergence.distM * 100, 1) } : null,
    firstContactDifference: cmp.firstContactDiff?.detail ?? null,
  }
}

// ---------- flip ----------

export const PROPERTIES = ['gravity', 'mass', 'friction', 'bounce', 'wind', 'obstacle_pos']

// Smallest tested change of each property that turns a pass into a fail, or the reverse.
export async function flip(h, launch, property, { limit = 600, onProgress = null } = {}) {
  await ready()
  if (property !== undefined && !PROPERTIES.includes(property)) throw Error(`property is ${JSON.stringify(property)}. Use one of: ${list(PROPERTIES)}.`)
  const a = action(launch), seconds = launch?.seconds ?? h.seconds
  const params = defaultFlipParams(h.world, h.actor).filter(p => !property || p.id === property)
  if (!params.length) return { found: false, results: [], untested: [property], reason: 'This world has no obstacle to move.' }
  const begin = now(), issues = preflightRapier(h.world, { tol: .006, assets })
  const base = passes([1, 2, 4].map(s => simulate(frozenWorld(h.world, h.actor, h.compiledGoal), a, seconds, false, s)))
  const results = [], untested = []
  let slowest = 0
  for (const [i, p] of params.entries()) {
    const t = now()
    // A property takes one uninterrupted scan. Skip it if the last ones suggest it would run over.
    if (results.length && t - begin + slowest > limit * 1000) { untested.push(p.id); continue }
    results.push(searchParameterFlips(h.world, h.actor, h.goal, a, seconds, p, assets, { basePreflightIssues: issues }))
    slowest = Math.max(slowest, now() - t)
    onProgress?.(i + 1, params.length)
  }
  return { found: results.some(r => r.smallestFlip), baseline: base, agrees: agree(base), results, untested, ms: Math.round(now() - begin) }
}

// ---------- plan ----------

// Search modules that may not be in this build yet. Null when the file or the function is missing.
export async function optional(file, name) {
  const url = new URL('./src/' + file, import.meta.url)
  if (!existsSync(url)) return null
  const mod = await import(url)
  return typeof mod[name] === 'function' ? mod[name] : null
}

// Several pushes in a row, for goals one push cannot reach.
export async function plan(h, options = {}) {
  await ready()
  const planPushes = await optional('plan-search.js', 'planPushes')
  return planPushes ? { available: true, ...await planPushes(h.world, h.compiledGoal, { ...options, assets }) } : { available: false }
}

// ---------- hand over to the app ----------

// The app's own .afterimage format. The launch, if any, becomes the start velocity.
// A world as it is, such as one that was learned from a recording. `like` keeps the goal and the thing to launch.
export async function takeWorld(world, { actor = 0, goal = '', seconds = 4, like = null } = {}) {
  await ready()
  if (like) return { ...like, world, scene: null }
  const compiled = goal ? compileScenario(goal, { engine: 'rapier', world, actor }) : null
  return { scene: null, sentence: goal, world, actor, goal, seconds: Math.max(seconds, ...(compiled?.goal.rules ?? []).map(r => Math.min(LIMITS.seconds, Math.ceil(r.deadline ?? 0)))), goalChecks: null, compiledGoal: compiled?.goal ?? null, lines: compiled?.lines ?? [] }
}

export async function worldFile(h, launch) {
  const scene = structuredClone(h.world)
  if (launch) scene.items[h.actor].vel = action(launch).vel
  return serialize(scene, assets)
}

export { byRate }
