// Runs the engine in a process of its own. The server can stop this process at any time
// (time limit, cancelled call, physics crash) and start another, so nothing here is the only copy.
import { ready, takeWorld, openWorld, forgetWorld, meshes, build, search, plan, whatIf, flip, worldFile, byRate, RATES } from '../engine.mjs'
import { designChange } from '../src/design-search.js'
import { describe, explain, readRecording, withCause } from '../src/learn.js'
import { alternatives, tellingPush, clearPush } from '../src/learn-plan.js'
import { drawEffects } from '../src/effects.js'
import { asScene, change as changeFilm, halves, freePart, fromPicture, kindOf, learnFilm, predictAll } from '../src/video-world.js'
import { reach as reachIt, sayReach } from '../src/film-aim.js'
import { placeOn } from '../src/film-track.js'
import { changeCourse, nameOf, orderOf, sayStory, sureFor, topOf } from '../src/film-course.js'
import { readFilm } from './film.mjs'
import { RapierFuturesBackend } from '../src/futures-backend.js'
import { SimulationBudget } from '../src/futures-budget.js'
import { validateObservationRecording } from '../src/futures-evidence.js'
import { evaluateActiveObservationPlan } from '../src/futures-probe-engine.js'
import { attributeCausalNecessity } from '../src/futures-causal-graph.js'

const handles = new Map() // world id -> engine handle, rebuilt from the scene when missing
const n = (x, d = 2) => Number(Number(x).toFixed(d))
const drop = o => Object.fromEntries(Object.entries(o).filter(([, v]) => v !== undefined && v !== null && !(Array.isArray(v) && !v.length)))

const store = (id, h) => {
  if (handles.size >= 20) { const [old, x] = handles.entries().next().value; handles.delete(old); forgetWorld(x) }
  handles.set(id, h)
}
async function handleOf({ id, scene, sentence, model, raw }) {
  if (!handles.has(id)) {
    if (raw && !model && !scene) { store(id, await takeWorld(raw.world, raw)); return handles.get(id) }
    const { handle } = model ? await openWorld(model) : await build(scene, sentence)
    if (!handle) throw Error('This world no longer builds. Call build_world again.')
    store(id, raw ? await takeWorld(raw.world, { like: handle }) : handle)
  }
  return handles.get(id)
}

const rates = p => p.every(Boolean) ? 'works at 120, 240 and 480 Hz' : !p.some(Boolean) ? 'fails at 120, 240 and 480 Hz' : byRate(p)
const showTests = (h, t) => t.map((x, i) => `${h.lines[i] ?? 'Goal'}: ${x.ok ? 'met' : 'NOT met'} (${x.detail})`)
const showLaunch = l => drop({ velocity: l.velocity, speed: l.speed, direction_deg: l.direction_deg, up_deg: l.up_deg })
const SENSITIVE = 'The three timesteps disagree. The answer depends on the timestep, so do not present it as a result.'

const ops = {
  async build({ id, scene, sentence, detail }) {
    const b = await build(scene, sentence), h = b.handle
    if (h && id) handles.set(id, h)
    const out = drop({
      ready: b.ok, name: h?.world.name, problems: b.problems,
      goal: b.goal, checked_as: b.checks, check_written_by: h && (b.checksBy === 'assistant_checks' ? 'you' : b.checksBy === 'parser' ? 'Afterimage' : undefined),
      claims: b.claims && (b.claims.hasClaims ? `${b.claims.claims.filter(c => c.ok).length} of ${b.claims.claims.length} measured facts true` + (b.claims.unchecked?.length ? `, ${b.claims.unchecked.length} not checked` : '') : 'none given'),
      assumed: b.assumptions?.slice(0, 20).map(a => String(a).slice(0, 200)), notes: b.notes,
    })
    if (h) {
      out.launched = h.world.items[h.actor].id
      out.parts = h.world.items.length
      if (detail) {
        out.measured = (b.claims.claims ?? []).filter(c => c.ok).slice(0, 40).map(c => c.summary)
        out.layout = h.world.items.slice(0, 60).map(o => `${o.id} | ${o.name} | ${o.kind.toLowerCase()} | centre [${o.pos.map(v => n(v))}] | size [${o.size.map(v => n(v))}]${o.dynamic ? ` | moves, ${o.mass} kg` : ''}`)
        if (h.world.items.length > 60) out.layout.push(`and ${h.world.items.length - 60} more`)
      }
    }
    return { result: out, scene: h?.scene, built: Boolean(h) }
  },

  async open({ id, model, limit = 60 }, progress) {
    const m = await openWorld(model, progress), h = m.handle, o = h.world.items
    if (id && !m.goalError) store(id, h)
    const shown = [...o].map((x, i) => ({ x, i })).sort((a, b) => b.x.dynamic - a.x.dynamic || Math.max(...b.x.size) - Math.max(...a.x.size)).slice(0, limit)
    return { result: drop({
      ready: Boolean(h.compiledGoal), name: h.world.name, read: m.said,
      parts: shown.map(({ x }) => `${x.id} | ${x.name} | centre [${x.pos.map(v => n(v))}] | size [${x.size.map(v => n(v, 3))}]${x.dynamic ? ` | moves, about ${n(x.mass, 3)} kg` : ' | held still'}${x.cavity ? ' | hollow, open at the top' : ''}`),
      more_parts: o.length > limit ? o.length - limit : undefined,
      launched: o[h.actor].id, added: m.added ? 'The scene had nothing easy to throw, so a ball was added.' : undefined,
      goal: h.goal || undefined, checked_as: h.lines, goal_problem: m.goalError ?? undefined, goals_that_fit: m.ideas,
    }), kept: !m.goalError }
  },

  async search({ world, launches, seconds, limit }, progress) {
    const h = await handleOf(world)
    const s = await search(h, { launches, seconds, limit, enough: 3, onProgress: progress })
    const out = {
      found: s.ok, tried: s.tried, worked_at_120_hz: s.passed120, seconds_simulated: s.seconds,
      launches: s.works.map(w => ({ ...showLaunch(w), result: rates(w.rates), evidence: showTests(h, w.tests), hits: w.contacts, ...(w.varies.length ? { varies_with_timestep: w.varies } : {}) })),
    }
    if (s.stopped) out.stopped_early = s.stopped === 'time limit' ? `time limit, after ${s.tried} of ${s.planned} launches` : `after round with 3 confirmed launches (${s.tried} of ${s.planned} tried)`
    if (s.withoutLaunch) {
      out.found = false
      out.launches = []
      out.warning = 'The goal is already met with no launch at all, so no launch can be credited with it. Something falls or drifts on its own, or the check is too loose. Fix the scene or goal_checks with build_world, or tell the user.'
      return { result: out, launches: [] }
    }
    if (s.thrown) out.warning = 'The sentence asks for a roll or a push. No level push worked, so these launches leave the ground. Tell the user.'
    if (!s.ok) {
      if (s.fragile.length) out.only_at_some_timesteps = s.fragile.slice(0, 3).map(w => ({ ...showLaunch(w), result: rates(w.rates) }))
      if (s.closest && !s.closest.works120) out.closest_miss = { ...showLaunch(s.closest), evidence: showTests(h, s.closest.tests), hits: s.closest.contacts }
      out.searched = `speeds ${s.range.speed[0]} to ${s.range.speed[1]} m/s, upward ${s.range.up[0]} to ${s.range.up[1]} m/s, every direction`
    }
    return { result: out, launches: s.works.map(w => ({ velocity: w.exact, seconds: w.seconds })) }
  },

  async plan({ world, pushes, limit }) {
    const h = await handleOf(world), p = await plan(h, { maxPushes: pushes ?? 3, seconds: Math.min(60, limit ?? 60) })
    if (!p.available) return { result: { found: false, reason: 'This build has no planner for several pushes.' } }
    const show = x => x.map(k => ({ at_seconds: n(k.at), velocity: k.vel.map(v => n(v, 3)) }))
    return { result: drop({
      found: p.solved, reason: p.reason, pushes: p.solved ? show(p.pushes) : undefined, seconds: p.seconds && n(p.seconds),
      result: p.solved ? rates(p.checks.map(c => c.pass)) : undefined,
      near_copies_that_also_work: p.robustness ? `${p.robustness.passed} of ${p.robustness.tried}` : undefined,
      closest: p.solved ? undefined : p.closest && { pushes: show(p.closest.pushes ?? []), metres_of_path_left: p.closest.remaining == null ? undefined : n(p.closest.remaining) },
    }) }
  },

  async whatif({ world, launch, change }) {
    const h = await handleOf(world), w = await whatIf(h, launch, change)
    const side = x => ({ result: rates(x.rates), evidence: showTests(h, x.tests), hits: x.contacts })
    const out = { change: w.change, before: side(w.before) }
    if (!w.possible) return { result: { ...out, after: null, cannot_compare: w.reason } }
    Object.assign(out, { after: side(w.after), outcome: { SURVIVED: 'still works', BROKEN: 'stops working', RESCUED: 'starts working', STILL_UNSOLVED: 'fails both times', TIMESTEP_SENSITIVE: 'depends on the timestep' }[w.status], timesteps_agree: w.agrees })
    if (!w.agrees) out.warning = SENSITIVE
    if (w.noOp) out.note = 'This change left the world as it was.'
    else if (w.noEffect) out.note = w.noEffect
    const name = h.world.items[h.actor].name
    out.first_difference = w.launchedParts ? `${name} is ${w.launchedParts.apartCm} cm off its earlier path at ${n(w.launchedParts.time)} s (timestep error so far ${w.launchedParts.errorCm} cm).`
      : w.firstDifference
      ? `By ${n(w.firstDifference.time)} s ${w.firstDifference.part} is ${w.firstDifference.apartCm} cm from its earlier path. That is the first gap too large to blame on the timestep (${w.thresholdCm} cm).`
      : `${change.kind === 'move' ? 'Apart from the moved part, nothing' : 'Nothing'} leaves its earlier path by more than the timestep alone could explain (${w.thresholdCm} cm).`
    out.first_contact_difference = w.firstContactDifference ?? 'Same contacts in the same order.'
    return { result: out }
  },

  async flip({ world, launch, property, limit }, progress) {
    const h = await handleOf(world), f = await flip(h, launch, property, { limit, onProgress: progress })
    if (!f.baseline) return { result: { found: false, reason: f.reason } }
    const works = f.baseline[0]
    const out = {
      launch_now: rates(f.baseline),
      properties: f.results.map(r => {
        const line = { property: r.param, about: r.label, now: `${r.baseline} ${r.unit}`, tested: `${r.range[0]} to ${r.range[1]} ${r.unit}` }
        const s = r.smallestFlip
        if (!s) return { ...line, flips: false, why: r.noEffectReason ?? 'Same outcome at every value tested. A narrow flip between test points could be missed.' }
        const up = s.delta > 0 ? '+' : ''
        return {
          ...line, flips: true, at: `${s.flipValue} ${r.unit}`, change: `${up}${s.delta} ${r.unit}`, then: works ? 'stops working' : 'starts working',
          confirmed_at_all_timesteps: s.confirmed3Rate || s.confirmedBothOuter,
          ...(s.rateDisagreementBand ? { uncertain_between: `${s.lo} and ${s.hi} ${r.unit}: the timesteps disagree in there` } : { boundary_between: `${s.lo} and ${s.hi} ${r.unit}` }),
          ...(r.flips.length > 1 ? { other_flips_near: r.flips.slice(1, 5).map(x => n((x.lo + x.hi) / 2, 3)) } : {}),
        }
      }),
    }
    if (!f.agrees) out.warning = SENSITIVE
    if (f.untested.length) out.not_tested = `Out of time before: ${f.untested.join(', ')}. Ask for one of them with "property".`
    return { result: out }
  },

  async design({ world, launch, aim, allow, lock, limit }, progress) {
    const h = await handleOf(world), seconds = Math.max(1, Math.min(10, Math.round(launch.seconds ?? h.seconds)))
    const mode = { make_it_work: 'fix', make_it_reliable: 'robust', stop_it: 'prevent' }[aim]
    const d = await designChange(h.world, h.actor, { text: h.goal, checks: h.goalChecks }, launch.exact ?? launch.velocity, { assets: meshes, mode, allow, lock, seconds, budgetMs: 1000 * (limit ?? 30), yieldMs: 250, onProgress: p => progress(Math.round(100 * p.done), 100) })
    const near = r => r && `${r.passed} of ${r.of}`, still = mode === 'prevent' ? 'near_copies_it_also_stops' : 'near_copies_that_also_work'
    const every = { fix: 'works', robust: 'works', prevent: 'no longer happens' }[mode] + ' at 120, 240 and 480 Hz'
    return { result: drop({
      found: d.status === 'found', already: d.status === 'already' || undefined, reason: d.message,
      launch_now: rates(d.baseline.rates.happens[0]), now: d.baseline.detail, [still + '_now']: near(d.baseline.reliable),
      changes: d.options.map(o => ({ change: o.sentence, result: every, after: o.after, [still]: near(o.reliable), ...(o.fragile ? { warning: 'Only just works. Slightly different launches mostly do not.' } : {}),
        edits: o.changes.map(c => drop({ part: c.part, property: c.property, from: c.from, to: c.to, unit: c.unit })) })),
      depends_on_timestep: d.sensitive.map(o => o.sentence),
      tried: d.searched.ranges.slice(0, 40), not_reached: d.searched.notReached.slice(0, 20), kept_as_is: d.searched.held, search_note: d.searched.note, simulations: d.searched.sims,
    }) }
  },

  // What really happened after a launch, and what about this world explains it.
  async learn({ world, recordings }, progress) {
    const h = await handleOf(world), clips = recordings.map(r => readRecording({ format: 'afterimage-recording', version: 1, launch: { body: r.launched ?? h.world.items[h.actor].id, vel: r.velocity }, times: r.times, tracks: r.tracks, noise: r.noise }, h.world))
    const got = await explain(h.world, clips, meshes, { patience: 30000, tell: p => progress(Math.round(100 * (p.part ?? 0)), 100) }), thrown = clips[0].launch.body
    const push = got.unclear ? clearPush(h.world, clips.at(-1), meshes, { where: got.where }) : tellingPush(h.world, got.usual ? got.found.map(f => ({ ...f, main: true })) : alternatives(h.world, clips, got.found, meshes), clips[0], meshes)
    const first = got.found[0], learned = first.cause.length && !got.unclear ? withCause(h.world, first.cause, thrown) : null
    if (learned) { for (const k of ['fields', 'magnets', 'water', 'links', 'pushes']) (learned.systems?.[k] ?? []).forEach((r, i) => { if (/^found-/.test(r.id)) r.id = `found-${k}-${i}-${learned.systems[k].length}` }); if (learned.systems && Object.values(learned.systems).every(a => !a.length)) delete learned.systems; else if (learned.systems) drawEffects(learned) }
    return { learned, result: drop({
      as_expected: got.usual || undefined, explained: got.usual ? undefined : got.explained, unclear: got.unclear ? 'Something is different, but it only shows after things knock into each other. A launch that stays clear of them would show what it is.' : undefined,
      explanations: got.usual || got.unclear ? undefined : got.found.map(f => ({ what: describe(h.world, f.cause, thrown), chance: n(f.chance), fits_to_times_the_noise: n(f.off, 1) })),
      only_up_to_the_first_knock: got.messy || undefined, off_before_learning_times_the_noise: n(got.before, 1),
      to_settle_it: push && push.tells >= .05 ? { velocity: push.vel.map(v => n(v)), why: 'The explanations still open differ most after this launch. Record it and call again with both recordings.' } : undefined,
    }) }
  },

  async film({ file, points, others = [], fps, start, end, click, second, options, test, ask, reach }, progress) {
    if (options.on === 'arms' && !file) throw Error('For the last of two arms I need the video file itself, because it also matters which way the arm lies.')
    const rangeOf = (one, others) => { const all = [one, ...others], seen = [Math.max(...all.map(t => t.findIndex(Boolean))), Math.min(...all.map(t => t.findLastIndex(Boolean)))]; return ['swing', 'spring', 'meet', 'arms', 'track', 'course'].includes(options.on) || others.length || !options.on && kindOf(all, seen) ? seen : freePart(one) }
    const half = (one, others) => { const range = rangeOf(one, others); return halves([one, ...others], range, options.on) }
    const f = file ? await readFilm(file, { start, end, click, second, bar: options.on === 'arms', half: test === false ? null : half }, progress) : { points, others, fps, H: undefined, start: 0 }
    const { range, cut } = f.range ? f : half(f.points, f.others), got = learnFilm(f.points, f.fps, range, { ...options, auto: !options.on, prefix: f.prefix ?? null, cut, others: f.others, test, bottom: f.H, scene: f.empty && { empty: f.empty, W: f.W, H: f.H } }), { v, test: c } = got
    // Planks go by the order in which the ball gets to them. Moved ones are given by where the two ends of their top are then.
    const planks = v.kind === 'course' ? orderOf(got.course).map(k => ({ k, name: nameOf(got.course, k), top: topOf(got.course, changeCourse(got).course.world.surfaces[k]) })) : null, asked = ask
    if (ask?.planks) { if (!planks) throw Error('"move_planks" is for a ball that goes over planks.'); const moved = {}; for (const m of ask.planks) { const q = planks[m.plank - 1]; if (!q) throw Error(`There are only ${planks.length} of them.`); const [a, b] = q.top, o = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], w = (m.steeper_deg ?? 0) * Math.PI / 180 * Math.sign((b[1] - a[1]) * (b[0] - a[0]) || 1), go = p => [o[0] + (p[0] - o[0]) * Math.cos(w) - (p[1] - o[1]) * Math.sin(w) + (m.right_cm ?? 0) / 100 * v.px, o[1] + (p[0] - o[0]) * Math.sin(w) + (p[1] - o[1]) * Math.cos(w) - (m.up_cm ?? 0) / 100 * v.px]; moved[q.k] = { a: go(a), b: go(b) } } const { planks: _, ...rest } = ask; ask = { ...rest, moved } }
    if (planks && ask?.bounce !== undefined) { const e = changeCourse(got).course.world.surfaces.map(s => s.e); ask = { ...ask, bounce: ask.bounce / (e.reduce((a, b) => a + b, 0) / e.length) } }
    const sure = c => { const t = sureFor(got, c); return t === Infinity ? 'to the end' : n(t, 2) + ' s' }
    const world = asScene(v, got), cm = x => n(100 * x, 1), T = v.times.at(-1), end3 = c => { const t = [T / 2, T], w = c ? changeFilm(v, got, c) : got; const each = predictAll(v, w, t).map((track, k) => { const from = (v.paths?.[k] ?? v.path)[0]; return track.map((q, i) => ({ after_seconds: n(t[i], 2), moved_cm: [cm(q[0] - from[0]), cm(q[1] - from[1])] })) }); return each.length > 1 ? { first: each[0], second: each[1] } : each[0] }
    return { world, result: drop({
      followed: `${range[1] - range[0] + 1} pictures, ${n(f.start + range[0] / f.fps, 2)} to ${n(f.start + range[1] / f.fps, 2)} s of the video, ${n(T, 2)} s in reality`, learned: [...v.notes, ...got.says].length ? [...v.notes, ...got.says] : ['Gravity and how it left explain all of it.'],
      width_cm: cm(v.size), slowed_down: n(v.slow, 1), left_at_m_per_s: v.kind ? undefined : got.vel.slice(0, 2).map(x => n(x)),
      kind: { swing: 'on a string', spring: 'on a spring', meet: 'two things on a table', arms: 'the last of two arms joined end to end', track: 'down a ramp and out over a table', course: 'over planks, a table or a floor' }[v.kind],
      test: c?.failed ? { what: 'From the first half alone it could not have told.', why: c.failed } : c && v.kind === 'arms' ? { what: 'Learned from the first half only, then predicted the second half without seeing it. Arms like these soon depend on the smallest differences.', seconds_still_to_come: n(c.left, 2), stayed_within_a_tenth_of_their_reach_for_s: n(c.kept[10].until, 2), within_a_quarter_for_s: n(c.kept[25].until, 2), expected_that_for_s: c.expected === null ? undefined : n(c.expected, 2), off_by_cm_on_average: cm(c.mean), pictures_not_compared: c.unseen || undefined } : c ? { what: 'Learned from the first half only, then predicted the second half without seeing it', path_still_to_come_cm: cm(c.ahead), off_by_cm_on_average: cm(c.mean), at_most_cm: cm(c.most) } : undefined,
      make_it_reach: reach ? (() => { const r = reachIt(v, got, fromPicture(v, [reach[0] * f.W - .5, reach[1] * f.H - .5])); return r ? v.kind === 'course' ? { answer: sayReach(v, r), possible: r.works, works_out_of_ten: r.answer.sure === null ? undefined : Math.round(10 * r.answer.sure), let_go_at_in_the_picture: r.works ? r.answer.place.map((q, k) => n((q + .5) / [f.W, f.H][k], 4)) : undefined } : r.answer ? { answer: sayReach(v, r), possible: r.works, let_go_at_in_the_picture: r.works ? placeOn(got.track.rail, r.answer.s).map((q, k) => n((q + .5) / [f.W, f.H][k], 4)) : undefined, should_stop_within_cm: r.spread === null ? undefined : cm(r.spread) } : { answer: sayReach(v, r), changes: r.changes, possible: r.works, misses_by_cm: cm(r.off) } : { answer: 'On a slope or a spring this question has no use: what if has the slope, the weight and the speed.' } })() : undefined,
      planks: planks?.map((q, i) => ({ number: i + 1, name: q.name, ends_in_the_picture: f.W ? q.top.map(p => [n((p[0] + .5) / f.W, 3), n((p[1] + .5) / f.H, 3)]) : q.top.map(p => p.map(x => n(x, 1))) })),
      what_if: ask && planks ? { changed: asked, what_happens: sayStory(got, changeFilm(v, got, ask), [f.W ?? 640, f.H ?? 400]), fairly_sure_for: sure(ask), as_filmed: end3(), changed_instead: end3(ask), note: 'moved_cm is [to the right, up] from where it started. Tell the user for how long this is fairly sure: after that small differences decide.' } : ask ? { changed: ask, as_filmed: end3(), changed_instead: end3(ask), note: 'moved_cm is [to the right, up] from where it started.' } : undefined,
    }) }
  },

  async file({ world, launch }) { return { text: await worldFile(await handleOf(world), launch) } },

  async futures_probe({ world, observations = [], goal, seconds = 4, max_sims = 220, max_wall_ms = 2500 }) {
    const h = await handleOf(world)
    const goalText = goal || h.goal || ''
    const obsList = (observations || []).map((o, idx) => validateObservationRecording({
      sourceName: o.name || `Observation ${idx + 1}`,
      sourceKind: 'mcp_observation',
      launchVel: o.launch_velocity,
      timestampsSec: o.times,
      positions: o.positions,
      noiseM: o.noise_m ?? 0.012,
      launchUncertaintyMps: o.launch_uncertainty_mps ?? 0,
    }))
    const budget = new SimulationBudget({ maxSims: max_sims, maxWallMs: max_wall_ms })
    const plan = await evaluateActiveObservationPlan({
      world: h.world,
      actorIndex: h.actor,
      goalText,
      observations: obsList,
      seconds,
      assets: h.assets || new Map(),
      budget,
    })
    const bestWorld = plan.fitResult?.discovered ? plan.fitResult.bestWorld : h.world
    let verification = null
    if (plan.recommendedVel && goalText) {
      const prep = RapierFuturesBackend.prepareWorld(bestWorld, h.actor, goalText, h.assets || new Map())
      const seq = [{ type: 'launch', tick: 0, vel: plan.recommendedVel }]
      const rep = RapierFuturesBackend.replayCandidate(prep, seq, seconds)
      const ver = RapierFuturesBackend.verifyResult(prep, seq, rep, seconds)
      verification = { pass_120hz: Boolean(rep.score?.pass), status: ver.status, rates: rates((ver.trials || []).map(t => t.pass)) }
    }
    return {
      updatedWorld: plan.fitResult?.discovered ? bestWorld : null,
      result: drop({
        decision: plan.decision,
        second_probe_needed: plan.secondProbeNeeded,
        reason: plan.reason,
        coverage_fraction_not_probability: n(plan.coverage?.coverageFraction ?? 0, 3),
        coverage_explanation: plan.coverage?.plainExplanation,
        untouched_contacts: (plan.coverage?.unobservedContacts || []).map(c => c.name),
        discovered_model: plan.fitResult ? drop({
          kind: plan.fitResult.modelKind,
          discovered: plan.fitResult.discovered,
          rms_cm: plan.fitResult.jointRmsM != null ? n(plan.fitResult.jointRmsM * 100, 2) : undefined,
          summary: plan.fitResult.summary,
          structure_caveat: plan.fitResult.discoveredStructure?.caveat,
        }) : undefined,
        recommended_launch: plan.recommendedVel,
        verification,
        recommended_probe: plan.recommendedProbe ? {
          label: plan.recommendedProbe.label,
          velocity: plan.recommendedProbe.vel,
          duration_s: plan.recommendedProbe.probeSec,
          mean_separation_cm: n((plan.recommendedProbe.meanSepM || 0) * 100, 1),
        } : undefined,
        budget: plan.budgetSnapshot,
      }),
    }
  },

  async causal_chain({ world, launch, goal, seconds = 4 }) {
    const h = await handleOf(world)
    const goalText = goal || h.goal || ''
    const vel = Array.isArray(launch) ? launch : launch?.velocity
    if (!Array.isArray(vel) || vel.length !== 3) throw Error('Launch velocity [x, y, z] is required.')
    const seq = [{ type: 'launch', tick: 0, vel }]
    const attr = attributeCausalNecessity(h.world, h.actor, seq, {
      goalText,
      seconds,
      assets: h.assets || new Map(),
      budget: new SimulationBudget({ maxSims: 12, maxWallMs: 1200 }),
    })
    return {
      result: drop({
        base_pass: attr.graph.baseOutcome.pass,
        chain_summary: attr.graph.chainSummary,
        necessary_parts: attr.necessaryItems,
        blocking_parts: attr.blockerItems,
        causal_links: attr.graph.causalEdges.map(e => ({
          from: e.fromName,
          to: e.toName,
          at_seconds: n(e.timeSec, 3),
          impact_speed_mps: e.impactSpeed,
          kind: e.edgeKind,
          pos_m: e.pos3D,
        })),
        attributions: attr.attributions.map(a => ({
          name: a.name,
          role: a.role,
          necessity: a.necessity,
          goal_flipped: a.goalFlipped,
          max_shift_cm: n(a.maxActorShiftM * 100, 1),
        })),
      }),
    }
  },
}

process.on('message', async ({ job, op, args }) => {
  try {
    const value = await ops[op](args, (done, total) => process.send({ job, progress: [done, total] }))
    process.send({ job, value })
  } catch (e) {
    const message = String(e?.message ?? e)
    // A WebAssembly trap leaves the physics engine unusable. Ask for a new thread.
    const broken = e instanceof WebAssembly.RuntimeError || /unreachable|recursive use|memory access/.test(message)
    process.send({ job, error: broken ? 'The physics engine could not handle this world. Check for extreme sizes, masses or speeds.' : message, broken })
  }
})
await ready()
process.send({ started: true, rates: RATES })
process.on('disconnect', () => process.exit()) // the server is gone
