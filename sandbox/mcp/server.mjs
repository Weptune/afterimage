#!/usr/bin/env node
// Afterimage as a local MCP server over stdio. No network, no dependencies beyond the app's own.
// Speaks MCP 2026-07-28 (stateless requests, server/discover) and the older initialize handshake,
// because clients of both kinds are in use. Only protocol messages go to stdout.
import { fork } from 'node:child_process'
import { randomBytes } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const write = process.stdout.write.bind(process.stdout)
for (const k of ['log', 'info', 'debug']) console[k] = (...a) => console.error(...a)
const { safeScene, LIMITS, CHANGES, PRESETS, PROPERTIES } = await import('../engine.mjs')
const { PROPERTIES: DESIGN } = await import('../src/design-search.js')
const { TOPICS, everything, INSTRUCTIONS } = await import('./guide.mjs')

const MODERN = ['2026-07-28'], LEGACY = ['2025-11-25', '2025-06-18', '2025-03-26', '2024-11-05']
const INFO = { name: 'afterimage', title: 'Afterimage', version: '0.2.0' }
const META = 'io.modelcontextprotocol/'
const LINE = 4_000_000, QUEUE = 8, KEEP = 40
const SOFT = Number(process.env.AFTERIMAGE_SECONDS) || 45 // search time per call, in seconds
const HARD = SOFT + 60 // then the engine process is stopped
const FOLDER = process.env.AFTERIMAGE_DIR || join(homedir(), 'Afterimage')
const PAGE = fileURLToPath(new URL('../dist/Build-a-world.html', import.meta.url))

const send = m => write(JSON.stringify({ jsonrpc: '2.0', ...m }) + '\n')
class Rpc extends Error { constructor(code, message, data) { super(message); Object.assign(this, { code, data }) } }

// ---------- engine process ----------
// The engine has a process of its own. Stopping a thread that is busy in WebAssembly can take the whole
// server down with it, which happened on Windows. Stopping a process cannot.

let worker, job = 0, running = null, early = 0
const queue = []
function engine() {
  const w = worker = fork(fileURLToPath(new URL('./worker.mjs', import.meta.url)), [], { stdio: ['ignore', 'pipe', 'pipe', 'ipc'], serialization: 'advanced', windowsHide: true, execArgv: ['--max-old-space-size=1024'] })
  w.stdout.pipe(process.stderr, { end: false })
  w.stderr.pipe(process.stderr, { end: false })
  let last = '', ready = false
  w.stderr.on('data', c => { last = (last + c).slice(-1500) })
  w.on('message', () => { ready = true; early = 0 })
  w.on('message', m => {
    if (w !== worker || m.job !== running?.job) return
    if (m.progress) return running.progress?.(...m.progress)
    settle(m.error ? [Error(m.error)] : [null, m.value])
    if (m.broken) restart()
  })
  const gone = why => {
    if (w !== worker) return
    // Windows reports a crash as a large number that is only recognisable in hexadecimal.
    console.error('The simulation process ended by itself: ' + why)
    if (!ready) early++
    const fatal = early >= 3, error = Error(fatal ? 'The simulation cannot start on this computer: ' + why + '\n' + last.trim() : 'The simulation stopped unexpectedly (' + why + ').')
    settle([error])
    if (fatal) { worker = null; for (const r of queue.splice(0)) r.reject(error) } else restart()
  }
  w.on('error', e => gone(e.message))
  w.on('close', (code, signal) => gone(signal ? 'signal ' + signal : 'exit code ' + code + (code > 255 ? ' = 0x' + code.toString(16) : '')))
}
function restart() {
  const old = worker
  engine()
  old.kill('SIGKILL')
}
function settle([error, value]) {
  if (!running) return
  const r = running
  running = null
  clearTimeout(r.timer)
  error ? r.reject(error) : r.resolve(value)
  queueMicrotask(pump)
}
function pump() {
  if (running || !queue.length) return
  if (!worker) { early = 2; engine() } // it could not start before. Try once more for a new call.
  running = queue.shift()
  running.timer = setTimeout(() => {
    settle([Error(`Stopped after ${HARD} s. This world is slow to simulate: use fewer moving parts, fewer launches or one "property".`)])
    restart()
  }, HARD * 1000)
  worker.send({ job: running.job, op: running.op, args: running.args }, () => {}) // a failed send also ends in 'exit'
}
function run(op, args, ctx) {
  if (queue.length >= QUEUE) throw Error('Busy with earlier calls. Wait for them to finish.')
  return new Promise((resolve, reject) => {
    const entry = { job: ++job, op, args, resolve, reject, progress: ctx.progress }
    ctx.stop = () => {
      const i = queue.indexOf(entry)
      if (i >= 0) {
        queue.splice(i, 1)
        reject(Error('Cancelled')) // receive() then releases the request id. A cancelled call gets no answer.
      }
      else if (running === entry) { settle([Error('Cancelled')]); restart() }
    }
    queue.push(entry)
    pump()
  })
}

// ---------- worlds ----------

const worlds = new Map()
function keep(world) {
  const id = 'w_' + randomBytes(5).toString('hex')
  worlds.set(id, { id, launches: [], ...world })
  if (worlds.size > KEEP) worlds.delete(worlds.keys().next().value)
  return worlds.get(id)
}
function world(id) {
  const w = worlds.get(id)
  if (!w) throw Error(`No world "${id}". The server keeps the last ${KEEP} worlds until it restarts. Call build_world again.`)
  return w
}
const forEngine = w => ({ id: w.id, scene: w.scene, sentence: w.sentence, model: w.model, raw: w.raw })
function launchOf(w, ref) {
  if (Array.isArray(ref)) return { velocity: ref }
  const l = w.launches[Number(String(ref).replace(/^L/i, '')) - 1]
  if (!l) throw Error(`No launch "${ref}" in this world. ${w.launches.length ? `Known: ${w.launches.map((_, i) => 'L' + (i + 1)).join(', ')}.` : 'Call find_launch first, or give a velocity [x, y, z] in m/s.'}`)
  return l
}

// ---------- tools ----------

const str = (description, max = 200) => ({ type: 'string', description, maxLength: max })
const obj = (properties, required = []) => ({ type: 'object', properties, required, additionalProperties: false })
const WORLD = str('World id from build_world, such as w_1a2b3c4d5e')
const LAUNCH = { description: 'A launch id from find_launch ("L1"), or a velocity [x, y, z] in m/s to test one directly.', anyOf: [{ type: 'string', maxLength: 10 }, { type: 'array', items: { type: 'number', minimum: -1000, maximum: 1000 }, minItems: 3, maxItems: 3 }] }
const SENTENCE = str("The user's description and goal, word for word, for example \"A ball and a crate 5 m away. Hit the crate.\" Never shorten, correct or complete it.", LIMITS.sentence)
const SCENE = { type: ['object', 'string'], description: 'The complete afterimage-scene v1 JSON object. Call get_format first to learn it.' }
const reads = title => ({ title, readOnlyHint: true, openWorldHint: false })

const TOOLS = [
  {
    name: 'get_format', title: 'Get the scene format', annotations: reads('Get the scene format'),
    description: 'How to write a scene: fields, units, placement, goal checks, claims, mechanisms and complete examples. Call this once before the first build_world. With no topic it returns everything.',
    inputSchema: obj({ topic: { type: 'string', enum: ['all', ...Object.keys(TOPICS)], description: Object.entries(TOPICS).map(([k, t]) => `${k}: ${t.about}`).join('. ') } }),
    call: ({ topic = 'all' }) => ({ text: topic === 'all' ? everything() : TOPICS[topic].text() }),
  },
  {
    name: 'build_world', title: 'Build a world', annotations: reads('Build a world'),
    description: `Build a 3D rigid-body world from the user's sentence and the scene you wrote, and check it: no overlaps, at rest for 2 s, every phrase of the sentence measured in the built scene, and a goal that can be tested. Pass the user's exact sentence. Never change the goal, and never make it easier so that it passes. If ready is false, fix each listed problem (it names the part, what was measured and what is wanted) and call again with the same sentence and the whole corrected scene. Tell the user what you assumed and how the goal is checked. Returns a world id, kept until the server restarts (last ${KEEP} worlds).`,
    inputSchema: obj({ sentence: SENTENCE, scene: SCENE }, ['sentence', 'scene']),
    call: (a, ctx) => buildTool(a, ctx, true),
  },
  {
    name: 'open_model', title: 'Open a 3D model', annotations: reads('Open a 3D model'),
    description: `Open a 3D model file from the user's computer (.glb, .gltf, .obj, .stl or .ply) as a world: it finds the separate things in it, decides which can move, and estimates sizes and weights. Only use a path the user gave you. First call it with the file alone, tell the user what was found and that sizes, weights and what can move are guesses, and offer the goals listed. Then call it again with the same file and the user's goal, word for word, to get a world for find_launch, plan_pushes, what_if, find_flip, suggest_change and open_in_app. Pass "size" or "changes" when the user corrects a guess. Large scenes can take a minute.`,
    inputSchema: obj({
      file: str('Full path of the model file, as the user gave it', 1000),
      goal: str('What should happen, in the user\'s words, naming things as listed. For example "Get the ball into the bowl without touching the mug."', 400),
      launched: str('Part id of the thing to launch. Left out: a ball in the scene, or one is added.'),
      size: { ...obj({ part: str('Part id'), metres: { type: 'number', minimum: .001, maximum: 1000 } }, ['part', 'metres']), description: 'The real longest side of one part. Everything else keeps its proportion.' },
      changes: { type: 'array', minItems: 1, maxItems: 100, description: 'Corrections to single parts', items: obj({ part: str('Part id'), moves: { type: 'boolean' }, kg: { type: 'number', minimum: .001, maximum: 10000 } }, ['part']) },
      seconds: { type: 'integer', minimum: 1, maximum: LIMITS.seconds, description: 'Simulated seconds after the launch. Default 4.' },
    }, ['file']),
    async call(model, ctx) {
      const w = keep({ model, sentence: model.goal ?? '', scene: null })
      let answer
      try { answer = await run('open', { id: w.id, model }, ctx) } catch (e) { worlds.delete(w.id); throw e }
      const { result, kept } = answer
      if (kept) Object.assign(w, { ready: result.ready, problems: result.ready ? [] : [{ kind: 'goal', fix: 'Call open_model again with the same file and a goal.' }], name: result.name })
      else worlds.delete(w.id)
      return { ...(kept ? { world: w.id } : {}), ...result, next: result.goal_problem ? 'Explain the problem to the user. Do not change the goal without asking them.' : result.ready ? 'find_launch' : 'Tell the user what was found and which parts were guessed, offer the goals that fit, then call open_model again with their goal.' }
    },
  },
  {
    name: 'check_world', title: 'Check a world', annotations: reads('Check a world'),
    description: 'The full check report. With a world id: every measured claim and the position and size of each part. With sentence and scene: the same checks without keeping the world. Use it to see why a claim fails or to describe the built scene to the user.',
    inputSchema: obj({ world: WORLD, sentence: SENTENCE, scene: SCENE }),
    async call(a, ctx) {
      if (a.world === undefined) {
        if (a.sentence === undefined || a.scene === undefined) throw Error('Give a world id, or both sentence and scene.')
        return buildTool(a, ctx, false)
      }
      const w = world(a.world), { result } = await run(w.model ? 'open' : 'build', { ...forEngine(w), detail: true, ...(w.model ? { limit: 200 } : {}) }, ctx)
      return { world: w.id, sentence: w.sentence, ...result, launches_found: w.launches.length || undefined }
    },
  },
  {
    name: 'find_launch', title: 'Find a launch that works', annotations: reads('Find a launch that works'),
    description: 'Search for a launch velocity that meets the goal. Every launch returned was replayed at 120, 240 and 480 Hz. If none works, it reports the closest miss with measured values: tell the user that none was found in the launches tried, which is not proof that it is impossible. Do not change the goal or the scene to get a pass unless the user asks. Say so when a result depends on the timestep. Can take up to a minute.',
    inputSchema: obj({
      world: WORLD,
      launches: { type: 'integer', minimum: 2, maximum: LIMITS.launches, description: 'How many to try. Default 256. It stops early once three are confirmed.' },
      seconds: { type: 'integer', minimum: 1, maximum: LIMITS.seconds, description: 'Simulated seconds after the launch, when the goal is judged. Default 4, more if the goal has a deadline.' },
      user_accepts_mismatch: { type: 'boolean', description: 'Only true after the user has seen the listed problems and said to go on with a scene that differs from their sentence.' },
    }, ['world']),
    async call({ world: id, user_accepts_mismatch: accepted, ...a }, ctx) {
      const w = world(id)
      if (!w.ready && !accepted) throw Error(`${id} is not ready: ${w.problems.length} open problem${w.problems.length === 1 ? '' : 's'} (${w.problems.map(p => p.kind).join(', ')}). Fix the scene with build_world. If it cannot match the sentence, show the user the problems and set user_accepts_mismatch only if they agree.`)
      const { result, launches } = await run('search', { world: forEngine(w), limit: SOFT, ...a }, ctx)
      const first = w.launches.length + 1
      w.launches.push(...launches)
      result.launches = result.launches.map((l, i) => ({ launch: 'L' + (first + i), ...l }))
      if (!w.ready) result.not_as_asked = w.problems.map(p => p.kind + ': ' + (p.phrase ?? p.words?.join(', ') ?? p.measured ?? p.fix)).slice(0, 6)
      return { ...result, next: result.found ? 'Tell the user the slowest launch (first). Then what_if, find_flip or open_in_app.' : 'Tell the user no launch was found, with the closest miss. Offer more launches (up to 512) or more seconds.' }
    },
  },
  {
    name: 'plan_pushes', title: 'Plan several pushes', annotations: reads('Plan several pushes'),
    description: 'For goals one launch cannot reach, such as a maze: search for 2 to 5 pushes of the launched object, one after another. Try find_launch first. The whole plan is replayed from the start at 120, 240 and 480 Hz and counts as solved only if all three pass. If nothing is found, tell the user how close it got. That is not proof that it is impossible.',
    inputSchema: obj({
      world: WORLD,
      pushes: { type: 'integer', minimum: 1, maximum: 5, description: 'Most pushes to use. Default 3.' },
      user_accepts_mismatch: { type: 'boolean', description: 'As in find_launch.' },
    }, ['world']),
    async call({ world: id, pushes, user_accepts_mismatch: accepted }, ctx) {
      const w = world(id)
      if (!w.ready && !accepted) throw Error(`${id} is not ready: ${w.problems.length} open problem${w.problems.length === 1 ? '' : 's'}. Fix the scene with build_world first.`)
      return (await run('plan', { world: forEngine(w), pushes, limit: SOFT }, ctx)).result
    },
  },
  {
    name: 'what_if', title: 'Change one thing', annotations: reads('Change one thing'),
    description: 'Replay the same launch after changing one thing, and compare: outcome before and after, the first moment the paths differ, the first contact that differs, and whether the three timesteps agree. If they disagree, tell the user the answer depends on the timestep and is not reliable.',
    inputSchema: obj({
      world: WORLD, launch: LAUNCH,
      change: {
        ...obj({
          kind: { type: 'string', enum: [...CHANGES, ...PRESETS], description: 'gravity (value in m/s2, Moon 1.62, Mars 3.71). mass (value in kg, of "part" or the launched object). friction, bounce (value multiplies every surface, or sets one "part" from 0 to 1). wind (value in m/s2, sideways +z unless the scene has wind). move ("part" and "by"). remove ("part"). The others switch parts of a scene off or add a pillar in the way.' },
          value: { type: 'number' }, part: str('Part id'),
          by: { type: 'array', items: { type: 'number' }, minItems: 3, maxItems: 3, description: 'Metres [x, y, z]' },
        }, ['kind']), description: 'Exactly one change',
      },
    }, ['world', 'launch', 'change']),
    async call({ world: id, launch, change }, ctx) {
      const w = world(id)
      return { launch, ...(await run('whatif', { world: forEngine(w), launch: launchOf(w, launch), change }, ctx)).result }
    },
  },
  {
    name: 'find_flip', title: 'Find what flips the outcome', annotations: reads('Find what flips the outcome'),
    description: 'Find the smallest tested change to a property that turns this launch from working to failing, or the reverse. Both sides are replayed at 120, 240 and 480 Hz. Reports "no flip" with the range tested. Name one property if you can: all of them can take a minute.',
    inputSchema: obj({ world: WORLD, launch: LAUNCH, property: { type: 'string', enum: PROPERTIES, description: 'gravity, mass (of the launched object), friction or bounce (a factor on every surface), wind, or obstacle_pos (sideways shift of the main obstacle). Leave out to test all.' } }, ['world', 'launch']),
    async call({ world: id, launch, property }, ctx) {
      const w = world(id)
      return { launch, ...(await run('flip', { world: forEngine(w), launch: launchOf(w, launch), property, limit: SOFT }, ctx)).result }
    },
  },
  {
    name: 'suggest_change', title: 'Suggest a change to the world', annotations: reads('Suggest a change to the world'),
    description: 'The reverse of what_if. Keep the launch and the goal, and search for small changes to the WORLD (where a part stands, its angle, size, mass, friction or bounce, gravity, wind) that make the goal happen, make it more reliable, or stop it. Every change returned gave the same answer at 120, 240 and 480 Hz. Nothing is applied: the world stays as it is until the user picks a change and you rebuild it with build_world. Changes under depends_on_timestep are not answers. If none is found, say what was tried: that is not proof that there is none. For "how heavy can the crate be before this stops working?" use aim stop_it with parts ["crate"] and properties ["mass"]. Can take half a minute.',
    inputSchema: obj({
      world: WORLD, launch: LAUNCH,
      aim: { type: 'string', enum: ['make_it_work', 'make_it_reliable', 'stop_it'], description: 'make_it_work (default): a launch that misses should meet the goal. make_it_reliable: slightly different launches should meet it too. stop_it: the goal should no longer happen.' },
      properties: { type: 'array', items: { type: 'string', enum: DESIGN }, minItems: 1, maxItems: DESIGN.length, description: 'What may change. Leave out for everything.' },
      parts: { type: 'array', items: str('Part id'), minItems: 1, maxItems: 20, description: 'Only these parts may change. Leave out for every part except the launched object\'s position and the parts the goal names, which stay put.' },
      keep: { type: 'array', items: str('Part id'), minItems: 1, maxItems: 20, description: 'Parts that must stay as they are.' },
    }, ['world', 'launch']),
    async call({ world: id, launch, aim = 'make_it_work', properties, parts, keep }, ctx) {
      const w = world(id), allow = { ...(properties ? { properties } : {}), ...(parts ? { parts } : {}) }
      return { launch, aim, ...(await run('design', { world: forEngine(w), launch: launchOf(w, launch), aim, allow, lock: keep, limit: Math.min(30, SOFT) }, ctx)).result }
    },
  },
  {
    name: 'learn_from_recording', title: 'Learn what is different', annotations: reads('Learn what is different'),
    description: 'Compare what really happened after a launch with what this world says should happen, and work out what is different: a wrong weight, grip or bounce, wind, other gravity, thick air, a push in one place, a magnet, a spring, spin, or two of these. If nothing with a name fits, it learns the push itself. Returns the explanations that fit, with how likely each is, a new world id with the best one in it for find_launch and what_if, and, when more than one fits, the launch that would settle it. Only use positions that were really measured. Tell the user when several explanations fit.',
    inputSchema: obj({
      world: WORLD,
      recordings: { type: 'array', minItems: 1, maxItems: 4, description: 'One or more launches in the same world', items: obj({
        launched: str('Part id of the launched thing. Default: the one this world launches.'),
        velocity: { type: 'array', items: { type: 'number', minimum: -1000, maximum: 1000 }, minItems: 3, maxItems: 3, description: 'How it was launched, [x, y, z] in m/s' },
        times: { type: 'array', items: { type: 'number', minimum: 0, maximum: 30 }, minItems: 6, maxItems: 3000, description: 'Seconds after the launch' },
        tracks: { type: 'object', description: 'Part id to its positions, one [x, y, z] in metres (or null) for each time. At least the launched thing.' },
        noise: { type: 'number', minimum: 0, maximum: 1, description: 'How exact the positions are, in metres. Left out: judged from how they shake.' },
      }, ['velocity', 'times', 'tracks']) },
    }, ['world', 'recordings']),
    async call({ world: id, recordings }, ctx) {
      const w = world(id), { result, learned } = await run('learn', { world: forEngine(w), recordings }, ctx)
      if (!learned) return { world: id, ...result, next: result.as_expected ? 'Tell the user nothing looks different.' : 'Suggest the launch in to_settle_it.' }
      const k = keep({ scene: w.scene, sentence: w.sentence, model: w.model, raw: { world: learned }, ready: w.ready, problems: w.problems, name: w.name })
      return { world_learned: k.id, ...result, next: 'Tell the user what explains it. Use world_learned from now on.' }
    },
  },
  {
    name: 'learn_from_video', title: 'Learn a world from a video', annotations: reads('Learn a world from a video'),
    description: `Learn from a video of something moving, filmed from the side with the camera in one place: thrown, dropped, bouncing, rolling or sliding down a slope, swinging on a string, bobbing on a spring, two things that run into each other on a table or side by side on strings, a ball let go on a ramp that rolls out over a table until it stops, a ball that falls from plank to plank, or two arms joined end to end (a double pendulum). It follows it, works out how it falls, bounces, rolls, grips or swings and how the weights of two things compare, tests itself on the second half of the video, and answers what would happen with one thing changed. Only use a path the user gave you. Reading a file needs ffmpeg on this computer; without it, give "points". On a surface, a table or a spring you must know how wide the thing is and whether the film is slowed down: ask the user, do not guess. Always tell the user how far off the test was.`,
    inputSchema: obj({
      file: str('Full path of the video, as the user gave it', 1000),
      points: { type: 'array', minItems: 10, maxItems: 3000, description: 'Instead of a file: where the thing is in each picture, [x, y, radius] in pixels with y downwards, or null', items: { type: ['array', 'null'], items: { type: 'number' }, minItems: 3, maxItems: 3 } },
      pictures_per_second: { type: 'number', minimum: 5, maximum: 1000, description: 'With "points"' },
      second_points: { type: 'array', minItems: 10, maxItems: 3000, description: 'With "points": the same for a second thing', items: { type: ['array', 'null'], items: { type: 'number' }, minItems: 3, maxItems: 3 } },
      thing: { type: 'string', enum: ['ball', 'can', 'block'], description: 'Default ball' },
      where: { type: 'string', enum: ['in the air', 'on a surface', 'on a string', 'on a spring', 'on a table', 'down a ramp', 'over planks', 'last of two arms'], description: 'Left out: judged from the path. "down a ramp" is a ball on a ramp that goes on over a level table. "over planks" is a course of several planks, tables or floors with falls and bounces in between. "on a table" is for two things that run into each other. "last of two arms" is for arms joined end to end: it needs a file and "click" on the middle of the last arm, and width_cm is then that arm’s length.' },
      width_cm: { type: 'number', minimum: .1, maximum: 1000, description: 'Real width of the thing. Not needed for something that falls freely in a film at normal speed.' },
      slowed_down: { type: 'number', minimum: .1, maximum: 100, description: 'How many times slower than life the film plays: 1 for an ordinary film, 8 for 240 pictures a second shown at 30. Left out: worked out from how things fall, which needs width_cm.' },
      start: { type: 'number', minimum: 0, maximum: 36000, description: 'Seconds. Leave out the part where a hand still holds it.' }, end: { type: 'number', minimum: 0, maximum: 36000 },
      click: { type: 'array', items: { type: 'number' }, minItems: 3, maxItems: 3, description: 'If it follows the wrong thing: where the right one is, [x, y, second], x and y from 0 to 1 from the top left' },
      second_click: { type: 'array', items: { type: 'number' }, minItems: 3, maxItems: 3, description: 'To follow two things, give "click" for the first and this for the second, best in a picture in which they are apart' },
      make_it_reach: { type: 'array', items: { type: 'number', minimum: 0, maximum: 1 }, minItems: 2, maxItems: 2, description: 'The question the other way round, for a file: a place in the picture, [x, y] from 0 to 1. Works out how fast and in which direction the thing has to leave to get there, when a string has to break, how fast the first ball has to be so that the second stops there, or where on the ramp to let a ball go so that it stops there. Tell the user to try it for real.' },
      ball_is: { type: 'string', enum: ['solid', 'hollow'], description: 'Over planks: whether the ball is solid or a thin shell like a ping-pong ball. The film often cannot tell. Ask the user.' },
      skip_test: { type: 'boolean', description: 'Skip the test on the second half. What is learned always comes from the whole film.' },
      what_if: { ...obj({
        steeper_deg: { type: 'number', minimum: -80, maximum: 80 }, times_as_fast: { type: 'number', minimum: 0, maximum: 10 }, aimed_higher_deg: { type: 'number', minimum: -180, maximum: 180 },
        inside: { type: 'string', enum: ['solid', 'hollow', 'liquid'] }, bounce: { type: 'number', minimum: 0, maximum: 1 }, grip: { type: 'number', minimum: 0, maximum: 1 }, gravity: { type: 'number', minimum: 0, maximum: 100, description: 'm/s2' },
        times_as_heavy: { type: 'number', minimum: .01, maximum: 100, description: 'The first thing. On a spring, or when two things meet.' }, string_times_as_long: { type: 'number', minimum: .1, maximum: 5 }, string_breaks_after_s: { type: 'number', minimum: 0, maximum: 60 }, spring_times_as_stiff: { type: 'number', minimum: .05, maximum: 20 }, let_go_higher_cm: { type: 'number', minimum: -200, maximum: 200, description: 'Down a ramp or over planks: this much further up along the (first) one' }, move_planks: { type: 'array', maxItems: 8, items: obj({ plank: { type: 'integer', minimum: 1, maximum: 9, description: 'Its number in "planks", counted in the order in which the ball gets to them. Call once without what_if to see them.' }, right_cm: { type: 'number', minimum: -200, maximum: 200 }, up_cm: { type: 'number', minimum: -200, maximum: 200 }, steeper_deg: { type: 'number', minimum: -60, maximum: 60, description: 'Steeper in the direction in which it goes down already' } }, ['plank']), description: 'Over planks: put planks somewhere else' }, table_drag_times: { type: 'number', minimum: .1, maximum: 10, description: 'Down a ramp: a table that holds it back this many times as much' }, first_arm_further_deg: { type: 'number', minimum: -180, maximum: 180, description: 'Let go with the first arm turned further round, against the clock' }, last_arm_further_deg: { type: 'number', minimum: -180, maximum: 180 }, last_arm_times_as_long: { type: 'number', minimum: .3, maximum: 3 },
      }), description: 'One or more changes to compare with the film' },
    }),
    async call({ file, points, pictures_per_second: fps, thing = 'ball', second_points: others, where, width_cm, slowed_down, start = 0, end, click, second_click: second, make_it_reach: reach, skip_test: all, ball_is: filled, what_if: q }, ctx) {
      if (!file === !points) throw Error('Give either "file" or "points".')
      if (points && !fps) throw Error('With "points", give "pictures_per_second" too.')
      const shape = { ball: 'Ball', can: 'Can', block: 'Box' }[thing], ask = q && Object.keys(q).length ? { tilt: q.steeper_deg, speed: q.times_as_fast, aim: q.aimed_higher_deg, spread: q.inside && { solid: 1, hollow: shape === 'Can' ? 2 : 1.67, liquid: .05 }[q.inside], bounce: q.bounce, grip: q.grip, gravity: q.gravity, heavy: q.times_as_heavy, length: q.string_times_as_long ?? q.last_arm_times_as_long, turn1: q.first_arm_further_deg, turn2: q.last_arm_further_deg, cut: q.string_breaks_after_s, stiff: q.spring_times_as_stiff, higher: q.let_go_higher_cm === undefined ? undefined : q.let_go_higher_cm / 100, table: q.table_drag_times, planks: q.move_planks } : undefined
      if (ask) for (const k of Object.keys(ask)) if (ask[k] === undefined) delete ask[k]
      if (second && !click) throw Error('With "second_click", give "click" for the first thing too.')
      if (where === 'last of two arms' && !click) throw Error('For the last of two arms, give "click" on the middle of that arm in a picture where all of it can be seen.')
      if (reach && !file) throw Error('"make_it_reach" needs a file.')
      const spots = list => list?.map(p => p && { x: p[0], y: p[1], r: p[2] }), { result, world: scene } = await run('film', { file, points: spots(points), others: others ? [spots(others)] : [], fps, start, end, click, second, test: !all, ask, reach, options: { shape, inside: filled ?? null, size: width_cm ? width_cm / 100 : null, slow: slowed_down ?? null, on: { 'in the air': 'air', 'on a surface': 'surface', 'on a string': 'swing', 'on a spring': 'spring', 'on a table': 'meet', 'down a ramp': 'track', 'over planks': 'course', 'last of two arms': 'arms' }[where] ?? null } }, ctx)
      const w = keep({ scene: null, sentence: '', raw: { world: scene, actor: 0 }, ready: false, problems: [{ kind: 'goal', fix: 'This world has no goal. Use learn_from_video again with what_if, or open_in_app.' }], name: scene.name })
      return { world: w.id, ...result, next: 'Tell the user what was learned and how far off the test was. open_in_app gives them the world to play with.' }
    },
  },
  {
    name: 'open_in_app', title: 'Open in the Afterimage app', annotations: { title: 'Open in the Afterimage app', readOnlyHint: false, destructiveHint: false, openWorldHint: false },
    description: `Write files the user can open to see the world in 3D. Gives a web page that opens the app offline with the sentence and scene filled in (the user reviews the checks and presses Build & search), and a small .afterimage file for the app's Open button, with the launch already set so Play shows it. This server cannot open a window itself: give the user the file path. Files go to ${process.env.AFTERIMAGE_DIR ? 'the configured folder' : 'the Afterimage folder in their home folder'}.`,
    inputSchema: obj({ world: WORLD, launch: LAUNCH }, ['world']),
    async call({ world: id, launch }, ctx) {
      const w = world(id), l = launch === undefined ? w.launches[0] : launchOf(w, launch)
      const { text } = await run('file', { world: forEngine(w), launch: l }, ctx)
      return saveFiles(w, l, text)
    },
  },
  {
    name: 'diagnose_uncertainty_and_probe', title: 'Diagnose observation coverage, hidden physics/obstacles & 2nd probe', annotations: reads('Diagnose uncertainty and probe'),
    description: 'Given a world and zero, one, or multiple observed trajectories, discovers continuous forces, localized spatial zones, per-surface friction/bounce, or unmodeled/shifted solid obstacles (with Huber outlier robustness and joint initial-velocity estimation), computes observation coverage (distinct from probability), decides whether a common robust action already works ("act_now") or a targeted 2nd probe is needed ("ask_second_probe"), and verifies the recommended action at 120, 240 and 480 Hz. Returns world_updated when a new model is inferred.',
    inputSchema: obj({
      world: WORLD,
      goal: str('Optional goal text override', 400),
      seconds: { type: 'number', minimum: 1, maximum: 10, description: 'Simulation horizon in seconds (default 4).' },
      max_sims: { type: 'integer', minimum: 10, maximum: 400, description: 'Strict simulation budget cap (default 220).' },
      max_wall_ms: { type: 'integer', minimum: 100, maximum: 10000, description: 'Strict wall-clock deadline in ms (default 2500).' },
      observations: {
        type: 'array', maxItems: 6, description: 'Observed actor trajectories in world metres',
        items: obj({
          name: str('Clip label', 120),
          launch_velocity: { type: 'array', items: { type: 'number' }, minItems: 3, maxItems: 3 },
          times: { type: 'array', items: { type: 'number' }, minItems: 4, maxItems: 1000 },
          positions: { type: 'array', minItems: 4, maxItems: 1000, items: { type: ['array', 'null'], items: { type: 'number' }, minItems: 3, maxItems: 3 } },
          noise_m: { type: 'number', minimum: 0.001, maximum: 0.5 },
          launch_uncertainty_mps: { type: 'number', minimum: 0, maximum: 2 },
        }, ['launch_velocity', 'times', 'positions']),
      },
    }, ['world']),
    async call({ world: id, observations, goal, seconds, max_sims, max_wall_ms }, ctx) {
      const w = world(id)
      const { result, updatedWorld } = await run('futures_probe', { world: forEngine(w), observations, goal, seconds, max_sims, max_wall_ms }, ctx)
      if (updatedWorld) {
        const k = keep({ scene: w.scene, sentence: w.sentence, model: w.model, raw: { world: updatedWorld }, ready: w.ready, problems: w.problems, name: w.name })
        return { world_updated: k.id, ...result }
      }
      return { world: id, ...result }
    },
  },
  {
    name: 'explain_causal_chain', title: 'Explain multi-body causal chain & necessity/blocker attribution', annotations: reads('Explain causal chain'),
    description: 'Instruments all dynamic and static bodies in a Rapier replay for a given launch, extracts the chronological multi-body causal contact DAG (e.g. Ball -> Domino 1 -> Domino 2 -> Target), and runs controlled counterfactual ablations to classify each intermediate body and force field as necessary, blocker, modulating, or incidental.',
    inputSchema: obj({
      world: WORLD,
      launch: LAUNCH,
      goal: str('Optional goal text override', 400),
      seconds: { type: 'number', minimum: 1, maximum: 10 },
    }, ['world', 'launch']),
    async call({ world: id, launch, goal, seconds }, ctx) {
      const w = world(id)
      const l = launchOf(w, launch)
      return { world: id, launch, ...(await run('causal_chain', { world: forEngine(w), launch: l, goal, seconds }, ctx)).result }
    },
  },
]

async function buildTool({ sentence, scene }, ctx, store) {
  let clean
  try { clean = safeScene(scene) } catch (e) { return { ready: false, problems: [{ kind: 'input', fix: e.message }], failed: true } }
  const w = store ? keep({ sentence, scene: clean }) : null
  let answer
  try { answer = await run('build', { id: w?.id, scene: clean, sentence, detail: !store }, ctx) }
  catch (e) { if (w) worlds.delete(w.id); throw e }
  const { result, built } = answer
  if (w && built) Object.assign(w, { ready: result.ready, problems: result.problems ?? [], name: result.name })
  else if (w) worlds.delete(w.id)
  const next = !store ? undefined
    : result.ready ? 'find_launch' + (result.check_written_by === 'you' ? '. You wrote the goal check: tell the user what it tests, in their words.' : '')
      : result.problems.some(p => p.kind === 'unsupported') ? 'Tell the user what cannot be simulated and ask what they want instead.'
        : 'Fix the problems and call build_world again with the same sentence and the whole scene.'
  return { ...(w && built ? { world: w.id } : {}), ...result, next, failed: !built }
}

function saveFiles(w, launch, text) {
  mkdirSync(FOLDER, { recursive: true })
  // The name comes from the scene, so keep only letters and digits.
  const base = join(FOLDER, (String(w.name).replace(/[^a-z0-9]+/gi, '-').replace(/^-+|-+$/g, '').slice(0, 50) || 'World') + '-' + w.id.slice(2, 8))
  writeFileSync(base + '.afterimage', text)
  const out = { world: w.id, world_file: base + '.afterimage', world_file_help: `In Afterimage choose Open and pick this file. ${launch ? 'The launch is set: press Space or Play to watch it.' : 'No launch is set yet.'}` }
  if (w.model || w.raw) return { ...out, page: null, page_help: 'Everything is inside the world file. Open it from the Afterimage app.' }
  if (!existsSync(PAGE)) return { ...out, page: null, page_help: 'The app has not been built, so no page was written. Run "npm run build" in the sandbox folder first.' }
  const fill = JSON.stringify({ sentence: w.sentence, scene: JSON.stringify(w.scene, null, 2) }).replace(/[<>&\u2028\u2029]/g, c => '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0'))
  // Types the sentence and the scene into the app's own dialog, as a person would.
  // The dialog reads a sentence after a short pause, so the scene waits for it.
  const script = `<script>(()=>{const a=${fill};let n=0;const t=setInterval(()=>{const d=document.getElementById('builder'),i=document.getElementById('worldText');if(++n>600)clearInterval(t);if(!d||!d.open||!i)return;clearInterval(t);const put=(e,v)=>{e.value=v;e.dispatchEvent(new Event('input'))};put(i,a.sentence);setTimeout(()=>put(document.getElementById('answerText'),a.scene),500)},100)})()</script>`
  const html = readFileSync(PAGE, 'utf8'), at = html.lastIndexOf('</body>')
  writeFileSync(base + '.html', at < 0 ? html + script : html.slice(0, at) + script + html.slice(at))
  return { ...out, page: base + '.html', page_link: pathToFileURL(base + '.html').href, page_help: 'Open this page in a browser. It is the whole app (about 10 MB) and works offline. The user checks the scene and presses Find a way.' }
}

// The part of JSON Schema that the tools above use.
function check(schema, v, path) {
  if (schema.anyOf) {
    const errors = schema.anyOf.map(s => check(s, v, path))
    return errors.includes(null) ? null : errors[Array.isArray(v) ? errors.length - 1 : 0]
  }
  const types = [].concat(schema.type ?? [])
  if (v === null && types.includes('null')) return null
  const is = { object: v !== null && typeof v === 'object' && !Array.isArray(v), array: Array.isArray(v), string: typeof v === 'string', number: Number.isFinite(v), integer: Number.isInteger(v), boolean: typeof v === 'boolean' }
  if (types.length && !types.some(t => is[t])) return `${path} must be ${types.join(' or ')}.`
  if (schema.enum && !schema.enum.includes(v)) return `${path} is ${JSON.stringify(v).slice(0, 60)}. Use one of: ${schema.enum.join(', ')}.`
  if (v < schema.minimum || v > schema.maximum) return `${path} is ${v}. Use ${schema.minimum} to ${schema.maximum}.`
  if (typeof v === 'string' && v.length > schema.maxLength) return `${path} is ${v.length} characters long. The limit is ${schema.maxLength}.`
  if (is.array) {
    if (v.length < schema.minItems || v.length > schema.maxItems) return `${path} needs ${schema.minItems === schema.maxItems ? schema.minItems : schema.minItems + ' to ' + schema.maxItems} ${schema.items?.type === 'number' ? 'numbers' : 'entries'}.`
    for (const [i, x] of v.entries()) { const e = schema.items && check(schema.items, x, `${path}[${i}]`); if (e) return e }
  }
  if (is.object && schema.properties) {
    for (const k of schema.required ?? []) if (v[k] === undefined) return `${path === 'arguments' ? '' : path + '.'}${k} is missing.`
    for (const [k, x] of Object.entries(v)) {
      if (!Object.hasOwn(schema.properties, k)) return `Unknown argument "${k.slice(0, 40)}". Use: ${Object.keys(schema.properties).join(', ')}.`
      const e = check(schema.properties[k], x, path === 'arguments' ? k : `${path}.${k}`)
      if (e) return e
    }
  }
  return null
}

const said = (text, isError) => ({ content: [{ type: 'text', text }], isError: Boolean(isError) })
async function callTool({ name, arguments: args = {} }, ctx) {
  const tool = TOOLS.find(t => t.name === name)
  if (!tool) throw new Rpc(-32602, `Unknown tool: ${String(name).slice(0, 60)}`)
  const wrong = check(tool.inputSchema, args, 'arguments')
  if (wrong) return said(wrong, true)
  try {
    const { text, failed, ...result } = await tool.call(args, ctx)
    return said(text ?? JSON.stringify(result), failed)
  } catch (e) {
    return said(e.message, true)
  }
}

// ---------- protocol ----------

const cached = { ttlMs: 3_600_000, cacheScope: 'public' }
const resource = k => ({ uri: 'afterimage://' + k.replace('_', '-'), name: k, title: TOPICS[k].title, description: TOPICS[k].about, mimeType: 'text/plain' })
const listed = {
  'tools/list': () => ({ tools: TOOLS.map(({ call, ...t }) => t) }),
  'resources/list': () => ({ resources: Object.keys(TOPICS).map(resource) }),
  'resources/templates/list': () => ({ resourceTemplates: [] }),
  'resources/read': ({ uri }, modern) => {
    const k = Object.keys(TOPICS).find(x => resource(x).uri === uri)
    if (!k) throw new Rpc(modern ? -32602 : -32002, 'Resource not found', { uri: String(uri).slice(0, 200) })
    return { contents: [{ uri, mimeType: 'text/plain', text: TOPICS[k].text() }] }
  },
}
const capabilities = { tools: {}, resources: {} }

async function answer(method, params, ctx) {
  const meta = params._meta ?? {}, version = meta[META + 'protocolVersion']
  const modern = version !== undefined
  const done = r => modern ? { resultType: 'complete', ...r, _meta: { [META + 'serverInfo']: INFO } } : r
  if (modern) {
    if (!MODERN.includes(version)) throw new Rpc(-32022, 'Unsupported protocol version', { supported: MODERN, requested: String(version).slice(0, 40) })
    const c = meta[META + 'clientCapabilities']
    if (!c || typeof c !== 'object') throw new Rpc(-32602, `Missing _meta["${META}clientCapabilities"]`)
    if (method === 'server/discover') return done({ supportedVersions: MODERN, capabilities, instructions: INSTRUCTIONS, ...cached })
  } else {
    if (method === 'initialize') return { protocolVersion: LEGACY.includes(params.protocolVersion) ? params.protocolVersion : LEGACY[0], capabilities, serverInfo: INFO, instructions: INSTRUCTIONS }
    if (method === 'ping') return {}
    if (method === 'server/discover') throw new Rpc(-32602, `Missing _meta["${META}protocolVersion"]`)
  }
  if (Object.hasOwn(listed, method)) return done({ ...listed[method](params, modern), ...(modern ? cached : {}) })
  if (method === 'tools/call') {
    if (typeof params.name !== 'string') throw new Rpc(-32602, 'tools/call needs a tool name')
    return done(await callTool(params, ctx))
  }
  throw new Rpc(-32601, `Unknown method: ${method.slice(0, 60)}`)
}

const active = new Map()
async function receive(line) {
  let m
  try { m = JSON.parse(line) } catch { return send({ error: { code: -32700, message: 'Parse error: expected one JSON-RPC message per line' } }) }
  const id = m?.id, hasId = typeof id === 'string' || Number.isInteger(id)
  if (!m || typeof m !== 'object' || Array.isArray(m) || m.jsonrpc !== '2.0' || (m.method !== undefined && typeof m.method !== 'string'))
    return send({ ...(hasId ? { id } : {}), error: { code: -32600, message: 'Invalid request' } })
  if (m.method === undefined) return // a response, but this server never asks anything
  const params = m.params && typeof m.params === 'object' && !Array.isArray(m.params) ? m.params : {}
  if (!Object.hasOwn(m, 'id')) {
    if (m.method === 'notifications/cancelled') {
      const ctx = active.get(params.requestId)
      if (ctx) { ctx.cancelled = true; ctx.stop?.() }
    }
    return
  }
  if (!hasId || active.has(id)) return send({ ...(hasId ? { id } : {}), error: { code: -32600, message: hasId ? 'This request id is already in use' : 'The request id must be a string or an integer' } })
  const token = params._meta?.progressToken
  const ctx = { progress: token === undefined ? null : (progress, total) => { if (!ctx.cancelled) send({ method: 'notifications/progress', params: { progressToken: token, progress, total } }) } }
  active.set(id, ctx)
  let reply
  try { reply = { id, result: await answer(m.method, params, ctx) } }
  catch (e) {
    if (!(e instanceof Rpc)) console.error(e)
    reply = { id, error: e instanceof Rpc ? { code: e.code, message: e.message, ...(e.data ? { data: e.data } : {}) } : { code: -32603, message: 'Internal error' } }
  }
  active.delete(id)
  if (!ctx.cancelled) send(reply)
  if (closing && !active.size) process.exit(0)
}

process.on('uncaughtException', e => console.error(e))
process.on('unhandledRejection', e => console.error(e))
process.stdout.on('error', () => process.exit(0)) // the client went away

let buffer = '', skipping = false, closing = false
engine()
process.on('exit', () => worker?.kill('SIGKILL'))
process.stdin.setEncoding('utf8')
process.stdin.on('data', chunk => {
  const lines = (buffer + chunk).split('\n')
  buffer = lines.pop()
  for (const line of lines) {
    if (skipping) skipping = false
    else if (line.length > LINE) tooLong()
    else if (line.trim()) receive(line)
  }
  if (buffer.length > LINE) {
    if (!skipping) tooLong()
    skipping = true
    buffer = ''
  }
})
const tooLong = () => send({ error: { code: -32600, message: `Message longer than ${LINE} characters` } })
process.stdin.on('end', () => {
  closing = true
  if (!active.size) process.exit(0)
  setTimeout(() => process.exit(0), 5000)
})
