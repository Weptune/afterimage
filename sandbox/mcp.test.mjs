// Drives mcp/server.mjs over stdio as a client would: a whole session, both protocol eras,
// broken and hostile input, cancellation, and the page it writes for the app.
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { existsSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { EXAMPLES, TOPICS } from './mcp/guide.mjs'
import { CLAIMS_REFERENCE, GOAL_CHECKS_REFERENCE, MECHANISMS_REFERENCE } from './src/scene-writers.js'
import { BUILTIN_GROUPS } from './src/scene-groups.js'

const folder = mkdtempSync(join(tmpdir(), 'afterimage-mcp-'))
function start(env = {}) {
  const p = spawn(process.execPath, [fileURLToPath(new URL('./mcp/server.mjs', import.meta.url))], { stdio: ['pipe', 'pipe', 'pipe'], env: { ...process.env, AFTERIMAGE_DIR: folder, ...env } })
  const all = [], waiting = new Map(), loose = []
  let buffer = '', errors = '', next = 0
  p.stderr.on('data', c => { errors += c })
  p.stdout.setEncoding('utf8').on('data', c => {
    buffer += c
    for (let i; (i = buffer.indexOf('\n')) >= 0; buffer = buffer.slice(i + 1)) {
      const m = JSON.parse(buffer.slice(0, i)) // throws if anything but protocol reaches stdout
      assert.equal(m.jsonrpc, '2.0')
      all.push(m)
      if (m.id !== undefined && waiting.has(m.id)) { waiting.get(m.id)(m); waiting.delete(m.id) } else loose.push(m)
    }
  })
  const raw = text => p.stdin.write(text + '\n')
  const rpc = (method, params, id = ++next) => new Promise((resolve, reject) => {
    const t = setTimeout(() => reject(Error('No answer to ' + method + '\n' + errors)), 170_000)
    t.unref() // the cancelled call never answers, and must not hold the test open
    waiting.set(id, m => { clearTimeout(t); resolve(m) })
    raw(JSON.stringify({ jsonrpc: '2.0', id, method, ...(params ? { params } : {}) }))
  })
  const tool = async (name, args) => {
    const m = await rpc('tools/call', { name, arguments: args })
    assert(m.result, JSON.stringify(m.error))
    const { text } = m.result.content[0]
    let data = text
    try { data = JSON.parse(text) } catch {}
    return { data, text, bad: m.result.isError }
  }
  const stray = async n => { while (loose.length < n) await new Promise(r => setTimeout(r, 20)); return loose.at(-1) }
  const exit = new Promise(r => p.on('exit', r))
  p.on('exit', (code, signal) => { for (const [id, answer] of waiting) if (id !== 9001) answer({ error: 'The server ended with ' + (signal ?? '0x' + (code >>> 0).toString(16)) + '\n' + errors.slice(-2000) }) })
  return { p, raw, rpc, tool, all, loose, stray, exit, errors: () => errors }
}

// ---------- 1. A whole session in the older, handshake protocol ----------
const s = start()
const hello = (await s.rpc('initialize', { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'test', version: '1' } })).result
assert.equal(hello.protocolVersion, '2025-06-18')
assert.match(hello.instructions, /word for word/)
s.raw('{"jsonrpc":"2.0","method":"notifications/initialized"}')
assert.deepEqual((await s.rpc('ping')).result, {})
const { tools } = (await s.rpc('tools/list')).result
assert.deepEqual(tools.map(t => t.name), ['get_format', 'build_world', 'open_model', 'check_world', 'find_launch', 'plan_pushes', 'what_if', 'find_flip', 'suggest_change', 'learn_from_recording', 'learn_from_video', 'open_in_app', 'diagnose_uncertainty_and_probe', 'explain_causal_chain'])
for (const t of tools) assert(t.inputSchema.type === 'object' && t.description && t.call === undefined)
const about = Object.fromEntries(tools.map(t => [t.name, t.description]))
assert.match(about.build_world, /exact sentence/i)
assert.match(about.build_world, /never change the goal/i)
for (const n of ['find_launch', 'what_if']) assert.match(about[n], /depends on the timestep/)

const { resources } = (await s.rpc('resources/list')).result
assert.equal(resources.length, 4)
const read = async uri => (await s.rpc('resources/read', { uri })).result.contents[0].text
for (const [uri, part] of [['afterimage://goal-checks', GOAL_CHECKS_REFERENCE], ['afterimage://claims', CLAIMS_REFERENCE], ['afterimage://mechanisms', MECHANISMS_REFERENCE], ['afterimage://scene', '"format": "afterimage-scene"']]) {
  assert(resources.some(r => r.uri === uri))
  assert((await read(uri)).includes(part), uri)
}
for (const g of Object.keys(BUILTIN_GROUPS)) assert((await read('afterimage://scene')).includes(`- ${g}: params`))
assert.equal((await s.rpc('resources/read', { uri: 'file:///etc/passwd' })).error.code, -32002)
const format = await s.tool('get_format', {})
assert(format.text.includes('CRITICAL RULES') && format.text.length < 20_000)

// The examples the server teaches with must pass its own checks and be solvable.
for (const e of EXAMPLES) {
  const { data } = await s.tool('build_world', e)
  assert.equal(data.ready, true, JSON.stringify(data.problems))
}

// Broken scene, precise errors, repaired scene, solve, question it.
const { sentence, scene } = EXAMPLES[0]
const broken = structuredClone(scene)
broken.goal = 'Hit the crate'
broken.parts[1].size[1] = 2
broken.parts[1].pos[1] = 1
broken.parts[2].pos[0] = 1
const no = (await s.tool('build_world', { sentence, scene: broken })).data
assert.equal(no.ready, false)
const say = JSON.stringify(no.problems)
assert.match(say, /measured height 2 m, wanted 1 m/)
assert.match(say, /measured distance 4\.00 m from Ball, wanted 6 m/)
assert.match(say, /Goal changed/)
const refused = await s.tool('find_launch', { world: no.world })
assert(refused.bad && /not ready/.test(refused.text))
const overlap = structuredClone(scene)
overlap.parts[0].pos = [2.4, .3, 0]
const hit = (await s.tool('build_world', { sentence, scene: overlap }))
assert(hit.bad && hit.data.world === undefined && /overlaps .* cm/.test(hit.data.problems[0].measured), hit.text)

const yes = (await s.tool('build_world', { sentence, scene: JSON.stringify(scene) })).data
assert.equal(yes.ready, true)
assert.equal(yes.goal, 'Hit the crate without touching the fence')
const full = (await s.tool('check_world', { world: yes.world })).data
assert(full.measured.length >= 3 && full.layout.length === 3 && full.sentence === sentence)
const dry = (await s.tool('check_world', { sentence, scene })).data
assert(dry.ready && dry.world === undefined)

const found = (await s.tool('find_launch', { world: yes.world, launches: 64 })).data
assert(found.found && found.launches[0].launch === 'L1')
for (const l of found.launches) assert.equal(l.result, 'works at 120, 240 and 480 Hz')
assert(found.launches[0].evidence.every(e => / met \(/.test(e)))
const plan = (await s.tool('plan_pushes', { world: yes.world, pushes: 2 })).data
assert(plan.found && plan.pushes.length >= 1 && plan.result === 'works at 120, 240 and 480 Hz', JSON.stringify(plan))
const what = (await s.tool('what_if', { world: yes.world, launch: 'L1', change: { kind: 'move', part: 'crate', by: [0, 0, 5] } })).data
assert.equal(what.outcome, 'stops working')
assert.equal(typeof what.timesteps_agree, 'boolean')
assert(what.first_contact_difference)
const flip = (await s.tool('find_flip', { world: yes.world, launch: 'L1', property: 'gravity' })).data
assert(flip.properties[0].flips && flip.properties[0].at && flip.properties[0].tested)
// The reverse question: which change to the world makes a missing launch work?
const suggestion = (await s.tool('suggest_change', { world: yes.world, launch: found.launches[0].velocity.map((v, k) => k === 2 ? v + 1.5 : v), properties: ['move', 'wind'] })).data
assert(suggestion.found && suggestion.changes.every(c => c.edits.length && c.result === 'works at 120, 240 and 480 Hz'), JSON.stringify(suggestion))
assert(suggestion.tried.length && suggestion.kept_as_is.length >= 2, JSON.stringify(suggestion))
const stopped = (await s.tool('suggest_change', { world: yes.world, launch: 'L1', aim: 'stop_it', properties: ['move', 'size'] })).data
assert(stopped.found && stopped.changes.every(c => c.edits.every(e => e.part === 'fence')), JSON.stringify(stopped))
const none = (await s.tool('find_flip', { world: yes.world, launch: 'L1', property: 'mass' })).data
assert(none.properties[0].flips !== undefined)

// A goal nothing can meet fails with the closest miss.
const high = structuredClone(scene), wide = sentence.replace('1 m high', '20 m high')
high.claims[1] = { phrase: 'a 20 m high fence', parts: ['fence'], size: { axis: 'y', value: 20 } }
Object.assign(high.parts[1], { pos: [0, 10, 0], size: [.2, 20, 60] })
const sealed = (await s.tool('build_world', { sentence: wide, scene: high })).data
assert(sealed.ready, JSON.stringify(sealed))
const missed = (await s.tool('find_launch', { world: sealed.world, launches: 32 })).data
assert.equal(missed.found, false)
assert(missed.closest_miss.evidence.some(e => /NOT met/.test(e)) && missed.searched)

// ---------- Learning from what really happened ----------
{
  // A wind the world does not know about: found from one measured throw, and then part of a new world.
  const { Runner, withCause } = await import('./src/learn.js'), { initPhysics } = await import('./src/physics.js'), { build, ready } = await import('./engine.mjs'); await initPhysics(); await ready()
  const w = (await build(scene, sentence)).handle.world, i = w.items.findIndex(o => o.dynamic && o.kind === 'Ball'), velocity = [2, 3, 1], times = Array.from({ length: 40 }, (_, k) => (k + 1) / 20), windy = (await new Runner(new Map()).run(withCause(w, [{ kind: 'wind', p: [0, -2] }], i), { launch: { body: i, vel: velocity }, times, bodies: [i] }))[0], track = p => p.map((q, k) => q.map((v, c) => v + .0015 * Math.sin(37 * k + 5 * c)))
  const learned = (await s.tool('learn_from_recording', { world: yes.world, recordings: [{ velocity, times, tracks: { [w.items[i].id]: track(windy) } }] })).data
  assert(learned.explained && /steady push of 2/.test(learned.explanations[0].what[0]) && learned.world_learned !== yes.world, JSON.stringify(learned))
  assert(!(await s.tool('find_launch', { world: learned.world_learned, launches: 8 })).bad, 'The learned world can be searched')
  const plain = (await new Runner(new Map()).run(w, { launch: { body: i, vel: velocity }, times, bodies: [i] }))[0], same = (await s.tool('learn_from_recording', { world: yes.world, recordings: [{ velocity, times, tracks: { [w.items[i].id]: track(plain) } }] })).data
  assert(same.as_expected && !same.world_learned, JSON.stringify(same))
  // A film as a list of places: a ball thrown at 3 m/s to the right and up, seen at 300 pixels a metre and 60 pictures a second.
  const points = Array.from({ length: 34 }, (_, k) => { const t = k / 60; return k === 9 ? null : [100 + 900 * t, 400 - 300 * (3 * t - 4.905 * t * t), 12] })
  const film = (await s.tool('learn_from_video', { points, pictures_per_second: 60, slowed_down: 1, what_if: { gravity: 1.62 } })).data
  assert(Math.abs(film.width_cm - 8) < .4 && film.test.off_by_cm_on_average < 1.5 && film.what_if.changed_instead[1].moved_cm[1] > film.what_if.as_filmed[1].moved_cm[1] + 40, JSON.stringify(film))
  const file = (await s.tool('open_in_app', { world: film.world })).data; assert(existsSync(file.world_file) && file.page === null)
  for (const [args, why] of [[{}, /either "file" or "points"/], [{ points }, /pictures_per_second/], [{ file: '/nowhere/x.mp4' }, /no file/], [{ points: points.slice(0, 12).map((_, k) => [100 + 9 * k, 200 + 3 * k, 12]), pictures_per_second: 30, where: 'on a surface' }, /How wide/], [{ points: [[1, 2]], pictures_per_second: 30 }, /needs/]]) { const r = await s.tool('learn_from_video', args); assert(r.bad, JSON.stringify(args).slice(0, 80)); assert.match(r.text, why) }
}

// ---------- 2. Bad arguments get an answer that says what is wanted ----------
for (const [name, args, why] of [
  ['find_launch', {}, /world is missing/], ['find_launch', { world: 'w_nope' }, /No world/], ['find_launch', { world: yes.world, launches: 5000 }, /2 to 512/],
  ['find_launch', { world: yes.world, launches: 2.5 }, /integer/], ['what_if', { world: yes.world, launch: 'L99', change: { kind: 'gravity', value: 1 } }, /No launch "L99"/],
  ['what_if', { world: yes.world, launch: [1, 2], change: { kind: 'gravity', value: 1 } }, /needs 3 numbers/], ['what_if', { world: yes.world, launch: 'L1', change: { kind: 'explode' } }, /Use one of/],
  ['what_if', { world: yes.world, launch: 'L1', change: { kind: 'gravity', value: 500 } }, /0 to 30/], ['find_flip', { world: yes.world, launch: 'L1', property: '__proto__' }, /Use one of/],
  ['build_world', { sentence }, /scene is missing/], ['build_world', { sentence: 'x'.repeat(2000), scene }, /limit is 1000/], ['open_in_app', { world: yes.world, path: '/etc' }, /Unknown argument/],
  ['build_world', { sentence, scene: { ...scene, name: '..\\..\\x' } }, /file path/], ['build_world', { sentence, scene: '{"parts":[{"__proto__":{"y":1}}]}' }, /forbidden key/],
  ['build_world', { sentence, scene: 'x'.repeat(300_000) }, /limit is 200000/], ['build_world', { sentence, scene: { ...scene, repeats: [{ kind: 'row', count: 1e9, template: { kind: 'ball' } }] } }, /limit is 150/],
  ['build_world', { sentence, scene: { ...scene, parts: null } }, /./], ['build_world', { sentence, scene: { ...scene, parts: [7] } }, /./],
]) {
  const r = await s.tool(name, args)
  assert(r.bad, name + ' must fail: ' + r.text.slice(0, 200))
  assert.match(r.text, why)
}
assert.equal((await s.rpc('tools/call', { name: 'rm', arguments: {} })).error.code, -32602)
assert.equal((await s.rpc('nothing/here')).error.code, -32601)

// ---------- 3. Malformed and oversized messages ----------
s.raw('{"jsonrpc":"2.0","id":')
assert.equal((await s.stray(1)).error.code, -32700)
s.raw('[1,2]'); assert.equal((await s.stray(2)).error.code, -32600)
s.raw('{"jsonrpc":"2.0","id":null,"method":"ping"}'); assert.equal((await s.stray(3)).error.code, -32600)
s.raw('{"x":"' + 'y'.repeat(9_000_000) + '"}'); assert.match((await s.stray(4)).error.message, /longer than/)
assert.deepEqual((await s.rpc('ping')).result, {}, 'still alive')

// ---------- 4. Cancelling stops the work and the next call still runs ----------
const slow = s.rpc('tools/call', { name: 'find_flip', arguments: { world: yes.world, launch: 'L1' }, _meta: { progressToken: 'p' } }, 9001)
slow.catch(() => {})
await new Promise(r => setTimeout(r, 300))
s.raw('{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":9001}}')
const after = await s.tool('what_if', { world: yes.world, launch: 'L1', change: { kind: 'gravity', value: 1.62 } })
assert(!after.bad && after.data.outcome, after.text)
assert(!s.all.some(m => m.id === 9001), 'a cancelled call gets no answer')

// At any moment, many times over. Stopping the engine must never stop the server.
for (let k = 0; k < 40; k++) {
  s.rpc('tools/call', { name: 'find_flip', arguments: { world: yes.world, launch: 'L1' } }, 'c' + k).catch(() => {})
  await new Promise(r => setTimeout(r, (k * 37) % 400))
  s.raw(JSON.stringify({ jsonrpc: '2.0', method: 'notifications/cancelled', params: { requestId: 'c' + k } }))
}
assert((await s.tool('what_if', { world: yes.world, launch: 'L1', change: { kind: 'gravity', value: 1.62 } })).data.outcome)

// ---------- a 3D model from disk ----------
const { glb, room } = await import('./understand.lib.mjs')
const model = join(folder, 'My room.glb')
writeFileSync(model, glb(room().flatMap(([name, l]) => l.length === 1 ? [[name, l[0], null]] : [[name, null, null], ...l.map((g, i) => [name + (i ? '_leg_' + i : '_top'), g, name])])))
const seen = (await s.tool('open_model', { file: model })).data
assert.equal(seen.ready, false)
assert.match(seen.read.join(' '), /I found 9 things\. 5 can move/)
assert.equal(seen.launched, 'football')
assert(seen.goals_that_fit.includes('Get the football into the bowl'), seen.goals_that_fit.join())
assert(seen.parts.some(p => /^mug \| .*hollow, open at the top/.test(p)))
assert.match((await s.tool('find_launch', { world: seen.world })).text, /not ready/)
assert.match((await s.tool('open_model', { file: model, goal: 'Paint the bowl blue' })).data.goal_problem, /./)
const inside = (await s.tool('open_model', { file: model, goal: 'Get the football into the bowl', changes: [{ part: 'mug', kg: .2 }] })).data
assert(inside.ready && inside.parts.some(p => /^mug .*about 0\.2 kg/.test(p)), JSON.stringify(inside))
const lob = (await s.tool('find_launch', { world: inside.world })).data
assert(lob.found, JSON.stringify(lob))
assert.match(lob.launches[0].result, /works at 120, 240 and 480/)
const moon = (await s.tool('what_if', { world: inside.world, launch: lob.launches[0].launch, change: { kind: 'gravity', value: 1.62 } })).data
assert.equal(moon.outcome, 'stops working')
const kept = (await s.tool('open_in_app', { world: inside.world, launch: lob.launches[0].launch })).data
assert(kept.world_file, JSON.stringify(kept))
assert.equal(JSON.parse(readFileSync(kept.world_file, 'utf8')).sources[0].files[0].name, 'My room.glb')
for (const [file, want] of [['room.glb', /full path/], [join(folder, 'none.glb'), /No file at/], [join(folder, 'x.exe'), /reads \.glb/], [folder + '/', /reads \.glb/]]) assert.match((await s.tool('open_model', { file })).text, want)
writeFileSync(join(folder, 'bad.glb'), 'not a model')
assert.match((await s.tool('open_model', { file: join(folder, 'bad.glb') })).text, /not a readable glTF/)
console.log('A model file opened, was solved, changed and saved')

// Cancelling work that is still waiting releases its id and leaves the running call alone. (Found by Codex.)
const first = s.tool('find_flip', { world: yes.world, launch: 'L1', property: 'gravity' })
s.raw(JSON.stringify({ jsonrpc: '2.0', id: 9002, method: 'tools/call', params: { name: 'what_if', arguments: { world: yes.world, launch: 'L1', change: { kind: 'gravity', value: 1.62 } } } }))
s.raw('{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":9002}}')
assert(!(await first).bad)
assert(!s.all.some(m => m.id === 9002), 'no answer to a cancelled call')
assert.deepEqual((await s.rpc('ping', {}, 9002)).result, {}, 'the id can be used again')

// An engine that dies by itself is reported with its exit code, and the next call works.
if (process.platform === 'linux') {
  const pid = readFileSync(`/proc/${s.p.pid}/task/${s.p.pid}/children`, 'utf8').trim().split(' ')[0]
  const lost = s.tool('find_flip', { world: yes.world, launch: 'L1', property: 'gravity' })
  await new Promise(r => setTimeout(r, 300))
  process.kill(+pid, 'SIGKILL')
  assert.match((await lost).text, /stopped unexpectedly \(signal SIGKILL\)/)
  assert(!(await s.tool('what_if', { world: yes.world, launch: 'L1', change: { kind: 'gravity', value: 1.62 } })).bad)
}

// ---------- 5. The current, stateless protocol on the same process ----------
const meta = v => ({ 'io.modelcontextprotocol/protocolVersion': v, 'io.modelcontextprotocol/clientCapabilities': {}, 'io.modelcontextprotocol/clientInfo': { name: 't', version: '1' } })
const now = { _meta: meta('2026-07-28') }
const found2 = (await s.rpc('server/discover', now)).result
assert.deepEqual(found2.supportedVersions, ['2026-07-28'])
assert.equal(found2.resultType, 'complete')
assert.equal(found2._meta['io.modelcontextprotocol/serverInfo'].name, 'afterimage')
const list = (await s.rpc('tools/list', now)).result
assert(list.resultType === 'complete' && list.ttlMs > 0 && list.cacheScope === 'public' && list.tools.length === 14)
const old = (await s.rpc('tools/list', { _meta: meta('1900-01-01') })).error
assert(old.code === -32022 && old.data.supported.includes('2026-07-28'))
assert.equal((await s.rpc('tools/list', { _meta: { 'io.modelcontextprotocol/protocolVersion': '2026-07-28' } })).error.code, -32602)
assert.equal((await s.rpc('ping', now)).error.code, -32601)
assert.equal((await s.rpc('server/discover')).error.code, -32602)
assert.equal((await s.rpc('resources/read', { uri: 'afterimage://none', ...now })).error.code, -32602)
const modern = (await s.rpc('tools/call', { name: 'check_world', arguments: { world: yes.world }, ...now })).result
assert(modern.resultType === 'complete' && !modern.isError)

// ---------- 6. Files for the app ----------
const open = (await s.tool('open_in_app', { world: yes.world, launch: 'L1' })).data
assert(open.world_file.startsWith(folder) && existsSync(open.world_file) && statSync(open.world_file).size < 50_000)
const saved = JSON.parse(readFileSync(open.world_file, 'utf8')).scene
assert(Math.hypot(...saved.items.find(o => o.id === 'ball').vel) > 0)
if (open.page) {
  const { chromium } = await import('playwright')
  const browser = await chromium.launch({ args: ['--use-gl=swiftshader', '--enable-webgl', '--ignore-gpu-blocklist'] })
  try {
    const tab = await browser.newPage(), problems = []
    tab.on('pageerror', e => problems.push(e.message))
    await tab.goto(pathToFileURL(open.page).href)
    await tab.waitForFunction(() => document.getElementById('answerText')?.value.includes('Crate behind a fence') && !document.getElementById('buildRun').disabled, null, { timeout: 90_000, polling: 500 })
    assert.equal((await tab.textContent('#buildRequestText')).replace(/\s+/g, ' ').includes('a 1 m high fence'), true)
    assert.match(await tab.textContent('#buildRules'), /Hit the crate without touching the fence/)
    assert.equal(await tab.locator('.claimRow.no').count(), 0, 'every claim holds in the app too')
    assert.deepEqual(problems, [])
    mkShot(await tab.screenshot())
  } finally { await browser.close() }
  console.log('The written page opens in the app with the sentence checked')
} else console.log('Skipped the page check: run npm run build first')
function mkShot(png) { if (process.env.SHOT) import('node:fs').then(f => f.writeFileSync(process.env.SHOT, png)) }

// ---------- 7. Quiet stdout, compact answers, clean exit ----------
for (const m of s.all) if (m.result?.content) assert(JSON.stringify(m).length < 24_000, 'answers stay compact')
const ending = performance.now()
s.p.stdin.end()
assert.equal(await s.exit, 0)
assert(performance.now() - ending < 3000, 'nothing is left waiting') // it gives up after 5 s

// A server whose engine is stopped by the time limit says so and carries on.
const t = start({ AFTERIMAGE_SECONDS: '0.001' }) // in 200 ms a fast forecast can already find three launches
const w = (await t.tool('build_world', { sentence, scene })).data.world
const cut = (await t.tool('find_launch', { world: w, launches: 512 })).data
assert.match(cut.stopped_early, /time limit, after \d+ of 511/)
t.p.stdin.end()
assert.equal(await t.exit, 0)
rmSync(folder, { recursive: true, force: true })
assert.equal(Object.keys(TOPICS).length, 4)
console.log('MCP session tests passed')
