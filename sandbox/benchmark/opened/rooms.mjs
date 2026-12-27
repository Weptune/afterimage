// Whole scenes laid out by other people, opened as they are. One process per scene, so that one bad file cannot
// stop the rest.
//   node benchmark/opened/rooms.mjs FOLDER [--out file.json] [--minutes 4]
// "Asked" goals name things in the scene by a fixed rule. "Suggested" ones are the goals the app offers.
import { spawnSync } from 'node:child_process'
import { existsSync, readFileSync, readdirSync, unlinkSync, writeFileSync } from 'node:fs'
import { basename, join } from 'node:path'
import { fileURLToPath } from 'node:url'
const [first, ...rest] = process.argv.slice(2), flag = n => { const i = rest.indexOf('--' + n); return i < 0 ? null : rest[i + 1] }

if (first === '--one') {
  const [path, out] = rest, save = r => writeFileSync(out, JSON.stringify(r))
  const { plain } = await import('./models.mjs'), { solve } = await import('./solve.mjs')
  const { initPhysics } = await import('../../src/physics.js'), { placeThings, unpack } = await import('../../src/import.js'), { settle } = await import('../../src/settle.js'), { ballFor, ideas, thrower } = await import('../../src/opened.js')
  await initPhysics()
  const name = basename(path).replace(/\.\w+$/, ''), row = { scene: name }; save(row)
  const bytes = plain(path), t = performance.now(), source = await unpack([new File([bytes], name + '.glb')], 'things'), { entries, found } = await placeThings(source, 'glb', 'auto')
  const assets = new Map(entries.map(e => [e.item.asset, e.asset])), scene = { name, items: entries.map(e => e.item), floor: true, gravity: 9.81 }, held = await settle(scene, assets), why = {}
  for (const x of [...found.things.filter(x => x.why), ...held]) why[x.why.replace(/^sunk into .*/, 'sunk into something')] = (why[x.why.replace(/^sunk into .*/, 'sunk into something')] ?? 0) + 1
  const all = [0, 1, 2].map(k => Math.max(...scene.items.map(o => o.pos[k] + o.size[k] / 2)) - Math.min(...scene.items.map(o => o.pos[k] - o.size[k] / 2)))
  Object.assign(row, { openMs: Math.round(performance.now() - t), triangles: Math.round(source.parts.reduce((n, p) => n + p.indices.length / 3, 0)), things: scene.items.length, move: scene.items.filter(o => o.dynamic).length, metres: all.map(v => +v.toFixed(2)), unit: found.unitName ?? found.unit, why, names: scene.items.filter(o => o.dynamic).slice(0, 12).map(o => o.name + ' ' + Math.max(...o.size).toFixed(2) + ' m') })
  save(row)
  let actor = thrower(scene, assets)
  if (!actor) { actor = ballFor(scene, assets); if (actor) scene.items.push(actor) }
  row.throws = actor?.name ?? null; row.goals = []; save(row)
  if (actor) {
    const count = new Map(); for (const o of scene.items) count.set(o.name, (count.get(o.name) ?? 0) + 1)
    // The three things closest to what is thrown, as someone would ask about them.
    const near = scene.items.filter(o => o !== actor && count.get(o.name) === 1 && Math.max(...o.size) < 4 && !/floor|ground|room|scenery/i.test(o.name)).sort((a, b) => Math.hypot(...a.pos.map((v, k) => v - actor.pos[k])) - Math.hypot(...b.pos.map((v, k) => v - actor.pos[k]))).slice(0, 3), n = o => 'the ' + o.name.toLowerCase()
    const asked = [...near.map(o => 'Hit ' + n(o)), ...near.slice(0, 1).map(o => 'Finish within 20 cm of ' + n(o)), ...(near.length > 1 ? [`Hit ${n(near[1])} without touching ${n(near[0])}`] : [])]
    for (const [kind, list] of [['suggested', ideas(scene, actor)], ['asked', asked]]) for (const goal of list) { row.goals.push({ kind, goal, ...await solve(scene, assets, scene.items.indexOf(actor), goal, 128) }); save(row) }
  }
  row.done = true; save(row); process.exit(0)
}

const find = d => readdirSync(d, { withFileTypes: true }).sort((a, b) => a.name < b.name ? -1 : 1).flatMap(e => e.isDirectory() ? find(join(d, e.name)) : /\.(glb|gltf)$/.test(e.name) ? [join(d, e.name)] : []), rows = []
for (const path of find(first)) {
  const out = join(first, '.row.json'); if (existsSync(out)) unlinkSync(out)
  const r = spawnSync(process.execPath, ['--max-old-space-size=6000', fileURLToPath(import.meta.url), '--one', path, out], { timeout: 6e4 * Number(flag('minutes') ?? 4), encoding: 'utf8' })
  const row = existsSync(out) ? JSON.parse(readFileSync(out)) : { scene: basename(path) }
  if (!row.done) row.failed = r.error?.code === 'ETIMEDOUT' || r.signal ? 'too slow' : (r.stderr.match(/^\w*Error: .*/m)?.[0] ?? 'stopped').slice(0, 160)
  rows.push(row)
  const g = k => { const a = (row.goals ?? []).filter(x => x.kind === k); return a.filter(x => x.solved).length + '/' + a.length }
  console.log(`${row.scene.padEnd(20)} ${row.things === undefined ? 'NOT OPENED' : `${(row.openMs / 1000).toFixed(1)} s, ${row.triangles} triangles, ${row.metres.join(' x ')} m, ${row.things} things, ${row.move} move, throws ${row.throws ?? 'nothing'}, suggested ${g('suggested')}, asked ${g('asked')}`}${row.failed ? '  FAILED: ' + row.failed : ''}`)
  if (row.names?.length) console.log('    ' + row.names.join(', '))
  for (const x of row.goals ?? []) if (!x.solved) console.log('    not solved:', x.goal, '|', x.why)
  if (flag('out')) writeFileSync(flag('out'), JSON.stringify(rows, null, 1) + '\n')
}
const total = k => { const a = rows.flatMap(r => r.goals ?? []).filter(x => x.kind === k); return a.filter(x => x.solved).length + '/' + a.length }
console.log(`\nROOMS  ${rows.filter(r => r.things).length}/${rows.length} opened, ${rows.filter(r => r.move).length} with something that can move. Suggested goals ${total('suggested')}, asked goals ${total('asked')}`)
