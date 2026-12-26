// node benchmark/film/blind.mjs FILMS_FOLDER TRACKS_FOLDER OUT_FOLDER [name ...]. The strict test. Each film is really cut off at the
// picture in cuts.json before anything looks at it: the tracker, the choice of what moves, the kind of motion, the scale, the
// clock and the fit get only the pictures up to there. TRACKS_FOLDER (from the whole films) is opened after the prediction is
// written down, only to score it. Needs ffmpeg. One process for each film: some are large.
import { spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { initPhysics } from '../../src/physics.js'
import { compare, foresee, judge } from '../../src/film-test.js'
import { runMore } from '../../src/film-worlds.js'
import { withCause } from '../../src/learn.js'
import { curve, predict, toPicture } from '../../src/video-world.js'
import { watch } from '../../src/track.js'

const [films, tracks, out, ...only] = process.argv.slice(2), cuts = JSON.parse(readFileSync(new URL('./cuts.json', import.meta.url)))
export const TOLD = {
  bouncing_ball: { size: .04, on: 'air' }, projectile: { size: .04, on: 'air' }, falling_ball: { size: .04, on: 'air' }, falling_apple: { size: .07, on: 'air' },
  rolling_full_can: { size: .066, shape: 'Can', slow: 8, on: 'surface' }, rolling_empty_can: { size: .066, shape: 'Can', slow: 8, on: 'surface' }, rolling_orange: { size: .07, slow: 8, on: 'surface' },
  Falling_ball: { slow: 1, on: 'air' }, Pendulum: { slow: 1, on: 'swing' }, Two_Moving: { slow: 1, on: 'swing' }, holonomic: { size: .03, on: 'swing' }, spring: { size: .03, slow: 8, shape: 'Box', on: 'spring' },
  collision_big: { size: .012, slow: 8, on: 'meet' }, collision_equal: { size: .012, slow: 8, on: 'meet' }, collision_small: { size: .008, slow: 8, on: 'meet' }, double_pendulum: { slow: 4, on: 'arms' },
}
if (only.length === 0) { for (const n of Object.keys(cuts)) if (!existsSync(join(out, n + '.json'))) spawnSync(process.execPath, ['--max-old-space-size=5000', process.argv[1], films, tracks, out, n], { stdio: 'inherit' }); process.exit() }
await initPhysics(); mkdirSync(out, { recursive: true })
const find = n => { for (const d of films.split(',')) { const f = join(d, n + '.mp4'); if (existsSync(f)) return f } throw Error('no film ' + n) }
for (const name of only) {
  const { cut, last, click, failed } = cuts[name], told = Object.entries(TOLD).find(([k]) => name.startsWith(k))[1], row = { film: name, cut, last }
  try {
    if (failed) throw Error(failed)
    const file = find(name), [w, h, rate] = spawnSync('ffprobe', ['-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height,r_frame_rate', '-of', 'csv=p=0', file], { encoding: 'utf8' }).stdout.trim().split(','), [a, b] = rate.split('/'), fps = a / b, W = 640, H = Math.round(W * h / w / 2) * 2, S = W * H * 4
    // Decoding stops after picture `cut`. Nothing after it is in memory.
    const raw = spawnSync('ffmpeg', ['-v', 'error', '-i', file, '-frames:v', String(cut + 1), '-vf', `scale=${W}:${H}`, '-f', 'rawvideo', '-pix_fmt', 'rgba', '-'], { maxBuffer: 4e9 }).stdout, count = Math.floor(raw.length / S); if (count !== cut + 1) throw Error(`only ${count} pictures`)
    const frame = i => new Uint8ClampedArray(raw.buffer, raw.byteOffset + i * S, S)
    // More than one thing at a time, or one that was pointed at.
    const got = await watch(frame, count, W, H, { at: click && (click.length > 1 || told.on === 'arms' ? told.on === 'arms' ? click[0] : click : click), bar: told.on === 'arms' }); if (!got.points) throw Error('found nothing that moves')
    const T = [got.points, ...got.others ?? []]; try { row.judged = told.on === 'arms' ? 'arms' : judge(T) } catch { row.judged = null }
    const until = last, f = foresee(T, fps, { ...told, cut, until, bottom: H }), { v } = f
    // The same without learning, and rules that know nothing about physics.
    const again = (world, vel) => { const t = []; for (let i = f.first + 1; i <= until; i++) t.push(i <= v.frames.at(-1) ? v.times[v.frames.findIndex(q => q >= i)] : v.times.at(-1) + (i - v.frames.at(-1)) / v.rate); const p = v.kind ? runMore(v, world, t) : [predict(v, { world, vel }, t)]; return { ...f, at: (n, i) => { const q = p[n][i - f.first - 1]; return q && toPicture(v, q, t[i - f.first - 1], n) } } }
    const plain = v.kind === 'arms' ? null : v.kind ? again(withCause(v.world, v.cause, 0)) : again(v.world, v.clip.launch.vel)
    let rule = null
    if (!v.kind) { const i = v.frames, x = curve(i, i.map(k => T[0][k].x), 2), y = curve(i, i.map(k => T[0][k].y), 2); rule = { ...f, at: (n, k) => [x.at(k), y.at(k)] } }
    else if (v.swings && !v.two && v.kind !== 'arms') { const L = Math.round(v.rate / v.swings); rule = { ...f, at: (n, k) => { const j = k - L * Math.ceil((k - cut) / L), p = T[n][j]; return p ? [p.x, p.y] : null } } }
    const said = JSON.stringify(f.paths); row.prediction = createHash('sha256').update(said).digest('hex').slice(0, 16)
    // From here on the rest of the film is known.
    const dir = tracks.split(',').find(d => existsSync(join(d, name + '.json'))), d = JSON.parse(readFileSync(join(dir, name + '.json'))), real = d.tracks ?? [d.points], c = compare(f, real, last), side = x => x && compare(x, real, last)?.mean
    Object.assign(row, c, { fps, H, rate: v.rate, px: v.px, size: v.size, learned: v.frames.at(-1) - v.frames[0] + 1, plain: side(plain), rule: side(rule), tries: f.got.arms?.tries, spread: v.kind ? undefined : f.got.world.items[0].spread, bounce: f.got.world.items[0].bounce, lengths: v.hang?.map(h => h.length), said: f.paths.map(p => p.map(q => q.map(x => Number(x.toFixed(2))))), first: f.first })
    console.log(`${name}: off ${(100 * c.mean).toFixed(1)} cm of ${(100 * c.ahead).toFixed(0)} (most ${(100 * c.most).toFixed(1)}), ${c.unseen} not seen${row.plain ? `, before learning ${(100 * row.plain).toFixed(1)}` : ''}${row.rule ? `, rule ${(100 * row.rule).toFixed(1)}` : ''}${row.judged !== told.on ? `, judged ${row.judged}` : ''}${c.kept ? ` close for ${c.kept[5].until.toFixed(2)} / ${c.kept[10].until.toFixed(2)} / ${c.kept[25].until.toFixed(2)} of ${c.left.toFixed(2)} s, expected ${c.expected?.toFixed(2)}` : ''}`)
  } catch (e) { row.failed = e.message; console.log(`${name}: FAILED ${e.message}`) }
  writeFileSync(join(out, name + '.json'), JSON.stringify(row))
}
