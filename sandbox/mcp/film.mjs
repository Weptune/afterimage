// A video file, read with the ffmpeg that is on this computer. Nothing is sent anywhere.
import { spawn, spawnSync } from 'node:child_process'
import { closeSync, existsSync, mkdtempSync, openSync, readSync, rmSync, statSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { pointAt } from '../src/film-test.js'
import { watch } from '../src/track.js'

const WIDE = 640, MOST = 900
const tool = name => process.env[name.toUpperCase() + '_PATH'] || name
// Phones do not take pictures at quite even times, so ffmpeg is asked for even ones.
// The same pictures, larger, one after the other. Asked for only when something small has to be seen better.
function larger(file, start, long, rate, W, H, dir) {
  let fd = null; const raw = join(dir, 'large'), size = W * H * 4
  return { frame: async i => { if (fd === null) { const p = spawnSync(tool('ffmpeg'), ['-v', 'error', '-ss', String(start), '-i', file, '-t', String(long), '-an', '-vf', `fps=${rate},scale=${W}:${H}`, '-f', 'rawvideo', '-pix_fmt', 'rgba', raw], { windowsHide: true }); if (p.status) throw Error('ffmpeg could not read this video.'); fd = openSync(raw, 'r') } const o = new Uint8ClampedArray(size); readSync(fd, o, 0, size, i * size); return o }, close() { if (fd !== null) closeSync(fd); fd = null } }
}
export async function readFilm(file, { start = 0, end = null, click = null, second = null, bar = false, half = null } = {}, progress = () => {}) {
  if (!existsSync(file) || !statSync(file).isFile()) throw Error(`There is no file "${file}".`)
  const p = spawnSync(tool('ffprobe'), ['-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height,avg_frame_rate:stream_side_data=rotation:format=duration', '-of', 'json', file], { encoding: 'utf8', windowsHide: true })
  if (p.error) throw Error('Reading a video needs ffmpeg on this computer, and I cannot find it. Install it, open the video in the Afterimage app instead, or give "points".')
  const info = p.status ? null : JSON.parse(p.stdout), s = info?.streams?.[0]; if (!s) throw Error('This file has no video I can read.')
  const [a, b] = s.avg_frame_rate.split('/'), fps = a / b, turned = Math.abs(s.side_data_list?.find(d => d.rotation)?.rotation ?? 0) % 180 === 90, w = turned ? s.height : s.width, h = turned ? s.width : s.height
  const long = Math.min(end ?? Infinity, Number(info.format?.duration) || Infinity) - start; if (!(fps > 0) || !(long > 0)) throw Error('That part of the video is empty.')
  if (long * fps > MOST) throw Error(`That is ${Math.round(long * fps)} pictures. Use "start" and "end" to choose at most ${MOST}: only the seconds in which the thing moves.`)
  const W = WIDE, H = Math.round(WIDE * h / w / 2) * 2, size = W * H * 4, dir = mkdtempSync(join(tmpdir(), 'afterimage-')), raw = join(dir, 'frames')
  let fd = null, sharp = null
  try {
    await new Promise((ok, no) => {
      const f = spawn(tool('ffmpeg'), ['-v', 'error', '-ss', String(start), '-i', file, '-t', String(long), '-an', '-vf', `fps=${a}/${b},scale=${W}:${H}`, '-f', 'rawvideo', '-pix_fmt', 'rgba', raw], { windowsHide: true, stdio: ['ignore', 'ignore', 'pipe'] }); let said = ''
      f.stderr.on('data', c => { said = (said + c).slice(-400) }); f.on('error', no); f.on('close', c => c ? no(Error('ffmpeg could not read this video: ' + said.trim().slice(0, 200))) : ok())
    })
    const count = Math.floor(statSync(raw).size / size); if (count < 10) throw Error('That part of the video is too short.')
    fd = openSync(raw, 'r'); const frame = i => { const o = new Uint8ClampedArray(size); readSync(fd, o, 0, size, i * size); return o }
    const seed = c => ({ i: Math.min(count - 1, Math.max(0, Math.round((c[2] - start) * fps))), x: c[0] * W, y: c[1] * H }), k = Math.min(1280, w) / W; sharp = k > 1.3 ? larger(file, start, long, s.avg_frame_rate, Math.round(W * k), Math.round(H * k), dir) : null; const got = await watch(frame, count, W, H, { sharp: sharp && { k, frame: sharp.frame }, at: click && second ? [seed(click), seed(second)] : click && seed(click), bar, tell: p => progress(Math.round(100 * p), 100) })
    if (!got.points) throw Error('I could not tell what moves in this video. Give "click": where the thing is in one picture.')
    // For the test, follow it once more in a film that ends in the middle.
    const plan = half?.(got.points, got.others ?? []); let prefix = null
    if (plan && plan.cut !== null) { const at = pointAt([got.points, ...got.others ?? []], plan.range[0], plan.cut); if (at) { const g = await watch(frame, plan.cut + 1, W, H, { sharp: sharp && { k, frame: sharp.frame }, at: at.length > 1 ? at : at[0], bar }).catch(() => ({})); prefix = [g.points ?? [], ...g.others ?? []] } }
    return { points: got.points, others: got.others ?? [], fps, W, H, start, prefix, empty: got.moves ? null : got.empty, ...plan }
  } finally { if (fd !== null) closeSync(fd); sharp?.close(); rmSync(dir, { recursive: true, force: true }) }
}
