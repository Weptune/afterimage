// Runs every recorded call again and rewrites the answers: node mcp/dev-transcripts/replay.mjs [key ...]
// The scenes, repairs included, were written by hand with only the server's own guide and answers.
import { spawn } from 'node:child_process'
import { readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const here = new URL('.', import.meta.url), keys = process.argv.slice(2)
const files = readdirSync(here).filter(f => /^\d\d-.*\.json$/.test(f) && (!keys.length || keys.some(k => f.startsWith(k)))).sort()
const p = spawn(process.execPath, [fileURLToPath(new URL('../server.mjs', here))], { stdio: ['pipe', 'pipe', 'inherit'] })
let buffer = '', id = 0
const waiting = new Map()
p.stdout.setEncoding('utf8').on('data', c => {
  buffer += c
  for (let i; (i = buffer.indexOf('\n')) >= 0; buffer = buffer.slice(i + 1)) { const m = JSON.parse(buffer.slice(0, i)); waiting.get(m.id)?.(m) }
})
const rpc = (method, params) => new Promise(r => { waiting.set(++id, r); p.stdin.write(JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n') })
await rpc('initialize', { protocolVersion: '2025-11-25', capabilities: {}, clientInfo: { name: 'replay', version: '1' } })
const table = []
for (const f of files) {
  const t = JSON.parse(readFileSync(new URL(f, here))), out = []
  let world
  for (const { tool, args } of t.calls) {
    const a = { ...args, ...(tool === 'build_world' ? { sentence: t.sentence } : {}), ...(args.world ? { world } : {}) }
    const from = performance.now(), { result } = await rpc('tools/call', { name: tool, arguments: a }), text = result.content[0].text
    let answer = text
    try { answer = JSON.parse(text) } catch {}
    if (tool === 'get_format') answer = `(${text.length} characters of guide)`
    world = answer.world ?? world
    out.push({ tool, args, seconds: Number(((performance.now() - from) / 1000).toFixed(1)), answer })
  }
  const builds = out.filter(c => c.tool === 'build_world'), find = out.find(c => c.tool === 'find_launch')
  const row = {
    builds: builds.length, ready: builds.at(-1).answer.ready, needed_users_ok: Boolean(find?.args.user_accepts_mismatch),
    solved: Boolean(find?.answer.found), calls_to_first_launch: find ? 2 + builds.length : null, seconds: Number(out.reduce((n, c) => n + c.seconds, 0).toFixed(1)),
  }
  table.push({ scene: f.slice(0, -5), ...row })
  // One call per line keeps the files small and the diffs readable.
  writeFileSync(new URL(f, here), `{"sentence":${JSON.stringify(t.sentence)},\n"outcome":${JSON.stringify(row)},\n"calls":[\n${out.map(c => JSON.stringify(c)).join(',\n')}\n]}\n`)
}
p.stdin.end()
console.table(table)
