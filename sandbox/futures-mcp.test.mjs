// Pillar 4B Integration Test: Real JSON-RPC stdio MCP server tests for diagnose_uncertainty_and_probe & explain_causal_chain.
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { initPhysics } from './src/physics.js'
import { emptySystems } from './src/systems.js'
import { EXAMPLES } from './mcp/guide.mjs'
import { build as buildEngine } from './engine.mjs'
import { createObservationProvider } from './src/futures-probe-engine.js'

await initPhysics()
const folder = mkdtempSync(join(tmpdir(), 'afterimage-futures-mcp-'))
const p = spawn(process.execPath, [fileURLToPath(new URL('./mcp/server.mjs', import.meta.url))], {
  stdio: ['pipe', 'pipe', 'pipe'],
  env: { ...process.env, AFTERIMAGE_DIR: folder },
})

const waiting = new Map()
let buf = '', errs = '', seqId = 0
p.stderr.on('data', c => { errs += c })
p.stdout.setEncoding('utf8').on('data', c => {
  buf += c
  for (let i; (i = buf.indexOf('\n')) >= 0; buf = buf.slice(i + 1)) {
    const m = JSON.parse(buf.slice(0, i))
    if (m.id !== undefined && waiting.has(m.id)) { waiting.get(m.id)(m); waiting.delete(m.id) }
  }
})
const rpc = (method, params) => new Promise((res, rej) => {
  const id = ++seqId
  const t = setTimeout(() => rej(Error(`MCP timeout on ${method}\n${errs}`)), 45000)
  t.unref()
  waiting.set(id, m => { clearTimeout(t); res(m) })
  p.stdin.write(JSON.stringify({ jsonrpc: '2.0', id, method, ...(params ? { params } : {}) }) + '\n')
})
const callTool = async (name, args) => {
  const m = await rpc('tools/call', { name, arguments: args })
  assert.ok(m.result && !m.result.isError, `MCP tool ${name} failed: ${JSON.stringify(m)}`)
  return JSON.parse(m.result.content[0].text)
}

try {
  await rpc('initialize', { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'futures-test', version: '1' } })
  p.stdin.write('{"jsonrpc":"2.0","method":"notifications/initialized"}\n')

  console.log('1. Building canonical scene (Crate behind a fence) via MCP build_world...')
  const ex = EXAMPLES[0]
  const built = await callTool('build_world', ex)
  assert.equal(built.ready, true, `build_world should be ready: ${JSON.stringify(built)}`)
  assert.ok(built.world, 'build_world must return a world id')

  console.log('2. Calling MCP explain_causal_chain on a failing straight throw (must attribute fence as blocker!)...')
  const chain = await callTool('explain_causal_chain', {
    world: built.world,
    launch: [6.8, 1.4, 0],
  })
  console.log('   MCP causal chain:', chain.chain_summary, '| blockers:', chain.blocking_parts)
  assert.equal(chain.base_pass, false, 'Straight low throw must fail by hitting Fence')
  assert.ok((chain.blocking_parts || []).some(n => /fence/i.test(n)), `MCP explain_causal_chain must identify Fence as blocker! Got: ${JSON.stringify(chain)}`)

  console.log('3. Calling MCP diagnose_uncertainty_and_probe with a simulated hidden crosswind observation...')
  const builtLocal = await buildEngine(ex.scene, ex.sentence)
  const hiddenWind = structuredClone(builtLocal.handle.world)
  hiddenWind.systems = emptySystems()
  hiddenWind.systems.fields.push({ id: 'w', type: 'acceleration', enabled: true, center: [0, 1, 0], size: [50, 50, 50], acceleration: [0.8, 0, -2.4] })
  const prov = createObservationProvider(hiddenWind, builtLocal.handle.actor, { seed: 551, noiseStdM: 0.003 })
  const obs1 = prov.observe([2.4, 1.9, 0], { durationSec: 1.2 })

  const diag = await callTool('diagnose_uncertainty_and_probe', {
    world: built.world,
    observations: [{
      name: 'Clip 1',
      launch_velocity: obs1.launchVel,
      times: obs1.timestampsSec,
      positions: obs1.positions,
      noise_m: obs1.noiseM,
    }],
  })
  console.log('   MCP diagnose result:', { decision: diag.decision, world_updated: diag.world_updated, model: diag.discovered_model, probe: diag.recommended_probe?.label })
  assert.ok(['act_now', 'ask_second_probe', 'unresolvable_by_probe'].includes(diag.decision), 'Valid active observation decision')
  assert.ok(diag.world_updated, 'Must return a new world_updated id when crosswind is discovered!')
  assert.equal(diag.discovered_model.discovered, true, 'Must discover crosswind cleanly via MCP!')

  console.log('ALL PILLAR 4B REAL-STDIO MCP FUTURES TESTS PASSED!')
} finally {
  p.kill()
  rmSync(folder, { recursive: true, force: true })
}
