// Text-to-scene benchmark CLI: evaluates replaceable writers on dev60 (or heldout60 ONCE at the end).
// Usage:
//   node benchmark/eval-writers.mjs --split dev
//   node benchmark/eval-writers.mjs --split heldout
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { initPhysics } from '../src/physics.js'
import { buildLegacyPrompt } from '../src/world-prompt.js'
import { createLegacyGrammarWriter, localSceneWriter, jsonSceneWriter } from '../src/scene-writers.js'
import { HANDWRITTEN_SCENES } from '../src/scene-examples-15.js'
import { evaluateWriter } from './checker.mjs'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const args = process.argv.slice(2)
const splitIdx = args.indexOf('--split')
const split = splitIdx >= 0 ? args[splitIdx + 1] : 'dev'
const noSolve = args.includes('--no-solve')

await initPhysics()

const filePath = path.join(__dirname, split === 'heldout' ? 'heldout60.json' : 'dev60.json')
const prompts = JSON.parse(fs.readFileSync(filePath, 'utf8'))

const legacyWriter = createLegacyGrammarWriter(buildLegacyPrompt)

// Pasted JSON writer evaluated on the 16 hand-written scenes (plus refusal JSON for the 4 unsupported of the 25)
const handwrittenMap = new Map(HANDWRITTEN_SCENES.map(h => [h.prompt, h.spec]))
const pastedJsonDemoWriter = {
  name: 'pasted-scene-json (hand-written subset)',
  async generate(prompt, opts) {
    const spec = handwrittenMap.get(prompt)
    if (!spec) return { ok: false, refused: false, reason: 'No pasted JSON provided for this prompt', assumptions: [] }
    return jsonSceneWriter.generate(JSON.stringify(spec), opts)
  },
}

const writers = split === 'heldout'
  ? [legacyWriter, localSceneWriter]
  : [legacyWriter, localSceneWriter, pastedJsonDemoWriter]

const summary = []
for (const w of writers) {
  const t0 = Date.now()
  const report = await evaluateWriter(w, prompts, { solve: !noSolve, launchCount: 128 })
  const dt = ((Date.now() - t0) / 1000).toFixed(1)
  const in25Rows = report.rows.filter(r => r.in25)
  const in25 = in25Rows.length ? {
    total: in25Rows.length,
    compiledOrRefused: in25Rows.filter(r => r.compileOk).length,
    preflightAndSettle: in25Rows.filter(r => r.preflightSettleOk).length,
    metAllRequirements: in25Rows.filter(r => r.reqOk).length,
    solved3Rate: in25Rows.filter(r => r.solved3Rate).length,
    buildableCompiled: in25Rows.filter(r => !r.unsupported && r.compileOk).length,
    buildableSolved3Rate: in25Rows.filter(r => !r.unsupported && r.solved3Rate).length,
    refusedCorrectly: in25Rows.filter(r => r.correctlyRefused).length,
  } : null

  console.log(`\n=== ${w.name} on ${split} (${report.total} prompts, ${dt}s) ===`)
  console.log(`  1. Compiled (or correctly refused):   ${report.compiledOrRefused}/${report.total}  (buildable: ${report.buildable.compiled}/${report.buildableTotal}, correct refusals: ${report.refusedCorrectly}/${report.unsupportedTotal})`)
  console.log(`  2. Passed preflight + 2s settle:      ${report.passedPreflightAndSettle}/${report.total}  (buildable: ${report.buildable.preflightAndSettle}/${report.buildableTotal})`)
  console.log(`  3. Met every written requirement:     ${report.metAllRequirements}/${report.total}  (buildable: ${report.buildable.metAllRequirements}/${report.buildableTotal})`)
  console.log(`  4. >=1 launch solved at 120/240/480Hz:${report.solved3Rate}/${report.total}  (buildable: ${report.buildable.solved3Rate}/${report.buildableTotal})`)
  if (in25) {
    console.log(`  [25-prompt subset] compiled/refused=${in25.compiledOrRefused}/25 | settle=${in25.preflightAndSettle}/25 | reqs=${in25.metAllRequirements}/25 | 3-rate=${in25.solved3Rate}/25 (buildable solved=${in25.buildableSolved3Rate}/21, correct refusals=${in25.refusedCorrectly}/4)`)
  }
  const fails = report.rows.filter(r => !r.solved3Rate)
  if (fails.length && w.name === 'local-scene-v1') {
    console.log(`  Failures (${fails.length}):`)
    for (const f of fails.slice(0, 12)) {
      console.log(`    - [${f.id}] (${f.failStage}) "${f.prompt}" -> ${f.detail}`)
    }
  }
  summary.push({ ...report, in25, elapsedSeconds: Number(dt) })
}

const outPath = path.join(__dirname, `results-${split}.json`)
fs.writeFileSync(outPath, JSON.stringify({ split, generatedAt: new Date().toISOString(), summary }, null, 2))
console.log(`\nSaved benchmark report to ${outPath}`)
