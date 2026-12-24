// Honest paired dev benchmark runner (NO held-out set written here — held-out is external after freeze).
// Usage:
//   node benchmark/eval-writers.mjs
//   node benchmark/eval-writers.mjs --no-solve
//   node benchmark/eval-writers.mjs --ollama qwen3.5:2b
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { initPhysics } from '../src/physics.js'
import { buildPrompt } from '../src/world-prompt.js'
import { localSceneWriter, detectUnsupportedPhysics, createLocalModelWriter, createOllamaCompleteFn } from '../src/scene-writers.js'
import { evaluateWriterHonest } from './checker.mjs'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const args = process.argv.slice(2)
const noSolve = args.includes('--no-solve')
const fileIdx = args.indexOf('--file')
const benchFile = fileIdx >= 0 ? args[fileIdx + 1] : path.join(__dirname, 'dev-honest.json')
const ollamaModels = []
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--ollama' && args[i + 1]) ollamaModels.push(args[i + 1])
}

await initPhysics()
const prompts = JSON.parse(fs.readFileSync(benchFile, 'utf8'))

const honestGrammarWriter = {
  name: 'honest-free-text (buildPrompt)',
  async generate(prompt, opts = {}) {
    const unsup = detectUnsupportedPhysics(prompt)
    if (unsup) return { ok: false, refused: true, reason: unsup.reason, assumptions: [] }
    try {
      const res = buildPrompt(prompt, opts.seed ?? 1)
      return { ok: true, refused: false, ...res, assumptions: res.defaults || [] }
    } catch (err) {
      return { ok: false, refused: false, reason: err.message, assumptions: [] }
    }
  },
}

const deprecatedKeywordWriter = {
  name: 'deprecated-keyword-templates (old 0688176)',
  generate: localSceneWriter.generate,
}

const writers = [
  honestGrammarWriter,
  deprecatedKeywordWriter,
  ...ollamaModels.map(m => createLocalModelWriter(createOllamaCompleteFn({ model: m }), { name: `ollama-2step (${m})`, maxRepairs: 3 })),
]

const summary = []
for (const w of writers) {
  const t0 = Date.now()
  const report = await evaluateWriterHonest(w, prompts, { solve: !noSolve, launchCount: 128 })
  const dt = ((Date.now() - t0) / 1000).toFixed(1)

  console.log(`\n=== ${w.name} on ${path.basename(benchFile)} (${dt}s) ===`)
  console.log(`  Buildable (${report.buildableTotal}):`)
  console.log(`    faithful (PRIMARY):       ${report.faithful}/${report.buildableTotal}`)
  console.log(`    compiled:                 ${report.compiled}/${report.buildableTotal}`)
  console.log(`    settled (preflight+2s):   ${report.settled}/${report.buildableTotal}`)
  console.log(`    solved (120/240/480 Hz):  ${report.solved}/${report.buildableTotal}`)
  console.log(`  Paired faithfulness (${report.pairCount} original/altered pairs):`)
  console.log(`    original faithful:        ${report.originalFaithful}/${report.pairCount}`)
  console.log(`    altered faithful:         ${report.alteredFaithful}/${report.pairCount}`)
  console.log(`    BOTH in pair faithful:    ${report.bothPairsFaithful}/${report.pairCount}`)
  console.log(`  Refusals (separate line):   ${report.correctRefusals}/${report.unsupportedTotal} correct | ${report.falseRefusals} false refusals | ${report.goalSubstitutions} silent goal substitutions`)
  summary.push({ ...report, elapsedSeconds: Number(dt) })
}

const outPath = path.join(__dirname, 'results-dev-honest.json')
fs.writeFileSync(outPath, JSON.stringify({ benchmark: path.basename(benchFile), generatedAt: new Date().toISOString(), summary }, null, 2))
console.log(`\nSaved honest dev benchmark report to ${outPath}`)
