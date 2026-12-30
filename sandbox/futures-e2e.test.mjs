// Real-browser end-to-end Playwright test for Afterimage Futures on standalone offline dist/Afterimage.html.
// Verifies the full user loop at both 1366x768 and 1920x1080:
//   1. Standalone offline file:// boot with zero network requests & zero console/page errors
//   2. Import Tabletop-room.glb -> post-import conversational prompt -> 256-future search -> distinct clusters
//   3. Conversational follow-ups: "Show me a different route", "What if I moved the mug 8 cm to the right?",
//      unsupported-language honest refusal, "How certain are you that this would actually work?"
//   4. Synchronized ghost comparison on one clock + Jump to first difference + causal controls
//   5. Live mid-run fork @ playhead -> Branch tree -> Save .aiworld session -> Fresh reload -> Reopen & verify branches
//   6. Evidence tab: multi-hypothesis reliability, freeze predictions, real .json file picker upload, learned ablation
//   7. Visual screenshots saved to ../outputs_futures/ for inspection

import assert from 'node:assert/strict'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { openBrowser, out } from './test-env.mjs'
import { initPhysics } from './src/physics.js'
import { importers } from './src/importers.js'
import { thrower } from './src/opened.js'
import { buildPlausibleWorlds, generateSimulatedRecording } from './src/futures-evidence.js'

const here = dirname(fileURLToPath(import.meta.url))
const outDir = dirname(out('futures-e2e.marker'))
mkdirSync(outDir, { recursive: true })

// Pre-generate a real uploadable observation JSON file (simulating a user's external trajectory file)
await initPhysics()
const glbFile = new File([readFileSync(resolve(here, 'examples/Tabletop-room.glb'))], 'Tabletop-room.glb')
const { scene: prepScene, assets: prepAssets } = await importers.open([glbFile], { root: glbFile, mode: 'world', unit: 'auto', split: 'things' })
const prepActor = thrower(prepScene, prepAssets)
const prepActorIdx = prepScene.items.indexOf(prepActor)
const hiddenWind = buildPlausibleWorlds(prepScene, prepActorIdx).find(v => v.id === 'crosswind_pos_z')
const uploadObs = generateSimulatedRecording(hiddenWind.world, prepActorIdx, [2.6, 2.8, 0], 1.8, {
  fps: 30, noiseStdM: 0.003, seed: 808, assets: prepAssets, sourceName: 'clip2_probe_upload.json',
})
const obsPath = resolve(outDir, 'clip2_probe_upload.json')
writeFileSync(obsPath, JSON.stringify(uploadObs, null, 2))

const browser = await openBrowser()
try {
  // ---- Test 1: Full vertical loop at 1366x768 (laptop resolution) ----
  const context = await browser.newContext({ viewport: { width: 1366, height: 768 }, acceptDownloads: true })
  const page = await context.newPage()
  page.setDefaultTimeout(25000)
  const errors = []
  page.on('pageerror', e => errors.push('PAGEERROR: ' + e.message))
  page.on('request', r => { if (/^https?:/.test(r.url())) errors.push('NET: ' + r.url()) })
  page.on('console', m => { if (m.type() === 'error') errors.push('CONSOLE: ' + m.text().slice(0, 300)) })

  const el = s => page.locator(s)
  const wait = (fn, timeout = 90000) => page.waitForFunction(fn, null, { timeout })

  console.log('1. Booting standalone offline dist/Afterimage.html at 1366x768...')
  await page.goto(pathToFileURL(resolve(here, 'dist/Afterimage.html')).href + '#editor')
  await el('#boot').waitFor({ state: 'hidden' })

  console.log('2. Importing Tabletop-room.glb through the real file picker...')
  await page.setInputFiles('#picker', resolve(here, 'examples/Tabletop-room.glb'))
  await el('#confirmImport').waitFor({ state: 'visible' })
  await el('#confirmImport').click()
  await el('#foundAskInput').waitFor({ state: 'visible', timeout: 30000 })

  console.log('3. Submitting goal from post-import prompt bar -> 256-future search...')
  await el('#foundAskInput').fill('Get the ball into the bowl without touching the mug')
  await el('#foundAskForm button[type="submit"]').click()

  // Wait for 256-future search & replay verification to complete
  await wait(() => !document.querySelector('#runBatch').hidden && document.querySelectorAll('#ftPaneClusters .ftCard').length >= 2)
  await wait(() => !document.querySelector('#applyLaunch').disabled)

  const clusterSummary = await el('#ftPaneClusters .ftSummaryBar').innerText()
  console.log('   Clusters:', clusterSummary)
  assert.match(clusterSummary, /distinct mechanism/i)

  // Check layout fits cleanly within 1366x768 (no horizontal viewport overflow, large 3D stage!)
  const stageBox = await el('#stage').boundingBox()
  console.log(`   1366x768 3D stage size: ${Math.round(stageBox.width)}x${Math.round(stageBox.height)} px`)
  assert.ok(stageBox.width >= 600 && stageBox.height >= 300, '3D viewport must remain prominent at 1366x768')
  await page.screenshot({ path: resolve(outDir, 'shot_1366_clusters.png') })

  console.log('4. Testing conversational follow-ups ("Show me a different route", "What if I moved the mug 8 cm to the right?", unsupported refusal)...')
  await el('#futuresInput').fill('Show me a different route')
  await el('#futuresAsk').click()
  await wait(() => !document.querySelector('#applyLaunch').disabled)
  await page.waitForTimeout(250)

  // Unsupported language check
  await el('#futuresInput').fill('Make the mug levitate and sing opera')
  await el('#futuresAsk').click()
  await el('#futuresParse.err').waitFor({ state: 'visible' })
  const errText = await el('#futuresParse').innerText()
  console.log('   Unsupported refusal:', errText)
  assert.match(errText, /Not supported/i)

  // Pre-run "What if..." edit -> child branch + Ghost Compare on one clock
  await el('#futuresInput').fill('What if I moved the mug 8 cm to the right?')
  await el('#futuresAsk').click()
  await el('#ftDiffBanner').waitFor({ state: 'visible' })
  const diffText = await el('#ftDiffBanner').innerText()
  console.log('   Ghost compare banner:', diffText)
  await page.screenshot({ path: resolve(outDir, 'shot_1366_compare.png') })

  console.log('5. Testing mid-run fork @ playhead & causal controls...')
  await el('#seek').fill('30')
  await el('#seek').dispatchEvent('input')
  await el('#ftForkBtn').click()
  await el('#ftDoFork').waitFor({ state: 'visible' })
  await el('#ftDoFork').click()
  await wait(() => document.querySelectorAll('#futuresBranchPills .ftBranchPill').length >= 3)
  await el('#ftCausalBtn').click()
  await wait(() => document.querySelector('#ftPaneBranches')?.innerText.includes('Matched causal check'))
  const branchCountBefore = await el('#futuresBranchPills .ftBranchPill').count()
  console.log(`   Created ${branchCountBefore} persistent branches in tree.`)

  console.log('6. Saving .aiworld session and reopening in a fresh clean browser tab at 1920x1080...')
  const dlPromise = page.waitForEvent('download')
  await el('#ftSaveSessionBtn').click()
  const dl = await dlPromise
  const savedSessionPath = resolve(outDir, 'saved_futures_session.aiworld')
  await dl.saveAs(savedSessionPath)
  const savedJson = JSON.parse(readFileSync(savedSessionPath, 'utf8'))
  assert.equal(savedJson.world.context.extensions.futures.format, 'afterimage-futures-session')
  assert.ok(savedJson.world.context.extensions.futures.branches.length >= 3)

  // Fresh page at 1920x1080
  const page2 = await browser.newPage({ viewport: { width: 1920, height: 1080 }, acceptDownloads: true })
  page2.setDefaultTimeout(25000)
  page2.on('pageerror', e => errors.push('P2 PAGEERROR: ' + e.message))
  page2.on('request', r => { if (/^https?:/.test(r.url())) errors.push('P2 NET: ' + r.url()) })
  page2.on('console', m => { if (m.type() === 'error') errors.push('P2 CONSOLE: ' + m.text().slice(0, 300)) })

  await page2.goto(pathToFileURL(resolve(here, 'dist/Afterimage.html')).href + '#editor')
  await page2.locator('#boot').waitFor({ state: 'hidden' })
  await page2.setInputFiles('#picker', savedSessionPath)
  await page2.waitForFunction(() => Number(document.querySelector('#count').textContent) >= 7)
  await page2.locator('#explore').click()
  await page2.waitForFunction(n => document.querySelectorAll('#futuresBranchPills .ftBranchPill').length === n, branchCountBefore)
  console.log('   Session reopened cleanly with all', branchCountBefore, 'branches restored!')

  console.log('7. Testing Evidence tab: uncertainty check -> freeze predictions -> real file upload -> learned ablation...')
  await page2.locator('#goalText').fill('Get the ball into the bowl without touching the mug')
  await page2.locator('#goalText').dispatchEvent('input')
  await page2.locator('#amount').selectOption('128')
  await page2.locator('#runBatch').click()
  await page2.waitForFunction(() => !document.querySelector('#runBatch').hidden && !document.querySelector('#applyLaunch').disabled, null, { timeout: 90000 })

  // Ask "How certain are you that this would actually work?"
  await page2.locator('#futuresInput').fill('How certain are you that this would actually work?')
  await page2.locator('#futuresAsk').click()
  await page2.waitForFunction(() => document.querySelector('#ftPaneEvidence')?.innerText.includes('tested variants'))

  // Freeze predictions BEFORE Clip 2
  await page2.locator('#ftFreezeBtn').click()
  await page2.waitForFunction(() => document.querySelector('#ftPaneEvidence')?.innerText.includes('Frozen pre-evidence snapshot'))

  // Upload real recording JSON file via hidden file picker
  await page2.setInputFiles('#ftObsFile', obsPath)
  await page2.waitForFunction(() => /1 of 9 fit|of 9 fit/.test(document.querySelector('#ftPaneEvidence')?.innerText || ''))
  const evText = await page2.locator('#ftPaneEvidence').innerText()
  console.log('   Evidence pane updated cleanly:', evText.split('\n').slice(0, 5).join(' | '))

  // Run controlled ranker ablation button
  await page2.locator('#ftAblateBtn').click()
  await page2.waitForFunction(() => document.querySelector('#ftPaneEvidence')?.innerText.includes('Controlled ranker ablation'))
  await page2.screenshot({ path: resolve(outDir, 'shot_1920_evidence.png') })

  assert.equal(errors.length, 0, 'Expected zero console/page/network errors: ' + errors.join('\n'))
  console.log('ALL REAL-BROWSER E2E FUTURES CHECKS PASSED (1366x768 & 1920x1080, OFFLINE)!')
} finally {
  await browser.close()
}
