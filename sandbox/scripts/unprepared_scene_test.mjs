// Honest "unprepared scene from a blank browser tab" test (Milestone 7).
// Imports examples/Slide.gltf (an existing glTF mesh we did NOT design or tune for Futures)
// with zero privileged metadata, runs open exploration + editing + branching, and records
// honestly what worked and any friction encountered.

import { mkdirSync, writeFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { openBrowser } from '../test-env.mjs'

const here = dirname(fileURLToPath(import.meta.url))
const sandboxDir = resolve(here, '..')
const outDir = resolve(sandboxDir, '..', 'outputs_futures')
mkdirSync(outDir, { recursive: true })

const browser = await openBrowser()
const log = {
  sceneFile: 'examples/Slide.gltf',
  testedAt: new Date().toISOString(),
  steps: [],
  errors: [],
  honestFriction: [],
}

try {
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 } })
  page.setDefaultTimeout(25000)
  page.on('pageerror', e => log.errors.push('PAGEERROR: ' + e.message))
  page.on('console', m => { if (m.type() === 'error') log.errors.push('CONSOLE: ' + m.text().slice(0, 300)) })

  await page.goto(pathToFileURL(resolve(sandboxDir, 'dist/Afterimage.html')).href + '#editor')
  await page.locator('#boot').waitFor({ state: 'hidden' })
  log.steps.push({ step: 'boot_blank_tab', ok: true })

  // Import Slide.gltf (unprepared raw mesh)
  await page.setInputFiles('#picker', resolve(sandboxDir, 'examples/Slide.gltf'))
  await page.locator('#confirmImport').waitFor({ state: 'visible' })
  await page.locator('#confirmImport').click()

  // Wait either for post-import modal (#foundAskInput) or direct editor load
  let postImportModal = false
  try {
    await page.locator('#foundAskInput').waitFor({ state: 'visible', timeout: 15000 })
    postImportModal = true
    const reportText = await page.locator('#dialogContent').innerText()
    log.steps.push({ step: 'import_unprepared_gltf', ok: true, modalShown: true, summary: reportText.split('\n').slice(0, 4).join(' | ') })
    await page.locator('#foundAskInput').fill('What could happen?')
    await page.locator('#foundAskForm button[type="submit"]').click()
  } catch {
    log.steps.push({ step: 'import_unprepared_gltf', ok: true, modalShown: false })
    log.honestFriction.push('Slide.gltf imported without triggering the post-import found-things modal; opened Explorer manually.')
    await page.locator('#explore').click()
  }

  // Wait for 256-future open exploration to complete
  await page.waitForFunction(() => !document.querySelector('#runBatch').hidden && document.querySelectorAll('#ftPaneClusters .ftCard').length >= 1, null, { timeout: 90000 })
  const clusterTxt = await page.locator('#ftPaneClusters').innerText()
  log.steps.push({ step: 'open_exploration', ok: true, clustersPreview: clusterTxt.split('\n').slice(0, 4).join(' | ') })

  // Try a gravity edit follow-up on the unprepared scene
  await page.locator('#futuresInput').fill('What if gravity were 3.7?')
  await page.locator('#futuresAsk').click()
  await page.locator('#ftDiffBanner').waitFor({ state: 'visible', timeout: 15000 })
  const diffTxt = await page.locator('#ftDiffBanner').innerText()
  log.steps.push({ step: 'gravity_followup_branch', ok: true, diffBanner: diffTxt.replace(/\s+/g, ' ') })

  // Check if Slide.gltf had meaningful auto-suggested goals or if generic mesh names made naming harder
  const chipsTxt = await page.locator('#futuresChips').innerText()
  log.steps.push({ step: 'contextual_chips', ok: true, chips: chipsTxt.replace(/\s+/g, ' | ') })
  if (/mesh|node|part|object/i.test(chipsTxt)) {
    log.honestFriction.push('Raw glTF node names required generic or numbered references rather than semantic furniture names.')
  }

  await page.screenshot({ path: resolve(outDir, 'shot_unprepared_slide_gltf.png') })
  log.overallOk = log.errors.length === 0
} catch (e) {
  log.overallOk = false
  log.errors.push(e.message)
} finally {
  await browser.close()
  writeFileSync(resolve(outDir, 'unprepared_scene_report.json'), JSON.stringify(log, null, 2))
  console.log('Unprepared scene test finished:', JSON.stringify({ overallOk: log.overallOk, steps: log.steps.length, errors: log.errors, friction: log.honestFriction }, null, 2))
}
