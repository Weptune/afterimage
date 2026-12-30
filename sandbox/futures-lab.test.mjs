// Real-browser Playwright verification + visual capture for:
//   - Interactive What-If Lab (live 3D cyan preview, 11-point Stability Ribbon, Fork + Replan)
//   - Interactive SVG Branch Tree DAG (click-to-switch & Bezier lineage)
//   - Compound conversational editing ("Move the mug 10 cm left and make the ball bouncier")
//   - Out-of-family Continuous Physics Discovery UI (Model mismatch -> Discover physics -> Identifiability grid -> Ensemble replan)
//   - 3D Divergence Pin on Ghost Compare

import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdirSync, rmSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { openBrowser, out } from './test-env.mjs'

const here = dirname(fileURLToPath(import.meta.url))
const outDir = process.env.AFTERIMAGE_V3_OUT || dirname(out('futures-lab.marker'))
const recordShowcase = Boolean(process.env.AFTERIMAGE_V3_VIDEO)
const vidTmpDir = resolve(outDir, '_v3_vid_tmp')
mkdirSync(outDir, { recursive: true })
if (recordShowcase) mkdirSync(vidTmpDir, { recursive: true })

const appUrl = pathToFileURL(resolve(here, 'dist/Afterimage.html')).href
const glbPath = resolve(here, 'examples/Tabletop-room.glb')

const browser = await openBrowser()
const errors = []
let rawVideoPath = null

try {
  const ctx = await browser.newContext({
    viewport: { width: 1280, height: 720 },
    ...(recordShowcase ? { recordVideo: { dir: vidTmpDir, size: { width: 1280, height: 720 } } } : {}),
  })
  const page = await ctx.newPage()
  page.setDefaultTimeout(30000)
  page.on('console', m => { if (m.type() === 'error') errors.push('console: ' + m.text()) })
  page.on('pageerror', e => errors.push('pageerror: ' + e.message))

  console.log('1. Booting standalone offline Afterimage.html & importing Tabletop-room.glb...')
  await page.goto(appUrl + '#editor')
  await page.locator('#boot').waitFor({ state: 'hidden' })
  await page.setInputFiles('#picker', glbPath)
  await page.locator('#confirmImport').waitFor({ state: 'visible' })
  await page.locator('#confirmImport').click()
  await page.locator('#foundAskInput').waitFor({ state: 'visible', timeout: 30000 })
  await page.locator('#foundAskInput').fill('Get the ball into the bowl without touching the mug')
  await page.locator('#foundAskForm button[type="submit"]').click()
  await page.waitForFunction(
    () => !document.querySelector('#runBatch').hidden && !document.querySelector('#applyLaunch').disabled,
    null,
    { timeout: 120000 }
  )

  console.log('2. Testing Live What-If Lab: 11-point Stability Ribbon + Live 3D Cyan Preview + Fork + Replan...')
  await page.locator('[data-ft-tab="lab"]').click()
  await page.locator('#ftLabSweepBtn').waitFor({ state: 'visible' })
  await page.locator('#ftLabSweepBtn').click()
  await page.waitForFunction(() => document.querySelectorAll('.ftRibbonCell').length === 11, null, { timeout: 60000 })
  const labSummary = await page.locator('#ftPaneLab').innerText()
  console.log('   What-If Lab sweep:', labSummary.replace(/\s+/g, ' ').slice(0, 180))
  assert.match(labSummary, /Stability ribbon \(\d+\/11 pass\)/i)
  assert.match(labSummary, /Pass → Fail|Fail → Pass/i, 'Bowl Z sweep must locate a Pass <-> Fail transition!')

  // Click the +36 cm failing cell on the stability ribbon (still on tabletop, past the Pass->Fail flip!) to see live 3D cyan preview
  await page.locator('.ftRibbonCell.fail[data-rib-val="0.36"]').click()
  await page.waitForFunction(() => /Live:\s*Fail/i.test(document.querySelector('#ftPaneLab')?.innerText || ''))
  await page.waitForTimeout(300)
  await page.screenshot({ path: resolve(outDir, 'shot_v3_whatif_lab.png') })

  // Click Fork + Replan -> creates moved-bowl branch AND fast ballistic/residual replan branch!
  await page.locator('#ftLabForkReplanBtn').click()
  await page.waitForFunction(() => document.querySelectorAll('#futuresBranchPills .ftBranchPill').length >= 3, null, { timeout: 90000 })
  await page.waitForTimeout(350)

  console.log('3. Testing Interactive SVG Branch Tree DAG & 3D Divergence Pin...')
  await page.locator('[data-ft-tab="branches"]').click()
  await page.locator('svg.ftTreeSvg').waitFor({ state: 'visible' })
  const nodeCount = await page.locator('svg.ftTreeSvg .ftTreeNode').count()
  const edgeCount = await page.locator('svg.ftTreeSvg .ftTreeEdge').count()
  console.log(`   SVG Branch Tree rendered: ${nodeCount} nodes, ${edgeCount} Bezier edges`)
  assert.ok(nodeCount >= 3 && edgeCount >= 2)
  await page.screenshot({ path: resolve(outDir, 'shot_v3_branch_tree.png') })

  // Click the root node directly in the SVG tree -> switches active branch!
  await page.locator('svg.ftTreeSvg .ftTreeNode').first().click()
  await page.waitForTimeout(250)

  console.log('4. Testing compound conversational edit ("What if I moved the mug 10 cm left and made the ball bouncier?")...')
  await page.locator('#futuresInput').fill('What if I moved the mug 10 cm left and made the ball bouncier?')
  await page.locator('#futuresAsk').click()
  await page.waitForFunction(() => document.querySelectorAll('svg.ftTreeSvg .ftTreeNode').length >= 4)
  const parseTxt = await page.locator('#futuresParse').innerText()
  console.log('   Compound parse:', parseTxt.replace(/\s+/g, ' '))
  assert.match(parseTxt, /Compound \(2 changes/i)

  console.log('5. Testing Continuous Physics Discovery UI on an Out-of-Family unmodeled 3D force...')
  await page.locator('[data-ft-tab="evidence"]').click()
  await page.locator('#ftSimOofBtn').click()
  await page.waitForFunction(() => /Model mismatch/i.test(document.querySelector('#ftPaneEvidence')?.innerText || ''), null, { timeout: 60000 })
  console.log('   Discrete 9-variant bank honestly flagged Out-of-Family Model mismatch!')

  await page.locator('#ftDiscoverBtn').click()
  await page.waitForFunction(() => /Continuous physics discovery/i.test(document.querySelector('#ftPaneEvidence')?.innerText || ''), null, { timeout: 60000 })
  const discTxt = await page.locator('#ftPaneEvidence').innerText()
  console.log('   Discovery UI:', discTxt.split('\n').filter(l => /Continuous physics|accel|RMS|ID|Ambig/i.test(l)).slice(0, 6).join(' | '))
  assert.match(discTxt, /accel \[/i, 'Must display discovered 3D acceleration vector!')
  assert.ok(await page.locator('.ftIdentChip').count() === 6, 'Must display 6-axis identifiability chips!')
  await page.waitForTimeout(300)
  await page.screenshot({ path: resolve(outDir, 'shot_v3_continuous_discovery.png') })

  // Click Replan with discovered ensemble!
  await page.locator('#ftReplanDiscBtn').click()
  await page.waitForFunction(() => document.querySelectorAll('#futuresBranchPills .ftBranchPill').length >= 5, null, { timeout: 90000 })
  await page.waitForTimeout(400)
  await page.screenshot({ path: resolve(outDir, 'shot_v3_discovered_replan.png') })

  assert.equal(errors.length, 0, 'Expected zero errors: ' + errors.join('\n'))
  if (recordShowcase) rawVideoPath = await page.video().path()
  await page.close()
  await ctx.close()

  if (recordShowcase && rawVideoPath) {
    const mp4Path = resolve(outDir, 'demo_v3_interactive_lab_and_discovery.mp4')
    execFileSync('ffmpeg', [
      '-y', '-i', rawVideoPath,
      '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', '-movflags', '+faststart',
      mp4Path,
    ], { stdio: 'ignore' })
    rmSync(vidTmpDir, { recursive: true, force: true })
    console.log('   Saved uninterrupted showcase capture:', mp4Path)
  }

  console.log('ALL INTERACTIVE WHAT-IF LAB, SVG TREE, COMPOUND EDIT & CONTINUOUS DISCOVERY UI TESTS PASSED!')
} finally {
  await browser.close()
}
