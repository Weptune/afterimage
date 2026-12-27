// Headless Chromium verification for outputs_v2/Afterimage-video-rescue-demo.html
const path = require('node:path')
const { pathToFileURL } = require('node:url')
const { chromium } = require('../../node_modules/playwright')

;(async () => {
  const htmlPath = path.resolve(__dirname, 'outputs_v2', 'Afterimage-video-rescue-demo.html')
  const pngPath = path.resolve(__dirname, 'outputs_v2', 'video_rescue_demo_preview.png')
  const browser = await chromium.launch({ headless: true })
  const page = await browser.newPage({ viewport: { width: 1120, height: 760 } })
  const errors = []
  page.on('pageerror', e => errors.push(String(e)))
  page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()) })

  await page.goto(pathToFileURL(htmlPath).href, { waitUntil: 'networkidle' })
  await page.waitForTimeout(300)
  // Click through all 3 case tabs and all 4 mode buttons
  const caseBtns = await page.locator('#caseTabs button').count()
  const modeBtns = await page.locator('#modeTabs button').count()
  if (caseBtns !== 3 || modeBtns !== 4) throw Error(`Unexpected buttons: cases=${caseBtns}, modes=${modeBtns}`)
  for (let c = 0; c < caseBtns; c++) {
    await page.locator('#caseTabs button').nth(c).click()
    for (let m = 0; m < modeBtns; m++) {
      await page.locator('#modeTabs button').nth(m).click()
      await page.waitForTimeout(40)
    }
    const startBtns = await page.locator('#startTabs button').count()
    if (startBtns !== 3) throw Error(`Expected 3 start buttons for case ${c}, got ${startBtns}`)
    for (let s = 0; s < startBtns; s++) {
      await page.locator('#startTabs button').nth(s).click()
      await page.waitForTimeout(30)
    }
  }
  // Verify Seed 86006 (case 2) retains both Demo & Benchmark tap sets in 4-pt policy mode
  await page.locator('#caseTabs button').nth(2).click()
  await page.locator('#modeTabs button').nth(3).click()
  const tapBtns = await page.locator('#tapTabs button').count()
  if (tapBtns < 2) throw Error(`Expected >= 2 tap sets on Seed 86006, got ${tapBtns}`)
  for (let t = 0; t < tapBtns; t++) {
    await page.locator('#tapTabs button').nth(t).click()
    await page.waitForTimeout(40)
  }
  // Screenshot Case 2 (Seed 86006) Mode 4 showing unified evaluator, all 3 starts & explicit fallback
  await page.locator('#tapTabs button').nth(0).click()
  await page.waitForTimeout(150)
  await page.screenshot({ path: pngPath, fullPage: true })
  await browser.close()

  if (errors.length) throw Error(`Page errors in video rescue demo: ${errors.join('; ')}`)
  console.log('[PASS] Afterimage-video-rescue-demo.html verified in headless Chromium (3 decoded-video cases, 4 modes, 3 starts each, Seed 86006 tap sets, 0 page errors)')
})()
