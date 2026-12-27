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
      await page.waitForTimeout(60)
    }
  }
  // Screenshot Case 0 Mode 4 (After: JS FFT + 4-Pt + Clip 2)
  await page.locator('#caseTabs button').nth(0).click()
  await page.locator('#modeTabs button').nth(3).click()
  await page.waitForTimeout(150)
  await page.screenshot({ path: pngPath, fullPage: true })
  await browser.close()

  if (errors.length) throw Error(`Page errors in video rescue demo: ${errors.join('; ')}`)
  console.log('[PASS] Afterimage-video-rescue-demo.html verified in headless Chromium (3 decoded-video cases, 4 modes, 0 page errors)')
})()
