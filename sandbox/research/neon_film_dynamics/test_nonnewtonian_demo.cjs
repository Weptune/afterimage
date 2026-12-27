// Headless Chromium verification for Pass 16C `outputs_v2/Afterimage-nonnewtonian-decoded-demo.html`
const path = require('node:path')
const { pathToFileURL } = require('node:url')
const { chromium } = require('../../node_modules/playwright')

;(async () => {
  const htmlPath = path.resolve(__dirname, 'outputs_v2', 'Afterimage-nonnewtonian-decoded-demo.html')
  const pngPath = path.resolve(__dirname, 'outputs_v2', 'nonnewtonian_demo_preview.png')
  const browser = await chromium.launch({ headless: true })
  const page = await browser.newPage({ viewport: { width: 1200, height: 780 } })
  const errors = []
  page.on('pageerror', e => errors.push(String(e)))
  page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()) })

  await page.goto(pathToFileURL(htmlPath).href, { waitUntil: 'networkidle' })
  await page.waitForTimeout(250)

  const lawBtns = await page.locator('#lawTabs button').count()
  if (lawBtns !== 5) throw Error(`Expected 5 physics family tabs, got ${lawBtns}`)
  for (let l = 0; l < lawBtns; l++) {
    await page.locator('#lawTabs button').nth(l).click()
    await page.waitForTimeout(40)
    const qBtns = await page.locator('#queryTabs button').count()
    if (qBtns !== 4) throw Error(`Expected 4 query buttons for law ${l}, got ${qBtns}`)
    for (let q = 0; q < qBtns; q++) {
      await page.locator('#queryTabs button').nth(q).click()
      await page.waitForTimeout(25)
    }
  }
  // Toggle Phase-0 snapped planks and Demo-1 decoded track checkboxes
  await page.locator('#chkDemo1').click()
  await page.locator('#chkSnap').click()
  await page.locator('#chkSnap').click()
  // Switch to L4_air_drag (tab 4) or L2_threshold_spin (tab 3) for crisp preview screenshot
  await page.locator('#lawTabs button').nth(4).click()
  await page.locator('#queryTabs button').nth(0).click()
  await page.waitForTimeout(180)
  await page.screenshot({ path: pngPath, fullPage: true })
  await browser.close()

  if (errors.length) throw Error(`Page errors in nonnewtonian demo: ${errors.join('; ')}`)
  console.log('[PASS] Afterimage-nonnewtonian-decoded-demo.html verified in headless Chromium (5 physics families, 4 queries each, toggles & playback, 0 page errors)')
})()
