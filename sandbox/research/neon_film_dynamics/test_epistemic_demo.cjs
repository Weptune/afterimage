// Headless Chromium verification for outputs_v2/Afterimage-epistemic-demo.html
const path = require('path')
const url = require('url')
const assert = require('assert')
const { chromium } = require(require.resolve('playwright', { paths: [path.resolve(__dirname, '../..')] }))

;(async () => {
  const browser = await chromium.launch({ headless: true })
  try {
    const page = await browser.newPage({ viewport: { width: 1120, height: 760 } })
    const errs = []
    page.on('pageerror', e => errs.push(e.message))
    await page.goto(url.pathToFileURL(path.join(__dirname, 'outputs_v2', 'Afterimage-epistemic-demo.html')).href)
    const tabs = page.locator('#tabs button')
    assert.equal(await tabs.count(), 4, 'Expected 4 interactive cases')
    // Switch to Case 2 (high_forecast_spread 225 -> 8 mm) and advance slider to peak view
    await tabs.nth(1).click()
    await page.locator('#tSlider').fill('110')
    await page.locator('#tSlider').dispatchEvent('input')
    await page.screenshot({ path: path.join(__dirname, 'outputs_v2', 'epistemic_demo_preview.png'), fullPage: true })
    // Verify Before/After toggle across all 4 tabs with zero page errors
    for (let i = 0; i < 4; i++) {
      await tabs.nth(i).click()
      await page.click('#btnAfter')
      assert((await page.locator('#mErr2').innerText()).includes('mm'))
      await page.click('#btnBefore')
    }
    assert.deepEqual(errs, [], 'Page errors found: ' + errs.join('; '))
    console.log('[PASS] Afterimage-epistemic-demo.html verified in headless Chromium (4 tabs, before/after toggle, 0 page errors)')
  } finally {
    await browser.close()
  }
})().catch(e => { console.error(e); process.exitCode = 1 })
