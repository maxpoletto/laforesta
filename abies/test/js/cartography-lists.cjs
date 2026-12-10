const assert = require('node:assert/strict');
const {chromium} = require(process.env.ABIES_PLAYWRIGHT_MODULE);
const {observeMaps} = require('./map-browser.cjs');

(async () => {
  const browser = await chromium.launch();
  try {
    const url = process.env.TEST_URL, width = Number(process.env.TEST_WIDTH);
    const context = await browser.newContext({viewport: {width, height: 900}});
    await context.addCookies([{name: 'sessionid', value: process.env.TEST_SESSION, url}]);
    await context.route(/^https?:\/\//, route => new URL(route.request().url()).origin === url ? route.continue() : route.abort());
    await observeMaps(context);
    const page = await context.newPage();
    page.setDefaultTimeout(7000);
    const errors = [];
    page.on('console', message => { if (message.type() === 'error') console.error(message.text()); });
    page.on('pageerror', e => {errors.push(e.stack); console.error(e.stack);});
    const started = performance.now();
    await page.goto(`${url}/impostazioni?scheda=cartografia&c=${process.env.TEST_REGION}`);
    const rows = page.locator('#cartography-drawings li');
    await rows.last().waitFor().catch(async error => {
      console.error(await page.locator('#content').innerText(), await page.locator('#modal-container').innerText());
      throw error;
    });
    assert.equal(await rows.count(), 50);
    const loadedMs = performance.now() - started;
    const filterStarted = performance.now();
    const filter = page.locator('[data-map-filter=drawing]');
    await filter.fill('TRACCIA 49');
    assert.equal(await page.locator('#cartography-drawings li:visible').count(), 1);
    assert.equal(await rows.last().isVisible(), true);
    const filteredMs = performance.now() - filterStarted;
    await filter.fill('absent');
    assert.equal(await page.locator('[data-no-match=drawing]').isVisible(), true);
    await page.locator('#cartography-drawings-label').click();
    if (width < 800) await page.locator('#cartography-map .mc-menu').click();
    await page.waitForFunction(() => {
      const map = window.testEditor.map;
      return !map._animatingZoom && !map._panAnim?._inProgress && map.getSize().x === map.getContainer().clientWidth;
    });
    const point = await page.evaluate(() => {
      const map = window.testEditor.map, p = map.latLngToContainerPoint([38.004, 16.009]);
      const box = map.getContainer().getBoundingClientRect();
      return {x: box.left + p.x, y: box.top + p.y};
    });
    await page.mouse.click(point.x, point.y);
    if (width < 800) await page.locator('#cartography-map .mc-menu').click();
    assert.equal(await filter.inputValue(), '');
    assert.equal(await rows.last().locator('[data-action=select-item]').getAttribute('aria-pressed'), 'true');
    assert.equal(await rows.last().evaluate(row => {
      const a = row.getBoundingClientRect(), b = row.parentElement.getBoundingClientRect();
      return a.top >= b.top && a.bottom <= b.bottom;
    }), true, 'Map selection reveals its row within the six-row scroll window');
    const group = page.locator('.cartography-list-header[data-kind=drawing] [data-action=toggle-all]');
    const visibleCount = () => page.evaluate(() => window.testEditor.objects.getLayers().length);
    await filter.fill('Traccia 49');
    await page.locator('[data-kind=drawing] [data-action=choose-none]').click();
    assert.equal(await visibleCount(), 0, 'Nessuno covers the whole group despite the name filter');
    await filter.clear();
    for (const index of [1, 3, 17, 49]) await rows.nth(index).locator('[data-action=toggle-item]').click();
    assert.equal(await visibleCount(), 4);
    await group.click();
    assert.equal(await visibleCount(), 0);
    assert.equal(await page.locator('#cartography-drawings [data-action=toggle-item][aria-pressed=true]').count(), 4);
    assert.equal(await rows.last().locator('[data-action=toggle-item]').isDisabled(), true);
    const restoredAt = performance.now();
    await group.click();
    assert.equal(await visibleCount(), 4, 'The group eye restores the four chosen drawings');
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    const restoredMs = performance.now() - restoredAt;
    await page.locator('[data-action=edit]').click();
    await page.locator('#cartography-map [data-action=save]').waitFor();
    await group.click();
    assert.equal(await visibleCount(), 0);
    assert.equal(await page.evaluate(() => window.testEditor.preview.getLayers().length), 1,
      'Hiding reference layers leaves the active editing preview visible');
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({viewport: width, drawings: 50, coordinates: 98001,
      load_ms: Math.round(loadedMs), filter_ms: Math.round(filteredMs), restore_four_ms: Math.round(restoredMs)}));
  } finally { await browser.close(); }
})().catch(error => {console.error(error); process.exitCode = 1;});
