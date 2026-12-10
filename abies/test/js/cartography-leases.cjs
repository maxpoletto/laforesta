const assert = require('node:assert/strict');
const {chromium} = require(process.env.ABIES_PLAYWRIGHT_MODULE);
const {observeMaps} = require('./map-browser.cjs');

(async () => {
  const browser = await chromium.launch();
  try {
    const url = process.env.TEST_URL, region = process.env.TEST_REGION;
    const pages = [];
    for (const session of [process.env.TEST_SESSION, process.env.TEST_SECOND_SESSION]) {
      const context = await browser.newContext({viewport: {width: Number(process.env.TEST_WIDTH), height: 900}});
      await context.addCookies([{name: 'sessionid', value: session, url}]);
      await context.route(/^https?:\/\//, route => new URL(route.request().url()).origin === url ? route.continue() : route.abort());
      await observeMaps(context);
      const page = await context.newPage();
      page.on('pageerror', error => console.error(error.stack));
      page.setDefaultTimeout(7000);
      await page.goto(`${url}/impostazioni?scheda=cartografia&c=${region}`);
      await page.locator('#cartography-roads [data-action=select-item]').click();
      pages.push(page);
    }
    const [first, second] = pages;
    const action = (page, name) => page.locator(`#settings-cartografia [data-action=${name}]`);
    await action(second, 'points').click();
    await second.locator('.cartography-vertex').first().waitFor().catch(async error => {
      console.error(await second.locator('#modal-container').innerText());
      console.error(await second.evaluate(() => ({kind: window.testController.kind, selected: window.testController.selected,
        draft: !!window.testController.draft, lease: window.testController.lease?.error})));
      throw error;
    });
    await action(first, 'points').click();
    await first.locator('#modal-container').getByText(/Secondo operatore/).waitFor();
    assert.equal(await first.locator('.cartography-vertex').count(), 0, 'A conflicting editor never opens from cached geometry');
    await first.locator('#modal-container').getByRole('button', {name: 'Chiudi'}).click();
    if (Number(process.env.TEST_WIDTH) < 800) await second.locator('#cartography-map .mc-menu').click();
    const last = second.locator('.cartography-vertex').last(), box = await last.boundingBox();
    await second.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await second.mouse.down();
    await second.mouse.move(box.x + 25, box.y + 18, {steps: 5});
    await second.mouse.up();
    const saved = await second.evaluate(() => window.testController.draft.parts[0]);
    await action(second, 'save').click();
    await action(second, 'save').waitFor({state: 'hidden'});
    const viewport = await first.evaluate(() => ({center: window.testEditor.map.getCenter(), zoom: window.testEditor.map.getZoom()}));
    await action(first, 'points').click();
    await first.locator('.cartography-vertex').first().waitFor();
    assert.deepEqual(await first.evaluate(() => window.testController.draft.parts[0]), saved,
      'Edit entry loads the road saved after this page was opened');
    assert.deepEqual(await first.evaluate(() => ({center: window.testEditor.map.getCenter(), zoom: window.testEditor.map.getZoom()})), viewport,
      'Freshness does not recreate or refit the map');
    if (Number(process.env.TEST_WIDTH) < 800) await second.locator('#cartography-map .mc-menu').click();
    await action(second, 'points').click();
    await second.locator('#modal-container').getByText(/testwriter/).waitFor();
    await first.locator('#cartography-map [data-action=cancel]').click();
    await first.locator('#modal-container [data-action=confirm]').click();
    await first.waitForFunction(() => !window.testController.lease);
  } finally { await browser.close(); }
})().catch(error => {console.error(error); process.exitCode = 1;});
