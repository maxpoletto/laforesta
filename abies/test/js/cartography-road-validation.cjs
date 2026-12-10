const assert = require('node:assert/strict');
const {chromium} = require(process.env.ABIES_PLAYWRIGHT_MODULE);
const {observeMaps} = require('./map-browser.cjs');

(async () => {
  const browser = await chromium.launch();
  try {
    const url = process.env.TEST_URL, width = Number(process.env.TEST_WIDTH), id = process.env.TEST_ROAD;
    const context = await browser.newContext({viewport: {width, height: 900}});
    await context.addCookies([{name: 'sessionid', value: process.env.TEST_SESSION, url}]);
    await context.route(/^https?:\/\//, route => new URL(route.request().url()).origin === url ? route.continue() : route.abort());
    await observeMaps(context);
    const page = await context.newPage(), errors = [];
    let writes = 0;
    page.on('pageerror', error => errors.push(error.message));
    page.on('request', request => { if (request.method() === 'POST' && request.url().endsWith('/road-points/')) writes++; });
    page.setDefaultTimeout(7000);
    await page.goto(`${url}/impostazioni?scheda=cartografia&c=${process.env.TEST_REGION}`);
    const action = name => page.locator(`#settings-cartografia [data-action="${name}"]`);
    await page.locator(`#cartography-roads [data-id="${id}"] [data-action=select-item]`).click();
    await action('points').click();
    await action('save').waitFor();
    if (width < 800) await page.locator('#cartography-map .mc-menu').click();
    const vertices = page.locator('.cartography-vertex');
    await vertices.nth(2).press('Enter');
    await action('break-link').click();
    const before = await page.evaluate(() => ({parts: window.testController.draft.parts, token: window.testController.lease.token}));
    assert.equal(before.parts.length, 2);
    assert.ok(before.parts.every(part => part.type === 'LineString'));
    await action('save').click();
    const modal = page.locator('#modal-container.open');
    const message = modal.locator('.modal-error');
    await message.waitFor();
    assert.match(await message.innerText(), /una sola linea/);
    assert.equal(await action('save').getAttribute('title'), 'Salva');
    assert.equal(writes, 0, 'Invalid multipart geometry never reaches the save endpoint');
    assert.equal(await modal.getByRole('button', {name: 'Chiudi', exact: true}).count(), 1);
    await page.keyboard.press('Escape');
    assert.equal(await modal.count(), 0);
    assert.deepEqual(await page.evaluate(() => ({parts: window.testController.draft.parts, token: window.testController.lease.token})), before,
      'Closing validation preserves both geometry and edit ownership');
    await action('undo').click();
    for (let count = 5; count > 1; count--) {
      await vertices.first().press('Enter');
      await action('remove-vertex').click();
    }
    assert.equal(await vertices.count(), 1);
    await action('save').click();
    await message.waitFor();
    assert.match(await message.innerText(), /una sola linea/);
    await modal.getByRole('button', {name: 'Chiudi', exact: true}).click();
    assert.equal(writes, 0, 'A singleton point is rejected by the same modal workflow');
    await action('undo').click();
    assert.equal(await vertices.count(), 2);
    await action('save').click();
    await action('save').waitFor({state: 'hidden'});
    assert.equal(writes, 1);
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
})().catch(error => {console.error(error); process.exitCode = 1;});
