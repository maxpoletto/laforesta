const assert = require('node:assert/strict');
const {chromium} = require(process.env.ABIES_PLAYWRIGHT_MODULE);

(async () => {
  const browser = await chromium.launch();
  try {
    const url = process.env.TEST_URL, region = process.env.TEST_REGION;
    const context = await browser.newContext({viewport: {width: Number(process.env.TEST_WIDTH), height: 900}});
    await context.addCookies([{name: 'sessionid', value: process.env.TEST_SESSION, url}]);
    await context.route(/^https?:\/\//, route => new URL(route.request().url()).origin === url
      ? route.continue() : route.abort());
    const page = await context.newPage(), errors = [];
    page.on('pageerror', error => { errors.push(error.message); console.error(error.stack); });
    page.on('console', message => {
      if (message.type() === 'error' && !message.text().includes('net::ERR_FAILED')) console.error(message.text());
    });
    let catalogs = 0;
    page.on('request', request => { if (/\/terrain\/\d+\/layers\/$/.test(request.url())) ++catalogs; });
    page.setDefaultTimeout(15000);
    let interrupted = false;
    await page.route(/\/terrain\/imports\/[\da-f-]+\/$/, route => {
      if (route.request().method() === 'GET' && !interrupted) {
        interrupted = true;
        return route.fulfill({status: 503, json: {message: 'Temporaneamente non disponibile'}});
      }
      return route.continue();
    });
    await page.goto(`${url}/impostazioni?scheda=cartografia&c=${region}`);
    await page.locator('[data-action=terrain-data]').click();
    const modal = page.locator('.terrain-data');
    await modal.locator('[data-role=areas] input:checked').waitFor();
    const download = page.waitForEvent('download');
    await modal.locator('[data-format=geojson]').click();
    assert.equal((await download).suggestedFilename(), 'terrain-areas.geojson');
    await modal.getByRole('button', {name: 'Importa DTM LiDAR', exact: true}).click();
    await modal.locator('input[name=files]').setInputFiles(process.env.TEST_FILE);
    await modal.locator('input[name=provider]').fill('MASE');
    await modal.locator('input[name=license]').fill('CC BY 4.0');
    await modal.locator('[data-role=inspect]').click();
    await modal.locator('[data-role=import-results]').getByText('terrain.tif', {exact: true}).waitFor();
    assert.equal(await modal.locator('[data-role=coverage-preview]').isVisible(), true);
    await modal.locator('form[data-path=import] [type=submit]').click();
    await modal.getByText('DTM importati.', {exact: false}).waitFor();
    await page.keyboard.press('Escape');
    const nativeTile = page.waitForResponse(response => response.status() === 200
      && /\/hillshade\/1m\/20\/\d+\/\d+\.png$/.test(response.url()));
    await page.goto(`${url}/bosco?c=${region}&mt=h1m&mc=37.99996,16.00004&mz=20`);
    await page.locator('.mc-basemap-item.mc-active[title*="1 m"]').waitFor();
    await nativeTile;
    assert.equal(await page.locator('#modal-container.open').count(), 0);
    const characteristic = page.locator('#bosco-characteristic-select');
    if (!await characteristic.isVisible()) {
      await page.locator('#bosco-map-host [title="Mostra/nascondi pannello"]').click();
    }
    await characteristic.selectOption('0');
    assert.equal(new URL(page.url()).searchParams.get('mt'), 'h1m');
    assert.equal(await page.locator('#modal-container.open').count(), 0);
    await page.goto(`${url}/impostazioni?scheda=cartografia&c=${region}&mt=h1m`);
    await page.locator('.mc-basemap-item.mc-active[title*="1 m"]').waitFor();
    assert.deepEqual(errors, []);
    assert.ok(interrupted, 'Import polling recovers from a transient server failure');
    assert.ok(catalogs <= 8, `Catalog requests must stay bounded: ${catalogs}`);
    console.log(`Terrain upload and tiled map selection passed at ${process.env.TEST_WIDTH}px`);
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
