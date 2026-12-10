const assert = require('node:assert/strict');
const {chromium} = require(process.env.ABIES_PLAYWRIGHT_MODULE);
const {observeMaps} = require('./map-browser.cjs');

(async () => {
  const browser = await chromium.launch();
  try {
    const url = process.env.TEST_URL, region = process.env.TEST_REGION;
    const context = await browser.newContext({viewport: {width: Number(process.env.TEST_WIDTH), height: 900}});
    await context.addCookies([{name: 'sessionid', value: process.env.TEST_SESSION, url}]);
    await context.route(/^https?:\/\//, route => new URL(route.request().url()).origin === url
      ? route.continue() : route.abort());
    await observeMaps(context);
    const page = await context.newPage(), errors = [], tileResponses = [], layerCatalogs = [];
    page.on('response', async response => {
      if (response.url().includes('/hillshade/')) tileResponses.push([new URL(response.url()).pathname, response.status()]);
      if (/\/terrain\/\d+\/layers\/$/.test(response.url())) {
        try { layerCatalogs.push(await response.json()); } catch {}
      }
    });
    page.on('pageerror', error => { errors.push(error.message); console.error(error.stack); });
    page.on('console', message => {
      if (message.type() === 'error' && !message.text().includes('net::ERR_FAILED')) console.error(message.text());
    });
    let catalogs = 0, restoredUploads = 0;
    page.on('request', request => {
      if (/\/terrain\/\d+\/layers\/$/.test(request.url())) ++catalogs;
      if (request.method() === 'GET' && request.url().endsWith('/terrain/imports/')) ++restoredUploads;
    });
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
    async function checkEmptyPicker() {
      await page.waitForLoadState('networkidle');
      assert.equal(await modal.locator('input[name=files]').evaluate(input => input.files.length), 0);
      assert.equal(await modal.locator('input[name=files]').evaluate(input => input.required), true);
      for (const field of ['name', 'provider', 'acquired', 'epsg']) {
        assert.equal(await modal.locator(`input[name=${field}]`).inputValue(), '', `${field} starts empty`);
      }
      assert.equal(await modal.locator('[data-role=selected-files]:visible').count(), 0);
    }
    await modal.locator('[data-role=areas] input:checked').waitFor();
    const download = page.waitForEvent('download');
    await modal.locator('[data-format=geojson]').click();
    assert.equal((await download).suggestedFilename(), 'terrain-areas.geojson');
    await modal.getByRole('button', {name: 'Importa DTM LiDAR', exact: true}).click();
    assert.equal(await modal.locator('input[name=license]').count(), 0);
    assert.equal(await modal.locator('[data-role=inspect]').isEnabled(), true);
    const epsg = modal.getByLabel('Codice EPSG (facoltativo)', {exact: true});
    const provider = modal.getByLabel('Fonte dati (facoltativo)', {exact: true});
    if (Number(process.env.TEST_WIDTH) > 768) {
      const positions = await Promise.all([epsg.boundingBox(), provider.boundingBox()]);
      assert.equal(positions[0].y, positions[1].y, 'EPSG and source inputs share a row');
      assert.ok(positions[0].width > 200 && positions[1].width > 200);
    }
    // Closing during a paused upload must not reopen a review or create a map.
    let releaseUpload;
    const uploading = new Promise(resolve => { releaseUpload = resolve; });
    const uploadPattern = /\/terrain\/imports\/[\da-f-]+\/files\//;
    await page.route(uploadPattern, route => { releaseUpload(route); });
    await modal.locator('input[name=files]').setInputFiles(process.env.TEST_FILE);
    await modal.locator('[data-role=inspect]').click();
    const pendingChunk = await uploading;
    await page.locator('.terrain-import-review [role=status]').getByText('Caricamento in corso… 0%', {exact: true}).waitFor();
    assert.equal(await page.locator('.terrain-import-review .leaflet-container').count(), 0);
    await page.keyboard.press('Escape');
    await pendingChunk.abort();
    await page.unroute(uploadPattern);
    assert.equal(await page.locator('#modal-container.open').count(), 0);

    // An invalid file ends in a red error and one close button, without an import action.
    await page.locator('[data-action=terrain-data]').click();
    await modal.getByRole('button', {name: 'Importa DTM LiDAR', exact: true}).click();
    await checkEmptyPicker();
    await modal.locator('input[name=files]').setInputFiles({name: 'broken.tif', mimeType: 'image/tiff', buffer: Buffer.from('broken')});
    await modal.locator('[data-role=inspect]').click();
    const failed = page.locator('.terrain-import-review');
    await failed.locator('.form-error').filter({hasText: 'broken.tif'}).waitFor();
    assert.equal(await failed.getByRole('button').count(), 1);
    assert.equal(await failed.getByRole('button', {name: 'Chiudi', exact: true}).count(), 1);
    assert.equal(await failed.locator('.leaflet-container').count(), 0);
    await failed.getByRole('button', {name: 'Chiudi', exact: true}).click();

    // A new page has no in-memory upload state, but the rejected file is still on the server.
    await page.reload();
    await page.locator('[data-action=terrain-data]').click();
    await modal.getByRole('button', {name: 'Importa DTM LiDAR', exact: true}).click();
    await checkEmptyPicker();
    await modal.locator('input[name=files]').setInputFiles(process.env.TEST_FILE);
    await modal.locator('input[name=provider]').fill('MASE');
    await modal.locator('[data-role=inspect]').click();
    const review = page.locator('.terrain-import-review');
    await review.waitFor();
    assert.equal(await page.locator('.terrain-data').count(), 0);
    await review.getByText('Per favore controlla la copertura e conferma l’importazione.', {exact: true}).waitFor();
    await review.locator('[data-role=import-results]').getByText('terrain.tif', {exact: true}).waitFor();
    assert.equal(await review.locator('[data-role=coverage-preview]').isVisible(), true);
    let releaseAcceptance;
    const accepting = new Promise(resolve => { releaseAcceptance = resolve; });
    const acceptPattern = /\/terrain\/imports\/[\da-f-]+\/accept\//;
    await page.route(acceptPattern, route => { releaseAcceptance(route); });
    await review.locator('[type=submit]').click();
    const pendingAcceptance = await accepting;
    const complete = page.locator('.terrain-import-result');
    await complete.getByText('Importazione in corso…', {exact: true}).waitFor();
    assert.equal(await review.count(), 0, 'Import immediately replaces the review before the server responds');
    assert.equal(await complete.locator('.leaflet-container').count(), 0);
    assert.equal(await complete.getByRole('button', {name: 'Chiudi', exact: true}).count(), 1);
    await complete.evaluate(element => { element.dataset.testInstance = 'import-result'; });
    await pendingAcceptance.continue();
    await page.unroute(acceptPattern);
    await complete.getByText('DTM importati. Gli strati verranno elaborati in background.', {exact: true}).waitFor();
    assert.equal(await complete.getAttribute('data-test-instance'), 'import-result', 'Completion updates the same dialog');
    assert.equal(await review.count(), 0);
    assert.equal(await complete.getByRole('button', {name: 'Chiudi', exact: true}).count(), 1);
    await page.keyboard.press('Escape');
    const deadline = Date.now() + 45000;
    for (;;) {
      const response = await page.request.get(`${url}/api/bosco/terrain/${region}/layers/`);
      if ((await response.json()).layers.some(layer => layer.key === '1m')) break;
      assert.ok(Date.now() < deadline, 'The worker must publish a one-metre layer');
      await new Promise(resolve => setTimeout(resolve, 250));
    }
    const nativeTile = page.waitForResponse(response => response.status() === 200
      && /\/hillshade\/1m\/20\/\d+\/\d+\.png$/.test(response.url()), {timeout: 30000}).catch(error => error);
    await page.goto(`${url}/bosco?c=${region}&mt=h1m&mc=37.99996,16.00004&mz=20`);
    try { await page.locator('.mc-basemap-item.mc-active[title*="1 m"]').waitFor(); }
    catch (error) {
      console.error(JSON.stringify({url: page.url(), layerCatalogs, tileResponses,
        controls: await page.locator('.mc-basemap-item').evaluateAll(nodes => nodes.map(node => [node.title, node.className]))}));
      await page.screenshot({path: `/tmp/abies-terrain-browser-${process.env.TEST_WIDTH}.png`});
      throw error;
    }
    assert.equal(await page.locator('.mc-basemap-item.mc-active .mc-basemap-label').textContent(), 'LiDAR 1x1');
    assert.ok(!((await nativeTile) instanceof Error), `No native tile at ${page.url()}: ${JSON.stringify(tileResponses)}`);
    assert.equal(await page.locator('#modal-container.open').count(), 0);
    const characteristic = page.locator('#bosco-characteristic-select');
    if (!await characteristic.isVisible()) {
      await page.locator('#bosco-map-host [title="Mostra/nascondi pannello"]').click();
    }
    await characteristic.selectOption('0');
    assert.equal(new URL(page.url()).searchParams.get('mt'), 'h1m');
    assert.equal(await page.locator('#modal-container.open').count(), 0);
    await page.locator('[data-action=print-map]').click();
    const printModal = page.locator('.bosco-map-print');
    try { await printModal.locator('[data-action=download-map]:not([disabled])').waitFor({timeout: 10000}); }
    catch (error) {
      console.error(JSON.stringify({modal: await page.locator('#modal-container').innerText(), errors, layerCatalogs}));
      throw error;
    }
    assert.equal(await printModal.locator('[data-field=print-context-status]').textContent(), '');
    assert.ok(await printModal.locator('[data-target=print-preview] svg').count(), 'Print preview uses its independently loaded snapshot');
    await page.keyboard.press('Escape');
    await page.goto(`${url}/impostazioni?scheda=cartografia&c=${region}&mt=h1m`);
    await page.locator('.mc-basemap-item.mc-active[title*="1 m"]').waitFor();
    await page.locator('[data-action=new-drawing]').click();
    if (Number(process.env.TEST_WIDTH) < 800)
      await page.locator('#cartography-map [title="Mostra/nascondi pannello"]').click();
    await page.locator('[data-action=line]').click();
    await page.evaluate(() => {
      const controller = window.testController;
      controller.placeSketchPoint([16, 37.99995]);
      controller.placeSketchPoint([16.00004, 37.99996]);
      window.retainedDraft = controller.draft;
      const map = window.testEditor.map;
      window.retainedView = [map.getCenter().lat, map.getCenter().lng, map.getZoom()];
    });
    const terrainCatalog = `**/api/bosco/terrain/${region}/layers/`;
    await page.route(terrainCatalog, async route => {
      const headers = {...route.request().headers()};
      delete headers['if-none-match'];
      delete headers['if-modified-since'];
      const response = await route.fetch({headers});
      const data = await response.json();
      data.layers = data.layers.map(layer => ({...layer, id: layer.id + '-rotated', url: layer.url + '?test-revision=2'}));
      await route.fulfill({response, json: data});
    });
    await page.evaluate(() => {
      const map = window.testEditor.map;
      const relief = Object.values(map._layers).find(layer => layer instanceof L.TileLayer && layer._url.includes('/hillshade/1m/'));
      relief.fire('tileerror');
    });
    await page.waitForFunction(() => Object.values(window.testEditor.map._layers)
      .some(layer => layer instanceof L.TileLayer && layer._url.includes('?test-revision=2')));
    const recovered = await page.evaluate(() => {
      const controller = window.testController, map = window.testEditor.map;
      return {same: controller.draft === window.retainedDraft, vertices: controller.draft.vertices,
        view: [map.getCenter().lat, map.getCenter().lng, map.getZoom()], previous: window.retainedView};
    });
    assert.equal(recovered.same, true, 'Recovery preserves the same in-progress drawing');
    assert.deepEqual(recovered.vertices, [[16, 37.99995], [16.00004, 37.99996]]);
    assert.deepEqual(recovered.view, recovered.previous, 'Recovery preserves the viewport');
    await page.unroute(terrainCatalog);
    await page.locator('#cartography-map [data-action=cancel]').click();
    await page.locator('#modal-container [data-action=confirm]').click();
    if (Number(process.env.TEST_WIDTH) < 800)
      await page.locator('#cartography-map [title="Mostra/nascondi pannello"]').click();
    await page.locator('[data-action=terrain-data]').click();
    await modal.getByRole('button', {name: 'Importa DTM LiDAR', exact: true}).click();
    await checkEmptyPicker();
    // A rejection after confirmation belongs to the third dialog too.
    await modal.locator('input[name=files]').setInputFiles(process.env.TEST_FILE);
    await modal.locator('[data-role=inspect]').click();
    await review.getByText('Per favore controlla la copertura e conferma l’importazione.', {exact: true}).waitFor();
    const rejected = 'Importazione rifiutata dal server di prova.';
    await page.route(acceptPattern, route => {
      assert.equal(route.request().postDataJSON().name, 'terrain');
      return route.fulfill({status: 400, json: {message: rejected}});
    });
    await review.locator('[type=submit]').click();
    await complete.locator('.form-error').getByText(rejected, {exact: true}).waitFor();
    assert.equal(await review.count(), 0);
    assert.equal(await complete.getByRole('button').count(), 1);
    await complete.getByRole('button', {name: 'Chiudi', exact: true}).click();
    assert.equal(await page.locator('#modal-container.open').count(), 0);
    assert.deepEqual(errors, []);
    assert.equal(restoredUploads, 0, 'New imports do not automatically restore server-side attempts');
    assert.ok(interrupted, 'Import polling recovers from a transient server failure');
    assert.ok(catalogs <= 14, `Catalog checks are per lifecycle operation, not per tile: ${catalogs}`);
    const completedCatalogs = catalogs;
    await page.waitForTimeout(500);
    assert.equal(catalogs, completedCatalogs, 'Idle terrain maps do not poll or repeatedly reconstruct their tiles');
    console.log(`Terrain upload and tiled map selection passed at ${process.env.TEST_WIDTH}px`);
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
