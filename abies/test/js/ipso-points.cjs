const assert = require('node:assert/strict');
const {chromium} = require(process.env.ABIES_PLAYWRIGHT_MODULE);
const {observeMaps, assertFlatMetricScale} = require('./map-browser.cjs');

(async () => {
  const browser = await chromium.launch();
  try {
    const url = process.env.TEST_URL;
    const context = await browser.newContext({viewport: {width: Number(process.env.TEST_WIDTH), height: 844},
      serviceWorkers: 'block', permissions: ['geolocation']});
    await context.route(/^https?:\/\//, route => new URL(route.request().url()).origin === url
      ? route.continue() : route.abort());
    await observeMaps(context);
    const page = await context.newPage(), errors = [];
    page.on('pageerror', error => errors.push(error.stack));
    page.setDefaultTimeout(15000);
    await page.goto(url + '/ipso/#secret=test-install-token');
    await page.locator('#screen-mode').waitFor();
    await page.evaluate(() => {
      createGps = () => ({start() {}, stop() {}, snapshot() {return State.lastFix;}});
      window.pointFix = (lat, lon, acc, t = Date.now()) => renderGpsStatus({tier: 'green', age: 0,
        fix: {lat, lon, acc, t}});
    });
    await page.locator('#btn-mode-points').click();
    await page.locator('#in-operatore').fill('Point test');
    await page.locator('#in-point-name').fill('Sentiero di prova');
    await page.locator('#in-compresa').selectOption({index: 1});
    await page.locator('#btn-start').click();
    await page.locator('#screen-map.point-recording').waitFor();
    await page.waitForFunction(() => State.map?.ready());
    await assertFlatMetricScale(page.locator('#map'));
    assert.equal(await page.locator('#btn-view-data').isVisible(), false);
    assert.equal(await page.locator('#btn-rec-map').isVisible(), false);
    const layout = () => page.locator('#screen-map').evaluate(root => {
      const map = root.querySelector('#map').getBoundingClientRect();
      const actions = [...root.querySelectorAll('.point-button-row:not([hidden])')]
        .filter(row => row.offsetHeight).at(-1);
      const [first, second] = [...actions.children].map(button => button.getBoundingClientRect());
      return {mapHeight: map.height, sameRow: Math.abs(first.top - second.top) < 1 && first.right < second.left,
        fits: root.getBoundingClientRect().bottom <= innerHeight + 1};
    });
    assert.ok((await layout()).sameRow && (await layout()).fits && (await layout()).mapHeight > 200);
    await page.locator('#point-add').click();
    assert.equal(await page.locator('#point-save').innerText(), 'Salva');
    assert.equal(await page.locator('#point-save').isDisabled(), true, 'Capture waits for a fresh fix');
    assert.equal(await page.locator('#point-end').isVisible(), false);
    assert.equal(await page.locator('#point-actions').isVisible(), false);
    assert.equal(await page.locator('#btn-map-back').isDisabled(), true);
    assert.ok((await layout()).sameRow && (await layout()).fits);
    await page.setViewportSize({width: Number(process.env.TEST_WIDTH), height: 460});
    await page.waitForFunction(() => {
      const map = testMaps.at(-1), element = map.getContainer(), size = map.getSize();
      return size.y === element.clientHeight && size.x === element.clientWidth &&
        document.getElementById('point-cancel').getBoundingClientRect().bottom <= innerHeight;
    });
    assert.ok((await layout()).sameRow && (await layout()).fits && (await layout()).mapHeight > 30,
      'A keyboard-sized viewport retains the map and Save/Cancel controls');
    await page.setViewportSize({width: Number(process.env.TEST_WIDTH), height: 844});
    await page.locator('#point-cancel').click();
    assert.equal(await page.locator('#point-end').isVisible(), true);
    await page.evaluate(() => pointFix(38.601, 16.301, 7));
    await page.locator('#point-add').click();
    const note = 'Sentiero <b>stretto</b> presso il grande faggio';
    await page.locator('#point-note').fill(note);
    await page.evaluate(() => pointFix(38.603, 16.303, 2));
    await page.locator('#point-save').click();
    await page.locator('#point-entry').waitFor({state: 'hidden'});
    await page.waitForFunction(() => State.mapRecords.length === 1);
    assert.equal(await page.locator('#map .ipso-point-label').innerText(), 'Sentiero <b>stre…');
    assert.equal(await page.locator('#map .ipso-point-label b').count(), 0);
    const rows = await page.evaluate(() => Store.listTrees(State.db, State.session.id));
    assert.equal(rows[0].lat, 38.601, 'Point retains the fix captured before typing');
    assert.equal(rows[0].acc_m, 7);
    async function clickCoordinate(lat, lon, offset = 0) {
      const spot = await page.evaluate(({lat, lon, offset}) => {
        const map = testMaps.at(-1), point = map.latLngToContainerPoint([lat, lon]);
        const box = map.getContainer().getBoundingClientRect();
        return {x: box.left + point.x, y: box.top + point.y + offset};
      }, {lat, lon, offset});
      await page.mouse.click(spot.x, spot.y);
      await page.locator('.leaflet-popup-content').waitFor();
    }
    await page.locator('#btn-map-frame').click();
    await page.waitForTimeout(300);
    await clickCoordinate(38.601, 16.301);
    const popup = page.locator('.leaflet-popup-content');
    assert.ok((await popup.innerText()).includes(note));
    assert.ok((await popup.innerText()).includes('38,60100'));
    assert.ok((await popup.innerText()).includes('16,30100'));
    assert.ok((await popup.innerText()).includes('±7 m'));
    assert.equal(await popup.locator('b').count(), 0, 'Annotations are text, never HTML');
    await page.locator('.leaflet-popup-close-button').click();
    await page.evaluate(() => {
      window.pointMapReads = 0;
      const read = Store.listTrees;
      Store.listTrees = (...args) => {pointMapReads++; return read(...args);};
    });
    await page.evaluate(() => renderGpsStatus({tier: 'red', fix: null}));
    await page.locator('#trace-toggle').click();
    await page.evaluate(() => {
      const t = Date.now();
      pointFix(38.604, 16.304, 2, t);
      pointFix(38.605, 16.305, 6, t + 1100);
      pointFix(38.606, 16.306, 4, t + 2200);
    });
    await page.locator('#trace-toggle').click();
    await page.waitForFunction(() => State.mapRecords.length === 4);
    assert.equal(await page.evaluate(() => pointMapReads), 0, 'Live fixes append without rereading the survey');
    await page.locator('#btn-map-frame').click();
    await page.waitForTimeout(300);
    await clickCoordinate(38.6045, 16.3045, 5);
    assert.deepEqual(await popup.locator('dt').allTextContents(), ['N. punti', 'Lunghezza', 'Errore GPS mediano']);
    const values = await popup.locator('dd').allTextContents();
    assert.equal(values[0], '3');
    assert.equal(values[2], '±4 m');
    const expectedLength = await page.evaluate(() => S.POINT_METRES(IpsoFormat.fmtDecimal(
      AbiesGeodesy.distanceMeters(38.604, 16.304, 38.605, 16.305) +
      AbiesGeodesy.distanceMeters(38.605, 16.305, 38.606, 16.306), 1)));
    assert.equal(values[1], expectedLength);
    await page.locator('.leaflet-popup-close-button').click();
    const before = await page.evaluate(() => testMaps.at(-1).getCenter());
    await page.evaluate(() => renderGpsStatus({tier: 'red', fix: null}));
    await page.locator('#trace-toggle').click();
    await page.evaluate(() => {
      pointFix(38.607, 16.307, 3, Date.now() + 4000);
      renderGpsStatus({tier: 'red', fix: null});
      pointFix(38.608, 16.308, 5, Date.now() + 5100);
    });
    await page.locator('#btn-map-back').click();
    await page.locator('#modal-confirm-end:not(.hidden)').waitFor();
    await page.locator('#end-cancel').click();
    assert.equal(await page.evaluate(() => State.pointRecorder.tracing), true, 'Cancel keeps the trace active');
    await page.locator('#trace-toggle').click();
    await page.waitForFunction(() => State.mapRecords.length === 6);
    assert.equal(await page.evaluate(() => Object.values(testMaps.at(-1)._layers)
      .filter(layer => layer.options?.className === 'ipso-point-trace').length), 1,
      'Single-fix segments across a GPS gap never become a connecting line');
    assert.deepEqual(await page.evaluate(() => testMaps.at(-1).getCenter()), before,
      'Committed fixes update the existing map without reframing it');
    if (process.env.ABIES_BROWSER_SCREENSHOT_DIR) {
      await page.screenshot({path: `${process.env.ABIES_BROWSER_SCREENSHOT_DIR}/ipso-points-${process.env.TEST_WIDTH}.png`});
    }
    const sessionId = await page.evaluate(() => State.session.id);
    await page.locator('#point-end').click();
    await page.locator('#end-pause').click();
    await page.locator('#screen-mode').waitFor();
    await page.locator('#btn-mode-points').click();
    await page.locator('#pre-continue-list button').first().click();
    await page.locator('#screen-map.point-recording').waitFor();
    assert.equal(await page.evaluate(() => State.session.id), sessionId);
    assert.equal(await page.evaluate(() => State.pointRecorder.tracing), false);
    assert.equal(await page.evaluate(() => State.lastFix), null);
    await page.waitForFunction(() => State.mapRecords.length === 6);
    assert.deepEqual(errors, []);
  } finally {await browser.close();}
})().catch(error => {console.error(error); process.exitCode = 1;});
