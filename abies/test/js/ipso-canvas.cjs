const assert = require('node:assert/strict');
const {chromium} = require(process.env.ABIES_PLAYWRIGHT_MODULE);
const {observeMaps, assertFlatMetricScale} = require('./map-browser.cjs');

(async () => {
  const browser = await chromium.launch();
  try {
    const url = process.env.TEST_URL;
    const context = await browser.newContext({viewport: {width: Number(process.env.TEST_WIDTH), height: 844}, serviceWorkers: 'block'});
    await context.route(/^https?:\/\//, route => new URL(route.request().url()).origin === url ? route.continue() : route.abort());
    await observeMaps(context);
    const page = await context.newPage();
    await page.goto(url + '/ipso/#secret=test-install-token');
    await page.locator('#screen-mode').waitFor();
    await page.evaluate(async () => {
      const host = document.createElement('div');
      host.id = 'map-audit';
      Object.assign(host.style, {height: '400px', width: '100%'});
      document.body.append(host);
      window.parcelClicks = 0;
      const editor = createOrientationMap({elementId: host.id, featureName: f => f.properties.name,
        getActiveName: () => null, getManualName: () => null,
        formatFeatureLabel: f => f.properties.name, onFeatureClick: () => window.parcelClicks++,
        formatPaiLabel: () => 'PAI di prova'});
      await editor.ensure();
      editor.renderParcels([{type: 'Feature', properties: {name: 'Test'}, geometry: {type: 'Polygon',
        coordinates: [[[16, 38], [16.01, 38], [16.01, 38.01], [16, 38.01], [16, 38]]]}}]);
      editor.renderPai([{lat: 38.005, lon: 16.008}], true);
      window.testMaps.at(-1).setView([38.005, 16.005], 16, {animate: false});
    });
    await page.locator('#map-audit').scrollIntoViewIfNeeded();
    await assertFlatMetricScale(page.locator('#map-audit'));
    assert.equal(await page.locator('#map-audit canvas').count(), 1,
      'PAI markers share the geographic Canvas instead of covering parcel clicks with empty pixels');
    const point = await page.evaluate(() => {
      const map = window.testMaps.at(-1), p = map.latLngToContainerPoint([38.004, 16.004]);
      const bounds = map.getContainer().getBoundingClientRect();
      return {x: bounds.left + p.x, y: bounds.top + p.y};
    });
    await page.mouse.click(point.x, point.y);
    assert.equal(await page.evaluate(() => window.parcelClicks), 1);
    await page.locator('#map-audit .ipso-pai-toggle').click();
    await page.mouse.click(point.x, point.y);
    assert.equal(await page.evaluate(() => window.parcelClicks), 2);
  } finally { await browser.close(); }
})().catch(error => {console.error(error); process.exit(1);});
