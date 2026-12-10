const assert = require('node:assert/strict');
const {chromium} = require(process.env.ABIES_PLAYWRIGHT_MODULE);

(async () => {
  const browser = await chromium.launch();
  try {
    const url = process.env.TEST_URL, width = Number(process.env.TEST_WIDTH);
    const context = await browser.newContext({viewport: {width, height: 900}});
    await context.addCookies([{name: 'sessionid', value: process.env.TEST_SESSION, url}]);
    await context.route(/^https?:\/\//, route => new URL(route.request().url()).origin === url
      ? route.continue() : route.abort());
    const page = await context.newPage(), errors = [];
    page.on('pageerror', error => { errors.push(error.message); console.error(error.stack); });
    page.setDefaultTimeout(7000);
    await page.goto(url + '/bosco');
    await page.locator('#bosco-map-host .leaflet-container').waitFor();
    await page.evaluate(async region => {
      const {CartographyMap} = await import('/static/impostazioni/js/cartography-map.js');
      const render = CartographyMap.prototype.render;
      // Retain the actual map only for coordinate conversion and inspection;
      // every interaction below goes through the browser's pointer/keyboard.
      CartographyMap.prototype.render = function (...args) {
        window.testEditor = this;
        return render.apply(this, args);
      };
      const {navigate} = await import('/static/base/js/router.js');
      navigate(`/impostazioni?scheda=cartografia&c=${region}`);
    }, process.env.TEST_REGION);
    const action = name => page.locator(`#settings-cartografia [data-action="${name}"]`);
    const sidebar = page.locator('#cartography-map [title="Mostra/nascondi pannello"]');
    const ruler = page.locator('#cartography-map .mc-ruler');
    const labels = page.locator('#cartography-map .mc-measure-label');
    const selected = page.locator('#cartography-sidebar [data-action=select-item][aria-pressed=true]');
    await page.locator('#cartography-drawings li').waitFor();
    const togglePanel = async () => { if (width < 800) await sidebar.click(); };
    await togglePanel();
    async function clickMap(lon, lat) {
      await page.waitForFunction(() => {
        const map = window.testEditor.map, box = map.getContainer();
        return map.getSize().x === box.clientWidth && !map._animatingZoom && !map._panAnim?._inProgress;
      });
      const position = await page.evaluate(([lon, lat]) => {
        const map = window.testEditor.map;
        const point = map.latLngToContainerPoint([lat, lon]);
        const box = map.getContainer().getBoundingClientRect();
        return {x: box.left + point.x, y: box.top + point.y};
      }, [lon, lat]);
      await page.mouse.click(position.x, position.y);
    }
    await ruler.click();
    assert.equal(await page.evaluate(() => {
      const map = window.testEditor.map;
      return +map.getPane('abies-measure').style.zIndex > +getComputedStyle(map.getPane('markerPane')).zIndex
        && map.getPane('abies-measure').style.pointerEvents === 'none';
    }), true, 'Measurement canvas and labels stay above markers without owning clicks');
    const points = [[16.007, 38.002], [16.002, 38.007], [16.007, 38.007],
      [16.009, 38.009], [16.002, 38.002], [16.002, 38.005], [16.005, 38.005]];
    for (const [i, point] of points.entries()) {
      await clickMap(...point);
      assert.equal(await selected.count(), 0, `measurement must not select feature ${i}`);
      assert.equal(await labels.count(), i, 'each click must reach the ruler exactly once');
    }
    await ruler.click();
    assert.equal(await labels.count(), 0);
    await clickMap(16.007, 38.002);
    assert.equal(await selected.count(), 1, 'selection resumes after measuring');
    await ruler.click();
    await clickMap(16.002, 38.007); // Accuracy marker of the selected walk.
    await clickMap(16.009, 38.009);
    assert.equal(await labels.count(), 1);
    await ruler.click();
    await togglePanel();
    await action('edit').click();
    await action('save').waitFor();
    await togglePanel();
    const geometry = () => page.evaluate(() => JSON.stringify(window.testEditor.activeLayer.toGeoJSON().geometry));
    const before = await geometry();
    const paths = () => page.evaluate(() => window.testEditor.preview.toGeoJSON());
    const beforePaths = await paths();
    const vertices = page.locator('.cartography-vertex');
    await clickMap(16.005, 38.005);
    assert.equal(await vertices.count(), 0, 'Background clears handles without discarding edited parts');
    assert.deepEqual(await paths(), beforePaths);
    await clickMap(16.007, 38.002);
    assert.equal(await vertices.count(), 2, 'A component click shows only that component\'s vertices');
    assert.equal(await page.evaluate(() => new Set(window.testEditor.preview.getLayers()
      .filter(layer => layer.options.className === 'cartography-draft-part')
      .map(layer => layer.options.color)).size), 1, 'Inactive components keep the editing color');
    await ruler.click();
    await clickMap(16.007, 38.007);
    await clickMap(16.002, 38.007);
    await vertices.first().click();
    await page.locator('.cartography-insert-vertex').first().click();
    await vertices.first().press('Enter');
    assert.equal(await labels.count(), 4);
    assert.equal(await geometry(), before, 'ruler must not change the active part or insert a vertex');
    assert.deepEqual(await paths(), beforePaths);
    assert.equal(await page.locator('.cartography-active-vertex').count(), 0);
    await ruler.click();
    await action('polygon').click();
    await clickMap(16.002, 38.003);
    await clickMap(16.003, 38.003);
    await clickMap(16.003, 38.004);
    const start = page.getByRole('button', {name: 'Chiudi il poligono', exact: true});
    await start.waitFor();
    await ruler.click();
    await start.click();
    await clickMap(16.0025, 38.003);
    assert.equal(await labels.count(), 1);
    assert.equal(await page.locator('#modal-container.open').count(), 0);
    await ruler.click();
    await start.click();
    await page.locator('.cartography-sketch-start').waitFor({state: 'hidden'});
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
