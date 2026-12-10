const assert = require('node:assert/strict');
const {chromium} = require(process.env.ABIES_PLAYWRIGHT_MODULE);
const {observeMaps} = require('./map-browser.cjs');

(async () => {
  const browser = await chromium.launch();
  try {
    const url = process.env.TEST_URL, width = Number(process.env.TEST_WIDTH);
    const [first, second] = JSON.parse(process.env.TEST_ROADS);
    const context = await browser.newContext({viewport: {width, height: 900}});
    await context.addCookies([{name: 'sessionid', value: process.env.TEST_SESSION, url}]);
    await context.route(/^https?:\/\//, route => new URL(route.request().url()).origin === url ? route.continue() : route.abort());
    await observeMaps(context);
    const page = await context.newPage(), errors = [];
    page.on('pageerror', error => errors.push(error.message));
    page.setDefaultTimeout(7000);
    await page.goto(`${url}/impostazioni?scheda=cartografia&c=${process.env.TEST_REGION}`);
    const action = name => page.locator(`#settings-cartografia [data-action="${name}"]`);
    const row = (kind, id) => page.locator(`#cartography-${kind} [data-id="${id}"] [data-action=select-item]`);
    const toggle = () => page.locator('#cartography-map .mc-menu').click();
    const canvasView = async () => {
      await page.waitForFunction(() => {
        const map = window.testEditor.map;
        return map.getSize().x === map.getContainer().clientWidth && !map._animatingZoom && !map._panAnim?._inProgress;
      });
    };
    async function clickFeature(lat, lng, kind, id) {
      await canvasView();
      const position = await page.evaluate(([lat, lng]) => {
        const map = window.testEditor.map, point = map.latLngToContainerPoint([lat, lng]);
        const box = map.getContainer().getBoundingClientRect();
        return {x: box.left + point.x, y: box.top + point.y};
      }, [lat, lng]);
      await page.mouse.move(position.x, position.y);
      await page.waitForFunction(({x, y}) => getComputedStyle(document.elementFromPoint(x, y)).cursor === 'pointer', position);
      await page.mouse.click(position.x, position.y);
      assert.equal(await row(kind, id).getAttribute('aria-pressed'), 'true', `${kind} must be selectable after leaving edit mode`);
    }
    async function edit(kind, id, operation) {
      try { await row(kind, id).click(); }
      catch (error) {
        console.error(JSON.stringify({url: page.url(), html: await page.locator('#content').innerText(),
          workspace: await (await page.request.get(`${url}/api/impostazioni/cartography/${process.env.TEST_REGION}/`)).json()}));
        throw error;
      }
      await action(kind === 'roads' ? 'points' : 'edit').click();
      await action('save').waitFor();
      if (width < 800) await toggle();
      const handle = page.locator('.cartography-vertex').first();
      const box = await handle.boundingBox();
      await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
      await page.mouse.down();
      await page.mouse.move(box.x + box.width / 2 + 10, box.y + box.height / 2 + 8, {steps: 5});
      await page.mouse.up();
      await action(operation).click();
      if (operation === 'cancel') await page.locator('#modal-container [data-action=confirm]').click();
      await action('save').waitFor({state: 'hidden'});
    }
    await edit('roads', first, 'save');
    await clickFeature(38.008, 16.004, 'roads', second);
    await clickFeature(38.006, 16.003, 'parcels', process.env.TEST_PARCEL);
    await clickFeature(38.005, 16.009, 'drawings', process.env.TEST_DRAWING);
    if (width < 800) await toggle();
    await edit('roads', second, 'cancel');
    await clickFeature(38.006, 16.003, 'parcels', process.env.TEST_PARCEL);
    await clickFeature(38.005, 16.009, 'drawings', process.env.TEST_DRAWING);
    if (width < 800) await toggle();
    await edit('drawings', process.env.TEST_DRAWING, 'cancel');
    await clickFeature(38.008, 16.004, 'roads', second);
    await clickFeature(38.006, 16.003, 'parcels', process.env.TEST_PARCEL);
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
})().catch(error => {console.error(error); process.exitCode = 1;});
