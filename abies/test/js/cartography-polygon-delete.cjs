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
    const page = await context.newPage(), errors = [];
    page.on('pageerror', error => errors.push(error.message));
    page.setDefaultTimeout(7000);
    await page.goto(`${url}/impostazioni?scheda=cartografia&c=${process.env.TEST_REGION}`);
    const action = name => page.locator(`#settings-cartografia [data-action="${name}"]`);
    const modal = page.locator('#modal-container.open');
    const vertices = page.locator('.cartography-vertex');
    const toggle = async () => { if (width < 800) await page.locator('#cartography-map .mc-menu').click(); };
    const parts = () => page.evaluate(() => window.testController.draft.parts);
    async function clickMap(lng, lat) {
      await page.waitForFunction(() => {
        const map = window.testEditor.map;
        return !map._animatingZoom && !map._panAnim?._inProgress && map.getSize().x === map.getContainer().clientWidth;
      });
      const p = await page.evaluate(([lng, lat]) => {
        const map = window.testEditor.map, point = map.latLngToContainerPoint([lat, lng]);
        const box = map.getContainer().getBoundingClientRect();
        return {x: box.left + point.x, y: box.top + point.y};
      }, [lng, lat]);
      await page.mouse.click(p.x, p.y);
    }
    async function editParcel() {
      await page.locator(`#cartography-parcels [data-id="${process.env.TEST_PARCEL}"] [data-action=select-item]`).click();
      await action('boundaries').click();
      await action('save').waitFor();
      await toggle();
    }
    async function save() {
      await action('save').click();
      await action('save').waitFor({state: 'hidden'});
    }
    await editParcel();
    const original = await parts();
    assert.equal(original.length, 2);
    assert.equal(original[0].coordinates.length, 2, 'The existing polygon includes a hole');
    await page.locator('.cartography-vertex.cartography-shared-vertex').first().press('Enter');
    await action('follow-boundary').click();
    assert.equal(await action('remove-vertex').isDisabled(), true, 'Following a boundary is not whole-part selection');
    await action('follow-boundary').click();
    await clickMap(16.0085, 38.0007);
    assert.equal(await vertices.count(), 3);
    await vertices.first().press('Enter');
    assert.equal(await action('remove-vertex').isDisabled(), true, 'Vertex deletion still protects triangle corners');
    await clickMap(16.0085, 38.0007);
    assert.equal(await action('remove-vertex').getAttribute('title'), 'Elimina poligono');
    assert.equal(await action('remove-vertex').isEnabled(), true);
    await action('remove-vertex').click();
    assert.deepEqual(await parts(), [original[0]]);
    await action('undo').click();
    assert.deepEqual(await parts(), original, 'Undo restores the polygon, hole and boundary workspace');
    await clickMap(16.0085, 38.0007);
    await action('remove-vertex').click();
    await save();
    await toggle();
    await editParcel();
    await action('remove-vertex').click();
    assert.deepEqual(await parts(), []);
    await action('save').click();
    await modal.locator('.modal-error').waitFor();
    assert.match(await modal.innerText(), /almeno un poligono/);
    await modal.getByRole('button', {name: 'Chiudi', exact: true}).click();
    assert.deepEqual(await parts(), [], 'A rejected save preserves the draft for correction');
    await action('undo').click();
    assert.deepEqual(await parts(), [original[0]]);
    await action('polygon').click();
    for (const [lng, lat] of [[16.0078, 38.0003], [16.0092, 38.0003], [16.0085, 38.0016]]) await clickMap(lng, lat);
    await page.locator('.cartography-sketch-start button').click();
    assert.equal((await parts()).length, 2);
    await action('remove-vertex').click();
    assert.deepEqual(await parts(), [original[0]]);
    await action('undo').click();
    assert.equal((await parts()).length, 2, 'Undo also restores an unsaved polygon');
    await action('remove-vertex').click();
    await save();
    await toggle();
    await page.locator(`#cartography-drawings [data-id="${process.env.TEST_DRAWING}"] [data-action=select-item]`).click();
    await action('edit').click();
    await action('save').waitFor();
    await toggle();
    const drawing = await parts();
    assert.equal(drawing[0].coordinates.length, 2);
    assert.equal(await action('remove-vertex').getAttribute('title'), 'Elimina poligono');
    await action('remove-vertex').click();
    assert.deepEqual(await parts(), [drawing[1]]);
    await action('undo').click();
    assert.deepEqual(await parts(), drawing);
    await action('remove-vertex').click();
    await save();
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
})().catch(error => {console.error(error); process.exitCode = 1;});
