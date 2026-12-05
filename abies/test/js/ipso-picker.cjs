const assert = require('node:assert/strict');
const {chromium} = require(process.env.ABIES_PLAYWRIGHT_MODULE);

(async () => {
  const browser = await chromium.launch();
  try {
    const url = process.env.TEST_URL;
    const context = await browser.newContext({viewport: {width: Number(process.env.TEST_WIDTH), height: 844},
      serviceWorkers: 'block'});
    await context.route(/^https?:\/\//, route => new URL(route.request().url()).origin === url
      ? route.continue() : route.abort());
    const page = await context.newPage(), errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(url + '/ipso/#secret=test-install-token');
    await page.locator('#screen-mode').waitFor();
    await page.evaluate(() => {
      const region = State.reference.regions[0];
      State.reference.parcels = Array.from({length: 80}, (_, index) => ({
        region_id: region.id, parcel_id: index + 1001, compresa: region.name, particella: '' + (index + 1),
      }));
      State.parcelFeatures = State.reference.parcels.map((parcel, index) => {
        const x = 16 + index * .003;
        return {type: 'Feature', properties: {region_id: region.id, parcel_id: parcel.parcel_id,
          layer: region.name, name: region.name + '-' + parcel.particella},
        geometry: {type: 'Polygon', coordinates: [[[x, 38], [x + .001, 38], [x + .001, 38.001],
          [x, 38.001], [x, 38]]]}};
      });
      State.reference.sampling = {
        surveys: [{survey_id: 3, sample_grid_id: 7}],
        sample_areas: State.reference.parcels.map((parcel, index) => ({sample_area_id: index + 1001,
          sample_grid_id: 7, compresa: region.name, particella: parcel.particella, number: 1,
          lat: 38.0005, lon: 16.0005 + index * .003, r_m: 12})),
      };
      // Deterministic fixes exercise the real locator and UI subscription;
      // the OS receiver and heartbeat are covered by the GPS module tests.
      createGps = () => ({start() {}, stop() {}, snapshot() { return State.lastFix; }});
      window.pickerFix = number => renderGpsStatus({tier: 'green', age: 0,
        fix: {lat: 38.0005, lon: 16.0005 + (number - 1) * .003, acc: 2, t: Date.now()}});
    });
    const picker = page.locator('#in-particella-rec');
    for (const mode of ['martellate', 'free_survey', 'samples']) {
      await page.evaluate(async mode => {
        const region = State.reference.regions[0];
        State.session = await Store.startSession(State.db, {mode, compresa: region.name, region_id: region.id,
          operatore: 'Picker test', data: '2026-12-05', survey_id: 3,
          work_package_id: 'sampling_survey:3',
          harvest_item: {region_id: region.id, parcel_id: null}});
        enterRecording();
        for (let i = 0; i < 4; i++) pickerFix(1);
      }, mode);
      await page.locator('#screen-rec').waitFor();
      assert.equal(await picker.locator('option').count(), 81, mode + ': long parcel/sample-area list');
      await picker.focus();
      const pending = mode === 'samples' ? '1070' : '70';
      await picker.evaluate((select, value) => {
        select.value = value; // Native pickers may expose a pending highlight before change.
        window.pickerWrites = [];
        const descriptor = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value');
        Object.defineProperty(select, 'value', {configurable: true,
          get() { return descriptor.get.call(this); },
          set(value) { pickerWrites.push('value'); descriptor.set.call(this, value); },
        });
        window.pickerObserver?.disconnect();
        window.pickerObserver = new MutationObserver(rows => pickerWrites.push(...rows.map(row => row.type)));
        pickerObserver.observe(select, {subtree: true, childList: true, characterData: true, attributes: true});
      }, pending);
      await page.evaluate(() => { for (let i = 0; i < 40; i++) pickerFix(i < 4 ? 1 : 2); });
      assert.deepEqual(await page.evaluate(() => pickerWrites), [], mode + ': open picker remains untouched');
      assert.equal(await picker.inputValue(), pending, mode + ': the pending choice survives GPS updates');
      assert.equal(await page.evaluate(() => State.session.mode === 'samples' ? State.sampleAreaId : State.parcelName),
        mode === 'samples' ? 1002 : '2', mode + ': GPS still updates the recording context');
      await picker.dispatchEvent('change');
      assert.equal(await page.evaluate(() => State.override.getManual()), pending);
      await page.locator('#in-specie').focus();
      assert.equal(await picker.inputValue(), pending, mode + ': manual choice survives closing the picker');
      await picker.focus();
      await picker.evaluate(select => { select.value = '__auto__'; });
      await picker.dispatchEvent('change');
      await page.evaluate(() => { for (let i = 0; i < 4; i++) pickerFix(1); });
      await page.locator('#in-specie').focus();
      assert.equal(await picker.inputValue(), '__auto__');
      assert.equal(await picker.locator('option').first().textContent(), mode === 'samples' ? '1/1' : '1');
      assert.equal(await picker.evaluate(select => select.classList.contains('error')), false);
      await page.evaluate(() => { pickerObserver.takeRecords(); pickerWrites.length = 0; });
      await page.evaluate(() => { for (let i = 0; i < 40; i++) pickerFix(1); });
      assert.deepEqual(await page.evaluate(() => pickerWrites), [], mode + ': unchanged GPS makes no picker writes');
      await page.evaluate(() => pickerObserver.disconnect());
    }
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
