const assert = require('node:assert/strict');
const {chromium} = require(process.env.ABIES_PLAYWRIGHT_MODULE);

(async () => {
  const browser = await chromium.launch();
  try {
    const url = process.env.TEST_URL;
    const detailPath = `/api/bosco/roads/${process.env.TEST_ROAD}/detail/`;
    const detailURL = `**${detailPath}`;
    const detailResponse = response => response.url().endsWith(detailPath);
    const context = await browser.newContext({viewport: {width: Number(process.env.TEST_WIDTH), height: 900}});
    await context.addCookies([{name: 'sessionid', value: process.env.TEST_SESSION, url}]);
    await context.route(/^https?:\/\//, route => new URL(route.request().url()).origin === url ? route.continue() : route.abort());
    const page = await context.newPage(), errors = [];
    let detailRequests = 0;
    page.on('request', request => { if (request.url().endsWith(detailPath)) detailRequests++; });
    page.on('pageerror', error => { errors.push(error.stack); console.error(error.stack); });
    page.setDefaultTimeout(15000);
    await page.goto(`${url}/bosco?c=${process.env.TEST_REGION}&q=0`);
    const road = page.locator('.bosco-road');
    await road.waitFor().catch(async error => {
      await page.screenshot({path: `/tmp/abies-bosco-road-${process.env.TEST_WIDTH}.png`});
      console.error(await page.locator('#content').innerText());
      throw error;
    });
    // Work with a full map on mobile, independently of the sidebar's default state.
    if (Number(process.env.TEST_WIDTH) < 700) await page.locator('.mc-menu').click();
    const clickRoad = async fraction => {
      const point = await road.evaluate((node, fraction) => {
        const p = node.getPointAtLength(node.getTotalLength() * fraction);
        const screen = new DOMPoint(p.x, p.y).matrixTransform(node.getScreenCTM());
        return {x: screen.x, y: screen.y};
      }, fraction);
      await page.mouse.move(point.x, point.y);
      await page.locator('.leaflet-tooltip').filter({hasText: 'Strada del bosco'}).waitFor({state: 'visible'});
      await page.mouse.down();
      await page.mouse.up();
    };
    const initialResponse = page.waitForResponse(detailResponse);
    await clickRoad(.8); // This end is in a parcel hole: a leaked click would open the region.
    const modal = page.locator('.bosco-road-detail');
    await modal.locator('[data-target="profile"]').waitFor({state: 'visible'});
    const firstResponse = await initialResponse;
    assert.equal(firstResponse.status(), 200);
    assert.ok(firstResponse.headers().etag);
    assert.equal(await modal.locator('h2').textContent(), 'Strada del bosco');
    assert.match(await modal.locator('[data-field="length"]').textContent(), /^\d+ m$/);
    assert.equal(await page.locator('.bosco-detail-overlay').isVisible(), false, 'A road click does not also open its parcel');
    const chart = await modal.locator('canvas').evaluate(canvas => {
      const chart = Chart.getChart(canvas);
      return {points: chart.data.datasets[0].data, gaps: chart.data.datasets[0].spanGaps,
        width: canvas.getBoundingClientRect().width,
        tooltip: chart.options.plugins.tooltip.callbacks.label({parsed: {x: 550, y: 53}}),
        tick: chart.options.scales.y.ticks.callback(1000),
        colors: [0, 1, 2, 3, 4, 5].map(i => getComputedStyle(canvas.closest('.bosco-road-detail')).getPropertyValue(`--road-grade-${i}`).trim())};
    });
    assert.equal(chart.gaps, false);
    assert.ok(chart.points.some(point => point.y === null));
    assert.ok(chart.points.some(point => point.y < 0));
    assert.ok(chart.width > 200 && chart.width <= Number(process.env.TEST_WIDTH));
    assert.equal(new Set(chart.colors).size, 6);
    assert.match(chart.tooltip.join(' '), /\+\d+,\d%/, 'Uphill grades show an explicit localized sign');
    assert.equal(chart.tick, '1000,0', 'Axis labels follow the application locale without digit grouping');
    assert.equal(await modal.locator('[data-target="profile-note"] [data-field="source"]').count(), 1,
      'Fine-terrain attribution belongs in the note below the profile');
    assert.equal(await modal.locator('[data-target="altitude-source"]').isVisible(), false);
    const altitudeGap = await modal.evaluate(node => {
      const values = node.querySelector('[data-target="altitude"] dl').getBoundingClientRect();
      return node.querySelector('[data-field="partial"]').getBoundingClientRect().top - values.bottom;
    });
    assert.ok(altitudeGap >= 12, `Altitude values need bottom spacing: ${altitudeGap}`);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
    await page.screenshot({path: `/tmp/abies-bosco-road-detail-${process.env.TEST_WIDTH}.png`});
    await page.keyboard.press('Escape');
    await modal.waitFor({state: 'hidden'});
    assert.equal(await page.evaluate(() => Object.keys(Chart.instances).length), 0, 'Dismissal destroys the chart');
    // Repeat above a filled parcel in the ordinary characteristics view.
    if (Number(process.env.TEST_WIDTH) < 700) await page.locator('.mc-menu').click();
    await page.locator('[data-role="characteristic-select"]').selectOption('1');
    if (Number(process.env.TEST_WIDTH) < 700) await page.locator('.mc-menu').click();
    let resumeValidation;
    const delayValidation = route => new Promise(resolve => {
      resumeValidation = async () => { await route.continue(); resolve(); };
    });
    await page.route(detailURL, delayValidation);
    const validationResponse = page.waitForResponse(detailResponse);
    await clickRoad(.2);
    await modal.locator('[data-target="profile"]').waitFor({state: 'visible'});
    const cachedChartId = await modal.locator('canvas').evaluate(canvas => Chart.getChart(canvas).id);
    assert.equal(await page.locator('.bosco-detail-overlay').isVisible(), false);
    for (let i = 0; !resumeValidation && i < 30; i++) await new Promise(resolve => setTimeout(resolve, 50));
    assert.ok(resumeValidation, 'The cached profile renders while its conditional request is still pending');
    await resumeValidation();
    const validated = await validationResponse;
    assert.equal(validated.status(), 304);
    assert.equal(validated.request().headers()['if-none-match'], firstResponse.headers().etag);
    assert.equal(await modal.locator('canvas').evaluate(canvas => Chart.getChart(canvas).id), cachedChartId,
      'An unchanged profile does not redraw the chart');
    await page.unroute(detailURL, delayValidation);
    await page.keyboard.press('Escape');
    // Ruler clicks on the road must not open any detail modal or select the parcel beneath it.
    await page.locator('.mc-ruler').click();
    await clickRoad(.2);
    await clickRoad(.8);
    await page.locator('.mc-measure-label').waitFor();
    assert.equal(await page.locator('.mc-measure-label').count(), 1, 'Two road clicks create one measured segment');
    assert.equal(await page.locator('#modal-container').getAttribute('class'), '');
    assert.equal(await page.locator('.bosco-detail-overlay').isVisible(), false);
    await page.locator('.mc-ruler').click();
    for (const mode of ['3', '4']) {
      if (Number(process.env.TEST_WIDTH) < 700) await page.locator('.mc-menu').click();
      await page.locator(`input[name="bosco-mode"][value="${mode}"]`).check();
      if (Number(process.env.TEST_WIDTH) < 700) await page.locator('.mc-menu').click();
      await clickRoad(.5);
      await modal.locator('[data-target="profile"]').waitFor({state: 'visible'});
      await modal.getByRole('button', {name: 'Chiudi', exact: true}).click();
    }
    // An open modal keeps its snapshot; reopening revalidates against new terrain.
    const beforeRefresh = page.waitForResponse(detailResponse);
    await clickRoad(.5);
    await modal.locator('[data-target="profile"]').waitFor({state: 'visible'});
    await beforeRefresh;
    const zeroAxis = modal.getByRole('checkbox', {name: 'Asse verticale da zero', exact: true});
    const fineData = {
      name: 'Strada lunga', road_type: 'Pista', length_m: 7892,
      altitude: {min_m: 1000, max_m: 1789.2, resolution_m: 1, complete: true},
      profile: {points: [[0, 1000], [4000, 1400], [7892, 1789.2]],
        segments: [{start_m: 0, end_m: 7892, gradient_pct: 10}]},
    };
    let publishedData = fineData, publishedETag = '"fine-publication"';
    const publication = route => route.fulfill({json: publishedData, headers: {ETag: publishedETag}});
    await page.route(detailURL, publication);
    const refresh = () => page.evaluate(async () => (await import('/static/base/js/cache.js')).refreshVisible());
    const beforePoll = detailRequests;
    await refresh();
    assert.equal(detailRequests, beforePoll, 'An open road modal must not poll for updates');
    assert.equal(await modal.locator('h2').textContent(), 'Strada del bosco');
    const reopen = async () => {
      const response = page.waitForResponse(detailResponse);
      await modal.getByRole('button', {name: 'Chiudi', exact: true}).click();
      await clickRoad(.5);
      return await response;
    };
    await reopen();
    await modal.getByRole('heading', {name: 'Strada lunga', exact: true}).waitFor();
    const axisState = () => modal.locator('canvas').evaluate(canvas => {
      const chart = Chart.getChart(canvas);
      return {min: chart.scales.y.min, max: chart.scales.y.max,
        ticks: chart.scales.x.ticks.map(tick => tick.value)};
    });
    assert.equal(await zeroAxis.isChecked(), true);
    assert.equal((await axisState()).min, 0);
    assert.deepEqual((await axisState()).ticks, [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000]);
    await zeroAxis.uncheck();
    const zoomed = await axisState();
    assert.ok(zoomed.min > 0 && zoomed.min <= 1000 && zoomed.max >= 1789.2,
      `Zoomed axis follows the data: ${JSON.stringify(zoomed)}`);
    await zeroAxis.check();
    assert.equal((await axisState()).min, 0);
    publishedData = {...fineData, profile: null, altitude: {...fineData.altitude, resolution_m: 10}};
    publishedETag = '"coarse-publication"';
    await reopen();
    await modal.locator('[data-target="altitude-source"]').waitFor({state: 'visible'});
    assert.equal(await modal.locator('[data-target="profile"]').isVisible(), false);
    assert.equal(await modal.locator('[data-target="altitude-source"]').isVisible(), true);
    assert.equal(await modal.locator('[data-target="altitude-source"] [data-field="source"]').count(), 1);
    assert.equal(await page.evaluate(() => Object.keys(Chart.instances).length), 0);
    publishedData = fineData;
    publishedETag = '"fine-publication-restored"';
    await reopen();
    await modal.locator('[data-target="profile"]').waitFor({state: 'visible'});
    assert.equal(await modal.locator('[data-target="profile-note"] [data-field="source"]').count(), 1);
    await modal.getByRole('button', {name: 'Chiudi', exact: true}).click();
    const afterClose = detailRequests;
    await refresh();
    assert.equal(detailRequests, afterClose, 'Closed road profiles do not consume background requests');
    await page.unroute(detailURL, publication);
    const deleted = route => route.fulfill({status: 404, json: {}});
    await page.route(detailURL, deleted);
    await clickRoad(.5);
    await modal.locator('.form-error').waitFor();
    assert.equal(await modal.locator('[data-target="profile"]').isVisible(), false);
    assert.equal(await modal.locator('[data-target="altitude"]').isVisible(), false);
    assert.equal(await page.evaluate(id => import('/static/base/js/cache.js').then(cache => cache.get(`road_detail_${id}`)),
      process.env.TEST_ROAD), null, 'Deleted road details are evicted');
    await modal.getByRole('button', {name: 'Chiudi', exact: true}).click();
    await page.unroute(detailURL, deleted);
    await clickRoad(.5);
    await modal.locator('[data-target="profile"]').waitFor({state: 'visible'});
    await modal.getByRole('button', {name: 'Chiudi', exact: true}).click();
    // A late response cannot recreate a dismissed chart.
    let release;
    await page.route(detailURL, route => new Promise(resolve => {
      release = async () => { await route.fulfill({json: {name: 'Late', road_type: 'Pista', profile: null, altitude: null, length_m: 600}}); resolve(); };
    }));
    await clickRoad(.5);
    await modal.waitFor();
    await page.keyboard.press('Escape');
    for (let i = 0; !release && i < 30; i++) await new Promise(resolve => setTimeout(resolve, 50));
    assert.ok(release);
    await release();
    await page.waitForLoadState('networkidle');
    assert.equal(await page.locator('.bosco-road-detail').count(), 0);
    assert.equal(await page.evaluate(() => Object.keys(Chart.instances).length), 0);
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
