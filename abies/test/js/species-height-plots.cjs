const assert = require('node:assert/strict');
const {chromium} = require(process.env.ABIES_PLAYWRIGHT_MODULE);

(async () => {
  const browser = await chromium.launch();
  try {
    const url = process.env.TEST_URL, width = Number(process.env.TEST_WIDTH);
    const context = await browser.newContext({viewport: {width, height: 900}});
    await context.addCookies([{name: 'sessionid', value: process.env.TEST_SESSION, url}]);
    await context.route(/^https?:\/\//, route => new URL(route.request().url()).origin === url ? route.continue() : route.abort());
    const page = await context.newPage(), errors = [];
    page.on('pageerror', error => errors.push(error.message));
    page.setDefaultTimeout(7000);
    await page.goto(`${url}/impostazioni?scheda=dati-di-base`);
    const section = page.locator('[data-settings-section=species]');
    await section.locator('.collapsible-header').click();
    const edit = section.locator('tbody tr').filter({has: page.getByText(process.env.TEST_SPECIES_NAME, {exact: true})}).locator('.action-edit');
    const modal = page.locator('#modal-container');
    const counts = JSON.parse(process.env.TEST_COUNTS);
    const chartCount = () => page.evaluate(() => Object.keys(Chart.instances).length);
    async function checkPlots() {
      await modal.locator('[data-role=height-plot]').last().waitFor();
      assert.equal(await chartCount(), 2);
      const plots = await modal.locator('[data-role=height-plot]').evaluateAll(plots => plots.map(plot => {
        const canvas = plot.querySelector('canvas'), chart = Chart.getChart(canvas);
        const region = plot.closest('[data-region-id]');
        const coefficients = region.querySelector('.form-row').getBoundingClientRect();
        const box = canvas.getBoundingClientRect();
        return {region: region.dataset.regionId, width: box.width, height: box.height,
          samples: chart.data.datasets[0].data.length, fit: chart.data.datasets[1].fit.n,
          x: chart.options.scales.x.title.text, y: chart.options.scales.y.title.text,
          yMin: chart.options.scales.y.min, n: region.querySelector('[data-field=n]').value,
          r2: region.querySelector('[data-field=r2]').value,
          noCaption: !plot.querySelector('figcaption') && !canvas.hasAttribute('aria-describedby'),
          between: plot.getBoundingClientRect().top >= coefficients.bottom
            && plot.getBoundingClientRect().bottom <= plot.nextElementSibling.getBoundingClientRect().top,
          fitsForm: box.right <= modalRight(plot)};
        function modalRight(element) {return element.closest('form').getBoundingClientRect().right;}
      }));
      for (const plot of plots) {
        assert.equal(plot.samples, counts[plot.region]);
        assert.equal(plot.fit, counts[plot.region]);
        assert.equal(Number(plot.n), counts[plot.region]);
        assert.ok(plot.r2 && plot.noCaption, 'Fit statistics remain in the parameter inputs');
        assert.equal(plot.x, 'D (cm)');
        assert.equal(plot.y, 'h (m)');
        assert.equal(plot.yMin, 0);
        assert.ok(plot.width > 200 && plot.height > 150 && plot.between && plot.fitsForm);
      }
    }
    await edit.click();
    await checkPlots();
    const enabled = modal.locator('[data-region-id] [data-field=enabled]').first();
    await enabled.uncheck();
    assert.ok(await modal.locator('[data-role=height-plot]').first().isHidden());
    await enabled.check();
    await checkPlots();
    await page.keyboard.press('Escape');
    assert.equal(await chartCount(), 0, 'Escape releases Chart.js instances');
    await edit.click();
    await checkPlots();
    const csrf = await page.evaluate(() => document.body.dataset.csrf);
    const changed = await page.request.post(`${url}/api/impostazioni/species/type/save/`, {
      headers: {'X-CSRFToken': csrf}, data: {row_id: Number(process.env.TEST_SPECIES), version: 1,
        botanical_type: 'broadleaf', nonce: 'height-plot-conflict'},
    });
    assert.ok(changed.ok(), await changed.text());
    await Promise.all([
      page.waitForResponse(response => response.url().endsWith('/species/save/') && response.status() === 400),
      modal.getByRole('button', {name: 'Salva', exact: true}).click(),
    ]);
    await modal.locator('.form-error').waitFor();
    await checkPlots();
    await modal.getByRole('button', {name: 'Annulla', exact: true}).click();
    assert.equal(await chartCount(), 0, 'Conflict replacement and cancel release all charts');
    await edit.click();
    await checkPlots();
    await Promise.all([
      page.waitForResponse(response => response.url().endsWith('/species/save/') && response.ok()),
      modal.getByRole('button', {name: 'Salva', exact: true}).click(),
    ]);
    await modal.locator('form').waitFor({state: 'detached'});
    assert.equal(await chartCount(), 0, 'Saving releases all charts');
    assert.deepEqual(errors, []);
  } finally {await browser.close();}
})().catch(error => {console.error(error); process.exitCode = 1;});
