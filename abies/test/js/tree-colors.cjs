const assert = require('node:assert/strict');
const {chromium} = require(process.env.ABIES_PLAYWRIGHT_MODULE);
const {assertFlatMetricScale} = require('./map-browser.cjs');

(async () => {
  const browser = await chromium.launch();
  try {
    const url = process.env.TEST_URL;
    const context = await browser.newContext({viewport: {width: Number(process.env.TEST_WIDTH), height: 900}});
    await context.addCookies([{name: 'sessionid', value: process.env.TEST_SESSION, url}]);
    await context.route(/^https?:\/\//, route => new URL(route.request().url()).origin === url ? route.continue() : route.abort());
    await context.addInitScript(() => {
      window.testTreeMarkers = [];
      window.testMaps = [];
      Object.defineProperty(window, 'L', {configurable: true, set(library) {
        Object.defineProperty(window, 'L', {value: library, configurable: true, writable: true});
        queueMicrotask(() => {
          const circle = library.circleMarker;
          library.circleMarker = (...args) => {
            const marker = circle(...args); window.testTreeMarkers.push(marker); return marker;
          };
          library.Map.addInitHook(function() {window.testMaps.push(this);});
        });
      }});
    });
    const page = await context.newPage(), errors = [];
    page.on('pageerror', error => errors.push(error.stack));
    page.setDefaultTimeout(15000);
    const state = () => page.evaluate(() => {
      const root = document.querySelector('.tree-detail-map');
      const map = window.testMaps.find(item => item.getContainer() === root);
      return {markers: window.testTreeMarkers.filter(marker => marker._map === map && marker.options.abiesMarkerTone === null)
        .map(marker => ({id: marker._leaflet_id, lat: marker.getLatLng().lat, color: marker.options.fillColor})),
        center: map ? [map.getCenter().lat, map.getCenter().lng, map.getZoom()] : null};
    });
    const colors = table => table.locator('.sortable-table-row').evaluateAll(rows => rows.map(row => ({
      species: row.querySelector('[data-column="Specie"] .tree-color-text').textContent,
      speciesColor: row.querySelector('[data-column="Specie"] .tree-color-dot').style.getPropertyValue('--tree-color'),
      group: row.querySelector('[data-column="Gruppo"] .tree-color-text')?.textContent,
      groupColor: row.querySelector('[data-column="Gruppo"] .tree-color-dot')?.style.getPropertyValue('--tree-color'),
    })));
    await page.goto(`${url}/piano-di-taglio?p=${process.env.TEST_PLAN}&i=${process.env.TEST_ITEM}`);
    let table = page.locator('.tree-measurement-table');
    await table.locator('.tree-color-dot').first().waitFor();
    let map = page.locator('.tree-detail-map');
    await map.locator('.tree-map-color-caption').waitFor();
    await assertFlatMetricScale(map);
    const species = new Map((await colors(table)).map(row => [row.species, row.speciesColor]));
    assert.notEqual(species.get('Abete'), species.get('Faggio'));
    let current = await state();
    assert.equal(current.markers.length, 3, 'Trees without GPS remain in the table only');
    assert.deepEqual(current.markers.map(marker => marker.color), [species.get('Abete'), species.get('Faggio'), species.get('Abete')]);
    assert.equal(await map.locator('.tree-map-color-caption').innerText(), 'Colori per specie');
    const palette = map.getByRole('button', {name: 'Cambia colori degli alberi'});
    assert.equal(await palette.locator('img').evaluate(image => image.complete && image.naturalWidth > 0), true);
    const iconLayout = await palette.evaluate(button => {
      const control = button.getBoundingClientRect();
      const icon = button.querySelector('img').getBoundingClientRect();
      return {inside: icon.left >= control.left && icon.right <= control.right &&
        icon.top >= control.top && icon.bottom <= control.bottom,
        offsetX: Math.abs((icon.left + icon.right - control.left - control.right) / 2),
        offsetY: Math.abs((icon.top + icon.bottom - control.top - control.bottom) / 2)};
    });
    assert.equal(iconLayout.inside, true, 'Palette image fits its button');
    assert.ok(iconLayout.offsetX <= 1 && iconLayout.offsetY <= 1, 'Palette image is centered');
    const before = current;
    await palette.click();
    assert.equal(await map.locator('.tree-map-color-caption').innerText(), 'Colori per gruppo');
    assert.equal(await palette.getAttribute('aria-pressed'), 'true');
    current = await state();
    assert.deepEqual(current.center, before.center);
    assert.deepEqual(current.markers.map(marker => marker.id), before.markers.map(marker => marker.id));
    const groups = new Map((await colors(table)).map(row => [row.group, row.groupColor]));
    assert.deepEqual(current.markers.map(marker => marker.color), [groups.get('A'), groups.get('B'), groups.get('-')]);
    assert.equal(groups.get('-'), '#d6a800');
    const summary = page.locator('.pdt-mark-groups');
    await summary.waitFor();
    const groupRows = () => summary.locator('.sortable-table-row').evaluateAll(rows => rows.map(row =>
      [...row.querySelectorAll('.sortable-table-cell')].map(cell => cell.textContent)));
    const groupTotals = () => summary.locator('tfoot td').allTextContents();
    assert.deepEqual(await groupRows(), [['A', '1', '1,00'], ['B', '1', '1,00'],
      ['C', '1', '1,00'], ['Nessun gruppo', '1', '1,00']]);
    assert.deepEqual(await groupTotals(), ['Totale', '4', '4,00']);
    assert.equal(await summary.locator('.sortable-table-controls').count(), 0);
    assert.deepEqual(await summary.locator('.tree-color-dot').evaluateAll(dots =>
      dots.map(dot => dot.style.getPropertyValue('--tree-color'))),
      [groups.get('A'), groups.get('B'), groups.get('C'), groups.get('-')]);
    const summaryLayout = await summary.evaluate(root => {
      const box = root.getBoundingClientRect();
      const tree = root.previousElementSibling.getBoundingClientRect();
      return {width: box.width, aligned: Math.abs(box.left - tree.left) < 1,
        fits: root.scrollWidth <= root.clientWidth};
    });
    assert.ok(summaryLayout.width <= 450 && summaryLayout.aligned && summaryLayout.fits,
      'Group summary stays compact, aligned and fits phone widths');
    if (process.env.ABIES_BROWSER_SCREENSHOT_DIR && process.env.TEST_READER !== '1') {
      await summary.scrollIntoViewIfNeeded();
      await page.screenshot({path: `${process.env.ABIES_BROWSER_SCREENSHOT_DIR}/mark-groups-${process.env.TEST_WIDTH}.png`});
    }
    const layout = await map.evaluate(root => {
      const box = root.querySelector('.tree-map-color-caption').getBoundingClientRect();
      const credit = root.querySelector('.leaflet-control-attribution').getBoundingClientRect();
      const bounds = root.getBoundingClientRect();
      return {inside: box.left >= bounds.left && box.right <= bounds.right && box.bottom <= bounds.bottom + 1,
        overlap: box.left < credit.right && box.right > credit.left && box.top < credit.bottom && box.bottom > credit.top};
    });
    assert.equal(layout.inside, true, 'Caption fits the map');
    assert.equal(layout.overlap, false, 'Caption avoids map credits');
    await table.locator('.table-search').fill('Faggio');
    await page.waitForTimeout(650);
    assert.equal((await state()).markers.length, 1);
    assert.equal((await state()).markers[0].color, groups.get('B'), 'Filtering retains stable group colors');
    assert.deepEqual(await groupRows(), [['B', '1', '1,00'], ['C', '1', '1,00']]);
    assert.deepEqual(await groupTotals(), ['Totale', '2', '2,00']);
    await table.locator('.table-search').fill('no-matching-tree');
    await page.waitForTimeout(650);
    assert.equal(await summary.isVisible(), true, 'A filter with no matches retains the summary');
    assert.deepEqual(await groupTotals(), ['Totale', '0', '0,00']);
    await table.locator('.table-search').fill('');
    await page.waitForTimeout(650);
    if (process.env.TEST_READER !== '1') {
      await table.locator('.sortable-table-row').filter({has: page.locator('[data-column="Numero"]', {hasText: /^1$/})}).click();
      await table.locator('.sortable-table-row').filter({has: page.locator('[data-column="Numero"]', {hasText: /^2$/})}).click();
      await table.locator('.table-selection-edit').click();
      const form = page.locator('.tree-bulk-edit');
      await form.getByRole('checkbox', {name: 'Gruppo', exact: true}).check();
      await form.getByRole('combobox', {name: 'Gruppo', exact: true}).selectOption('D');
      await form.getByRole('button', {name: 'Salva', exact: true}).click();
      await form.waitFor({state: 'hidden'});
      const changed = (await colors(table)).find(row => row.group === 'D');
      assert.ok(changed);
      assert.equal((await state()).markers.find(marker => Math.abs(marker.lat - 38.602) < 1e-8).color, changed.groupColor);
      assert.equal(await map.locator('.tree-map-color-caption').innerText(), 'Colori per gruppo');
      assert.deepEqual((await groupRows()).find(row => row[0] === 'D'), ['D', '2', '2,00']);
      await table.locator('.table-select-all-checkbox').check();
      await table.locator('.table-selection-edit').click();
      await form.getByRole('checkbox', {name: 'Gruppo', exact: true}).check();
      await form.getByRole('combobox', {name: 'Gruppo', exact: true}).selectOption('A');
      await form.getByRole('button', {name: 'Salva', exact: true}).click();
      await form.waitFor({state: 'hidden'});
      assert.equal(await summary.isVisible(), false, 'One source category hides the summary');
      await table.locator('.sortable-table-row').filter({has: page.locator('[data-column="Numero"]', {hasText: /^1$/})}).click();
      await table.locator('.sortable-table-row').filter({has: page.locator('[data-column="Numero"]', {hasText: /^2$/})}).click();
      await table.locator('.table-selection-edit').click();
      await form.getByRole('checkbox', {name: 'Gruppo', exact: true}).check();
      await form.getByRole('combobox', {name: 'Gruppo', exact: true}).selectOption('');
      await form.getByRole('button', {name: 'Salva', exact: true}).click();
      await form.waitFor({state: 'hidden'});
      assert.equal(await summary.isVisible(), true, 'Unassigned plus one named group shows the summary');
      assert.deepEqual(await groupRows(), [['A', '2', '2,00'], ['Nessun gruppo', '2', '2,00']]);
    }
    await page.goto(`${url}/campionamenti?s=${process.env.TEST_FREE}`);
    table = page.locator('.tree-measurement-table');
    await table.locator('.tree-color-dot').first().waitFor();
    map = page.locator('.tree-detail-map');
    await map.locator('.tree-map-color-caption').waitFor();
    const sampleColors = await colors(table);
    await assertFlatMetricScale(map);
    for (const row of sampleColors) assert.equal(row.speciesColor, species.get(row.species));
    assert.deepEqual((await state()).markers.map(marker => marker.color), sampleColors.map(row => row.speciesColor));
    assert.equal(await map.locator('.tree-map-color-toggle').count(), 0, 'Surveys have no group coloring');
    await page.goto(`${url}/campionamenti?s=${process.env.TEST_STRUCTURED}`);
    table = page.locator('.tree-measurement-table');
    await table.locator('.tree-color-dot').first().waitFor();
    await page.locator('.rilevamenti-map').waitFor();
    await assertFlatMetricScale(page.locator('.rilevamenti-map'));
    assert.equal(await page.locator('.tree-detail-map').count(), 0, 'Structured surveys retain area maps');
    assert.equal(await page.locator('.tree-map-color-toggle').count(), 0);
    for (const row of await colors(table)) assert.equal(row.speciesColor, species.get(row.species));
    assert.deepEqual(errors, []);
  } finally {await browser.close();}
})().catch(error => {console.error(error); process.exitCode = 1;});
