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
    const page = await context.newPage();
    page.setDefaultTimeout(7000);
    const errors = [];
    page.on('console', message => { if (message.type() === 'error') console.error(message.text()); });
    page.on('pageerror', e => {errors.push(e.stack); console.error(e.stack);});
    const started = performance.now();
    await page.goto(`${url}/impostazioni?scheda=cartografia&c=${process.env.TEST_REGION}`);
    const rows = page.locator('#cartography-drawings li');
    await rows.last().waitFor().catch(async error => {
      console.error(await page.locator('#content').innerText(), await page.locator('#modal-container').innerText());
      throw error;
    });
    assert.equal(await rows.count(), 50);
    const loadedMs = performance.now() - started;
    const filter = page.locator('[data-map-filter=drawing]');
    const inputStyle = input => input.evaluate(element => {
      const style = getComputedStyle(element);
      return Object.fromEntries(['height', 'paddingTop', 'paddingBottom', 'paddingLeft', 'paddingRight',
        'borderTopWidth', 'borderTopStyle', 'borderTopColor', 'borderRadius', 'fontSize', 'fontFamily',
        'backgroundColor', 'boxSizing'].map(key => [key, style[key]]));
    });
    await page.locator('[data-action=new-region]').click();
    const modal = page.locator('#modal-container');
    const name = modal.getByLabel('Nome', {exact: true});
    await name.waitFor();
    await modal.getByRole('button', {name: 'Annulla', exact: true}).focus();
    assert.deepEqual(await inputStyle(filter), await inputStyle(name), 'Filters use the shared form input styles');
    await modal.getByRole('button', {name: 'Annulla', exact: true}).click();
    const filterStarted = performance.now();
    await filter.fill('TRACCIA 49');
    assert.equal(await page.locator('#cartography-drawings li:visible').count(), 1);
    assert.equal(await rows.last().isVisible(), true);
    const filteredMs = performance.now() - filterStarted;
    await filter.fill('absent');
    assert.equal(await page.locator('[data-no-match=drawing]').isVisible(), true);
    await page.locator('#cartography-drawings-label').click();
    if (width < 800) await page.locator('#cartography-map .mc-menu').click();
    await page.waitForFunction(() => {
      const map = window.testEditor.map;
      return !map._animatingZoom && !map._panAnim?._inProgress && map.getSize().x === map.getContainer().clientWidth;
    });
    const point = await page.evaluate(() => {
      const map = window.testEditor.map, p = map.latLngToContainerPoint([38.004, 16.009]);
      const box = map.getContainer().getBoundingClientRect();
      return {x: box.left + p.x, y: box.top + p.y};
    });
    await page.mouse.click(point.x, point.y);
    if (width < 800) await page.locator('#cartography-map .mc-menu').click();
    assert.equal(await filter.inputValue(), '');
    assert.equal(await rows.last().locator('[data-action=select-item]').getAttribute('aria-pressed'), 'true');
    assert.equal(await rows.last().evaluate(row => {
      const a = row.getBoundingClientRect(), b = row.parentElement.getBoundingClientRect();
      return a.top >= b.top && a.bottom <= b.bottom;
    }), true, 'Map selection reveals its row within the six-row scroll window');
    const group = page.locator('.cartography-list-header[data-kind=drawing] [data-action=toggle-group]');
    assert.equal(await group.getAttribute('role'), 'switch');
    assert.ok(await group.isChecked());
    assert.equal(await page.locator('#cartography-sidebar .cartography-eye').count(), 0);
    assert.equal(await page.locator('[data-action=choose-all], [data-action=choose-none]').count(), 0);
    const all = page.locator('[data-kind=drawing] [data-action=choose-matching]');
    const menu = page.locator('.cartography-list-menu');
    const summary = menu.locator('summary');
    const count = page.locator('[data-kind=drawing] [data-role=choice-count]');
    const label = page.locator('[data-kind=drawing] [data-role=choose-label]');
    const mixed = () => all.evaluate(input => input.indeterminate);
    const visibleCount = () => page.evaluate(() => window.testEditor.objects.getLayers().length);
    await filter.fill('Traccia 49');
    assert.equal(await label.textContent(), 'Tutti i risultati');
    assert.ok(await all.isChecked());
    await all.uncheck();
    assert.equal(await visibleCount(), 49, 'The header checkbox changes only matching drawings');
    assert.equal(await count.textContent(), '49 di 50 scelti');
    await all.check();
    assert.equal(await visibleCount(), 50);
    await filter.clear();
    assert.equal(await label.textContent(), 'Tutti');
    await all.uncheck();
    assert.equal(await visibleCount(), 0);
    for (const index of [1, 3, 17, 49]) await rows.nth(index).locator('[data-action=toggle-item]').click();
    assert.equal(await visibleCount(), 4);
    assert.equal(await count.textContent(), '4 di 50 scelti');
    assert.ok(await mixed());
    assert.equal(await rows.last().locator('[data-action=select-item]').getAttribute('aria-pressed'), 'true',
      'Visibility choices do not change the feature selected for editing');
    await filter.fill('Traccia 4');
    assert.ok(await mixed());
    await all.click();
    assert.equal(await visibleCount(), 13, 'A mixed checkbox includes all ten matching rows');
    assert.ok(await all.isChecked());
    assert.equal(await mixed(), false);
    await all.click();
    assert.equal(await visibleCount(), 3, 'Clearing matches preserves choices outside the filter');
    await filter.fill('absent');
    assert.ok(await all.isDisabled());
    assert.equal(await all.isChecked(), false);
    assert.equal(await mixed(), false);
    assert.equal(await count.textContent(), '3 di 50 scelti');
    await filter.clear();
    await rows.last().locator('[data-action=toggle-item]').check();
    await group.focus();
    await page.keyboard.press('Space');
    assert.equal(await visibleCount(), 0);
    assert.equal(await page.locator('#cartography-drawings [data-action=toggle-item]:checked').count(), 4);
    assert.equal(await rows.last().locator('[data-action=toggle-item]').isDisabled(), true);
    assert.ok(await all.isDisabled());
    assert.equal(await count.textContent(), '4 di 50 scelti');
    const restoredAt = performance.now();
    await page.keyboard.press('Space');
    assert.equal(await visibleCount(), 4, 'The labelled switch restores the four chosen drawings');
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    const restoredMs = performance.now() - restoredAt;
    await page.locator('[data-action=edit]').click();
    await page.locator('#cartography-map [data-action=save]').waitFor();
    assert.equal(await summary.getAttribute('aria-disabled'), 'true');
    await summary.press('Enter');
    assert.equal(await menu.getAttribute('open'), null, 'Bulk deletion is unavailable while editing');
    await rows.nth(17).locator('[data-action=toggle-item]').uncheck();
    assert.equal(await visibleCount(), 2, 'Individual reference choices remain available while editing');
    await rows.nth(17).locator('[data-action=toggle-item]').check();
    assert.equal(await visibleCount(), 3, 'The edited drawing is rendered separately from its references');
    assert.ok(await page.locator('[data-action=undo]').isDisabled(), 'Visibility changes do not enter geometry undo');
    await group.click();
    assert.equal(await visibleCount(), 0);
    assert.equal(await page.evaluate(() => window.testEditor.preview.getLayers().length), 1,
      'Hiding reference layers leaves the active editing preview visible');
    await page.locator('[data-action=cancel]').click();
    await modal.getByRole('button', {name: 'Abbandona modifiche', exact: true}).click();
    await page.locator('#cartography-map [data-action=save]').waitFor({state: 'hidden'});
    await filter.fill('Traccia 49');
    await summary.click();
    await page.keyboard.press('Escape');
    assert.equal(await menu.getAttribute('open'), null);
    assert.ok(await summary.evaluate(element => element === document.activeElement));
    await summary.click();
    await page.locator('[data-action=clear]').click();
    assert.match(await modal.locator('[data-field=message]').textContent(), /\(50\)/,
      'Deleting all drawings explicitly counts hidden and filtered-out drawings');
    await modal.getByRole('button', {name: 'Annulla', exact: true}).click();
    assert.equal(await rows.count(), 50);
    await summary.click();
    await page.locator('[data-action=clear]').click();
    await Promise.all([
      page.waitForResponse(response => response.url().endsWith('/clear/') && response.ok()),
      modal.getByRole('button', {name: 'Elimina', exact: true}).click(),
    ]);
    await rows.first().waitFor({state: 'detached'});
    assert.ok(await group.isHidden());
    assert.ok(await all.isHidden());
    assert.ok(await menu.isHidden());
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({viewport: width, drawings: 50, coordinates: 98001,
      load_ms: Math.round(loadedMs), filter_ms: Math.round(filteredMs), restore_four_ms: Math.round(restoredMs)}));
  } finally { await browser.close(); }
})().catch(error => {console.error(error); process.exitCode = 1;});
