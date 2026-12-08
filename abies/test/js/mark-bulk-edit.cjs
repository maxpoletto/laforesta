const assert = require('node:assert/strict');
const {chromium} = require(process.env.ABIES_PLAYWRIGHT_MODULE);

(async () => {
  const browser = await chromium.launch();
  try {
    const url = process.env.TEST_URL;
    const context = await browser.newContext({viewport: {width: Number(process.env.TEST_WIDTH), height: 900}});
    await context.addCookies([{name: 'sessionid', value: process.env.TEST_SESSION, url}]);
    await context.route(/^https?:\/\//, route => new URL(route.request().url()).origin === url ? route.continue() : route.abort());
    const page = await context.newPage(), errors = [], requests = [];
    page.on('pageerror', error => errors.push(error.stack));
    page.on('request', request => {
      if (request.url().endsWith('/mark/bulk-edit/')) requests.push(request.postDataJSON());
    });
    page.setDefaultTimeout(15000);
    await page.goto(`${url}/piano-di-taglio?p=${process.env.TEST_PLAN}&i=${process.env.TEST_ITEM}`);
    const table = page.locator('.tree-measurement-table');
    const rows = table.locator('.sortable-table-row');
    const submit = table.locator('.table-delete-selected');
    const form = page.locator('.pdt-mark-bulk-edit');
    await table.locator('.table-edit-toggle').click();
    await rows.first().click();
    await table.locator('[data-action=next]').click();
    await rows.first().click();
    await submit.click();
    await form.waitFor();
    const labels = await form.locator('.form-group > label').evaluateAll(nodes => nodes.map(label => {
      const box = label.querySelector('input').getBoundingClientRect();
      const text = label.querySelector('span')?.getBoundingClientRect();
      return text ? {gap: text.left - box.right,
        offset: Math.abs((box.top + box.bottom - text.top - text.bottom) / 2)} : null;
    }));
    assert.ok(labels.length === 2 && labels.every(label => label && label.gap >= 8 && label.offset < .5),
      `Checkbox labels have spacing and matching centerlines: ${JSON.stringify(labels)}`);
    await form.getByRole('button', {name: 'Salva', exact: true}).click();
    await form.locator('.form-error').waitFor();
    assert.equal(requests.length, 0, 'An edit with no chosen fields cannot be submitted');
    await form.getByRole('button', {name: 'Annulla', exact: true}).click();
    assert.equal(await submit.textContent(), 'Modifica selezionati (2)', 'Cancel retains the reviewed selection');
    await submit.click();
    await form.getByRole('checkbox', {name: 'Gruppo', exact: true}).check();
    await form.getByRole('combobox', {name: 'Gruppo', exact: true}).selectOption('B');
    await form.getByRole('checkbox', {name: 'Operatore', exact: true}).check();
    await form.getByRole('textbox', {name: 'Operatore', exact: true}).fill('Corretto');
    await form.getByRole('button', {name: 'Salva', exact: true}).click();
    await form.waitFor({state: 'hidden'});
    assert.deepEqual(requests[0].changes, {group: 'B', operator: 'Corretto'});
    assert.equal(requests[0].rows.length, 2);
    assert.ok(requests[0].rows.every(row => Number.isInteger(row.version)));
    assert.equal(await rows.first().getByText('Corretto', {exact: true}).count(), 1, 'Patched rows stay on the same page');
    await table.locator('.table-edit-toggle').click();
    await rows.nth(0).click();
    await rows.nth(1).click();
    await submit.click();
    assert.equal(await form.getByRole('textbox', {name: 'Operatore', exact: true}).isDisabled(), true);
    await form.getByRole('checkbox', {name: 'Gruppo', exact: true}).check();
    await form.getByRole('combobox', {name: 'Gruppo', exact: true}).selectOption('');
    await form.getByRole('button', {name: 'Salva', exact: true}).click();
    await form.waitFor({state: 'hidden'});
    assert.deepEqual(requests[1].changes, {group: ''}, 'Clearing groups never changes the operator');
    // A concurrent edit patches the table, but the reviewed batch cannot be silently retried.
    await table.locator('.table-edit-toggle').click();
    await rows.first().click();
    await submit.click();
    await form.getByRole('checkbox', {name: 'Operatore', exact: true}).check();
    await form.getByRole('textbox', {name: 'Operatore', exact: true}).fill('Retry');
    const digest = await (await page.request.get(`${url}/api/piano-di-taglio/mark-trees/${process.env.TEST_ITEM}/`)).json();
    const record = digest.rows.find(row => row[digest.columns.indexOf('Numero')] === 26);
    record[digest.columns.indexOf('version')]++;
    await page.route(/\/mark\/bulk-edit\/$/, route => route.fulfill({status: 400, json: {
      status: 'conflict', message: 'Il record è stato modificato da un altro utente.',
      patches: [{data_id: `mark_trees_${process.env.TEST_ITEM}`, row_id: record[0], record}],
    }}));
    await form.getByRole('button', {name: 'Salva', exact: true}).click();
    await form.getByText('Chiudi e seleziona di nuovo gli alberi: uno o più dati sono cambiati.', {exact: true}).waitFor();
    await form.getByRole('button', {name: 'Salva', exact: true}).click();
    assert.equal(requests.length, 3, 'A stale selection requires explicit reselection');
    await form.getByRole('button', {name: 'Annulla', exact: true}).click();
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
