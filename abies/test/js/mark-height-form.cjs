const assert = require('node:assert/strict');
const {chromium} = require(process.env.ABIES_PLAYWRIGHT_MODULE);

(async () => {
  const browser = await chromium.launch();
  try {
    const url = process.env.TEST_URL;
    const context = await browser.newContext({viewport: {width: Number(process.env.TEST_WIDTH), height: 900}});
    await context.addCookies([{name: 'sessionid', value: process.env.TEST_SESSION, url}]);
    await context.route(/^https?:\/\//, route => new URL(route.request().url()).origin === url ? route.continue() : route.abort());
    const page = await context.newPage(), errors = [];
    page.on('pageerror', error => errors.push(error.stack));
    page.setDefaultTimeout(15000);
    await page.goto(`${url}/piano-di-taglio?p=${process.env.TEST_PLAN}&i=${process.env.TEST_ITEM}`);
    const table = page.locator('.tree-measurement-table');
    const form = page.locator('#pdt-mark-form');
    const height = form.locator('#tf-h-m');
    const diameter = form.locator('#tf-d-cm');
    const notice = form.locator('[data-role="height-equation-status"]');
    const open = async () => {
      await table.locator('.sortable-table-row').first().click();
      await form.waitFor();
      assert.equal(await form.locator('label[for="tf-d-cm"]').innerText(), 'Diam (cm)');
      assert.equal(await form.locator('label[for="tf-h-m"]').innerText(), 'Alt (m)');
      const state = await form.evaluate(form => ({
        height: form.querySelector('#tf-h-m').value,
        noticeHidden: form.querySelector('[data-role="height-equation-status"]').hidden,
        display: getComputedStyle(form.querySelector('[data-role="height-equation-status"]')).display,
      }));
      assert.equal(state.height, '32,00', `Opening must preserve captured height: ${JSON.stringify(state)}`);
      assert.equal(await form.locator('#tf-h-measured').inputValue(), '0');
      assert.equal(await notice.isVisible(), false);
    };
    await open();
    await diameter.fill('40');
    assert.equal(await height.inputValue(), '31,94', 'Editing diameter calculates a new estimate');
    assert.equal(await notice.isVisible(), false, 'An available equation hides the hint in actual CSS');
    await form.locator('#tf-species').selectOption(process.env.TEST_OTHER_SPECIES);
    assert.equal(await height.inputValue(), '');
    assert.equal(await notice.isVisible(), true, 'An unavailable estimate shows the hint');
    assert.ok((await notice.innerText()).endsWith('inserisci l’altezza a mano.'));
    const layout = await notice.evaluate(element => {
      const parent = element.closest('.tree-fustaia-fields');
      const box = element.getBoundingClientRect(), container = parent.getBoundingClientRect();
      const row = parent.querySelector('.form-row').getBoundingClientRect();
      const range = document.createRange();
      range.selectNodeContents(element);
      return {left: box.left, width: box.width, top: box.top, rowBottom: row.bottom,
        parentLeft: container.left, parentWidth: container.width,
        lines: range.getClientRects().length, overflow: element.scrollWidth > element.clientWidth};
    });
    assert.ok(layout.top >= layout.rowBottom, `The hint occupies its own row below the measurements: ${JSON.stringify(layout)}`);
    assert.ok(Math.abs(layout.left - layout.parentLeft) < .5 && Math.abs(layout.width - layout.parentWidth) < .5,
      `The hint spans the form width: ${JSON.stringify(layout)}`);
    assert.equal(layout.overflow, false, 'The hint fits without horizontal scrolling');
    if (Number(process.env.TEST_WIDTH) >= 768) assert.equal(layout.lines, 1, 'The desktop hint fits on one line');
    await form.locator('#tf-species').selectOption(process.env.TEST_FIR);
    assert.equal(await height.inputValue(), '31,94');
    assert.equal(await notice.isVisible(), false, 'Returning to an available equation hides the hint');
    await form.getByRole('button', {name: 'Annulla', exact: true}).click();
    await open();
    await form.locator('#tf-operator').fill('Corrected');
    await form.getByRole('button', {name: 'Salva', exact: true}).click();
    await form.waitFor({state: 'hidden'});
    await table.locator('.sortable-table-row').first().getByText('Corrected', {exact: true}).waitFor();
    await table.getByRole('button', {name: '+ Nuovo albero', exact: true}).click();
    await form.waitFor();
    await diameter.fill('30');
    assert.equal(await height.inputValue(), '31,94', 'New trees still receive automatic estimates');
    assert.equal(await notice.isVisible(), false);
    await form.getByRole('button', {name: 'Annulla', exact: true}).click();
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
})().catch(error => {console.error(error); process.exitCode = 1;});
