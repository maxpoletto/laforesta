// Run via test_cartography_browser.py, which provisions an isolated site.
const assert = require('node:assert/strict');
const {observeMaps, roadCount, clickPath} = require('./map-browser.cjs');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { chromium } = require(process.env.ABIES_PLAYWRIGHT_MODULE);

async function walk(browser) {
  const url = process.env.TEST_URL;
  const width = Number(process.env.TEST_WIDTH);
  const context = await browser.newContext({
    viewport: {width, height: 850},
    permissions: ['geolocation'], geolocation: { latitude: 38, longitude: 16, accuracy: 2 },
    serviceWorkers: 'block',
  });
  await context.addCookies([{ name: 'sessionid', value: process.env.TEST_SESSION, url }]);
  await context.route(/^https?:\/\//, route => new URL(route.request().url()).origin === url
    ? route.continue() : route.abort());
  await observeMaps(context);
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', e => {
    errors.push(e.message);
    console.error(e.stack);
  });
  page.on('response', response => {
    const path = new URL(response.url());
    if (path.origin === url && response.status() >= 400 && path.pathname.startsWith('/api/')) {
      console.error(response.status(), path.pathname);
    }
  });
  page.setDefaultTimeout(7000);
  const loc = selector => page.locator(selector);
  const action = name => loc(`#settings-cartografia [data-action="${name}"]`);
  const vertices = loc('.cartography-vertex');
  const trash = action('remove-vertex');
  async function removeFirstVertex() {
    await vertices.first().press('Enter');
    assert.equal(await trash.getAttribute('aria-label'), 'Rimuovi vertice');
    await trash.click();
  }
  const editor = url + '/impostazioni?scheda=cartografia';
  const modal = loc('#modal-container');
  const boscoHelp = loc('#bosco-map-host [data-action=open-help]');
  const boscoDialog = modal.locator('[role=dialog][aria-labelledby=bosco-help-title]');
  await page.goto(url + '/bosco');
  // Map controls attach once the workflow has created mapped geography.
  // The keyboard, layout and dismissal checks below use that rendered map.

  await page.goto(url + '/impostazioni');
  const footer = loc('#settings-generali footer');
  await footer.waitFor();
  await page.waitForFunction(() => {
    const content = document.querySelector('#content');
    const footer = content.querySelector('#settings-generali footer');
    const padding = parseFloat(getComputedStyle(content).paddingBottom);
    return footer && Math.abs(footer.getBoundingClientRect().bottom - (innerHeight - padding)) < 1;
  });
  const credits = footer.getByRole('link', {name: 'th studio', exact: true});
  assert.equal(await credits.getAttribute('href'), 'https://www.flaticon.com/authors/th-studio');
  assert.equal(await credits.textContent(), 'th studio');
  assert.match(await footer.textContent(), /Icone di th studio da Flaticon.com/);
  assert.match(await footer.textContent(), /INGV TINITALY 1.1/);
  assert.match(await footer.textContent(), /Contains modified Copernicus Sentinel data since 2015/);
  assert.equal(await footer.locator('a[href^="https://doi.org/10.1038/"]').getAttribute('href'),
    'https://doi.org/10.1038/s41597-026-06765-8');
  await page.getByRole('link', {name: 'Cartografia', exact: true}).click();
  await footer.waitFor({state: 'hidden'});
  async function checkNameField() {
    const field = modal.getByLabel('Nome', {exact: true});
    assert.equal(await field.getAttribute('type'), 'text');
    assert.ok(await field.evaluate(input => {
      const group = input.closest('.form-row > .form-group');
      return group && input.offsetWidth === group.clientWidth && parseFloat(getComputedStyle(input).paddingLeft) >= 8;
    }));
  }
  const sidebar = loc('#cartography-sidebar');
  const sidebarToggle = loc('#cartography-map [title="Mostra/nascondi pannello"]');
  const help = action('open-help');
  const helpDialog = modal.locator('[role=dialog][aria-labelledby=cartography-help-title]');
  await help.click();
  await helpDialog.waitFor();
  const helpIconMask = await help.evaluate(button => getComputedStyle(button, '::before').maskImage);
  assert.match(helpIconMask, /help\.webp/);
  const toolHints = helpDialog.getByRole('listitem');
  assert.equal(await toolHints.count(), 10);
  assert.equal(await toolHints.locator('[aria-hidden="true"]').count(), 10);
  assert.ok((await toolHints.allTextContents()).every(text => text.trim().length > 0));
  await page.waitForFunction(() => [...document.querySelectorAll('#modal-container .cartography-help-tools use')]
    .every(glyph => glyph.getBBox().width > 0));
  await helpDialog.getByRole('button', {name: 'Chiudi', exact: true}).click();
  await helpDialog.waitFor({state: 'hidden'});
  assert.ok(await help.evaluate(button => button === document.activeElement));
  assert.equal(await sidebar.locator('[data-action=save], [data-action=cancel], [data-action=finish]').count(), 0);
  assert.equal(await loc('#cartography-map [data-action=save] svg').count(), 1);
  assert.equal(await loc('#cartography-map [data-action=cancel] svg').count(), 1);
  const drawings = loc('#cartography-drawings li');
  const visibleDrawing = loc('#cartography-drawings [data-action=toggle-item]');
  const drawingSummary = loc('#cartography-drawings-label');
  assert.deepEqual(await sidebar.locator(':scope > *').evaluateAll(sections => sections.map(section =>
    [section.tagName, section.querySelector('label, summary, h2, [data-action=refresh-terrain]').textContent.trim()])),
    [['SECTION', 'Compresa'], ['SECTION', 'Particelle'], ['SECTION', 'Strade'], ['DETAILS', 'Disegni'],
      ['DIV', 'Aggiorna strati']]);
  assert.equal(await loc('#settings-cartografia a[href*="flaticon.com"]').count(), 0);
  await drawingSummary.click();
  assert.ok(await action('open-import').isHidden());
  assert.ok(await sidebar.getByText('Nessuna particella').isVisible());
  assert.ok(await sidebar.getByText('Nessuna strada').isVisible());
  await drawingSummary.click();
  const groupSwitches = sidebar.locator('.cartography-list-header [role=switch]:visible');
  assert.equal(await groupSwitches.count(), 0);
  const selected = loc('#cartography-region option:checked');
  async function saveRegion(name, description) {
    await modal.getByLabel('Nome', {exact: true}).fill(name);
    await modal.getByLabel('Descrizione').fill(description);
    await modal.getByRole('button', {name: 'Salva', exact: true}).click();
    await page.waitForFunction(label => document.querySelector('#cartography-region')?.selectedOptions[0]?.text === label, name);
  }

  assert.ok(await action('edit-region').isDisabled());
  assert.ok(await action('edit-region').evaluate(button => {
    const style = getComputedStyle(button);
    return style.opacity === '1' && style.boxShadow.includes('inset')
      && style.backgroundColor !== getComputedStyle(button.closest('aside')).backgroundColor;
  }));
  await action('new-region').click();
  await saveRegion('Temporanea', '');
  assert.ok(await action('line').isHidden());
  assert.ok(await action('polygon').isHidden());
  assert.ok(await action('join-link').isHidden());
  await action('new-drawing').waitFor();
  await action('edit-region').click();
  await modal.getByRole('button', {name: 'Elimina', exact: true}).click();
  await modal.getByRole('button', {name: 'Elimina', exact: true}).click();
  await page.waitForFunction(() => !document.querySelector('#cartography-region').options.length);
  assert.ok(await action('edit-region').isDisabled());
  await action('new-region').click();
  await saveRegion('Costa', 'Versante est');
  assert.match(await sidebarToggle.evaluate(button => getComputedStyle(button, '::before').maskImage),
    /menu\.webp/);
  await action('new-region').click();
  await saveRegion('Abetaia', '');
  assert.deepEqual(await loc('#cartography-region option').allTextContents(), ['Abetaia', 'Costa']);
  await loc('#cartography-region').selectOption({label: 'Costa'});
  await page.waitForURL(/&c=\d+/);
  await action('edit-region').click();
  assert.equal(await modal.getByLabel('Descrizione').inputValue(), 'Versante est');
  await saveRegion('Costa nord', 'Versante nord');
  await page.goto(url + '/impostazioni?scheda=dati-di-base');
  await page.getByRole('link', {name: 'Cartografia', exact: true}).click();
  await action('edit-region').click();
  assert.equal(await modal.getByLabel('Nome', {exact: true}).inputValue(), 'Costa nord');
  await saveRegion('Costa', 'Versante nord');
  await loc('#cartography-region').selectOption({label: 'Abetaia'});
  await action('edit-region').click();
  await modal.getByRole('button', {name: 'Elimina', exact: true}).click();
  await modal.getByRole('button', {name: 'Annulla'}).click();
  assert.equal(await selected.textContent(), 'Abetaia');
  await action('edit-region').click();
  await modal.getByRole('button', {name: 'Elimina', exact: true}).click();
  await modal.getByRole('button', {name: 'Elimina', exact: true}).click();
  await page.waitForFunction(() => document.querySelector('#cartography-region')?.options.length === 1);
  assert.equal(await selected.textContent(), 'Costa');
  await action('open-import').click();
  const [surveyCatalog] = await Promise.all([
    page.waitForResponse(r => r.url().endsWith('/surveys/')),
    modal.getByRole('button', {name: 'Da rilevamento', exact: true}).click(),
  ]);
  assert.ok(surveyCatalog.ok());
  assert.deepEqual((await surveyCatalog.json()).surveys, []);
  await modal.getByText('Nessun rilevamento con posizioni in questa compresa.').waitFor();
  assert.ok(await modal.locator('form[data-path=survey] [type=submit]').isDisabled());
  await modal.getByRole('button', {name: 'Annulla', exact: true}).click();
  assert.deepEqual(await sidebar.locator('.cartography-sidebar-actions').evaluateAll(rows => rows.map(row =>
    [...row.children].map(button => button.textContent.trim()))), [
    ['Proprietà', 'Nuova'], ['Proprietà', 'Confini'], ['Proprietà', 'Punti'],
    ['Nuovo', 'Importa…'], ['Modifica', 'Promuovi'],
    ['Dati dei terreni', 'Aggiorna strati'],
  ]);
  const sidebarSizes = await sidebar.locator('.cartography-sidebar-actions button').evaluateAll(buttons =>
    buttons.map(button => [button.offsetWidth, button.offsetHeight].join('×')));
  assert.equal(new Set(sidebarSizes).size, 1);
  const drawingList = loc('#cartography-drawings');
  assert.ok(await drawingList.evaluate(list =>
    (list.parentElement.querySelector('[data-action=new-drawing]').compareDocumentPosition(list)
      & Node.DOCUMENT_POSITION_FOLLOWING) && list.nextElementSibling.querySelector('[data-action=edit]')));
  assert.equal(await action('new-drawing').evaluate(button => getComputedStyle(button.parentElement).marginBottom), '6px');

  await page.goto(url + '/ipso/#secret=cartography-browser-test');
  await loc('#btn-mode-points').click();
  await loc('#in-operatore').fill('Ada');
  await loc('#in-compresa').selectOption({ label: 'Costa' });
  await loc('#in-point-name').fill('Traccia nord');
  await loc('#btn-start').click();
  await loc('#trace-toggle').click();
  // Wait for distinct GPS windows, just as the receiver reports fixes on a walk.
  for (const lat of [38.0001, 38.0002, 38.0003]) {
    await context.setGeolocation({ latitude: lat, longitude: 16, accuracy: 2 });
    await page.waitForTimeout(1150);
  }
  await loc('#point-add').click();
  await loc('#point-note').fill('Cancello');
  await loc('#point-save').click();
  async function record(latitudes, lon = 16) {
    for (const lat of latitudes) {
      await context.setGeolocation({latitude: lat, longitude: lon, accuracy: 2});
      await page.waitForTimeout(1150);
    }
  }
  await record([38.0005, 38.0006, 38.0007]);
  await loc('#trace-toggle').click();
  await loc('#trace-toggle').click();
  await record([38.0008, 38.0009], 16.0002);
  await loc('#btn-end').click();
  await loc('#end-confirm').click();
  await loc('#screen-done').waitFor();

  if (width >= 800) {
    await page.goto(url + '/importazione');
    assert.ok(await loc('[data-ipso-pending-dot]:not([hidden])').count());
    await loc('.ipso-inbox-page [title="Apri"]').click();
    await page.getByRole('button', {name: 'Importa in Cartografia'}).click();
  } else {
    await page.goto(editor);
    await action('open-import').click();
    await modal.getByRole('button', {name: 'Importa', exact: true}).click();
  }
  await drawings.first().waitFor({state: 'attached'});
  assert.equal(await loc('[data-ipso-pending-dot]:not([hidden])').count(), 0);
  await action('edit-region').click();
  await modal.getByLabel('Nome', {exact: true}).waitFor();
  assert.equal(await modal.getByRole('button', {name: 'Elimina', exact: true}).count(), 0);
  await modal.getByRole('button', {name: 'Annulla'}).click();
  assert.equal(await drawings.count(), 1);
  assert.ok(await action('promote').isDisabled());
  assert.match(await action('promote').getAttribute('title'), /Unisci i tratti/);
  const layout = await drawings.first().evaluate(row => {
    const list = row.parentElement;
    const header = list.closest('details').querySelector('[data-action=choose-matching]');
    const choice = row.querySelector('[data-action=toggle-item]');
    const alignment = () => header.getBoundingClientRect().left - choice.getBoundingClientRect().left;
    const shortAlignment = alignment();
    const before = list.clientHeight;
    const rowHeight = row.offsetHeight;
    for (let i = 0; i < 6; i++) list.append(row.cloneNode(true));
    const capped = list.clientHeight;
    const scrolls = list.scrollHeight > capped;
    const scrollbar = list.offsetWidth - list.clientWidth - 2;
    const longAlignment = alignment();
    while (list.lastElementChild !== row) list.lastElementChild.remove();
    return {before, rowHeight, capped, scrolls, scrollbar, shortAlignment, longAlignment};
  });
  assert.equal(layout.rowHeight, 40);
  assert.equal(layout.before, 40);
  assert.equal(layout.capped, 240);
  assert.ok(layout.scrolls);
  assert.ok(layout.scrollbar > 0);
  assert.equal(layout.shortAlignment, 0);
  assert.equal(layout.longAlignment, 0);
  assert.equal(await visibleDrawing.getAttribute('type'), 'checkbox');
  assert.ok(await visibleDrawing.isChecked());
  await visibleDrawing.click();
  assert.equal(await visibleDrawing.isChecked(), false);
  await sidebar.locator('[data-kind=drawing] [data-action=toggle-group]').click();
  assert.equal(await visibleDrawing.isChecked(), false);
  assert.ok(await visibleDrawing.isDisabled());
  await sidebar.locator('[data-kind=drawing] [data-action=toggle-group]').click();
  await visibleDrawing.click();
  assert.ok(await visibleDrawing.isChecked());
  await drawings.first().locator('[data-action=select-item]').click();
  await loc('#cartography-roads-label').click();
  assert.equal(await sidebar.locator('[data-action=select-item][aria-pressed=true]').count(), 0);
  assert.ok(await action('edit').isDisabled());
  await drawings.first().locator('[data-action=select-item]').click();
  await action('edit').click();
  await action('save').waitFor();
  const editParts = {count: () => page.evaluate(() => window.testEditor.preview.getLayers().filter(layer => layer.options.className === 'cartography-draft-part').length)};
  const selectEditPart = part => clickPath(page, {part});
  assert.equal(await loc('#cartography-parts').count(), 0);
  assert.equal(await editParts.count(), 4);
  if (width < 800) await sidebarToggle.click();
  await selectEditPart(3);
  assert.equal(await trash.getAttribute('title'), 'Elimina linea');
  await trash.click();
  assert.equal(await editParts.count(), 3);
  await action('undo').click();
  assert.equal(await editParts.count(), 4);
  await removeFirstVertex();
  await removeFirstVertex();
  await action('join-link').click();
  await loc('.cartography-endpoint[title="Punto 2"]').press('Enter');
  await loc('.cartography-endpoint[title="Linea 1: fine"]').press('Enter');
  assert.equal(await editParts.count(), 2);
  await action('undo').click();
  await selectEditPart(1);
  await removeFirstVertex();
  await selectEditPart(0);
  assert.ok(await action('promote').isDisabled());
  const joinWalk = async () => {
    await action('join-link').click();
    await loc('.cartography-endpoint[title="Linea 2: inizio"]').click();
    await loc('.cartography-endpoint[title="Linea 1: fine"]').click();
  };
  await joinWalk();
  await action('undo').click();
  if (width < 800) await sidebarToggle.click();
  assert.ok(await action('promote').isDisabled());
  if (width < 800) await sidebarToggle.click();
  await joinWalk();
  assert.equal(await action('promote').getAttribute('title'), '');
  const joinedVertexCount = await vertices.count();
  await vertices.first().press('Enter');
  assert.ok(await action('break-link').isDisabled());
  assert.ok(await action('remove-vertex').isEnabled());
  await vertices.nth(1).click();
  assert.ok(await action('remove-vertex').isEnabled());
  await action('break-link').click();
  assert.equal(await editParts.count(), 2);
  assert.equal(await vertices.count(), 1);
  assert.equal(await page.evaluate(() => new Set(window.testEditor.preview.getLayers().filter(layer => layer.options.className === 'cartography-draft-part').map(layer => layer.options.color)).size), 1, 'Both split parts remain the editing color');
  await page.getByRole('button', {name: 'Seleziona linea 2', exact: true}).last().click();
  assert.equal(await vertices.count(), joinedVertexCount - 2);
  if (width < 800) await sidebarToggle.click();
  assert.ok(await action('promote').isDisabled());
  assert.match(await action('promote').getAttribute('title'), /Unisci i tratti/);
  if (width < 800) await sidebarToggle.click();
  await action('undo').click();
  if (width < 800) await sidebarToggle.click();
  await page.getByRole('link', {name: 'Dati di base', exact: true}).click();
  await page.getByRole('link', {name: 'Cartografia', exact: true}).click();
  await action('save').waitFor();
  assert.equal(await editParts.count(), 1);
  if (width < 800) await sidebarToggle.click();
  const handle = loc('.cartography-vertex').first();
  const box = await handle.boundingBox();
  assert.ok(box);
  const x = box.x + box.width / 2, y = box.y + box.height / 2;
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x + 28, y + 12, { steps: 5 });
  await page.mouse.up();
  if (width < 800) await sidebarToggle.click();
  await action('promote').click();
  await modal.getByRole('button', {name: 'Annulla'}).click();
  assert.equal(await editParts.count(), 1);
  await action('promote').click();
  await checkNameField();
  await modal.locator('input[name=name]').fill('Strada nord');
  await modal.locator('select').selectOption({label: 'Pista di prova'});
  await Promise.all([
    page.waitForResponse(r => r.url().endsWith('/road/') && r.request().method() === 'POST' && r.ok()),
    modal.locator('button[type=submit]').click(),
  ]);
  assert.equal((await (await page.request.get(url + '/api/geo/roads.geojson')).json()).features.length, 1);
  await action('road-properties').click();
  assert.equal(await modal.locator('[data-action=delete]').count(), 0);
  await modal.getByLabel('Nome').fill('Via nord');
  await modal.getByRole('button', {name: 'Salva', exact: true}).click();
  await loc('#cartography-roads').getByRole('button', {name: 'Via nord', exact: true}).waitFor();
  await action('points').click();
  await action('save').waitFor();
  assert.ok(await action('reduce-vertices').isVisible());
  if (width < 800) await sidebarToggle.click();
  assert.ok(await action('join-link').isDisabled());
  // Insert handles can overlap the GPS vertices at the current zoom.
  await loc('.cartography-insert-vertex').first().dispatchEvent('click');
  const roadVertices = loc('.cartography-vertex');
  const insertedCount = await roadVertices.count();
  await loc('.cartography-insert-vertex').nth(2).dispatchEvent('click');
  await loc('.cartography-insert-vertex').last().dispatchEvent('click');
  assert.equal(await roadVertices.count(), insertedCount + 2);
  await action('undo').click();
  await action('undo').click();
  assert.equal(await roadVertices.count(), insertedCount);
  assert.ok(await action('remove-vertex').isEnabled());
  assert.equal(await action('remove-vertex').getAttribute('aria-label'), 'Elimina linea');
  await roadVertices.nth(1).press('Enter');
  assert.equal(await roadVertices.nth(1).getAttribute('aria-pressed'), 'true');
  assert.equal(await roadVertices.count(), insertedCount);
  await action('remove-vertex').click();
  assert.equal(await roadVertices.count(), insertedCount - 1);
  await action('undo').click();
  assert.equal(await roadVertices.count(), insertedCount);
  await roadVertices.nth(1).press('Enter');
  assert.ok(await action('line').isVisible());
  assert.ok(await action('polygon').isHidden());
  assert.ok(await action('reduce-vertices').isVisible());
  assert.ok(await action('break-link').isVisible());
  assert.ok(await action('break-link').isEnabled());
  await action('break-link').click();
  assert.equal(await editParts.count(), 2);
  await action('save').click();
  await modal.locator('.modal-error').waitFor();
  assert.match(await modal.locator('.modal-error').innerText(), /una sola linea/);
  await modal.getByRole('button', {name: 'Chiudi', exact: true}).click();
  assert.equal(await editParts.count(), 2, 'An invalid road save preserves both fragments');
  await action('undo').click();
  await action('reduce-vertices').click();
  await action('undo').click();
  assert.equal(await editParts.count(), 1);
  assert.ok(await action('save').isEnabled());
  if (width < 800) await sidebarToggle.click();
  await Promise.all([
    page.waitForResponse(r => r.url().endsWith('/road-points/') && r.ok()),
    action('save').click(),
  ]);
  await action('save').waitFor({state: 'hidden'});
  await page.goto(url + '/bosco');
  const filter = page.getByRole('checkbox', {name: 'Pista di prova'});
  await filter.waitFor();
  const boscoUrl = page.url();
  assert.equal(await boscoHelp.evaluate(button => getComputedStyle(button, '::before').maskImage), helpIconMask);
  const boscoHelpBox = await boscoHelp.boundingBox();
  const boscoMenuBox = await loc('#bosco-map-host .mc-menu').locator('..').boundingBox();
  assert.equal(boscoHelpBox.y - boscoMenuBox.y - boscoMenuBox.height, 10);
  await boscoHelp.press('Enter');
  await boscoDialog.waitFor();
  for (const index of ['NDVI', 'NDMI', 'EVI']) {
    assert.ok(await boscoDialog.getByText(index, {exact: true}).isVisible());
  }
  await page.keyboard.press('Escape');
  await boscoDialog.waitFor({state: 'hidden'});
  assert.ok(await boscoHelp.evaluate(button => button === document.activeElement));
  assert.equal(page.url(), boscoUrl);
  assert.ok(await filter.isChecked());
  assert.equal(await roadCount(page), 1);
  await filter.uncheck();
  assert.equal(await roadCount(page), 0);
  await page.reload();
  await filter.waitFor();
  assert.equal(await filter.isChecked(), false);
  assert.equal(await roadCount(page), 0);
  await filter.check();
  assert.equal(await roadCount(page), 1);

  await page.goto(editor);
  await action('open-import').click();
  await modal.locator('[data-action=restore]').click();
  await drawings.first().waitFor({state: 'attached'});
  await sidebar.locator('.cartography-list-menu > summary').click();
  await action('clear').click();
  await modal.locator('[data-action=confirm]').click();
  await page.waitForFunction(() => !document.querySelector('#cartography-drawings').children.length);
  assert.ok(await action('clear').isHidden());
  await action('open-import').click();
  await modal.locator('[data-action=restore]').click();
  await drawings.first().waitFor({state: 'attached'});
  await action('new-region').click();
  await saveRegion('Costa alta', '');
  await action('new-drawing').click();
  if (width < 800) await sidebarToggle.click();
  // At world zoom the viewport can include repeated copies of a longitude.
  for (let i = 0; i < 4; i++) await loc('#cartography-map .leaflet-control-zoom-in').click();
  const lineIcon = await action('line').boundingBox();
  const polygonIcon = await action('polygon').boundingBox();
  const helpIcon = await help.boundingBox();
  const menuControl = await sidebarToggle.locator('..').boundingBox();
  const pinControl = await loc('#cartography-map .mc-pin').locator('..').boundingBox();
  assert.equal(helpIcon.y - menuControl.y - menuControl.height,
    menuControl.y - pinControl.y - pinControl.height);
  assert.equal(lineIcon.y - helpIcon.y - helpIcon.height, helpIcon.y - menuControl.y - menuControl.height);
  assert.equal(lineIcon.x, polygonIcon.x);
  assert.ok(lineIcon.y + lineIcon.height <= polygonIcon.y);
  const map = loc('#cartography-map .leaflet-container');
  await action('line').click();
  await map.click({position: {x: 100, y: 295}});
  await help.click();
  await helpDialog.waitFor();
  await page.keyboard.press('Escape');
  await helpDialog.waitFor({state: 'hidden'});
  assert.ok(await help.evaluate(button => button === document.activeElement));
  await map.click({position: {x: 165, y: 295}});
  await action('finish').click();
  await checkNameField();
  await modal.getByLabel('Nome').fill('Segmento');
  await modal.locator('[type=submit]').click();
  await drawings.first().waitFor({state: 'attached'});
  if (width < 800) await sidebarToggle.click();
  await action('edit').click();
  await action('save').waitFor();
  if (width < 800) await sidebarToggle.click();
  await removeFirstVertex();
  assert.equal(await vertices.count(), 1);
  assert.ok(await action('join-link').isDisabled());
  if (width < 800) await sidebarToggle.click();
  assert.equal(await editParts.count(), 1);
  await action('save').click();
  await action('save').waitFor({state: 'hidden'});
  await action('edit').click();
  await action('save').waitFor();
  if (width < 800) await sidebarToggle.click();
  await removeFirstVertex();
  assert.equal(await vertices.count(), 0);
  await action('undo').click();
  assert.equal(await vertices.count(), 1);
  await removeFirstVertex();
  if (width < 800) await sidebarToggle.click();
  await action('save').click();
  assert.match(await modal.textContent(), /Segmento/);
  await modal.locator('[data-action=confirm]').click();
  await drawings.first().waitFor({state: 'detached'});
  assert.ok(await action('save').isHidden());

  await action('new-drawing').click();
  if (width < 800) await sidebarToggle.click();
  await action('polygon').click();
  assert.ok(await action('line').isHidden());
  assert.ok(await action('finish').isHidden());
  const startVertex = loc('.cartography-sketch-start button');
  await map.click({position: {x: 100, y: 295}});
  await map.click({position: {x: 165, y: 295}});
  assert.ok(await startVertex.isDisabled());
  assert.ok(await modal.isHidden());
  await map.click({position: {x: 145, y: 360}});
  await map.click({position: {x: 100, y: 340}});
  assert.ok(await modal.isHidden());
  await startVertex.press('Enter');
  await modal.getByLabel('Nome').waitFor();
  assert.ok(await startVertex.isHidden());
  await modal.getByRole('button', {name: 'Annulla', exact: true}).click();
  await startVertex.waitFor();
  await startVertex.press('Enter');
  await modal.getByLabel('Nome').fill('Confine');
  await modal.locator('[type=submit]').click();
  if (width < 800) await sidebarToggle.click();
  await action('edit').click();
  await action('save').waitFor();
  if (width < 800) await sidebarToggle.click();
  assert.equal(await trash.getAttribute('title'), 'Elimina poligono');
  await removeFirstVertex();
  assert.equal(await vertices.count(), 3);
  await vertices.first().press('Enter');
  assert.ok(await trash.isDisabled());
  assert.equal(await trash.getAttribute('aria-label'), 'Rimuovi vertice');
  await action('undo').click();
  assert.equal(await vertices.count(), 4);
  await map.click({position: {x: 60, y: 295}});
  assert.equal(await vertices.count(), 0);
  await clickPath(page, {part: 0, fraction: .17});
  await trash.click();
  assert.equal(await editParts.count(), 0);
  assert.ok(await trash.isDisabled());
  await action('save').click();
  assert.match(await modal.textContent(), /Confine/);
  await modal.getByRole('button', {name: 'Annulla', exact: true}).click();
  await action('undo').click();
  assert.equal(await editParts.count(), 1);
  await action('save').click();
  await action('save').waitFor({state: 'hidden'});
  if (width < 800) await sidebarToggle.click();
  await action('promote').click();
  assert.match(await modal.locator('[name=eclass_id] option:checked').textContent(), /A —/);
  assert.equal(await modal.getByLabel('Area catastale (ha)').inputValue(), '');
  await modal.getByLabel('Nome', {exact: true}).fill('2a');
  const [promoted] = await Promise.all([
    page.waitForResponse(r => r.url().endsWith('/parcel/') && r.request().method() === 'POST' && r.ok()),
    modal.locator('[type=submit]').click(),
  ]);
  const {parcel_id: parcelId} = await promoted.json();
  const selectedParcel = loc('#cartography-parcels [data-action=select-item][aria-pressed=true]');
  await selectedParcel.waitFor();
  assert.equal((await selectedParcel.textContent()).trim(), '2a');
  assert.equal(await drawings.count(), 0);
  assert.equal(await groupSwitches.count(), 1);
  await page.getByText('Aggiornamento in attesa.', {exact: true}).waitFor();
  assert.ok(await action('refresh-terrain').isDisabled());
  const terrainUrl = `/api/impostazioni/cartography/${await loc('#cartography-region').inputValue()}/terrain/`;
  const failure = 'Impossibile scaricare le immagini da Copernicus (HTTP 503).';
  const monitor = await sidebar.evaluateHandle(element => {
    const changed = [];
    const observer = new MutationObserver(records => changed.push(...records));
    observer.observe(element, {attributes: true, childList: true, subtree: true});
    return {observer, changed};
  });
  await page.route(url + terrainUrl, route => route.fulfill({json: {
    state: 'failed', available: true, message: failure,
  }}));
  await sidebar.getByText(failure, {exact: true}).waitFor();
  await page.unroute(url + terrainUrl);
  assert.ok(await action('refresh-terrain').isEnabled());
  assert.equal(await monitor.evaluate(({observer, changed}) => {
    observer.disconnect();
    return changed.filter(record => !record.target.closest('.cartography-terrain')).length;
  }), 0);
  const parcelTrash = loc('#cartography-parcels [data-action=remove-item]');
  assert.match(await parcelTrash.evaluate(button => getComputedStyle(button, '::before').maskImage),
    /trash\.webp/);
  await parcelTrash.click();
  assert.match(await modal.textContent(), /«2a»/);
  await modal.getByRole('button', {name: 'Annulla', exact: true}).click();

  await action('parcel-properties').click();
  assert.equal(await modal.locator('[data-action=delete]').count(), 0);
  await modal.getByLabel('Nome', {exact: true}).fill('2b');
  const rename = modal.locator('[name=confirm_rename]');
  assert.equal(await rename.getAttribute('required'), '');
  await rename.check();
  await modal.getByRole('button', {name: 'Salva', exact: true}).click();
  await loc('#cartography-parcels').getByRole('button', {name: '2b', exact: true}).waitFor();

  await action('new-drawing').click();
  if (width < 800) await sidebarToggle.click();
  await action('line').click();
  await map.click({position: {x: 100, y: 295}});
  await action('cancel').click();
  await modal.locator('[data-action=confirm]').click();
  if (width < 800) await sidebarToggle.click();
  assert.equal((await selectedParcel.textContent()).trim(), '2b');
  assert.ok(await action('polygon').isHidden());

  await action('boundaries').click();
  await action('save').waitFor();
  assert.ok(await action('reduce-vertices').isHidden());
  if (width < 800) await sidebarToggle.click();
  assert.ok(await action('line').isVisible());
  assert.ok(await action('join-link').isDisabled());
  const parcelVertices = loc('.cartography-vertex');
  await parcelVertices.first().press('Enter');
  assert.equal(await parcelVertices.first().getAttribute('aria-pressed'), 'true');
  await action('remove-vertex').click();
  assert.equal(await parcelVertices.count(), 3);
  await parcelVertices.first().click();
  assert.ok(await action('remove-vertex').isDisabled());
  await action('polygon').click();
  const size = await map.boundingBox();
  const corner = [size.width - 95, size.height - 105];
  for (const [dx, dy] of [[0, 0], [55, 0], [40, 42]]) {
    await map.click({position: {x: corner[0] + dx, y: corner[1] + dy}});
  }
  await startVertex.click();
  assert.ok(await modal.isHidden());
  if (width < 800) await sidebarToggle.click();
  await Promise.all([
    page.waitForResponse(r => r.url().endsWith('/parcel-boundaries/') && r.ok()),
    action('save').click(),
  ]);
  await action('save').waitFor({state: 'hidden'});

  const regionId = await loc('#cartography-region').inputValue();
  const headers = {'X-CSRFToken': await page.locator('body').getAttribute('data-csrf')};
  const outline = await (await page.request.get(url + '/api/geo/map.geojson')).json();
  assert.equal(outline.features.length, 2);
  assert.ok(outline.features.every(feature => feature.properties.name === 'Costa alta-2b'));
  // Removing the first vertex leaves a closed triangle.
  const editedRing = outline.features[0].geometry.coordinates[0];
  assert.equal(editedRing.length, 4);
  assert.deepEqual(editedRing[0], editedRing.at(-1));

  await action('boundaries').click();
  await action('save').waitFor();
  if (width < 800) await sidebarToggle.click();
  await parcelVertices.first().click();
  assert.ok(await action('remove-vertex').isDisabled());
  await action('break-link').click();
  assert.equal(await parcelVertices.count(), 2);
  assert.ok(await action('join-link').isDisabled());
  await removeFirstVertex();
  assert.equal(await parcelVertices.count(), 1);
  await removeFirstVertex();
  assert.equal(await parcelVertices.count(), 3);
  await action('undo').click();
  assert.equal(await parcelVertices.count(), 1);
  if (width < 800) await sidebarToggle.click();
  await action('save').click();
  assert.equal(await modal.locator('[data-field=message]').textContent(), 'Solo i poligoni verranno salvati. Continuare?');
  assert.ok(await modal.getByRole('button', {name: 'Annulla', exact: true}).isVisible());
  await Promise.all([
    page.waitForResponse(r => r.url().endsWith('/parcel-boundaries/') && r.ok()),
    modal.getByRole('button', {name: 'Salva', exact: true}).click(),
  ]);
  await action('save').waitFor({state: 'hidden'});
  const remaining = await (await page.request.get(url + '/api/geo/map.geojson')).json();
  assert.deepEqual(remaining.features, [outline.features[1]]);
  const [lon, lat] = remaining.features[0].geometry.coordinates[0][0];
  const tree = await page.request.post(url + '/api/bosco/pai/save/', {
    headers, data: {parcel_id: parcelId, species_id: Number(process.env.TEST_SPECIES),
      number: 1, d_cm: 42, h_m: 18.5, date: '2026-11-19', lat, lon, nonce: 'list-pai'},
  });
  assert.ok(tree.ok(), await tree.text());
  const observation = await page.request.post(url + '/api/bosco/observations/save/', {
    headers, form: {region_id: regionId, date: '2026-11-19', text: 'Verifica elenco',
      lat, lon, category_ids: process.env.TEST_CATEGORY, nonce: 'list-observation'},
  });
  assert.ok(observation.ok(), await observation.text());
  await page.goto(editor + `&c=${regionId}`);
  await parcelTrash.waitFor({state: 'attached'});
  assert.ok(await parcelTrash.isDisabled());
  assert.equal(await parcelTrash.getAttribute('title'), 'Questa particella è in uso');
  const icons = await parcelTrash.evaluate(trash => {
    const choice = trash.parentElement.querySelector('.cartography-choice-control');
    const aligned = [choice, trash].map(element => {
      const box = element.getBoundingClientRect();
      return {height: box.height, centerY: box.top + box.height / 2};
    });
    const {display, paddingTop, paddingBottom, alignItems} = getComputedStyle(trash);
    const {width, height} = getComputedStyle(trash, '::before');
    return {aligned, style: {display, paddingTop, paddingBottom, alignItems, width, height}};
  });
  assert.deepEqual(icons.aligned[0], icons.aligned[1]);
  assert.deepEqual(icons.style, {
    display: 'grid', paddingTop: '0px', paddingBottom: '0px', alignItems: 'center',
    width: '20px', height: '20px',
  });

  await action('open-import').click();
  await modal.getByRole('button', {name: 'Da rilevamento', exact: true}).click();
  await modal.locator('#cartography-surveys option').first().waitFor({state: 'attached'});
  assert.deepEqual(await modal.locator('#cartography-surveys option').allTextContents(),
    ['Alberi da preservare · Libero · 1 posizione']);
  assert.deepEqual(await modal.locator('form[data-path=survey] .form-actions button').allTextContents(),
    ['Annulla', 'Importa']);
  await Promise.all([
    page.waitForResponse(r => r.url().endsWith('/import-survey/') && r.ok()),
    modal.getByRole('button', {name: 'Importa', exact: true}).click(),
  ]);
  await drawings.getByRole('button', {name: 'Alberi da preservare', exact: true}).waitFor();

  await action('open-import').click();
  await modal.getByRole('button', {name: 'Da file', exact: true}).click();
  const file = modal.locator('input[type=file]');
  assert.deepEqual(await modal.locator('form[data-path=file] .form-actions button').allTextContents(),
    ['Annulla', 'Importa']);
  const track = [[16, 38], [16, 38.00006], [16, 38.00010], [16, 38.00016], [16, 38.00025]];
  const geojson = {name: 'Traccia.geojson', mimeType: 'application/geo+json',
    buffer: Buffer.from(JSON.stringify({type: 'LineString', coordinates: track}))};
  await file.setInputFiles(geojson);
  assert.ok(await modal.getByLabel('Codice EPSG', {exact: true}).isHidden());
  assert.equal(await modal.getByLabel('Nome', {exact: true}).inputValue(), 'Traccia.geojson');
  await file.setInputFiles([geojson, {
    name: 'Cammino.gpx', mimeType: 'application/gpx+xml',
    buffer: Buffer.from('<gpx><wpt lat="38" lon="16"/></gpx>'),
  }, {
    name: 'Confini.dxf', mimeType: 'application/dxf',
    buffer: Buffer.from('0\nSECTION\n2\nBLOCKS\n0\nBLOCK\n2\nSymbol\n'
      + '0\nLINE\n10\n0\n20\n0\n11\n1\n21\n1\n0\nENDBLK\n0\nENDSEC\n'
      + '0\nSECTION\n2\nENTITIES\n0\nPOINT\n10\n16\n20\n38\n'
      + '0\nTEXT\n1\nLabel\n0\nCIRCLE\n10\n16\n20\n38\n40\n1\n'
      + '0\nINSERT\n2\nSymbol\n0\nENDSEC\n0\nEOF\n'),
  }, {
    name: 'Bad.geojson', mimeType: 'application/geo+json', buffer: Buffer.from('{"type":"Unknown"}'),
  }]);
  assert.ok(await modal.getByLabel('Nome', {exact: true}).isHidden());
  await modal.getByLabel('Codice EPSG', {exact: true}).fill('4326');
  const imports = [];
  await page.route('**/import-file/', async route => {
    const {name, nonce, epsg} = route.request().postDataJSON();
    imports.push({name, nonce, epsg});
    if (imports.length > 1) return route.continue();
    assert.equal((await route.fetch()).status(), 200);
    await route.abort('failed');
  });
  await modal.getByRole('button', {name: 'Importa', exact: true}).click();
  const result = modal.getByRole('dialog', {name: 'Esito importazione', exact: true});
  await result.waitFor();
  assert.match(await result.locator('[data-field=summary]').textContent(), /2 di 4/);
  const outcomes = result.locator('.cartography-import-file-result');
  assert.equal(await outcomes.count(), 4);
  assert.match(await outcomes.filter({hasText: 'Traccia.geojson'}).textContent(), /Impossibile confermare/);
  assert.equal(await outcomes.filter({hasText: 'Bad.geojson'}).locator('.form-error').count(), 1);
  assert.deepEqual(await outcomes.filter({hasText: 'Confini.dxf'}).locator('li').allTextContents(),
    ['Testi ignorati: 1.', 'Cerchi ignorati: 1.', 'Blocchi ignorati: 1.']);
  assert.equal(await result.locator('button').count(), 1);
  assert.equal(await result.locator('input').count(), 0);
  const centered = await result.getByRole('button', {name: 'Chiudi', exact: true}).evaluate(button => {
    const b = button.getBoundingClientRect(), a = button.parentElement.getBoundingClientRect();
    return Math.abs((b.left + b.right) / 2 - (a.left + a.right) / 2) < 1;
  });
  assert.ok(centered);
  await modal.getByRole('button', {name: 'Chiudi', exact: true}).click();
  await modal.waitFor({state: 'hidden'});
  for (const name of ['Traccia.geojson', 'Cammino.gpx', 'Confini.dxf']) {
    assert.equal(await drawings.getByRole('button', {name, exact: true}).count(), 1);
  }
  assert.deepEqual(imports.map(({name}) => name), ['Traccia.geojson', 'Cammino.gpx', 'Confini.dxf', 'Bad.geojson']);
  assert.deepEqual(imports.map(({epsg}) => epsg), ['', '', '4326', '']);

  await action('open-import').click();
  await modal.getByRole('button', {name: 'Da file', exact: true}).click();
  await file.setInputFiles(['prj', 'shp'].map(extension => ({
    name: `Vertici.${extension === 'prj' ? 'PRJ' : extension}`,
    mimeType: 'application/octet-stream',
    buffer: readFileSync(join(__dirname, '../fixtures/shapefile', `scotland-point.${extension}`)),
  })));
  assert.ok(await modal.getByLabel('Codice EPSG', {exact: true}).isHidden());
  assert.equal(await modal.getByLabel('Nome', {exact: true}).inputValue(), 'Vertici.shp');
  await modal.getByRole('button', {name: 'Importa', exact: true}).click();
  await result.waitFor();
  assert.match(await result.locator('[data-field=summary]').textContent(), /1 di 1/);
  assert.equal(await result.locator('.form-error:visible').count(), 0);
  assert.match(await result.textContent(), /Vertici.shp.*Importato\./s);
  assert.notEqual(imports[0].nonce, imports[4].nonce, 'A new selection starts a fresh attempt');
  await page.keyboard.press('Escape');
  await modal.waitFor({state: 'hidden'});
  assert.equal(imports.length, 5, 'The .prj companion must not create another import');
  assert.equal(await drawings.getByRole('button', {name: 'Vertici.shp', exact: true}).count(), 1);

  await drawings.getByRole('button', {name: 'Traccia.geojson', exact: true}).click();
  await action('edit').click();
  await action('save').waitFor();
  if (width < 800) await sidebarToggle.click();
  const tools = await page.locator('.cartography-map-tools button:visible')
    .evaluateAll(buttons => buttons.map(button => button.dataset.action));
  assert.deepEqual(tools, ['line', 'polygon', 'reduce-vertices', 'join-link', 'break-link',
    'remove-vertex', 'undo', 'cancel', 'save']);
  const reduce = action('reduce-vertices');
  assert.match(await reduce.evaluate(button => getComputedStyle(button, '::before').maskImage), /reduce-vertices\.webp/);
  assert.match(await reduce.getAttribute('title'), /5 m/);
  await reduce.click();
  assert.equal(await vertices.count(), 4);
  assert.match(await reduce.getAttribute('title'), /10 m/);
  await reduce.click();
  assert.equal(await vertices.count(), 3);
  await action('undo').click();
  assert.equal(await vertices.count(), 4);
  await reduce.click();
  const [adjusted] = await Promise.all([
    page.waitForRequest(request => request.url().endsWith('/adjust/') && request.method() === 'POST'),
    action('save').click(),
  ]);
  assert.deepEqual(adjusted.postDataJSON().parts[0].coordinates, [track[0], track[2], track[4]]);
  await action('save').waitFor({state: 'hidden'});

  async function checkFilterList(target, hasSwatch = false) {
    const row = loc(`ul[data-target="${target}"] li.map-workspace-list-row`).first();
    const checkbox = row.getByRole('checkbox');
    await checkbox.waitFor();
    const style = await row.evaluate(li => {
      const label = li.querySelector('label');
      const text = label.querySelector('.map-workspace-list-label');
      const swatch = label.querySelector('.bosco-legend-dot');
      return {
        font: getComputedStyle(text).fontSize, weight: getComputedStyle(text).fontWeight,
        padding: parseFloat(getComputedStyle(label).paddingInlineStart),
        gap: parseFloat(getComputedStyle(label).columnGap),
        swatch: swatch?.getBoundingClientRect().width ?? 0,
      };
    });
    assert.equal(style.font, '16px');
    assert.equal(style.weight, '400');
    assert.ok(style.padding >= 6 && style.gap >= 6);
    if (hasSwatch) assert.equal(style.swatch, 12);
    await checkbox.uncheck();
    assert.ok(!await checkbox.isChecked());
  }
  await page.goto(url + `/bosco?c=${regionId}&m=3`);
  await checkFilterList('pai-parcels');
  await checkFilterList('pai-species', true);
  await page.goto(url + `/bosco?c=${regionId}&m=4`);
  await checkFilterList('observation-categories');
  const reliefURL = `/api/bosco/terrain/${regionId}/test/hillshade/10m/{z}/{x}/{y}.png`;
  await page.route(url + `/api/bosco/terrain/${regionId}/layers/`, route => route.fulfill({
    json: {revision: 'test', layers: [{key: '10m', nativeZoom: 14, bounds: [-180, -85, 180, 85],
      source: 'INGV', resolution: 10, attribution: 'CC BY 4.0', url: reliefURL,
      thumbnail: '/static/base/img/basemap-topo.png'}]},
  }));
  await page.route('**/test/hillshade/10m/**', route => route.fulfill({
    contentType: 'image/png',
    body: Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aB1sAAAAASUVORK5CYII=', 'base64'),
  }));
  await page.goto(url + `/bosco?c=${regionId}&mt=h10m`);
  await loc('.mc-basemap-item.mc-active[title*="10 m"]').waitFor();
  assert.equal(await loc('#bosco-characteristic-select option[value="11"]').count(), 0);
  await page.waitForFunction(() => [...document.querySelectorAll('.leaflet-tile')]
    .some(image => image.src.includes('/test/hillshade/10m/') && image.naturalWidth === 1));
  await page.goto(url + `/impostazioni?scheda=cartografia&c=${regionId}&mt=h10m`);
  await loc('.mc-basemap-item.mc-active[title*="10 m"]').waitFor();
  assert.deepEqual(errors, []);
}

(async () => {
  const browser = await chromium.launch({ignoreDefaultArgs: ['--hide-scrollbars']});
  try { await walk(browser); } finally { await browser.close(); }
})().catch(e => { console.error(e); process.exitCode = 1; });
