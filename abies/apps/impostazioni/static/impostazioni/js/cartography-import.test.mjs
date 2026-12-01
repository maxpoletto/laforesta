import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { Element, installDOM } from '../../../../../test/js-dom.mjs';

const body = installDOM();
const keyboard = new Set();
document.addEventListener = (kind, callback) => { if (kind === 'keydown') keyboard.add(callback); };
document.removeEventListener = (kind, callback) => { if (kind === 'keydown') keyboard.delete(callback); };
const container = new Element();
container.id = 'modal-container';
body.appendChild(container);
const here = path.dirname(fileURLToPath(import.meta.url));
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'abies-drawing-import-'));
process.on('exit', () => fs.rmSync(root, {recursive: true, force: true}));
fs.mkdirSync(path.join(root, 'impostazioni/js'), {recursive: true});
fs.mkdirSync(path.join(root, 'base/js'), {recursive: true});
fs.copyFileSync(path.join(here, 'cartography-import.js'), path.join(root, 'impostazioni/js/cartography-import.js'));
for (const name of ['strings.js', 'strings_it.js', 'modals.js', 'templates.js']) {
  fs.copyFileSync(path.join(here, '../../../../base/static/base/js', name), path.join(root, 'base/js', name));
}
fs.copyFileSync(path.join(here, '../../../../base/static/base/js/ui-widgets.js'), path.join(root, 'base/js/ui-widgets-real.js'));
fs.writeFileSync(path.join(root, 'base/js/ui-widgets.js'), `
  export {wireCancelButtons} from './ui-widgets-real.js';
  export function wireTabbedModal() {}
`);
const {wireDrawingImportTabs, fileImportEntries} = await import(pathToFileURL(path.join(root, 'impostazioni/js/cartography-import.js')));
const S = await import(pathToFileURL(path.join(root, 'base/js/strings.js')));
const modals = await import(pathToFileURL(path.join(root, 'base/js/modals.js')));

function field(parent, tag, name) {
  const node = new Element(tag);
  node.dataset.field = name;
  parent.appendChild(node);
  return node;
}
function template(id, create) {
  const node = new Element('template');
  node.id = id;
  node.content = new Element('#fragment');
  node.content.appendChild(create());
  body.appendChild(node);
}
template('tmpl-cartography-import-result', () => {
  const root = new Element();
  root.className = 'form-card cartography-import-result';
  root.setAttribute('role', 'dialog');
  root.appendChild(new Element('h2', 'Esito importazione'));
  field(root, 'p', 'summary');
  field(root, 'div', 'files');
  field(root, 'p', 'error').className = 'form-error';
  const actions = new Element();
  actions.className = 'form-actions';
  const close = new Element('button', S.DISMISS);
  close.dataset.action = 'cancel';
  actions.appendChild(close);
  root.appendChild(actions);
  return root;
});
template('tmpl-cartography-import-file-result', () => {
  const row = new Element('section');
  row.className = 'cartography-import-file-result';
  field(row, 'h3', 'name');
  field(row, 'p', 'status');
  field(row, 'ul', 'warnings');
  return row;
});

function fixture(saveFiles) {
  const file = {files: []}, name = {maxLength: 100}, epsg = {value: '7792'};
  const submit = {}, status = {}, nameRow = {}, crs = {}, missingPrj = {};
  const nodes = {
    '[data-role=file-name]': nameRow, '[data-role=file-crs]': crs,
    '[data-role=missing-prj]': missingPrj,
    '[type=submit]': submit, '[role=status]': status,
  };
  const form = {elements: {file, name, epsg}, querySelector: selector => nodes[selector.replaceAll('"', '')]};
  const survey = {elements: {survey_id: {}}, querySelector: () => ({})};
  const modal = {querySelector: selector => selector.replaceAll('"', '').includes('path=file') ? form : survey};
  const view = new Element();
  modals.show(view);
  const state = {current: true};
  wireDrawingImportTabs(modal, {current: () => state.current && container.contains(view), saveFiles,
    loadSurveys: async () => [], save() {}});
  return {form, file, submit, state, crs, missingPrj,
    select(names) { file.files = names.map(name => ({name})); file.onchange(); },
    save() { return form.onsubmit({preventDefault() {}}); },
  };
}
const result = () => container.querySelector('.cartography-import-result');
const rows = () => result().querySelector('[data-field="files"]').children;
const status = row => row.querySelector('[data-field="status"]');

let firstNonce;
const clean = fixture(async entries => { entries[0].drawingId = 1; firstNonce = entries[0].nonce; });
clean.select(['Track.gpx']);
await clean.save();
assert.ok(result(), 'Clean success also replaces the picker with an outcome modal');
assert.equal(result().querySelector('[data-field="summary"]').textContent, S.CARTOGRAPHY_IMPORT_FILE_PROGRESS(1, 1));
assert.equal(rows().length, 1);
assert.equal(status(rows()[0]).textContent, S.CARTOGRAPHY_IMPORT_FILE_OK);
assert.equal(status(rows()[0]).classList.contains('form-error'), false);
assert.equal(result().querySelectorAll('button').length, 1);
assert.equal(result().querySelector('button').textContent, S.DISMISS);
assert.equal(result().querySelector('button').focused, true, 'Focus the only available action');
await result().querySelector('button').dispatch();
assert.equal(container.classList.contains('open'), false, 'Use the shared dismiss behavior');

const reimport = fixture(async entries => {
  assert.equal(entries[0].drawingId, undefined, 'A fresh selection does not retain previous results');
  assert.notEqual(entries[0].nonce, firstNonce, 'Explicit reimport is a new attempt');
  entries[0].drawingId = 6;
});
reimport.select(['Track.gpx']);
await reimport.save();
assert.equal(rows()[0].querySelector('[data-field="name"]').textContent, 'Track.gpx');

let attempts = 0;
const warnedName = '<img src=x onerror=alert(1)>.dxf';
const mixed = fixture(async (entries, current, report) => {
  attempts++;
  entries[0].drawingId = 2;
  entries[0].warnings = ['Testi ignorati: 145.', 'Blocchi ignorati: 51.'];
  entries[1].error = 'Il file non contiene geometrie valide.';
  entries[2].drawingId = 3;
  report();
});
mixed.select([warnedName, 'Broken.dxf', 'Clean.geojson']);
await mixed.save();
assert.equal(result().querySelector('[data-field="summary"]').textContent, S.CARTOGRAPHY_IMPORT_FILE_PROGRESS(2, 3));
assert.equal(rows().length, 3);
assert.equal(rows()[0].querySelector('[data-field="name"]').textContent, warnedName);
assert.equal(rows()[0].querySelector('[data-field="name"]').children.length, 0, 'Filenames are plain text');
assert.equal(status(rows()[0]).textContent, S.CARTOGRAPHY_IMPORT_FILE_WARNED);
assert.match(rows()[0].querySelector('[data-field="warnings"]').textContent, /Testi ignorati: 145/);
assert.equal(status(rows()[1]).classList.contains('form-error'), true);
assert.match(status(rows()[1]).textContent, /geometrie valide/);
assert.equal(status(rows()[2]).textContent, S.CARTOGRAPHY_IMPORT_FILE_OK);
await mixed.save();
assert.equal(attempts, 1, 'The consumed form cannot submit the batch again');
for (const callback of [...keyboard]) callback({key: 'Escape'});
assert.equal(container.classList.contains('open'), false, 'Escape closes the result modal');

const failed = fixture(async entries => { entries[0].error = 'Formato non supportato.'; });
failed.select(['Bad.dxf']);
await failed.save();
assert.ok(result(), 'A single blocking error also replaces the form');
assert.equal(result().querySelector('[data-field="summary"]').textContent, S.CARTOGRAPHY_IMPORT_FILE_PROGRESS(0, 1));
assert.equal(status(rows()[0]).textContent, 'Formato non supportato.');
assert.equal(status(rows()[0]).classList.contains('form-error'), true);
assert.equal(result().querySelectorAll('input').length, 0);

const refreshFailure = fixture(async entries => {
  entries[0].drawingId = 4;
  entries[0].warnings = ['Cerchi ignorati: 1.'];
  throw new Error('Workspace refresh failed after import');
});
refreshFailure.select(['Saved.dxf']);
await refreshFailure.save();
assert.equal(status(rows()[0]).textContent, S.CARTOGRAPHY_IMPORT_FILE_WARNED);
assert.equal(result().querySelector('[data-field="error"]').textContent, S.CSV_IMPORT_REFRESH_FAILED);
assert.equal(result().querySelector('[data-field="error"]').hidden, false);
assert.match(rows()[0].textContent, /Cerchi ignorati: 1/);

const interrupted = fixture(async entries => { throw new Error('Attempt stopped before a response'); });
interrupted.select(['Pending.gpx']);
await interrupted.save();
assert.equal(status(rows()[0]).textContent, S.CARTOGRAPHY_IMPORT_FILE_NOT_ATTEMPTED);
assert.equal(result().querySelector('[data-field="error"]').hidden, false);

let release;
const delayed = fixture(async entries => {
  await new Promise(resolve => { release = resolve; });
  entries[0].drawingId = 5;
});
delayed.select(['Later.gpx']);
const pending = delayed.save();
modals.dismiss();
release();
await pending;
assert.equal(container.classList.contains('open'), false, 'A late response cannot reopen a dismissed import');

const blobs = ['parcel.v1.PRJ', 'Track.gpx', 'PARCEL.v1.SHP', 'parcel.v1.dbf', 'parcel.v1.shx',
  'parcel.v1.cpg', 'parcel.v1.qix', 'parcel.v1.qmd', 'Points.shp'].map(name => ({name}));
const grouped = fileImportEntries(blobs);
assert.deepEqual(grouped.map(entry => entry.blob.name), ['Track.gpx', 'PARCEL.v1.SHP', 'Points.shp']);
assert.equal(grouped[1].prj, blobs[0]);
assert.equal(grouped[1].format, 'shp');
assert.equal(grouped[2].prj, undefined);
assert.equal(grouped[1].error, undefined);
assert.equal(fileImportEntries([{name:'Only.prj'}])[0].error, S.CARTOGRAPHY_SHAPE_MISSING_SHP);
assert.equal(fileImportEntries([{name:'A.shp'}, {name:'a.prj'}, {name:'A.PRJ'}])[0].error,
  S.CARTOGRAPHY_SHAPE_DUPLICATE);
assert.equal(fileImportEntries([{name:'A.shp'}, {name:'A.SHP'}])[0].error, S.CARTOGRAPHY_SHAPE_DUPLICATE);
assert.equal(fileImportEntries([{name:'A.shp'}, {name:'A.shp.xml'}]).length, 1);
assert.deepEqual(fileImportEntries(['A.shp', 'A.prj', 'A.shp.shp', 'A.shp.prj'].map(name => ({name})))
  .map(entry => entry.blob.name), ['A.shp', 'A.shp.shp']);
const withPrj = fixture(async entries => { entries[0].drawingId = 7; });
withPrj.select(['Site.prj', 'Site.shp', 'Site.dbf']);
assert.equal(withPrj.file.disabled, false);
assert.equal(withPrj.form.elements.name.value, 'Site.shp');
assert.equal(withPrj.form.elements.epsg.required, false, 'A matching .prj removes manual EPSG entry');
assert.equal(withPrj.crs.hidden, true);
assert.equal(withPrj.missingPrj.hidden, true);
const withoutPrj = fixture(async () => {});
withoutPrj.select(['Site.shp']);
assert.equal(withoutPrj.form.elements.epsg.required, true);
assert.equal(withoutPrj.crs.hidden, false);
assert.equal(withoutPrj.missingPrj.hidden, false);
withoutPrj.select(['Site.shp', 'Other.prj']);
assert.equal(withoutPrj.missingPrj.hidden, false, 'A different prefix does not supply the projection');
withoutPrj.select(['Site.shp', 'SITE.PRJ', 'Site.dbf']);
assert.equal(withoutPrj.missingPrj.hidden, true, 'Selecting the companion clears the prompt');
assert.equal(withoutPrj.crs.hidden, true);
withoutPrj.select(['Site.shp', 'SITE.PRJ', 'Other.shp']);
assert.equal(withoutPrj.missingPrj.hidden, false, 'Every selected SHP needs its own projection');
assert.equal(withoutPrj.crs.hidden, false);
withoutPrj.select(['Track.dxf']);
assert.equal(withoutPrj.missingPrj.hidden, true, 'DXF requires EPSG without the SHP-specific prompt');
assert.equal(withoutPrj.crs.hidden, false);
withoutPrj.select(['Track.gpx']);
assert.equal(withoutPrj.missingPrj.hidden, true);
assert.equal(withoutPrj.crs.hidden, true);
withoutPrj.select(['Site.shp', 'SITE.SHP']);
assert.equal(withoutPrj.missingPrj.hidden, true, 'Ambiguous datasets are rejected without requesting EPSG');
assert.equal(withoutPrj.crs.hidden, true);
withoutPrj.select([]);
assert.equal(withoutPrj.missingPrj.hidden, true);
assert.equal(withoutPrj.crs.hidden, true);

console.log('Drawing import results and Shapefile companion grouping passed');
