import { copyGeodesicVendor } from '../../../../../test/js-static.mjs';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'abies-plan-source-'));
for (const app of ['base', 'bosco']) {
  fs.cpSync(path.resolve(here, `../../../../${app}/static/${app}/js`),
    path.join(tmp, app, 'js'), { recursive: true });
}
copyGeodesicVendor(tmp);
process.on('exit', () => fs.rmSync(tmp, { recursive: true, force: true }));
const { wirePlanSource, futureDataForPlan } = await import(pathToFileURL(path.join(tmp, 'bosco/js/bosco-plan-source.js')));
const select = {
  value: '', disabled: false, options: [], listeners: new Map(),
  replaceChildren() { this.options = []; },
  appendChild(option) { this.options.push(option); },
  addEventListener(event, fn) { this.listeners.set(event, fn); },
  removeEventListener(event) { this.listeners.delete(event); },
};
const message = { textContent: '' };
const host = { querySelector: selector => selector === 'select' ? select : message };
globalThis.document = {
  body: { dataset: { csrf: 'test-token' } },
  createElement() { return {}; },
};
const first = {selected_plan: {id: 1, name: 'First', year_start: 2026, year_end: 2040}, rows: [[1]], calendar: [{parcel_id: 1, years: [2026]}]};
const second = {selected_plan: {id: 2, name: 'Second', year_start: 2010, year_end: 2025}, rows: [[2]], calendar: [{parcel_id: 1, years: [2015]}]};
const data = {columns: ['id'], default_plan_id: 1, plans: [first, second]};
let selected = null;
globalThis.fetch = () => { throw Error('Viewing a plan must not write or fetch a shared selection'); };
const controller = wirePlanSource(host, {onSelect: id => { selected = id; }});
controller.update(data, null);
assert.equal(select.value, '1');
assert.equal(select.disabled, false);
assert.match(select.options[0].textContent, /First.*2026.*2040/);
select.value = '2';
select.listeners.get('change')();
assert.equal(selected, 2);
assert.equal(data.default_plan_id, 1, 'browsing retains the shared default');
controller.update(data, 2);
assert.equal(select.value, '2', 'the URL-selected historical plan remains selected');
const historic = futureDataForPlan(data, 2);
assert.deepEqual(historic.rows, [[2]]);
assert.equal(historic.selected_plan.id, 2);
assert.deepEqual(historic.calendar, second.calendar);
assert.deepEqual(historic.columns, data.columns);
const expectedDefault = {columns: data.columns, ...first};
assert.deepEqual(futureDataForPlan(data), expectedDefault, 'no URL choice selects the default');
assert.deepEqual(futureDataForPlan(data, 999), expectedDefault, 'a missing plan falls back to the default');
assert.deepEqual(futureDataForPlan({...data, default_plan_id: 2}), {columns: data.columns, ...second},
  'an updated default selects its plan without repeated top-level data');
assert.equal(futureDataForPlan(null), null, 'unloaded data retains the loading state');
const noDefault = {...data, default_plan_id: null};
const empty = {columns: data.columns, rows: [], selected_plan: null, calendar: []};
assert.deepEqual(futureDataForPlan(noDefault), empty, 'no default yields an explicit empty dataset');
assert.deepEqual(futureDataForPlan(noDefault, 2), historic, 'a historical plan can be viewed without a default');
controller.update(noDefault, 2);
assert.equal(select.value, '2');
controller.update({columns: data.columns, default_plan_id: null, plans: []}, null);
assert.equal(select.disabled, true);
assert.ok(message.textContent);
controller.destroy();
assert.equal(select.listeners.has('change'), false);
console.log('Bosco plan selector: local browsing, snapshots and defaults passed.');
