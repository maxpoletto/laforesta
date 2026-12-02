import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath, pathToFileURL} from 'node:url';

const require = createRequire(import.meta.url);
const {sessionDendrometryValues, historyDendrometryValues, createDendrometrySummary} = require('./dendrometry.js');
const {S: strings} = require('./strings_it.js');
const here = path.dirname(fileURLToPath(import.meta.url));
const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'ipso-dendrometry-'));
fs.cpSync(path.resolve(here, '../../../../base/static/base/js'), temp, {recursive: true});
process.on('exit', () => fs.rmSync(temp, {recursive: true, force: true}));
const shared = await import(pathToFileURL(path.join(temp, 'dendrometry.js')));
const volume = await import(pathToFileURL(path.join(temp, 'volume.js')));
const labels = await import(pathToFileURL(path.join(temp, 'strings.js')));
const reference = {diameter_class_mode: 'centered', species_names: ['Abete', 'Faggio', 'Aarchived'],
  species: [{id: 1, common: 'Abete', volume_coefficients: [0, .05]},
    {id: 2, common: 'Faggio', volume_coefficients: [0, .04]}]};
const trees = [
  {species_id: 1, specie: 'Abete', d_cm: 20, h_m: 10},
  {species_id: 1, specie: 'Abete', d_cm: 22, h_m: 20},
  {species_id: 2, specie: 'Faggio', d_cm: 30, h_m: null},
];
const originalTrees = structuredClone(trees);
const evaluate = rows => sessionDendrometryValues(rows, reference, volume.storedVolumeFromCoefficientsM3);
assert.deepEqual(evaluate(trees).map(tree => tree.volume), [.2, .484, null]);
assert.equal(evaluate([{...trees[0], specie: 'Old name'}])[0].species, 'Abete');
assert.equal(evaluate([{...trees[0], species_id: 999}])[0].volume, null,
  'an unknown captured ID never remaps by name');
assert.equal(evaluate([{...trees[0], species_id: undefined}])[0].volume, .2,
  'legacy sessions can still resolve a species by name');
assert.equal(volume.storedVolumeFromCoefficientsM3(1, 1, [1.25, 0]), .0012, 'exact midpoints round to even');
assert.equal(volume.storedVolumeFromCoefficientsM3(1, 1, [1.75, 0]), .0018);
assert.equal(volume.storedVolumeFromCoefficientsM3(1, 1, [.15, 0]), .0001, 'binary values below a midpoint round down');
assert.equal(volume.storedVolumeFromCoefficientsM3(1, 1, [.35, 0]), .0003);
assert.deepEqual(trees, originalTrees, 'summary calculations do not modify local records');

class Element {
  constructor() { this.children = []; this.style = {}; this.hidden = false; this.textContent = ''; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
}
globalThis.S = strings;
globalThis.document = {documentElement: {lang: 'it'}, createElement: () => new Element(),
  createTextNode: text => ({textContent: text})};
const charts = [];
globalThis.window = {Chart: class {
  constructor(_canvas, config) { Object.assign(this, config); charts.push(this); }
  update() { this.updated = true; }
  destroy() { this.destroyed = true; }
}};
function fixture(loader = async () => [shared, volume, labels], options = {}) {
  const elements = new Map();
  const root = {querySelector(id) {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  }};
  return {summary: createDendrometrySummary(root, {...options, loadModules: loader}), get: id => root.querySelector('#' + id)};
}
const f = fixture();
await f.summary.render(trees, reference);
assert.equal(charts.length, 3);
assert.ok(charts.every(chart => chart.type === 'bar' && chart.options.scales.x.stacked && chart.options.scales.y.stacked));
assert.deepEqual(charts[0].data.labels, ['20', '25', '30']);
assert.deepEqual(charts[0].data.datasets.map(dataset => dataset.data), [[2, 0, 0], [0, 0, 1]]);
assert.deepEqual(charts[1].data.datasets.map(dataset => dataset.data), [[.684, 0, 0], [0, 0, 0]]);
assert.equal(charts[0].data.datasets[0].backgroundColor, shared.dendrometrySpeciesColor(1),
  'inactive species still participate in the Abies color universe');
assert.equal(f.get('data-volume-warning').textContent, strings.DATA_VOLUME_MISSING(1));
assert.equal(f.get('data-tree-count-info').children[0].textContent, labels.BOSCO_TOTAL_TREES('3'));
assert.equal(f.get('data-summary-status').hidden, true);
assert.equal(charts[2].data.datasets[0].data[0], .0694, 'basal area uses actual diameters');
await f.summary.render([{...trees[0], d_cm: 23}], {...reference, diameter_class_mode: 'shifted_up'});
assert.equal(charts.length, 3, 'refreshes update the existing charts');
assert.deepEqual(charts[0].data.labels, ['20']);
assert.ok(charts.every(chart => chart.updated));
await f.summary.render([], reference);
assert.ok(charts.every(chart => chart.destroyed));
assert.equal(f.get('data-summary-status').textContent, strings.DATA_EMPTY);
assert.equal(f.get('data-summary-charts').hidden, true);

const old = fixture();
await old.summary.render([trees[0]], {species: [{id: 1, common: 'Abete'}]});
assert.equal(old.get('data-volume-warning').hidden, false, 'old offline bundles keep counts and basal area');
old.summary.destroy();

let resolve;
const pending = fixture(() => new Promise(done => { resolve = done; }));
const before = charts.length;
const stale = pending.summary.render(trees, reference);
pending.summary.destroy();
resolve([shared, volume, labels]);
await stale;
assert.equal(charts.length, before, 'leaving the screen cancels delayed chart creation');

const overlap = fixture(() => new Promise(done => { resolve = done; }));
const older = overlap.summary.render(trees, reference);
const newer = overlap.summary.render([trees[0]], reference);
resolve([shared, volume, labels]);
await Promise.all([older, newer]);
assert.equal(charts.length, before + 3, 'overlapping renders create only the latest chart set');
assert.equal(charts.at(-3).data.datasets[0].data[0], 1, 'the newest tree list wins');
overlap.summary.destroy();

let attempts = 0;
const retry = fixture(async () => {
  if (++attempts === 1) throw Error('offline cache missing');
  return [shared, volume, labels];
});
await retry.summary.render(trees, reference);
assert.equal(retry.get('data-summary-status').textContent, strings.DATA_SUMMARY_ERROR);
await retry.summary.render(trees, reference);
assert.equal(retry.get('data-summary-status').hidden, true);
retry.summary.destroy();

const historicalTrees = [
  {species: 'Abete', species_id: 1, d_cm: 23, h_m: null, volume_m3: 1.2345},
  {species: 'Abete', species_id: 1, d_cm: 23, h_m: '20', volume_m3: 0},
  {species: 'Faggio', species_id: 2, d_cm: 30, h_m: '20', volume_m3: null},
];
assert.deepEqual(historyDendrometryValues(historicalTrees).map(tree => tree.volume), [1.2345, 0, null]);
assert.equal(historyDendrometryValues([{species: 'Abete', d_cm: 20}])[0].volume, null,
  'an older cached history row does not invent a volume');
const history = fixture(async () => [shared, {storedVolumeFromCoefficientsM3() {
  throw Error('history must never recompute stored volumes');
}}, labels], {history: true, prefix: 'history'});
await history.summary.render(historicalTrees, {...reference, diameter_class_mode: 'shifted_up'});
assert.equal(history.get('history-summary-status').hidden, true);
assert.deepEqual(charts.at(-3).data.labels, ['20', '25', '30']);
assert.deepEqual(charts.at(-2).data.datasets.map(dataset => dataset.data), [[1.2345, 0, 0], [0, 0, 0]]);
assert.equal(history.get('history-volume-warning').textContent, strings.HISTORY_VOLUME_MISSING(1));
history.summary.destroy();
console.log('Ipso dendrometry: volume identity, Abies chart parity, updates, empty/legacy data and lifecycle passed.');
