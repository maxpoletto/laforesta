import { copyGeodesicVendor } from '../../../../../test/js-static.mjs';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'abies-species-editor-'));
copyGeodesicVendor(root);
process.on('exit', () => fs.rmSync(root, { recursive: true, force: true }));
fs.mkdirSync(path.join(root, 'impostazioni/js'), { recursive: true });
fs.cpSync(path.join(here, '../../../../base/static/base/js'), path.join(root, 'base/js'), { recursive: true });
fs.copyFileSync(path.join(here, 'species-equations.js'), path.join(root, 'impostazioni/js/species-equations.js'));
const { collectSpeciesEquations, wireSpeciesEquations } = await import(pathToFileURL(path.join(root, 'impostazioni/js/species-equations.js')));
const values = { volume_mode: 'own', volume_b0: '-1,8381', volume_b1: '0,037836',
  volume_b2: '0,39934', volume_source: 'Tabacchi', volume_proxy_species_id: '17' };
const region = { dataset: { regionId: '2' }, querySelector(selector) {
  const key = selector.match(/data-field="([^"]+)"/)[1];
  return key === 'enabled' ? { checked: true } : { value: { a: '7,1234', b: '-4', n: '', r2: '' }[key] };
} };
const form = {
  querySelector(selector) { return { value: values[selector.match(/name="([^"]+)"/)[1]] }; },
  querySelectorAll() { return [region]; },
};
let data = collectSpeciesEquations(form);
assert.equal(data.volume_equation.b1, '0,037836'); // Preserve locale and precision.
assert.equal(data.height_equations[0].region_id, 2);
assert.equal(data.height_equations[0].a, '7,1234');
assert.equal(data.height_equations[0].enabled, true);
values.volume_mode = 'proxy';
data = collectSpeciesEquations(form);
assert.equal(data.volume_equation.proxy_species_id, '17');
assert.equal(data.volume_equation.mode, 'proxy');

const charts = [];
globalThis.window = {Chart: class {
  constructor(canvas, config) { Object.assign(this, {canvas, ...config, destroyed: 0}); charts.push(this); }
  destroy() { this.destroyed++; }
}};
function control(value = '') {
  return {value, listeners: {}, addEventListener(event, fn) { this.listeners[event] = fn; }};
}
const mode = control('none'), reference = control();
reference.selectedOptions = [];
const rows = ['7', '9'].map(id => {
  const enabled = {...control(), checked: true};
  const fields = {hidden: false, querySelectorAll: () => []};
  const canvas = {};
  return {dataset: {regionId: id}, enabled, fields, canvas,
    querySelector(selector) {
      if (selector === '[data-field="enabled"]') return enabled;
      if (selector === '[data-role="height-coefficients"]') return fields;
      if (selector === 'canvas') return canvas;
    }};
});
const plotForm = {
  querySelector(selector) {
    if (selector === 'input[name="equation_state"]') return {};
    if (selector === '[name="volume_mode"]') return mode;
    if (selector === '[name="volume_proxy_species_id"]') return reference;
    if (selector === '[data-role="volume-reference-coefficients"]') return {};
    if (selector === '#species-height-plots') return {textContent: JSON.stringify({
      speciesId: 4, species: 'Faggio', allSpeciesNames: ['Abete', 'Faggio'],
      regions: {7: [[10, 5], [20, 8]], 9: [[15, 9], [30, 12], [60, 15]]},
    })};
    return null;
  },
  querySelectorAll: selector => selector === '[data-region-id]' ? rows : [],
};
const dispose = wireSpeciesEquations(plotForm);
assert.equal(charts.length, 2, 'Each computed regional equation has its own chart');
for (const [index, chart] of charts.entries()) {
  assert.equal(chart.type, 'scatter');
  assert.equal(chart.options.scales.x.title.text, 'D (cm)');
  assert.equal(chart.options.scales.y.min, 0);
  assert.equal(chart.options.scales.y.title.text, 'h (m)');
  const [samples, line] = chart.data.datasets;
  assert.equal(samples.data.length, index === 0 ? 2 : 3);
  assert.equal(line.type, 'line', 'Even fits below Bosco’s usual five-tree threshold have a curve');
  assert.equal(line.fit.n, samples.data.length);
  assert.equal(samples.backgroundColor, charts[0].data.datasets[0].backgroundColor,
    'A species has the same palette color in both regions');
}
rows[0].enabled.checked = false;
rows[0].enabled.listeners.change();
assert.equal(rows[0].fields.hidden, true);
rows[0].enabled.checked = true;
rows[0].enabled.listeners.change();
assert.equal(rows[0].fields.hidden, false);
assert.equal(charts.length, 2, 'Toggling an equation reuses its chart');
assert.equal(typeof dispose, 'function');
dispose();
dispose();
assert.deepEqual(charts.map(chart => chart.destroyed), [1, 1], 'Dismissal and conflict replacement dispose each chart once');
console.log('Species editor: regional identity, proxy selection and coefficient precision passed');
