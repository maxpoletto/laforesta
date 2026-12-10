import assert from 'node:assert/strict';
import {Element, installDOM} from '../../../../../test/js-dom.mjs';
import {stagePrintModules} from '../../../../../test/js-static.mjs';
import {pathToFileURL} from 'node:url';
const root = stagePrintModules('abies-road-layer-');
const {BoscoRoads} = await import(pathToFileURL(`${root}/bosco/js/bosco-roads.js`));

installDOM();
const append = Element.prototype.append;
Element.prototype.append = function(...nodes) {
  return append.call(this, ...nodes.map(node => typeof node === 'string' ? new Element('#text', node) : node));
};
globalThis.getComputedStyle = () => ({getPropertyValue: () => '#123456'});
let layer, selected, captured = false;
const clicks = [];
globalThis.L = {
  Polyline: class { _clickTolerance() { return 0; } },
  canvas: options => ({options}), featureGroup: () => ({addTo() {}, remove() {}}),
  geoJSON: (feature, options) => {
    layer = {options, on(type, fn) { this.click = fn; return this; },
      bindTooltip() { return this; }, addTo() { return this; }};
    options.onEachFeature(feature, layer);
    return layer;
  },
};
const panel = new Element(), controls = new Element();
controls.dataset.target = 'road-types';
panel.append(controls);
const feature = {id: 7, properties: {name: '<test>', road_type: 'Pista', road_type_id: 3, sort_order: 30}};
const roads = new BoscoRoads({fire: (type, event) => clicks.push([type, event]),
  getPane: () => null, createPane: () => ({style: {}})}, [feature], panel, () => {}, {
  onSelect: road => { selected = road; }, capturesClicks: () => captured,
});
assert.equal(layer.options.bubblingMouseEvents, false);
assert.ok(layer.options.style.abiesHitTolerance > 0, 'Roads share the wider Canvas hit target');
layer.click({latlng: {lat: 38, lng: 16}});
assert.equal(selected, feature);
assert.equal(clicks.length, 0, 'Opening road details cannot also select a parcel');
selected = null;
captured = true;
const event = {latlng: {lat: 38, lng: 16}};
layer.click(event);
assert.equal(selected, null, 'The ruler owns road clicks');
assert.deepEqual(clicks, [['click', event]], 'The geographic click reaches the ruler exactly once');
roads.apply([3]);
assert.equal(roads.groups.get(3).checkbox.checked, false);
console.log('Road layers: selection, ruler routing and type filters passed');
