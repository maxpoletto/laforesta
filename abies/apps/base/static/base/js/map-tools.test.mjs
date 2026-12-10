/**
 * Unit tests for map-tools.js's pure `formatDistance` helper.
 *
 * Run with: node apps/base/static/base/js/map-tools.test.mjs (part of `make
 * test-js`).  With no document language, format.js defaults to the
 * Italian locale — these assertions therefore also prove the distance is
 * formatted locale-aware (comma decimal), NOT via `.toFixed()` (dot).
 */
import { attachMeasure, formatDistance } from './map-tools.js';
import '../../../../../test/js/map-css.mjs';

let pass = 0;
const failures = [];
const eq = (actual, expected, msg) => {
  if (actual === expected) pass++;
  else failures.push(`${msg}: expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`);
};

console.log('map-tools.js');

eq(formatDistance(0), '0,0 m', 'zero meters → "0,0 m"');
eq(formatDistance(12.3), '12,3 m', 'meters: 1 decimal, comma separator');
eq(formatDistance(999), '999,0 m', 'just below 1 km stays in meters');
eq(formatDistance(1000), '1,00 km', '1000 m → "1,00 km" (km threshold, 2 decimals)');
eq(formatDistance(1234.5), '1,23 km', 'kilometers: 2 decimals, comma separator');

let controlClick, mapClick;
const measuredLabels = [];
const annotations = [];
const annotation = (_points, options) => { annotations.push(options); return layer; };
const node = { classList: { toggle() {} } };
const layer = { addTo() { return this; } };
globalThis.L = {
  Control: { extend: definition => class { onAdd() { return definition.onAdd(); } } },
  DomUtil: { create: () => node },
  DomEvent: { disableClickPropagation() {}, stopPropagation() {}, preventDefault() {},
    on(_node, _event, handler) { controlClick = handler; } },
  layerGroup: () => layer, circleMarker: annotation, polyline: annotation,
  divIcon: options => options,
  marker(_point, options) { measuredLabels.push(options.icon.html); return annotation(_point, options); },
};
const map = {
  getPane: () => null,
  createPane: () => ({style: {}}),
  addControl(control) { control.onAdd(); },
  on(_event, handler) { mapClick = handler; },
  getContainer: () => ({ style: {} }),
  distance() { throw new Error('Ruler must use the shared WGS84 core'); },
};
attachMeasure(map);
controlClick({});
// GeographicLib references in wgs84-geodesy.json give 3599.26 m and 5011.60 m.
mapClick({ latlng: { lat: 57.48, lng: -4.32 } });
mapClick({ latlng: { lat: 57.48, lng: -4.26 } });
mapClick({ latlng: { lat: 57.525, lng: -4.26 } });
eq(measuredLabels[0].includes('3,60 km'), true, 'ruler measures the east–west leg in Scotland');
eq(measuredLabels[1].includes('8,61 km'), true, 'ruler sums the legs instead of measuring the diagonal');
eq(annotations.every(options => options.interactive === false), true,
   'measurement annotations do not intercept later map or vertex clicks');
eq(annotations.every(options => options.pane === 'abies-measure'), true,
   'ruler points, lines and labels use the same topmost pane');

if (failures.length) {
  for (const f of failures) console.error(`FAIL ${f}`);
  console.log(`\n${pass} passed, ${failures.length} failed`);
  process.exit(1);
}
console.log(`\n${pass} passed, 0 failed`);
