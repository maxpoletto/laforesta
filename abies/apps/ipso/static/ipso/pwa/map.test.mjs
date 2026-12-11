// Adversarial tests for Ipso history-map point validation and fitting.

import { createRequire } from 'node:module';
import assert from 'node:assert/strict';

const require = createRequire(import.meta.url);
const { recordLatLng, recordLatLngs, fitRecordPoints, recordMarkerStyle } = require('./map.js');
const {pointSurveyFeatures, pointTraceSummary, shortPointNote} = require('./map.js');
const { IpsoMapLayers } = require('./map-layers.js');

const point = (segment, lon, acc_m = 3) => ({segment, lat: 38, lon, acc_m});
const survey = [point('a', 16), point('a', 16.001), point(null, 16.002),
  point('b', 16.003), point('b', 16.004), {segment: 'b', lat: null, lon: 16.005},
  point('b', 16.006)];
assert.deepEqual(pointSurveyFeatures(survey).map(feature => [feature.segment, feature.records.length]),
  [['a', 2], [null, 1], ['b', 2], ['b', 1]], 'Notes, segment changes and corrupt coordinates break paths');
const distance = (_lat1, lon1, _lat2, lon2) => Math.round(Math.abs(lon2 - lon1) * 1000);
assert.deepEqual(pointTraceSummary([point('a', 16, 2), point('a', 16.003, 8),
  point('a', 16.007, 4)], distance), {count: 3, length: 7, accuracy: 4});
assert.deepEqual(pointTraceSummary([point('a', 16, 0), point('a', 16, 6)], distance),
  {count: 2, length: 0, accuracy: 3}, 'Even medians include valid zero accuracy');
assert.deepEqual(pointTraceSummary([point('a', 16, null)], distance),
  {count: 1, length: 0, accuracy: null}, 'Unknown accuracy stays unavailable');
assert.equal(shortPointNote('Bosco'), 'Bosco');
assert.equal(shortPointNote('12345678901234567'), '1234567890123456…');
assert.equal(shortPointNote('🌳'.repeat(17)), '🌳'.repeat(16) + '…');

const semanticStyle = {radius:5, fillColor:'yellow', abiesMarkerTone:'dark',
  abiesStandardFillColor:'green'};
assert.equal(recordMarkerStyle(semanticStyle, null), semanticStyle,
  'uncolored map layers retain their semantic basemap behavior');
const categorical = recordMarkerStyle(semanticStyle, '#123456');
assert.equal(categorical.fillColor, '#123456');
assert.equal(categorical.abiesMarkerTone, null,
  'basemap refreshes cannot replace categorical colors with yellow');
assert.equal(categorical.abiesStandardFillColor, null);
assert.equal(semanticStyle.abiesMarkerTone, 'dark', 'shared style remains unchanged');

const points = recordLatLngs([
  { lat: '38.5', lon: '16.1' },
  { lat: 0, lon: 0 },
  { lat: '', lon: '' },
  { lat: '   ', lon: '16.2' },
  { lat: 91, lon: 16.2 },
  { lat: 38.5, lon: -181 },
  { lat: false, lon: 16.2 },
  { lat: null, lon: 16.2 },
]);
if (JSON.stringify(points) !== JSON.stringify([[38.5, 16.1], [0, 0]])) {
  throw new Error('map points must accept valid zero/numeric strings and reject corrupt coordinates');
}
if (recordLatLng({ lat: 38.5, lon: null }) !== null) {
  throw new Error('half-present coordinates must not be rendered at an invented location');
}

const calls = [];
const leaflet = {
  setView(point, zoom) { calls.push(['setView', point, zoom]); },
  fitBounds(bounds, options) { calls.push(['fitBounds', bounds, options]); },
};
if (!fitRecordPoints(leaflet, [[38.5, 16.1]], {})) {
  throw new Error('a single valid point must fit successfully');
}
if (JSON.stringify(calls[0]) !==
    JSON.stringify(['setView', [38.5, 16.1], 18])) {
  throw new Error('a single point must center at the history-map detail zoom');
}

const bounds = { isValid: () => true };
const leafletApi = {
  latLngBounds(value) {
    if (value !== points) throw new Error('all validated points must reach Leaflet');
    return bounds;
  },
};
if (!fitRecordPoints(leaflet, points, leafletApi)) {
  throw new Error('multiple valid points must fit successfully');
}
const fitCall = calls[1];
if (fitCall[0] !== 'fitBounds' || fitCall[1] !== bounds ||
    JSON.stringify(fitCall[2]) !==
      JSON.stringify({ padding: [24, 24], maxZoom: 18 })) {
  throw new Error('multi-point history maps must use the intended fit bounds');
}
if (fitRecordPoints(leaflet, [], leafletApi)) {
  throw new Error('an empty point set must fall back to contextual map centering');
}
if (fitRecordPoints(leaflet, points, {
  latLngBounds: () => ({ isValid: () => false }),
})) {
  throw new Error('invalid Leaflet bounds must not be reported as fitted');
}

{
  const road = (region_id, road_type_id) => ({
    properties: {region_id, road_type_id, road_type: 'Strada ' + road_type_id, sort_order: road_type_id},
  });
  const drawing = (id, region_id) => ({id, properties: {region_id}});
  const data = {
    roads: {features: [road(1, 20), road(1, 10), road(1, 10), road(2, 30)]},
    drawings: {features: [drawing(1, 1), drawing(2, 1), drawing(3, 2)]},
  };
  const scope = IpsoMapLayers.forRegion(data, 1);
  assert.deepEqual(IpsoMapLayers.roadTypes(scope.roads).map(row => row.road_type_id), [10, 20]);
  assert.deepEqual(IpsoMapLayers.visible(scope, IpsoMapLayers.preferences()), {
    roads: scope.roads, drawings: [],
  });
  const prefs = IpsoMapLayers.preferences({hiddenRoadTypes: [20], hiddenDrawings: [2], drawings: true});
  const draft = IpsoMapLayers.preferences(prefs);
  draft.roads = false;
  draft.drawings = false;
  assert.deepEqual(IpsoMapLayers.visible(scope, draft), {roads: [], drawings: []});
  draft.roads = draft.drawings = true;
  assert.deepEqual(IpsoMapLayers.visible(scope, draft), {
    roads: [scope.roads[1], scope.roads[2]], drawings: [scope.drawings[0]],
  });
  draft.hiddenDrawings = IpsoMapLayers.setVisible([2, 3], [1, 2], true);
  assert.deepEqual(draft.hiddenDrawings, [3], 'show all affects only the current list');
  draft.hiddenDrawings = IpsoMapLayers.setVisible([2, 3], [1, 2], false);
  assert.deepEqual(draft.hiddenDrawings, [2, 3, 1]);
  assert.deepEqual(prefs.hiddenDrawings, [2], 'discarding the draft leaves saved preferences intact');
}

console.log('Ipso map tests passed.');
