// Adversarial tests for Ipso history-map point validation and fitting.

import { createRequire } from 'node:module';
import assert from 'node:assert/strict';

const require = createRequire(import.meta.url);
const { recordLatLng, recordLatLngs, fitRecordPoints, recordMarkerStyle } = require('./map.js');
const { IpsoMapLayers } = require('./map-layers.js');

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
