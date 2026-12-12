/**
 * Unit tests for TreePointsMap's digest mapping and geolocated tree overlay.
 * Run with: node apps/base/static/base/js/tree-points-map.test.mjs (part of
 * `make test-js`).
 */

import MapCommon from './map-common.js';
import { ROW_ID } from './constants.js';
import * as S from './strings.js';
import {groupColor, speciesColorer, unassignedColor} from './tree-colors.js';
import '../../../../../test/js/map-css.mjs';

let pass = 0;
const failures = [];
const check = (ok, msg) => { if (ok) pass++; else failures.push(msg); };

class MockNode {
  constructor(tagName = null, text = '') {
    this.tagName = tagName;
    this._text = text;
    this.children = [];
    this.className = '';
  }
  get textContent() {
    return this.children.length
      ? this.children.map(child => child.textContent).join('')
      : this._text;
  }
  set textContent(value) {
    this.children = [];
    this._text = String(value ?? '');
  }
  appendChild(child) { this.children.push(child); return child; }
  append(...children) { for (const child of children) this.appendChild(child); }
  remove() {}
}

global.document = {
  documentElement: { lang: 'it' },
  createElement: tag => new MockNode(tag),
  createTextNode: text => new MockNode('#text', String(text)),
};

let lastMap = null;
function makeFakeMap() {
  const handlers = {};
  return {
    on(name, callback) { (handlers[name] ||= []).push(callback); return this; },
    off(name, callback) {
      handlers[name] = (handlers[name] || []).filter(item => item !== callback);
      return this;
    },
    fire(name, detail) { for (const callback of handlers[name] || []) callback(detail); },
    size: {x:0,y:0}, invalidations: 0, fits: 0,
    getSize() { return {...this.size}; },
    invalidateSize() { this.invalidations++; this.size={x:this.container.clientWidth,y:this.container.clientHeight}; },
    setView(center,zoom) { this.view={center,zoom}; },
    fitBounds(bounds, opts) { this.fits++; this.fitted = { bounds, opts }; return this; },
    remove() { this.removed = true; },
  };
}
MapCommon.create = container => {
  lastMap = makeFakeMap();
  lastMap.container=container;
  let basemap = 'satellite';
  return {
    getLeafletMap: () => lastMap,
    getBasemap: () => basemap,
    setBasemap(name) {
      if (name === basemap) return;
      basemap = name;
      lastMap.fire('basemapstylechange', { name });
    },
    syncBasemap(name) { this.setBasemap(name); },
  };
};

function fakeLayerGroup() {
  return {
    layers: [],
    addTo() { return this; },
    addLayer(layer) { this.layers.push(layer); },
    clearLayers() { this.layers.length = 0; },
    eachLayer(callback) { this.layers.forEach(callback); },
  };
}
function fakeBounds(valid) {
  return { isValid: () => valid };
}
function treeBounds(points) {
  const extent = points.length ? [Math.min(...points.map(p => p.lat)), Math.min(...points.map(p => p.lng)),
    Math.max(...points.map(p => p.lat)), Math.max(...points.map(p => p.lng))] : [];
  return {extent, isValid: () => !!points.length,
    equals: other => JSON.stringify(extent) === JSON.stringify(other?.extent)};
}
function fakeMarker(latlng, style) {
  return {
    latlng,
    getLatLng() { return {lat: latlng[0], lng: latlng[1]}; },
    style: { ...style },
    options: { ...style },
    handlers: {},
    bindTooltip(content, options) {
      this.tooltip = {options, lazy:typeof content === 'function',
        get content() { return typeof content === 'function' ? content() : content; }};
      return this;
    },
    on(event, handler) { this.handlers[event] = handler; return this; },
    addTo(layer) { layer.addLayer(this); return this; },
    setStyle(update) { Object.assign(this.style, update); Object.assign(this.options, update); },
    click() { this.handlers.click?.({}); },
  };
}

global.L = {
  latLngBounds: treeBounds,
  layerGroup: () => fakeLayerGroup(),
  geoJSON(data, opts) {
    const layer = {
      addTo() { return this; },
      on() {},
      getBounds() { return fakeBounds((data.features || []).length > 0); },
    };
    for (const feature of data.features || []) {
      opts.onEachFeature?.(feature, { bindTooltip() {}, on() {} });
    }
    return layer;
  },
  circleMarker: (latlng, style) => fakeMarker(latlng, style),
  DomEvent: { stopPropagation() {} },
};

const { TreePointsMap, treePointsFromDigest, treeTooltipContent } = await import('./tree-points-map.js');

const columns = [
  ROW_ID, S.COL_NUMBER, S.COL_SPECIES, S.COL_D_CM, S.COL_H_M, S.COL_LAT, S.COL_LON,
  S.COL_GROUP,
];
const rows = [
  [101, 12, 'Abete bianco', 31, 18.25, 38.1, 16.2, 'B'],
  [102, 13, 'Faggio', 20, 12, null, 16.3, 'A'],
  [103, 14, 'Cerro', 22, 13, '38.4', '16.5', ''],
];
const points = treePointsFromDigest(rows, columns);
check(points.length === 3, 'treePointsFromDigest keeps every source row');
check(points[0].id === 101 && points[0].row === rows[0]
      && points[0].number === 12 && points[0].species === 'Abete bianco'
      && points[0].diameter === 31 && points[0].height === 18.25
      && points[0].lat === 38.1 && points[0].lon === 16.2,
      'treePointsFromDigest maps id, source row, and standard tree fields');

const sampleColumns = columns.map(column => (
  column === S.COL_NUMBER ? S.COL_TREE_NUM : column
));
const samplePoints = treePointsFromDigest(rows, sampleColumns, {
  number: S.COL_TREE_NUM,
});
check(samplePoints[0].number === 12 && samplePoints[0].species === 'Abete bianco'
      && samplePoints[0].lat === 38.1,
      'a partial column override preserves the shared tree field defaults');

const detailed = treePointsFromDigest(rows, columns, {}, [
  {key:ROW_ID,label:'Internal identity',hidden:true},
  {key:S.COL_SPECIES,label:'Species name'},
  {key:S.COL_H_M,label:'Height',formatter:value=>String(value).replace('.',',')},
  {key:S.COL_GROUP,label:'Group'},
])[0];
const tooltip = treeTooltipContent(detailed).textContent;
check(tooltip.includes('Species name: Abete bianco') && tooltip.includes('Height: 18,25')
  && tooltip.includes('Group: B') && !tooltip.includes('Internal identity'),
  'Detailed tooltips reuse supplied display labels and formatters, excluding internal columns');

const host = new MockNode('div');
let clicked = null;
const map = new TreePointsMap({
  container: host,
  className: 'test-tree-map',
  geojson: { type: 'FeatureCollection', features: [] },
  tools: {},
  speciesNames: ['Abete bianco', 'Cerro', 'Faggio'],
  groupColors: true,
  colorControls: false,
  onTreeClick: tree => { clicked = tree; },
});
map.setSelectedTreeIds(new Set([101]));
map.setTrees(points);
check(map.selectionLayer.layers.length === 1, 'Selected geolocated trees have a halo');
check(map.selectionLayer.layers[0].options.interactive === false,
  'Selection halos do not capture clicks from the underlying tree');
check(map.selectionLayer.layers[0].options.color === getComputedStyle(document.documentElement).getPropertyValue('--map-tree-selection'),
  'Tree selection uses the shared orange color');
map.setSelectedTreeIds(new Set([102]));
check(map.selectionLayer.layers.length === 0, 'Rows without coordinates remain selectable without a map halo');
map.setTrees(points);
check(JSON.stringify(lastMap.fitted?.bounds.extent) === JSON.stringify([38.1, 16.2, 38.4, 16.5]),
      'The viewport fits the listed trees instead of their parcels');
check(JSON.stringify(lastMap.fitted?.opts.padding) === '[20,20]' && lastMap.fitted?.opts.maxZoom === 20,
      'Tree framing has the shared margin and caps singleton zoom');
const initialTreeFits = lastMap.fits;
map.setTrees([...points].reverse().map(tree => ({...tree, diameter: 50})));
check(lastMap.fits === initialTreeFits, 'Sorting and metadata-only edits preserve manual pan and zoom');
map.setTrees(points);
check(map.markerLayer.layers.length === 2,
      'setTrees renders only rows with finite Lat/Lon');
const first = map.markerLayer.layers[0];
check(first.latlng[0] === 38.1 && first.latlng[1] === 16.2,
      'setTrees uses [lat, lon] marker coordinates');
const color = speciesColorer(['Abete bianco', 'Cerro', 'Faggio']);
check(first.style.fillColor === color('Abete bianco') && first.style.fillOpacity === 0.85,
      'tree marker uses the shared species color');
map.wrapper.syncBasemap('topo');
check(first.style.fillColor === color('Abete bianco'),
      'categorical tree colors remain stable on topo');
const fitsBefore = lastMap.fits;
map.setColorMode('group');
check(map.markerLayer.layers[0] === first && first.style.fillColor === groupColor('B'),
      'group coloring recolors existing markers in place');
check(map.markerLayer.layers[1].style.fillColor === unassignedColor(),
      'unassigned marks use the Abies yellow');
check(lastMap.fits === fitsBefore, 'Changing colors preserves the map viewport');
map.wrapper.syncBasemap('satellite');
check(first.style.fillColor === groupColor('B'), 'Satellite keeps categorical group colors');
map.setTrees([points[2]]);
check(JSON.stringify(lastMap.fitted?.bounds.extent) === '[38.4,16.5,38.4,16.5]',
      'Filtering to a single tree frames that tree');
const singletonFits = lastMap.fits;
map.setTrees([]);
check(lastMap.fits === singletonFits && map.treeMarkers.length === 0,
      'An empty filter clears points without moving the map');
map.setTrees([points[2]]);
check(lastMap.fits === singletonFits + 1, 'Restoring a filtered tree frames it again');
check(map.colorMode === 'group' && map.markerLayer.layers[0].style.fillColor === unassignedColor(),
      'Filtering retains group mode and colors');
map.setTrees(points);
map.setColorMode('species');
const recolored = map.markerLayer.layers[0];
check(recolored.style.fillColor === color('Abete bianco'), 'Returning to species restores its stable color');
check(first.tooltip.options.sticky === true,
      'tree marker tooltip is sticky like parcel hover labels');
first.click();
check(clicked?.id === 101 && clicked?.row === rows[0],
      'tree marker click reports the mapped tree row');
check(first.tooltip.lazy, 'Tooltip DOM is built on hover rather than for every mapped tree');
check(first.tooltip.content.textContent.includes('Numero: 12')
      && first.tooltip.content.textContent.includes('Specie: Abete bianco')
      && first.tooltip.content.textContent.includes('Diam (cm): 31')
      && first.tooltip.content.textContent.includes('Alt (m): 18,25'),
      'tree marker tooltip lists number, species, diameter, and height');

map.destroy();
check(lastMap.removed === true, 'destroy delegates to ParcelMap teardown');

const observers=[];
globalThis.ResizeObserver=class {
  constructor(callback) { this.callback=callback; observers.push(this); }
  observe(target) { this.target=target; }
  disconnect() { this.disconnected=true; }
};
const {ParcelMap}=await import('./parcel-map.js');
const geographicContext={type:'FeatureCollection',features:[{properties:{layer:'Serra',name:'Serra-9'}}]};
const hiddenTreeMap = new TreePointsMap({container: new MockNode('div'), geojson: geographicContext, tools: {}});
hiddenTreeMap.setTrees(points);
hiddenTreeMap.mapEl.clientWidth = 390;
hiddenTreeMap.mapEl.clientHeight = 840;
observers.at(-1).callback();
check(JSON.stringify(lastMap.fitted?.bounds.extent) === '[38.1,16.2,38.4,16.5]',
      'First visible sizing keeps tree framing instead of reverting to parcel bounds');
hiddenTreeMap.destroy();
for(const initialView of [undefined,{center:[38.1,16.2],zoom:14}]) {
  const sized=new ParcelMap({container:new MockNode('div'),geojson:geographicContext,initialView});
  const leaflet=sized.leaflet;
  const observer=observers.at(-1);
  check(Boolean(observer),'ParcelMap observes its actual container dimensions');
  if(observer) {
    const fits=leaflet.fits;
    sized.mapEl.clientWidth=800;sized.mapEl.clientHeight=600;
    observer.callback();
    check(leaflet.size.x===800&&leaflet.size.y===600,'a first visible box replaces the cached zero-size viewport');
    check(leaflet.fits===fits+(initialView?0:1),'first visibility fits parcels without replacing a saved view');
    const initialFits=leaflet.fits;
    sized.mapEl.clientWidth=1000;
    observer.callback();
    check(leaflet.size.x===1000&&leaflet.fits===initialFits,'later container resizing retains the current map view');
    const invalidations=leaflet.invalidations;
    observer.callback();
    sized.mapEl.clientHeight=0;observer.callback();
    check(leaflet.invalidations===invalidations,'unchanged and hidden boxes do not invalidate the map');
    sized.destroy();observer.callback();
    check(observer.disconnected&&leaflet.invalidations===invalidations,'teardown disconnects sizing observation and ignores queued callbacks');
  } else sized.destroy();
}
delete globalThis.ResizeObserver;

console.log('tree-points-map.js');
if (failures.length) {
  for (const f of failures) console.error(`FAIL ${f}`);
  console.log(`\n${pass} passed, ${failures.length} failed`);
  process.exit(1);
}
console.log(`\n${pass} passed, 0 failed`);
