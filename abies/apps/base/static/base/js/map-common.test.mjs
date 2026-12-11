let pass = 0;
const failures = [];
const check = (ok, msg) => { if (ok) pass++; else failures.push(msg); };

function classList() {
  const values = new Set();
  return {
    toggle(name, enabled) {
      const add = enabled === undefined ? !values.has(name) : enabled;
      if (add) values.add(name); else values.delete(name);
      return add;
    },
    contains: name => values.has(name),
  };
}

function element(className = '') {
  const properties = {};
  return {
    className,
    classList: classList(),
    style: {
      properties,
      setProperty(name, value) { properties[name] = value; },
    },
    appendChild(child) { (this.children ||= []).push(child); },
    setAttribute(name, value) { this[name] = value; },
  };
}

let leaflet = null;
global.document = {
  documentElement: { lang: 'it' },
  getElementById: () => null,
};
global.L = {
  map() {
    const handlers = {};
    leaflet = {
      container: element(),
      on(name, callback) { (handlers[name] ||= []).push(callback); return this; },
      fire(name, detail) { for (const callback of handlers[name] || []) callback(detail); },
      getContainer() { return this.container; },
      removeLayer(layer) { this.removedLayer = layer; },
      addControl(control) { control.onAdd?.(this); },
      removeControl() {},
    };
    return leaflet;
  },
  tileLayer(url, options) { return { url, options, handlers: {},
    on(name, fn) { this.handlers[name] = fn; return this; },
    addTo(map) { map.basemap = this; return this; } }; },
  layerGroup(layers) { return {layers, addTo(map) { map.basemap = this; return this; }}; },
  control: {
    zoom: () => ({ addTo() {} }),
    scale: options => ({addTo(map) { (map.scales ||= []).push(options); return this; }}),
  },
  Control: {
    extend(proto) {
      return class {
        constructor() {
          Object.assign(this, proto);
          this.initialize?.();
        }
      };
    },
  },
  DomUtil: {
    create(tag, className, parent) {
      const child = element(className);
      parent?.appendChild(child);
      return child;
    },
  },
  DomEvent: {
    disableClickPropagation() {}, on() {}, stop() {},
  },
};

const { default: MapCommon } = await import('./map-common.js');
const {mapPane, vectorOptions} = await import('./map-common.js');
const panes = new Map(), renderers = [];
const canvasMap = {getPane: name => panes.get(name), createPane(name) {
  const pane = {style: {}};
  panes.set(name, pane);
  return pane;
}};
L.canvas = options => { const renderer = {options}; renderers.push(renderer); return renderer; };
L.Polyline = function() {};
L.Polyline.prototype._clickTolerance = function() { return this.options.weight / 2; };
const roads = vectorOptions(canvasMap, 'roads');
check(roads.renderer === vectorOptions(canvasMap, 'roads').renderer,
      'one Canvas renderer is reused for all road features on a map');
check(L.Polyline.prototype._clickTolerance.call({options: {...roads, weight: 4}}) === 8,
      'road hit tolerance widens picking without changing the stroke');
check(vectorOptions(canvasMap, 'drawings').renderer === roads.renderer,
      'published paths share one Canvas so empty drawing pixels do not block roads or parcels');
const editing = vectorOptions(canvasMap, 'editing');
check(L.Polyline.prototype._clickTolerance.call({options: {...editing, weight: 4}}) === 2,
      'road hit tolerance does not spread to editing paths');
const measurePane = mapPane(canvasMap, 'measure');
check(Number(panes.get(measurePane).style.zIndex) > 650,
      'measurements appear above geographic paths, vertex markers and tooltips');
check(panes.get(measurePane).style.pointerEvents === 'none', 'measurement pane never owns pointer events');
check(renderers.length === 2, 'only the two requested Canvas renderers are created');
const S = await import('./strings.js');
check(S.BASEMAP_RESOLUTION('1m') === 'LiDAR 1x1', 'one-metre badge names LiDAR');
check(S.BASEMAP_RESOLUTION('10m') === 'LiDAR 10x10', 'ten-metre badge names LiDAR');
const wrapper = MapCommon.create('map', { basemap: 'satellite' });
check(leaflet.scales?.length === 1 && leaflet.scales[0].position === 'bottomleft'
      && leaflet.scales[0].metric === true && leaflet.scales[0].imperial === false,
      'every map starts with one bottom-left metric scale');
check(leaflet.basemap.options.maxZoom === 20 && leaflet.basemap.options.maxNativeZoom === 19,
      'satellite zoom 20 enlarges level-19 imagery');
check(leaflet.container.classList.contains('mc-basemap-satellite'),
      'initial satellite basemap marks the map container');

const styles = [];
const userChanges = [];
leaflet.on('basemapstylechange', event => styles.push(event.name));
leaflet.on('basemapchange', event => userChanges.push(event.name));
wrapper.syncBasemap('topo');
check(leaflet.basemap.options.maxZoom === 17, 'Topo display stops at zoom 17');
check(wrapper.getBasemap() === 'topo'
      && !leaflet.container.classList.contains('mc-basemap-satellite'),
      'synchronized topo change updates the basemap and container class');
check(JSON.stringify(styles) === JSON.stringify(['topo']) && userChanges.length === 0,
      'synchronized change fires style event without the user-sync event');

wrapper.setBasemap('satellite');
wrapper.setBasemap('satellite');
check(leaflet.container.classList.contains('mc-basemap-satellite')
      && JSON.stringify(styles) === JSON.stringify(['topo', 'satellite']),
      'direct change fires one style event and same-basemap calls do no work');

wrapper.syncBasemap('osm');
check(leaflet.scales?.length === 1, 'basemap changes retain the existing scale');
check(leaflet.basemap.options.maxZoom === 20 && leaflet.basemap.options.maxNativeZoom === 19,
      'OSM zoom 20 enlarges level-19 tiles');

wrapper.setTerrainLayers([{key: '1m', url: '/terrain/{z}/{x}/{y}.png', nativeZoom: 20,
                          thumbnail: '/thumbnail.png', resolution: 1, source: 'MASE',
                          bounds: [16, 38, 17, 39], attribution: '<img src=x onerror=alert(1)> & CC BY 4.0'}]);
wrapper.syncBasemap('hillshade-1m');
check(leaflet.basemap.layers.length === 2, 'hillshade and Topo form one composite basemap');
check(leaflet.basemap.layers[0].options.maxNativeZoom === 17
      && leaflet.basemap.layers[0].options.maxZoom === 20, 'Topo enlarges above its native limit');
check(leaflet.basemap.layers[1].options.maxNativeZoom === 20, 'one-metre hillshade is native through zoom 20');
check(leaflet.basemap.layers[1].options.attribution.startsWith('&lt;img')
      && !leaflet.basemap.layers[1].options.attribution.includes('<'), 'operator-supplied attribution remains plain text');
const selectedRelief = leaflet.basemap;
const currentLayer = {key: '1m', url: '/terrain/{z}/{x}/{y}.png', nativeZoom: 20,
                     thumbnail: '/thumbnail.png', resolution: 1, bounds: [16, 38, 17, 39]};
wrapper.setTerrainLayers([{...currentLayer, source: 'Corrected credit'},
  {key: '10m', url: '/changed-10m/{z}/{x}/{y}.png', nativeZoom: 16, bounds: [16, 38, 17, 39]}]);
check(leaflet.basemap === selectedRelief, 'metadata and another resolution cannot discard selected tiles');
wrapper.setTerrainLayers([{...currentLayer, url: '/new-1m/{z}/{x}/{y}.png'}]);
check(leaflet.basemap !== selectedRelief, 'a new selected numerical product replaces just its basemap');
wrapper.setTerrainLayers([]);
check(wrapper.getBasemap() === 'topo', 'unavailable hillshade falls back to Topo');
const {mapTypeName, mapTypeToken} = await import('./map-common.js');
check(mapTypeName(mapTypeToken('hillshade-1m')) === 'hillshade-1m', 'terrain selection survives URL round trips');

const restored = MapCommon.create('restored', {basemap: 'hillshade-1m'});
check(leaflet.scales?.length === 1, 'a second map owns its own scale');
check(leaflet.basemap.options.maxZoom === 20 && leaflet.basemap.options.maxNativeZoom === 17,
      'pending hillshade preserves zoom 20 while enlarging temporary Topo tiles');
restored.setTerrainLayers([]);
check(leaflet.basemap.options.maxZoom === 17,
      'a completed catalog without hillshade restores the standalone Topo limit');

const asyncWrapper = MapCommon.create('async', {basemap: 'osm'});
const asyncMap = leaflet;
let resolveOld;
const response = (id, status = 200) => ({ok: true, status, headers: {get: () => '"' + id + '"'},
  json: async () => ({layers: [{key: '1m', id, url: '/' + id + '/{z}/{x}/{y}.png',
    nativeZoom: 20, bounds: [16, 38, 17, 39]}], print: {id: 'print-' + id}})});
globalThis.fetch = async url => url.includes('/52/')
  ? new Promise(resolve => { resolveOld = resolve; }) : response('new');
const oldRequest = asyncWrapper.loadTerrain(52);
for (let i = 0; !resolveOld && i < 100; i++) await new Promise(resolve => setImmediate(resolve));
if (!resolveOld) throw new Error('Catalog request did not start');
await asyncWrapper.loadTerrain(53);
asyncWrapper.syncBasemap('hillshade-1m');
const newest = asyncMap.basemap;
resolveOld(response('old'));
await oldRequest;
check(asyncMap.basemap === newest && newest.layers[1].url.startsWith('/new/'),
      'a delayed catalog for the previous region cannot replace current tiles');
globalThis.fetch = async () => response('new', 304);
await asyncWrapper.loadTerrain(53);
check(asyncMap.basemap === newest, 'conditional 304 does not reconstruct the selected basemap');
globalThis.fetch = async () => { throw new Error('offline'); };
await asyncWrapper.loadTerrain(53);
check(asyncMap.basemap === newest, 'a catalog outage keeps already displayed terrain');
let pendingResponse, pendingCalls = 0;
globalThis.fetch = async () => ++pendingCalls === 1
  ? new Promise(resolve => { pendingResponse = resolve; }) : response('newer');
const ordinaryCheck = asyncWrapper.loadTerrain(53);
for (let i = 0; !pendingResponse && i < 100; i++) await new Promise(resolve => setImmediate(resolve));
newest.layers[1].handlers.tileerror();
pendingResponse(response('new', 304));
await ordinaryCheck;
for (let i = 0; pendingCalls < 2 && i < 100; i++) await new Promise(resolve => setImmediate(resolve));
check(pendingCalls === 2, 'a tile failure during another catalog check is retried after that check');
asyncMap.fire('unload');
const callsAfterUnload = [];
globalThis.fetch = async url => { callsAfterUnload.push(url); return response('unused'); };
await asyncWrapper.loadTerrain(54);
check(callsAfterUnload.length === 0, 'destroyed maps cannot revalidate or replace terrain');

console.log('map-common.js');
if (failures.length) {
  for (const failure of failures) console.error(`FAIL ${failure}`);
  console.log(`\n${pass} passed, ${failures.length} failed`);
  process.exit(1);
}
console.log(`\n${pass} passed, 0 failed`);
