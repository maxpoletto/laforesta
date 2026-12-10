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
  tileLayer(url, options) { return { url, options, addTo(map) { map.basemap = this; return this; } }; },
  layerGroup(layers) { return {layers, addTo(map) { map.basemap = this; return this; }}; },
  control: { zoom: () => ({ addTo() {} }) },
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
wrapper.setTerrainLayers([]);
check(wrapper.getBasemap() === 'topo', 'unavailable hillshade falls back to Topo');
const {mapTypeName, mapTypeToken} = await import('./map-common.js');
check(mapTypeName(mapTypeToken('hillshade-1m')) === 'hillshade-1m', 'terrain selection survives URL round trips');

const restored = MapCommon.create('restored', {basemap: 'hillshade-1m'});
check(leaflet.basemap.options.maxZoom === 20 && leaflet.basemap.options.maxNativeZoom === 17,
      'pending hillshade preserves zoom 20 while enlarging temporary Topo tiles');
restored.setTerrainLayers([]);
check(leaflet.basemap.options.maxZoom === 17,
      'a completed catalog without hillshade restores the standalone Topo limit');

console.log('map-common.js');
if (failures.length) {
  for (const failure of failures) console.error(`FAIL ${failure}`);
  console.log(`\n${pass} passed, ${failures.length} failed`);
  process.exit(1);
}
console.log(`\n${pass} passed, 0 failed`);
