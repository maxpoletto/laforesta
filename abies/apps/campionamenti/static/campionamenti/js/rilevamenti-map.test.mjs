import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'abies-area-framing-'));
process.on('exit', () => fs.rmSync(root, {recursive: true, force: true}));
fs.mkdirSync(path.join(root, 'campionamenti/js'), {recursive: true});
fs.mkdirSync(path.join(root, 'base/js'), {recursive: true});
fs.copyFileSync(fileURLToPath(new URL('./rilevamenti-map.js', import.meta.url)), path.join(root, 'campionamenti/js/rilevamenti-map.js'));
fs.writeFileSync(path.join(root, 'base/js/parcel-map.js'), `
export const POINT_FIT_OPTIONS = {padding: [20,20], maxZoom: 20, animate: false};
export class ParcelMap {
  constructor() { this.markers=new Map(); this.fits=[]; this.leaflet={fitBounds:(bounds,options)=>this.fits.push({bounds,options})}; }
  _clearMarkers() { this.markers.clear(); }
  _addAreaMarker(area) { this.markers.set(area.id,{getLatLng:()=>({lat:area.lat,lng:area.lon})}); }
  _areaTooltip() { return ''; }
  _refreshHighlight() {}
  setMarkerSelection(markers) { this.selectedMarkers=markers; }
  fitContent() { this.fallback=true; }
}
`);
fs.writeFileSync(path.join(root, 'base/js/strings.js'), 'export const SAMPLES_TREE_COUNT=n=>String(n);');
globalThis.L = {latLngBounds(points) {
  const extent = points.length ? [Math.min(...points.map(p=>p.lat)), Math.min(...points.map(p=>p.lng)),
    Math.max(...points.map(p=>p.lat)), Math.max(...points.map(p=>p.lng))] : [];
  return {extent,isValid:()=>!!points.length,equals:other=>JSON.stringify(extent)===JSON.stringify(other?.extent)};
}};
const {RilevamentiMap} = await import(pathToFileURL(path.join(root, 'campionamenti/js/rilevamenti-map.js')));
const areas = [{id:1,lat:38.2,lon:16.2},{id:2,lat:38.21,lon:16.21},{id:3,lat:38.4,lon:16.4}];
const map = new RilevamentiMap({});
map.setAreas(areas, new Map());
assert.deepEqual(map.fits.at(-1).bounds.extent, [38.2,16.2,38.4,16.4], 'Empty surveys initially frame all plots');
map.setListedAreas(new Set([1,2]));
assert.deepEqual(map.fits.at(-1).bounds.extent, [38.2,16.2,38.21,16.21]);
assert.equal(map.markers.size,3,'Unvisited plots remain available outside the listed-tree extent');
map.setSelectedAreas(new Set([1,2]));
assert.equal(map.selectedMarkers.length,2, 'Selected trees highlight each corresponding plot');
map.setSelectedAreas(new Set([2]));
assert.equal(map.selectedMarkers.length,1, 'A plot halo disappears after its last tree is unchecked');
assert.equal(map.activeAreaColor,'plot-filter', 'The active plot filter has its own blue color');
const before=map.fits.length;
map.setAreas(areas,new Map([[1,{treeCount:20}]]));
map.setListedAreas(new Set([2,1]));
assert.equal(map.fits.length,before,'Progress updates and reordered rows preserve pan and zoom');
map.setListedAreas(new Set());
assert.equal(map.fits.length,before,'An empty filter does not move the map');
map.setListedAreas(new Set([2]));
assert.deepEqual(map.fits.at(-1).bounds.extent,[38.21,16.21,38.21,16.21]);
assert.deepEqual(map.fits.at(-1).options,{padding:[20,20],maxZoom:20,animate:false});
map.fitContent();
assert.deepEqual(map.fits.at(-1).bounds.extent,[38.21,16.21,38.21,16.21],'Reveal/initial resize retains the listed plot scope');
const restored=new RilevamentiMap({initialView:{center:[38,16],zoom:14}});
restored.setAreas(areas,new Map());
restored.setListedAreas(new Set([1,2]));
assert.equal(restored.fits.length,0,'A restored manual view takes precedence on workspace refresh');
restored.setListedAreas(new Set([2]));
assert.equal(restored.fits.length,1,'Subsequent filters frame the restored map');
console.log('Survey framing: filtered plot centers, retained markers, empty filters and saved views passed');
