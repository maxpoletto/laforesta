import { fetchJSON, postJSON } from '../../base/js/api.js';
import { fmtDecimal, fmtInt } from '../../base/js/format.js';
import MapCommon from '../../base/js/map-common.js';
import { drawingStyle } from '../../base/js/map-palette.js';
import * as modals from '../../base/js/modals.js';
import { cloneTemplate } from '../../base/js/templates.js';
import * as S from '../../base/js/strings.js';

const API = '/api/impostazioni/terrain/imports/';
const CHUNK = 4 * 1024 * 1024;
const pendingFiles = new Map();
const userError = message => Object.assign(new Error(message), {userMessage: message});

export function wireTerrainImport(form) {
  const files = form.elements.files;
  const inspect = form.querySelector('[data-role=inspect]');
  const accept = form.querySelector('[type=submit]');
  const status = form.querySelector('[data-role=import-status]');
  const results = form.querySelector('[data-role=import-results]');
  const choice = form.querySelector('[data-role=overlap-choice]');
  const preview = form.querySelector('[data-role=coverage-preview]');
  let state = null, timer = null, busy = false, map = null, opened = false;
  const transitions = new Map();
  const controller = new AbortController();
  const current = () => form.isConnected && !controller.signal.aborted;
  const url = action => `${API}${state.id}/${action}/`;
  const working = () => ['inspect', 'inspecting', 'accept', 'accepting'].includes(state?.state);
  function sync() {
    const locked = busy || working();
    files.disabled = locked;
    inspect.disabled = locked || state?.state === 'accepted'
      || !(files.files.length || pendingFiles.has(state?.id)
        || state?.files?.every(file => file.offset === file.size));
    accept.disabled = locked || state?.state !== 'review' || !!state?.result?.errors?.length
      || (!choice.hidden && !form.elements.preference.value);
  }
  function render() {
    if (state.state === 'accepted') pendingFiles.delete(state.id);
    status.textContent = state.result?.failure || S.TERRAIN_IMPORT_STATES[state.state] || '';
    results.replaceChildren();
    for (const item of state.result?.rasters || []) {
      const row = cloneTemplate('tmpl-terrain-import-row');
      row.querySelector('[data-field=name]').textContent = item.filename;
      row.querySelector('[data-field=details]').textContent = S.TERRAIN_RASTER_DETAILS(
        fmtDecimal(item.resolution, 2), item.crs, fmtInt(Math.round(item.coverage * 100)),
        item.regions.join(', '), item.duplicate, item.overlaps.join(', '));
      results.appendChild(row);
    }
    for (const error of state.result?.errors || []) {
      const paragraph = document.createElement('p');
      paragraph.className = 'form-error';
      paragraph.textContent = `${error.filename}: ${error.message}`;
      results.appendChild(paragraph);
    }
    choice.hidden = !state.result?.rasters?.some(item => item.overlaps.length);
    if (map) { map.getLeafletMap().remove(); map = null; }
    preview.hidden = !state.result?.rasters?.length;
    if (!preview.hidden) {
      map = MapCommon.create(preview, {basemap: 'topo', coordsElement: null});
      const features = state.result.rasters.map(item => {
        const [w, s, e, n] = item.bounds;
        return {type: 'Feature', properties: {}, geometry: {type: 'Polygon', coordinates: [[[w,s],[e,s],[e,n],[w,n],[w,s]]]}};
      });
      const layer = L.geoJSON({type: 'FeatureCollection', features}, {style: drawingStyle()}).addTo(map.getLeafletMap());
      map.getLeafletMap().fitBounds(layer.getBounds());
      setTimeout(() => map?.getLeafletMap().invalidateSize(), 0);
    }
    sync();
    if (working()) timer = setTimeout(poll, 2000);
  }
  async function poll() {
    if (!current()) return;
    try {
      const response = await fetchJSON(`${API}${state.id}/`);
      state = response.data;
      if (current()) render();
    } catch (error) {
      if (current()) {
        status.textContent = error.userMessage || S.ERROR_NETWORK;
        timer = setTimeout(poll, 5000);
      }
    }
  }
  async function send(action, body) {
    const key = JSON.stringify([state.id, action, body]);
    if (!transitions.has(key)) transitions.set(key, crypto.randomUUID());
    const response = await postJSON(url(action), {...body, nonce: transitions.get(key)});
    if (response.status >= 400) throw userError(response.data.message || S.ERROR_GENERIC);
    transitions.delete(key);
    state = response.data;
  }
  files.onchange = () => {
    clearTimeout(timer);
    state = {id: crypto.randomUUID(), state: 'uploading', files: [...files.files].map(file => ({
      id: crypto.randomUUID(), name: file.name, size: file.size, offset: 0,
    })), result: {}};
    pendingFiles.set(state.id, [...files.files]);
    if (files.files.length) form.elements.name.value = files.files[0].name.replace(/\.(zip|tiff?)$/i, '').slice(0, 200);
    render();
  };
  inspect.onclick = async () => {
    if (inspect.disabled) return;
    busy = true;
    sync();
    status.textContent = S.TERRAIN_IMPORT_PROGRESS(fmtInt(0));
    try {
      if (state.state === 'uploading') {
        const response = await postJSON(API, {id: state.id, files: state.files});
        if (response.status >= 400) throw userError(response.data.message || S.ERROR_GENERIC);
        state = response.data;
        const local = pendingFiles.get(state.id);
        for (const [index, entry] of state.files.entries()) {
          for (let offset = entry.offset; offset < entry.size; offset = entry.offset) {
            if (!current()) return;
            if (!local?.[index]) throw userError(S.ERROR_GENERIC);
            const response = await fetch(`${API}${state.id}/files/${entry.id}/?offset=${offset}`, {
              method: 'PUT', headers: {'X-CSRFToken': document.body.dataset.csrf, 'Content-Type': 'application/octet-stream'},
              body: local[index].slice(offset, offset + CHUNK), signal: controller.signal,
            });
            const data = await response.json();
            if (!response.ok) throw userError(data.message || S.ERROR_GENERIC);
            entry.offset = data.offset;
            const done = state.files.reduce((sum, item) => sum + item.offset, 0);
            const total = state.files.reduce((sum, item) => sum + item.size, 0);
            status.textContent = S.TERRAIN_IMPORT_PROGRESS(fmtInt(Math.round(100 * done / total)));
          }
        }
      }
      await send('inspect', {epsg: form.elements.epsg.value});
      if (current()) render();
    } catch (error) { if (current()) status.textContent = error.userMessage || S.ERROR_NETWORK; }
    finally { busy = false; if (current()) sync(); }
  };
  form.onsubmit = async event => {
    event.preventDefault();
    if (accept.disabled || !form.reportValidity()) return;
    busy = true;
    sync();
    try {
      await send('accept', Object.fromEntries(new FormData(form)));
      if (current()) render();
    } catch (error) { if (current()) status.textContent = error.userMessage || S.ERROR_NETWORK; }
    finally { busy = false; if (current()) sync(); }
  };
  form.elements.preference.onchange = sync;
  modals.onDismiss(() => {
    controller.abort(); clearTimeout(timer); map?.getLeafletMap().remove(); map = null;
  });
  sync();
  return {async open() {
    if (opened) { map?.getLeafletMap().invalidateSize(); return; }
    opened = true;
    try {
      const response = await fetchJSON(API);
      if (current() && !state && response.data.id) {
        state = response.data;
        form.elements.name.value = state.files[0]?.name.replace(/\.(zip|tiff?)$/i, '').slice(0, 200) || '';
        render();
      }
    } catch (error) { if (current()) status.textContent = error.userMessage || S.ERROR_NETWORK; }
  }};
}
