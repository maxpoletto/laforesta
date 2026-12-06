import { fetchJSON, postJSON } from '../../base/js/api.js';
import { fmtDecimal, fmtInt } from '../../base/js/format.js';
import MapCommon from '../../base/js/map-common.js';
import { drawingStyle } from '../../base/js/map-palette.js';
import * as modals from '../../base/js/modals.js';
import { cloneTemplate } from '../../base/js/templates.js';
import { wireCancelButtons } from '../../base/js/ui-widgets.js';
import * as S from '../../base/js/strings.js';

const API = '/api/impostazioni/terrain/imports/';
const CHUNK = 4 * 1024 * 1024;
const userError = message => Object.assign(new Error(message), {userMessage: message});
const defaultName = name => name?.replace(/\.(zip|tiff?)$/i, '').slice(0, 200) || '';

export function wireTerrainImport(form) {
  const files = form.elements.files;
  let state = null, timer = null, busy = false, map = null;
  let root = form, review = null;
  const transitions = new Map();
  const controller = new AbortController();
  const current = () => root.isConnected && !controller.signal.aborted;
  const working = () => ['inspect', 'inspecting', 'accept', 'accepting'].includes(state?.state);
  const role = name => root.querySelector(`[data-role=${name}]`);
  function removeMap() { map?.getLeafletMap().remove(); map = null; }
  function setStatus(message, error = false) {
    role('import-status').textContent = message;
    role('import-status').classList.toggle('form-error', error);
  }
  function fail(message) {
    clearTimeout(timer);
    removeMap();
    setStatus(message, true);
    if (review) {
      role('import-results').replaceChildren();
      role('coverage-preview').hidden = role('overlap-choice').hidden = true;
      review.querySelector('[type=submit]').hidden = true;
    }
    root.querySelector('[data-action=cancel]').textContent = S.DISMISS;
  }
  function showResult() {
    removeMap();
    review = null;
    const content = cloneTemplate('tmpl-terrain-import-result');
    root = content.querySelector('.terrain-import-result');
    setStatus(S.TERRAIN_IMPORT_STATES.accept);
    wireCancelButtons(content, modals.dismiss);
    modals.show(content);
    root.querySelector('button').focus({preventScroll: true});
  }
  function showCoverage() {
    if (map) return;
    const rasters = state.result.rasters;
    for (const item of rasters) {
      const row = cloneTemplate('tmpl-terrain-import-row');
      row.querySelector('[data-field=name]').textContent = item.filename;
      row.querySelector('[data-field=details]').textContent = S.TERRAIN_RASTER_DETAILS(
        fmtDecimal(item.resolution, 2), item.crs, fmtInt(Math.round(item.coverage * 100)),
        item.regions.join(', '), item.duplicate, item.overlaps.join(', '));
      role('import-results').appendChild(row);
    }
    const overlap = rasters.some(item => item.overlaps.length);
    role('overlap-choice').hidden = !overlap;
    review.elements.preference.required = overlap;
    const preview = role('coverage-preview');
    preview.hidden = false;
    map = MapCommon.create(preview, {basemap: 'topo', coordsElement: null});
    const features = rasters.map(item => {
      const [w, s, e, n] = item.bounds;
      return {type: 'Feature', properties: {}, geometry: {type: 'Polygon', coordinates: [[[w,s],[e,s],[e,n],[w,n],[w,s]]]}};
    });
    const layer = L.geoJSON({type: 'FeatureCollection', features}, {style: drawingStyle()}).addTo(map.getLeafletMap());
    map.getLeafletMap().fitBounds(layer.getBounds());
    setTimeout(() => map?.getLeafletMap().invalidateSize(), 0);
  }
  function render() {
    if (!current()) return;
    clearTimeout(timer);
    const errors = state.result?.errors || [];
    if (state.state === 'failed' || state.result?.failure || errors.length) {
      fail(errors.length ? errors.map(error => `${error.filename}: ${error.message}`).join('\n')
        : state.result?.failure || S.ERROR_GENERIC);
      return;
    }
    setStatus(S.TERRAIN_IMPORT_STATES[state.state] || '');
    if (state.state === 'review' && review) {
      showCoverage();
      review.querySelector('[type=submit]').hidden = false;
    }
    if (working()) timer = setTimeout(poll, 2000);
  }
  async function poll() {
    if (!current()) return;
    try {
      const response = await fetchJSON(`${API}${state.id}/`);
      if (!current()) return;
      state = response.data;
      render();
    } catch {
      if (current()) {
        setStatus(S.ERROR_NETWORK, true);
        timer = setTimeout(poll, 5000);
      }
    }
  }
  async function send(action, body) {
    const key = JSON.stringify([state.id, action, body]);
    if (!transitions.has(key)) transitions.set(key, crypto.randomUUID());
    const response = await postJSON(`${API}${state.id}/${action}/`, {...body, nonce: transitions.get(key)});
    if (response.status >= 400) throw userError(response.data.message || S.ERROR_GENERIC);
    transitions.delete(key);
    state = response.data;
  }
  function showReview(metadata) {
    const content = cloneTemplate('tmpl-terrain-import-review');
    root = review = content.querySelector('.terrain-import-review');
    wireCancelButtons(content, modals.dismiss);
    review.onsubmit = async event => {
      event.preventDefault();
      if (busy || state.state !== 'review' || !review.reportValidity()) return;
      busy = true;
      const body = {...metadata, preference: review.elements.preference.value};
      showResult();
      try {
        await send('accept', body);
        if (current()) render();
      } catch (error) { if (current()) fail(error.userMessage || S.ERROR_NETWORK); }
      finally { busy = false; }
    };
    modals.show(content);
    review.querySelector('h2').focus({preventScroll: true});
  }
  files.onchange = () => {
    state = {id: crypto.randomUUID(), state: 'uploading', files: [...files.files].map(file => ({
      id: crypto.randomUUID(), name: file.name, size: file.size, offset: 0,
    })), result: {}};
    form.elements.name.value = defaultName(files.files[0]?.name);
  };
  form.onsubmit = async event => {
    event.preventDefault();
    if (busy || !form.reportValidity()) return;
    busy = true;
    const metadata = Object.fromEntries(['name', 'provider', 'acquired', 'epsg'].map(key => [key, form.elements[key].value]));
    const local = [...files.files];
    showReview(metadata);
    setStatus(S.TERRAIN_IMPORT_PROGRESS(fmtInt(0)));
    try {
      if (state.state === 'uploading') {
        const response = await postJSON(API, {id: state.id, files: state.files});
        if (!current()) return;
        if (response.status >= 400) throw userError(response.data.message || S.ERROR_GENERIC);
        state = response.data;
        for (const [index, entry] of state.files.entries()) {
          for (let offset = entry.offset; offset < entry.size; offset = entry.offset) {
            if (!current()) return;
            const response = await fetch(`${API}${state.id}/files/${entry.id}/?offset=${offset}`, {
              method: 'PUT', headers: {'X-CSRFToken': document.body.dataset.csrf, 'Content-Type': 'application/octet-stream'},
              body: local[index].slice(offset, offset + CHUNK), signal: controller.signal,
            });
            const data = await response.json();
            if (!current()) return;
            if (!response.ok) throw userError(data.message || S.ERROR_GENERIC);
            entry.offset = data.offset;
            const done = state.files.reduce((sum, item) => sum + item.offset, 0);
            const total = state.files.reduce((sum, item) => sum + item.size, 0);
            setStatus(S.TERRAIN_IMPORT_PROGRESS(fmtInt(Math.round(100 * done / total))));
          }
        }
      }
      await send('inspect', metadata);
      if (current()) render();
    } catch (error) { if (current()) fail(error.userMessage || S.ERROR_NETWORK); }
    finally { busy = false; }
  };
  modals.onDismiss(() => {
    controller.abort(); clearTimeout(timer); removeMap();
  });
}
