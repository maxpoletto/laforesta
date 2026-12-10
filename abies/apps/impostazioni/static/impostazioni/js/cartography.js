import { fetchJSON, fileToBase64, postJSON } from '../../base/js/api.js';
import { renderModalForm, showFormError } from '../../base/js/forms.js';
import { wireParcelMetadataGovernance } from '../../bosco/js/parcel-metadata.js';
import * as cache from '../../base/js/cache.js';
import { distanceMeters, sortFeaturesByArea } from '../../base/js/geo.js';
import { fmtInt } from '../../base/js/format.js';
import * as modals from '../../base/js/modals.js';
import { navigateWithParams } from '../../base/js/page-sync.js';
import { cloneTemplate } from '../../base/js/templates.js';
import { showConfirmModal, showHelpModal, wireCancelButtons } from '../../base/js/ui-widgets.js';
import * as S from '../../base/js/strings.js';
import { mapTypeName, mapTypeToken } from '../../base/js/map-common.js';
import { showRegionForm } from './region-form.js';
import { CartographyMap } from './cartography-map.js';
import { MapListState } from './map-list-state.js';
import { MapEditSession } from '../../base/js/map-edit-session.js';
import { wireDrawingImportTabs } from './cartography-import.js';
import { showTerrainData } from './terrain-data.js';
import {
  addSketchPoint, addSketchRun, cancelSketch, changeGeometry, hasActivePath,
  reduceActivePart, REDUCTION_STEP_M, undoEdit,
} from './draft-edits.js';
import { boundaryTargetMode, traceBetween, traceInsertion, vertexKey } from './boundary-targets.js';
import { boundaryVertexRemoval, detachBoundary, editBoundary, removeBoundaryVertex } from './parcel-boundaries.js';
import { updateInboxDot } from '../../ipso/js/inbox-status.js';

import {
  breakPart, canBreakPart, canJoinEndpoints, canRemoveVertex, handPart, insertVertex,
  joinEndpoints, moveVertex, removeVertex, rings,
} from './drawing-parts.js';

// Unsaved edits belong to this browser tab and compresa.
const drafts = new Map();
const listStates = new Map();
const API = '/api/impostazioni/cartography/';
const tab = 'cartografia';
const selectionKey = 'abies.cartography.region';
const terrainActive = state => state === 'queued' || state === 'running';
const versions = rows => rows.map(row => [row.id, row.version]).sort((a, b) => a[0] - b[0]);
const sourceLabel = row => [row.name, row.date, row.operator].filter(Boolean).join(' · ');

function fill(select, rows, label = row => row.name) {
  select.replaceChildren(...rows.map(row => new Option(label(row), String(row.id))));
}

function removeActivePart(draft) {
  const part = draft.parts[draft.active];
  if (draft.kind === 'parcel' && part.type === 'Polygon') detachBoundary(draft, part);
  draft.parts.splice(draft.active, 1);
  draft.active = Math.min(draft.active, draft.parts.length - 1);
}

export class CartographyEditor {
  constructor(panel) {
    this.panel = panel;
    this.life = new AbortController();
    this.generation = 0;
    this.region = panel.querySelector('#cartography-region');
    this.lists = {
      drawing: panel.querySelector('#cartography-drawings'),
      parcel: panel.querySelector('#cartography-parcels'),
      road: panel.querySelector('#cartography-roads'),
    };
    this.listStates = Object.fromEntries(Object.keys(this.lists).map(kind => [kind, new MapListState()]));
    this.mapControls = panel.querySelector('[data-role=map-controls]');
    this.listMenu = panel.querySelector('.cartography-list-menu');
    this.mapTools = this.mapControls.querySelector('[data-role=map-tools]');
    this.status = panel.querySelector('[role=status]');
    this.terrainStatus = panel.querySelector('[data-role=terrain-status]');
    this.buttons = Object.fromEntries([...panel.querySelectorAll('[data-action]')].map(b => [b.dataset.action, b]));
    const listen = (element, event, fn) => element.addEventListener(event, fn, {signal: this.life.signal});
    listen(this.region, 'change', () => this.navigate(this.region.value));
    for (const [kind, list] of Object.entries(this.lists)) {
      listen(panel.querySelector(`[data-map-filter=${kind}]`), 'input', event => {
        this.listStates[kind].filter = event.target.value;
        this.filterList(kind);
      });
      listen(list, 'scroll', () => { this.listStates[kind].scrollTop = list.scrollTop; });
    }
    listen(panel.querySelector('#cartography-sidebar'), 'click', e => {
      if (!this.busy && !e.target.closest('button, label, select, input, .map-workspace-list, .cartography-list-menu')) this.select(null);
    });
    listen(panel, 'click', e => {
      if (e.target.closest('.cartography-list-menu summary[aria-disabled=true]')) e.preventDefault();
      const button = e.target.closest('button[data-action]');
      if (button && !button.disabled && !this.busy) this.act(button);
    });
    listen(panel, 'change', e => {
      const input = e.target.closest('input[data-action]');
      if (input && !input.disabled && !this.busy) this.act(input);
    });
    listen(document, 'click', e => {
      if (!this.listMenu.contains(e.target)) this.listMenu.open = false;
    });
    listen(panel, 'keydown', e => {
      if (e.key === 'Escape' && this.listMenu.open) {
        this.listMenu.open = false;
        this.listMenu.querySelector('summary').focus();
        e.stopPropagation();
      }
    });
    this.ready = this.loadCatalog();
  }

  async loadCatalog(geo = cache.load('terreni')) {
    const [response, parcels] = await Promise.all([fetchJSON(API), geo]);
    if (this.life.signal.aborted) return;
    this.catalog = response.data;
    this.geo = sortFeaturesByArea(parcels);
    const lang = document.documentElement.lang;
    this.catalog.regions.sort((a, b) => a.name.localeCompare(b.name, lang));
    fill(this.region, this.catalog.regions);
  }

  navigate(id, mt = this.mt) {
    const params = new URLSearchParams({scheda: tab});
    if (id) params.set('c', id);
    if (mt) params.set('mt', mt);
    navigateWithParams('/impostazioni', params);
  }

  async open(params) {
    if (this.map && this.regionId === Number(params.c)) {
      this.mt = params.mt;
      this.map.parcels.wrapper.syncBasemap(mapTypeName(this.mt));
      return;
    }
    const generation = ++this.generation;
    try {
      await this.ready;
      if (!this.current(generation)) return;
      const regions = this.catalog.regions;
      const lastRegion = Number(sessionStorage.getItem(selectionKey));
      const region = regions.find(r => r.id === Number(params.c))
        || regions.find(r => r.id === lastRegion) || regions[0];
      this.mt = params.mt;
      if (!region) {
        this.busy = false;
        sessionStorage.removeItem(selectionKey);
        this.updateButtons();
        if (params.c) this.navigate(null);
        return;
      }
      sessionStorage.setItem(selectionKey, region.id);
      if (region.id === this.regionId && this.map) return;
      this.regionId = region.id;
      this.region.value = String(region.id);
      this.showRegionMap(region);
      this.state = null;
      this.draft = null;
      this.terrain = null;
      this.terrainPending = false;
      clearTimeout(this.terrainPoll);
      this.setTerrainMessage('');
      this.busy = false;
      this.status.textContent = '';
      this.updateButtons();
      await this.reload(generation);
      if (this.current(generation)) {
        this.map.fitRegion();
        if (params.fonte && !this.draft) {
          const drawing = this.state.drawings.find(d => d.source_id === Number(params.fonte));
          if (drawing) this.select('drawing', drawing.id, true);
        }
      }
    } catch (error) {
      if (this.current(generation)) modals.showError(S.ERROR_NETWORK);
    }
  }

  showRegionMap(region, preserveView = false) {
    if (!listStates.has(region.id)) listStates.set(region.id,
      Object.fromEntries(Object.keys(this.lists).map(kind => [kind, new MapListState()])));
    this.listStates = listStates.get(region.id);
    const initialView = preserveView && this.map ? {
      center: this.map.map.getCenter(), zoom: this.map.map.getZoom(),
    } : undefined;
    this.map?.destroy();
    this.map = new CartographyMap(this.panel.querySelector('#cartography-map'), this.geo, region.name,
      (kind, id) => this.select(kind, id, false, true), mapTypeName(this.mt), ll => this.place(ll), this.mapControls, initialView);
    this.map.parcels.wrapper.loadTerrain(region.id, mapTypeName(this.mt));
    this.map.map.on('basemapchange', e => this.navigate(region.id, mapTypeToken(e.name)));
    this.map.map.on('sidebartoggle', event => {
      if (event.visible && this.pendingReveal) this.revealRow(...this.pendingReveal);
    });
  }

  renderList(kind, rows) {
    const list = this.lists[kind];
    const state = this.listStates[kind];
    state.reconcile(rows);
    list.replaceChildren(...rows.map(row => {
      const item = cloneTemplate('tmpl-cartography-row').firstElementChild;
      item.dataset.kind = kind;
      item.dataset.id = row.id;
      item.dataset.name = row.name;
      const select = item.querySelector('[data-action=select-item]');
      select.title = row.name;
      select.querySelector('.map-workspace-list-label').textContent = row.name;
      const toggle = item.querySelector('[data-action=toggle-item]');
      toggle.title = S.CARTOGRAPHY_VISIBILITY(row.name);
      toggle.setAttribute('aria-label', toggle.title);
      const remove = item.querySelector('[data-action=remove-item]');
      remove.title = row.deleteBlock || S.CARTOGRAPHY_REMOVE_ITEM(row.name);
      remove.setAttribute('aria-label', remove.title);
      remove.toggleAttribute('data-unavailable', !!row.deleteBlock);
      return item;
    }));
    list.hidden = !rows.length;
    this.panel.querySelector(`[data-empty=${kind}]`).hidden = !!rows.length;
    this.panel.querySelector(`[data-map-filter=${kind}]`).value = state.filter;
    this.filterList(kind);
    list.scrollTop = state.scrollTop;
  }

  filterList(kind) {
    const list = this.lists[kind], state = this.listStates[kind];
    let count = 0;
    for (const row of list.children) {
      row.hidden = !state.matches(row.dataset.name);
      if (!row.hidden) count++;
    }
    list.hidden = !count;
    this.panel.querySelector(`[data-no-match=${kind}]`).hidden = !!count || !state.rows.length;
    this.updateListControls(kind);
  }

  updateListControls(kind) {
    const state = this.listStates[kind];
    const {count, chosen, totalChosen} = state.selection();
    const toggle = this.panel.querySelector(`.cartography-list-header[data-kind=${kind}] [data-action=toggle-group]`);
    toggle.closest('label').hidden = !state.rows.length;
    toggle.checked = state.groupVisible;
    toggle.disabled = !!this.busy || !state.rows.length;
    const controls = this.panel.querySelector(`.cartography-list-controls[data-kind=${kind}]`);
    controls.hidden = !state.rows.length;
    const choose = controls.querySelector('[data-action=choose-matching]');
    choose.disabled = !!this.busy || !state.groupVisible || !count;
    choose.checked = count > 0 && chosen === count;
    choose.indeterminate = chosen > 0 && chosen < count;
    controls.querySelector('[data-role=choose-label]').textContent = state.filter.trim()
      ? S.CARTOGRAPHY_LIST_RESULTS : S.CARTOGRAPHY_LIST_ALL;
    controls.querySelector('[data-role=choice-count]').textContent =
      S.CARTOGRAPHY_LIST_CHOSEN(fmtInt(totalChosen), fmtInt(state.rows.length));
  }

  revealRow(kind, id) {
    const list = this.lists[kind];
    const row = [...list.children].find(row => row.dataset.id === String(id));
    if (!row) return;
    const details = list.closest('details');
    if (details) details.open = true;
    if (this.listStates[kind].reveal(row.dataset.name)) {
      this.panel.querySelector(`[data-map-filter=${kind}]`).value = '';
      this.filterList(kind);
    }
    const outer = list.getBoundingClientRect(), inner = row.getBoundingClientRect();
    this.pendingReveal = outer.height ? null : [kind, id];
    if (!outer.height) return;
    if (inner.top < outer.top) list.scrollTop -= outer.top - inner.top;
    else if (inner.bottom > outer.bottom) list.scrollTop += inner.bottom - outer.bottom;
  }

  updateLists(locked) {
    for (const [kind, list] of Object.entries(this.lists)) {
      const state = this.listStates[kind];
      for (const item of list.children) {
        const id = item.dataset.id;
        for (const button of item.querySelectorAll('button')) {
          button.disabled = locked || button.hasAttribute('data-unavailable');
        }
        const choice = item.querySelector('[data-action=toggle-item]');
        choice.disabled = !!this.busy || !state.groupVisible;
        choice.checked = state.chosen(id);
        item.querySelector('[data-action=select-item]').setAttribute('aria-pressed',
          this.kind === kind && String(this.selected?.id) === id);
      }
      this.updateListControls(kind);
    }
    this.listMenu.hidden = !this.state?.drawings.length;
    this.listMenu.querySelector('summary').setAttribute('aria-disabled', this.buttons.clear.disabled);
    if (this.buttons.clear.disabled) this.listMenu.open = false;
  }

  applyVisibility() {
    for (const [kind, state] of Object.entries(this.listStates)) {
      for (const row of state.rows) this.map.setVisible(kind, row.id, state.visible(row.id));
    }
  }

  current(generation) {
    return !this.life.signal.aborted && this.generation === generation;
  }

  async reload(generation, selection, data = null) {
    if (!data) ({data} = await fetchJSON(API + this.regionId + '/'));
    if (!this.current(generation)) return;
    this.state = data;
    this.map.setParcelCatalog(data.parcels);
    if (!this.terrainPending) {
      this.terrainRequest = null;
      this.setTerrainStatus(data.terrain, generation);
    }
    const byName = (a, b) => a.name.localeCompare(b.name, document.documentElement.lang, {numeric: true});
    const parcels = new Map(data.parcels.map(row => [row.name, row]));
    const names = new Set([...this.map.parcelLayers.keys(), ...parcels.keys()]);
    this.renderList('parcel', [...names].map(name => ({
      id: parcels.get(name)?.id ?? 'unlinked:' + name, name, deleteBlock: !parcels.has(name) ? S.CARTOGRAPHY_PARCEL_UNLINKED
        : parcels.get(name).in_use ? S.CARTOGRAPHY_PARCEL_IN_USE : null,
    })).sort(byName));
    this.renderList('drawing', data.drawings.sort(byName));
    this.renderList('road', data.roads.sort(byName));
    this.draft = null;
    this.map.render(data);
    this.applyVisibility();
    const draft = drafts.get(this.regionId);
    if (draft) {
      const kind = draft.kind || 'drawing';
      const selection = draft.returnSelection ?? {kind, id: draft.id};
      this.select(selection.kind, selection.id);
      if (draft.returnSelection || this.selected) {
        this.startEdit(draft);
        return;
      }
    }
    drafts.delete(this.regionId);
    this.select(selection?.kind, selection?.id);
  }

  select(kind, id, frame = false, reveal = false) {
    if (!this.state || this.draft) return;
    this.kind = kind;
    const rows = kind === 'drawing' ? this.state.drawings : this.state.roads;
    const record = this.state.parcels.find(parcel => parcel.id === id);
    this.selected = kind === 'parcel' && (record || this.map.parcelLayers.has(this.map.parcelName(id)))
      ? {id, name: record?.name ?? this.map.parcelName(id), parcelId: record?.id} : rows.find(row => row.id === id);
    this.map.select(kind, this.selected);
    if (frame && this.selected) this.map.frame(kind, id);
    if ((reveal || frame) && this.selected) this.revealRow(kind, id);
    this.updateButtons();
  }

  updateButtons() {
    const b = this.buttons, draft = this.draft;
    const locked = !!(this.busy || draft);
    const drawing = this.state && this.kind === 'drawing' && this.selected;
    const parcel = this.state && this.kind === 'parcel' && this.selected;
    const road = this.state && this.kind === 'road' && this.selected;
    const parts = draft?.parts ?? drawing?.parts;
    b.edit.disabled = locked || !drawing;
    b['parcel-properties'].disabled = b.boundaries.disabled = locked || !parcel?.parcelId;
    b['parcel-properties'].title = b.boundaries.title = parcel && !parcel.parcelId ? S.CARTOGRAPHY_PARCEL_UNLINKED : '';
    b['road-properties'].disabled = b.points.disabled = locked || !road;
    const drawingTools = draft && !draft.tool;
    this.mapTools.hidden = !draft;
    b.line.hidden = !draft;
    b.polygon.hidden = draft?.kind === 'road';
    b.line.disabled = !!this.busy || !this.state;
    b.polygon.disabled = !!this.busy || !this.state;
    this.mapTools.querySelector('[data-role=draw-tools]').hidden = !drawingTools;
    const follow = b['follow-boundary'];
    follow.hidden = !boundaryTargetMode(draft);
    follow.disabled = !!this.busy || !draft?.traceReady;
    follow.setAttribute('aria-pressed', String(!!draft?.following));
    const singleLine = parts?.length === 1 && parts[0].type === 'LineString';
    const multipleLines = parts?.length > 1 && parts.every(piece => ['LineString', 'Point'].includes(piece.type));
    const promotableLine = singleLine && this.catalog?.road_types.length;
    const promotablePolygon = parts?.length && parts.every(piece => piece.type === 'Polygon');
    b.promote.disabled = !!this.busy || !!draft?.kind || !(promotableLine || promotablePolygon);
    b.promote.title = !draft?.kind && parts?.length && !promotableLine && !promotablePolygon
      ? (singleLine ? S.CARTOGRAPHY_PROMOTE_ROAD_TYPE
        : multipleLines ? S.CARTOGRAPHY_PROMOTE_MULTIPLE_LINES : S.CARTOGRAPHY_PROMOTE_GEOMETRY) : '';
    b.save.hidden = !draft || !!draft.tool || !!draft.returnSelection;
    b.save.disabled = !!this.busy || (!!draft?.kind && !draft.dirty);
    b.save.title = S.SAVE;
    b.cancel.hidden = !draft;
    b.undo.hidden = !draft;
    b.undo.disabled = !!this.busy || !draft?.history?.length;
    const activePart = draft?.parts?.[draft.active];
    const selectedVertex = !draft?.join && !draft?.following && draft?.vertex;
    const canRemove = selectedVertex && (draft.kind === 'parcel' && activePart?.type === 'Polygon'
      ? !!boundaryVertexRemoval(draft, selectedVertex.ring, selectedVertex.index)
      : canRemoveVertex(activePart, selectedVertex.ring, selectedVertex.index));
    const drawingPath = hasActivePath(draft);
    const canRemovePart = !selectedVertex && !draft?.join && !draft?.following && !draft?.tool && !!activePart;
    const remove = b['remove-vertex'];
    const editingVertices = draft && !draft.tool && !draft.returnSelection;
    const reduce = b['reduce-vertices'];
    reduce.hidden = !editingVertices || draft?.kind === 'parcel';
    reduce.disabled = !!this.busy || !drawingPath;
    reduce.title = S.CARTOGRAPHY_REDUCE_VERTICES(fmtInt((draft?.reduction?.spacing ?? 0) + REDUCTION_STEP_M));
    remove.hidden = !editingVertices;
    remove.disabled = !!this.busy || !(canRemove || canRemovePart);
    const removeLabel = canRemovePart
      ? (activePart.type === 'Polygon' ? S.CARTOGRAPHY_REMOVE_POLYGON
        : activePart.type === 'Point' ? S.CARTOGRAPHY_REMOVE_POINT : S.CARTOGRAPHY_REMOVE_LINE)
      : S.CARTOGRAPHY_REMOVE_VERTEX;
    remove.title = selectedVertex && !canRemove ? S.CARTOGRAPHY_VERTEX_REQUIRED : removeLabel;
    remove.setAttribute('aria-label', removeLabel);
    b['join-link'].hidden = remove.hidden;
    b['break-link'].hidden = remove.hidden;
    b['break-link'].disabled = b['break-link'].hidden || !!this.busy || !selectedVertex
      || !canBreakPart(activePart, selectedVertex.ring, selectedVertex.index);
    b['join-link'].disabled = !!this.busy || !editingVertices || !!draft?.following
      || !canJoinEndpoints(draft.parts, {close: draft.kind !== 'road'});
    b['join-link'].setAttribute('aria-pressed', String(!!draft?.join));
    b.finish.hidden = draft?.tool !== 'LineString';
    b.finish.disabled = !!this.busy || !draft?.tool || draft.vertices.length < 2;
    b.cancel.disabled = !!this.busy;
    b.clear.disabled = locked || !this.state?.drawings.length;
    b['new-drawing'].disabled = b['open-import'].disabled = locked || !this.state;
    b['new-region'].disabled = locked;
    b['terrain-data'].disabled = locked;
    this.updateTerrainButton();
    b['edit-region'].disabled = locked || !this.state;
    this.region.disabled = locked;
    this.updateLists(locked);
  }

  updateTerrainButton() {
    const button = this.buttons['refresh-terrain'];
    const disabled = !!(this.busy || this.draft || this.terrainPending || !this.terrain?.available
      || terrainActive(this.terrain?.state));
    const title = this.terrain && !this.terrain.available ? S.TERRAIN_REFRESH_NO_PARCELS : '';
    if (button.disabled !== disabled) button.disabled = disabled;
    if (button.title !== title) button.title = title;
  }

  setTerrainMessage(message) {
    if (this.terrainStatus.textContent !== message) this.terrainStatus.textContent = message;
  }

  scheduleTerrainPoll(generation) {
    clearTimeout(this.terrainPoll);
    this.terrainPoll = setTimeout(() => this.refreshTerrainStatus(generation),
      terrainActive(this.terrain?.state) ? 5000 : 30000);
  }

  setTerrainStatus(data, generation) {
    this.terrain = data;
    this.setTerrainMessage(data.message);
    this.scheduleTerrainPoll(generation);
    this.map?.parcels.wrapper.loadTerrain(this.regionId, mapTypeName(this.mt));
  }

  async refreshTerrainStatus(generation, enqueue = false) {
    if (!this.current(generation) || (this.terrainPending && !enqueue)) return;
    const request = this.terrainRequest = Symbol();
    const current = () => this.current(generation) && this.terrainRequest === request;
    clearTimeout(this.terrainPoll);
    const url = `${API}${this.regionId}/terrain/`;
    if (enqueue) {
      this.terrainPending = true;
      this.updateTerrainButton();
    }
    try {
      const {data, status: code} = enqueue ? await postJSON(url, {}) : await fetchJSON(url);
      if (!current()) return;
      if (code >= 400) {
        this.setTerrainMessage(data.message || S.ERROR_GENERIC);
        this.scheduleTerrainPoll(generation);
        return;
      }
      this.setTerrainStatus(data, generation);
    } catch {
      if (current()) {
        this.setTerrainMessage(S.ERROR_NETWORK);
        this.scheduleTerrainPoll(generation);
      }
    } finally {
      if (current()) {
        this.terrainPending = false;
        this.updateTerrainButton();
      }
    }
  }

  startEdit(draft) {
    const restoring = draft.lease && draft.lease !== this.lease;
    draft.lease ??= this.lease;
    if (draft.lease) this.bindLease(draft.lease);
    this.draft = draft;
    drafts.set(this.regionId, draft);
    this.refreshEdit();
    if (restoring) draft.lease.ensure().catch(() => {});
  }

  bindLease(lease) {
    this.lease = lease;
    let showedError = !!lease.error;
    lease.onChange = () => {
      if (this.life.signal.aborted || this.lease !== lease) return;
      if (lease.error || showedError) {
        this.status.classList.toggle('form-error', !!lease.error);
        this.status.textContent = lease.error || S.CARTOGRAPHY_DRAG;
      }
      showedError = !!lease.error;
    };
  }

  async acquireEdit() {
    const generation = this.generation;
    const selection = {kind: this.kind, id: this.selected?.id};
    const lease = new MapEditSession(this.regionId);
    this.busy = true;
    this.updateButtons();
    try {
      this.map?.parcels.wrapper.loadTerrain(this.regionId);
      const snapshot = await lease.acquire();
      if (!this.current(generation)) { await lease.close(); return false; }
      this.bindLease(lease);
      const geo = sortFeaturesByArea(snapshot.geo);
      const region = this.catalog.regions.find(region => region.id === this.regionId);
      Object.assign(region, snapshot.workspace.region);
      this.catalog.road_types = snapshot.workspace.road_types;
      fill(this.region, this.catalog.regions);
      this.region.value = String(this.regionId);
      if (JSON.stringify(geo) !== JSON.stringify(this.geo)) this.map.updateParcels(geo, region.name);
      this.geo = geo;
      await this.reload(generation, selection, snapshot.workspace);
      if (selection.id != null && !this.selected) {
        await lease.close();
        this.lease = null;
        this.status.textContent = S.CARTOGRAPHY_STALE;
        return false;
      }
      return true;
    } catch (error) {
      await lease.close();
      if (this.current(generation)) modals.showError(error.userMessage || S.ERROR_NETWORK);
      return false;
    } finally {
      if (this.current(generation)) { this.busy = false; this.updateButtons(); }
    }
  }

  trackModalLease() {
    const lease = this.lease;
    modals.onDismiss(reason => {
      if (reason === 'confirm') return;
      if (!this.draft && this.lease === lease) {
        this.lease = null;
        lease?.close();
      }
    });
  }

  selectPart(index, vertex = null) {
    if (this.draft.active !== index) delete this.draft.reduction;
    this.draft.active = index;
    this.draft.vertex = vertex;
    this.draft.join = null;
    this.draft.following = false;
    if (!this.draft.tool) this.draft.traceReady = !!vertex;
    this.refreshEdit();
  }

  changeParts(change, vertex) {
    const d = this.draft;
    if (changeGeometry(d, change)) this.selectPart(d.active, vertex);
  }

  place(ll) {
    if (!this.draft) return false;
    if (this.draft.tool) this.placeSketchPoint([ll.wrap().lng, ll.lat]);
    else if (!this.busy && !this.draft.join && !this.draft.following) this.selectPart(-1);
    return true;
  }

  placeSketchPoint(point, atBoundary = false) {
    const d = this.draft;
    if (this.busy || d.following || !addSketchPoint(d, point)) return;
    d.traceReady = atBoundary;
    this.refreshEdit();
  }

  traceAnchor() {
    const d = this.draft;
    if (!d.traceReady) return null;
    if (d.tool === 'Polygon') return d.vertices.at(-1);
    const {ring, index} = d.vertex;
    return rings(d.parts[d.active])[ring][index];
  }

  tracePlan(from, target) {
    const d = this.draft;
    let allows;
    if (d.tool) {
      const placed = new Set(d.vertices.map(vertexKey));
      // The trace may end at the first vertex and close the sketch.
      const first = vertexKey(d.vertices[0]);
      allows = path => path.slice(1).every((point, index) => {
        const key = vertexKey(point);
        return !placed.has(key) || (key === first && index === path.length - 2
          && d.vertices.length + path.length - 2 >= 3);
      });
    } else {
      const {ring, index} = d.vertex;
      const boundary = rings(d.parts[d.active])[ring];
      allows = path => !!traceInsertion(boundary, index, path);
    }
    return traceBetween(from, target, allows);
  }

  selectBoundaryTarget(point, path) {
    if (this.busy) return;
    const d = this.draft;
    if (d.following) {
      if (!path) {
        this.status.textContent = S.CARTOGRAPHY_FOLLOW_UNAVAILABLE;
        return;
      }
      if (d.tool) {
        const close = vertexKey(d.vertices[0]) === vertexKey(point);
        addSketchRun(d, path.slice(1, close ? -1 : undefined));
        d.following = d.traceReady = false;
        if (close) this.finishSketch();
        else this.refreshEdit();
      } else {
        const {ring, index} = d.vertex;
        const insertion = traceInsertion(rings(d.parts[d.active])[ring], index, path);
        if (!insertion.points.length) {
          d.following = d.traceReady = false;
          this.refreshEdit();
          return;
        }
        this.changeParts(draft => {
          for (const [offset, coord] of insertion.points.entries()) {
            editBoundary(draft, 'insert', ring, insertion.index + offset, coord);
          }
        });
      }
    } else if (d.tool === 'Polygon') {
      this.placeSketchPoint(point, true);
    } else if (d.vertex) {
      this.editVertex('move', d.vertex.ring, d.vertex.index, point, true);
    }
  }

  finishSketch() {
    const d = this.draft;
    if (this.busy || !d?.tool || d.following || d.vertices.length < (d.tool === 'Polygon' ? 3 : 2)) return;
    const part = handPart(d.tool, d.vertices);
    if (d.returnSelection) {
      d.completedSketch = part;
      this.refreshEdit();
      this.form('tmpl-cartography-drawing', (body, form) => this.write('create', {...body, parts: [part]}, form));
      modals.onDismiss(() => {
        delete d.completedSketch;
        if (this.draft === d && !this.life.signal.aborted) this.refreshEdit();
      });
    } else {
      this.changeParts(draft => {
        delete draft.tool;
        delete draft.vertices;
        if (draft.kind === 'parcel' && part.type === 'Polygon') draft.added.push(part);
        draft.parts.push(part);
        draft.active = draft.parts.length - 1;
      });
    }
  }

  refreshEdit() {
    const d = this.draft;
    this.status.classList.remove('form-error');
    this.status.textContent = d.following ? S.CARTOGRAPHY_FOLLOW_TARGET
      : d.join ? (d.join.first ? S.CARTOGRAPHY_JOIN_SECOND : S.CARTOGRAPHY_JOIN_FIRST)
      : d.tool === 'Polygon' ? S.CARTOGRAPHY_PLACE_POLYGON
      : d.tool ? S.CARTOGRAPHY_PLACE
      : d.returnSelection ? S.CARTOGRAPHY_CHOOSE_TOOL
      : d.reduction ? S.CARTOGRAPHY_REDUCTION_SPACING(fmtInt(d.reduction.spacing))
      : d.parts.length ? S.CARTOGRAPHY_DRAG : S.CARTOGRAPHY_EMPTY_EDIT;
    this.map.edit(d, {
      vertex: d.vertex,
      selectVertex: (ring, index, shared) => {
        if (d.following) return;
        d.vertex = {ring, index};
        d.traceReady = shared;
        this.updateButtons();
      },
      selectPart: i => this.selectPart(i), place: ll => this.place(ll),
      finish: () => this.finishSketch(),
      anchor: () => this.traceAnchor(),
      rearm: () => { d.traceReady = true; this.refreshEdit(); },
      trace: (from, target) => this.tracePlan(from, target),
      snap: (point, path) => this.selectBoundaryTarget(point, path),
      endpoint: (part, index) => this.selectEndpoint(part, index),
      move: (r, i, pt, snapped) => this.editVertex('move', r, i, pt, snapped),
      insert: (r, i, pt) => this.editVertex('insert', r, i, pt),
    });
    this.updateButtons();
    if (this.lease?.error) {
      this.status.textContent = this.lease.error;
      this.status.classList.add('form-error');
    }
  }

  editVertex(operation, ring, index, point, snapped = false) {
    if (this.busy) return;
    const d = this.draft;
    if (operation === 'move' && vertexKey(rings(d.parts[d.active])[ring][index]) === vertexKey(point)) return;
    this.changeParts(draft => {
      if (draft.kind === 'parcel' && draft.parts[draft.active].type === 'Polygon') {
        editBoundary(draft, operation, ring, index, point);
      } else {
        const edit = operation === 'move' ? moveVertex : insertVertex;
        edit(draft.parts[draft.active], ring, index, point);
      }
    }, snapped ? {ring, index} : null);
  }

  removeSelection() {
    const d = this.draft;
    if (!d.vertex) {
      if (!d.join && !d.tool && d.parts[d.active]) this.changeParts(removeActivePart);
      return;
    }
    const {ring, index} = d.vertex;
    const part = d.parts[d.active];
    if (d.kind === 'parcel' && part.type === 'Polygon') {
      const removal = boundaryVertexRemoval(d, ring, index);
      if (removal) this.changeParts(draft => removeBoundaryVertex(draft, ring, index, removal));
    } else if (canRemoveVertex(part, ring, index)) {
      this.changeParts(draft => {
        if (removeVertex(part, ring, index) === null) removeActivePart(draft);
      });
    }
  }

  saveFeature(kind, action) {
    const {id, version, parts} = this.draft;
    if (kind === 'road' && parts.length && (parts.length !== 1 || parts[0].type !== 'LineString')) {
      modals.showError(S.CARTOGRAPHY_ROAD_NEEDS_LINE);
      return;
    }
    if (parts.length) {
      this.write(action, {id, version, parts});
    } else {
      showConfirmModal(S.DELETE_REFERENCE_CONFIRM(this.selected.name),
        () => this.write(`remove-${kind}`, {id, version}));
    }
  }

  breakSelectedPart() {
    const d = this.draft;
    const {ring, index} = d.vertex;
    const part = d.parts[d.active], pieces = breakPart(part, ring, index);
    if (!pieces) return;
    this.changeParts(draft => {
      if (draft.kind === 'parcel' && part.type === 'Polygon') detachBoundary(draft, part);
      draft.parts.splice(draft.active, 1, ...pieces);
      draft.active += ring;
    });
  }

  selectEndpoint(part, index) {
    const d = this.draft;
    if (this.busy || !d?.join) return;
    const second = {part, index};
    const first = d.join.first;
    if (!first) {
      d.join.first = second;
      this.refreshEdit();
      return;
    }
    if (first.part === part && first.index === index) {
      d.join.first = null;
      this.refreshEdit();
      return;
    }
    this.changeParts(draft => {
      const joined = joinEndpoints(draft.parts, first, second, {close: draft.kind !== 'road'});
      if (joined === null) {
        this.status.textContent = draft.kind === 'road' ? S.CARTOGRAPHY_JOIN_ROAD : S.CARTOGRAPHY_JOIN_NEEDS_VERTICES;
        return false;
      }
      draft.active = joined;
      const result = draft.parts[joined];
      if (draft.kind === 'parcel' && result.type === 'Polygon') draft.added.push(result);
    });
  }

  async loadParcel(row, view) {
    const generation = this.generation;
    this.busy = true;
    this.updateButtons();
    try {
      const {data} = await fetchJSON(`${API}${this.regionId}/parcels/${row.parcelId}/${view}/`);
      if (this.current(generation)) return data;
    } catch {
      if (this.current(generation)) modals.showError(S.ERROR_NETWORK);
    } finally {
      if (this.current(generation)) { this.busy = false; this.updateButtons(); }
    }
  }

  async editBoundaries(row) {
    const data = await this.loadParcel(row, 'boundaries');
    if (!data) return;
    const {features, review} = data;
    const parts = features.filter(feature => feature.parcel_id === row.parcelId).flatMap(feature => feature.parts);
    this.startEdit({kind: 'parcel', id: row.id, name: row.name, parcelId: row.parcelId, features, review,
      parts, active: 0, edits: [], added: [], neighbors: []});
  }

  wireProperties(form, kind, id, version) {
    this.trackModalLease();
    const name = form.elements.name;
    const oldName = name.value;
    const rename = form.elements.confirm_rename;
    const submit = form.querySelector('[type=submit]');
    form.querySelector('[data-action=cancel]').onclick = modals.dismiss;
    if (rename) {
      name.oninput = () => {
        const changed = name.value.trim() !== oldName;
        rename.closest('.form-row').hidden = !changed;
        rename.required = changed;
        rename.checked = false;
      };
    }
    form.onsubmit = async event => {
      event.preventDefault();
      if (!form.reportValidity()) return;
      const values = Object.fromEntries(new FormData(form));
      if (rename) values.confirm_rename = rename.checked;
      submit.disabled = true;
      try { await this.write(`${kind}-properties`, {...values, id, version}, form); }
      finally { submit.disabled = false; }
    };
    name.focus();
  }

  async showParcelProperties(row) {
    const data = await this.loadParcel(row, 'properties');
    if (!data) return;
    const form = renderModalForm(data.html);
    wireParcelMetadataGovernance(form);
    this.wireProperties(form, 'parcel', row.parcelId, Number(form.elements.version.value));
  }

  showRoadProperties(row) {
    const form = cloneTemplate('tmpl-cartography-road').querySelector('form');
    form.querySelector('h2').textContent = S.CARTOGRAPHY_ROAD_PROPERTIES;
    form.querySelector('[type=submit]').textContent = S.SAVE;
    const types = [...this.catalog.road_types];
    if (!types.some(type => type.id === row.road_type_id)) {
      types.push({id: row.road_type_id, name: row.road_type__name});
    }
    fill(form.elements.road_type_id, types);
    form.elements.road_type_id.value = row.road_type_id;
    form.elements.name.value = row.name;
    modals.show(form);
    this.wireProperties(form, 'road', row.id, row.version);
  }

  form(template, submit) {
    const form = cloneTemplate(template).querySelector('form');
    const select = form.querySelector('select');
    if (select) fill(select, this.catalog.road_types);
    form.querySelector('[data-action=cancel]').onclick = modals.dismiss;
    form.onsubmit = async event => {
      event.preventDefault();
      if (!form.reportValidity()) return;
      const body = Object.fromEntries(new FormData(form));
      const button = form.querySelector('[type=submit]');
      button.disabled = true;
      try { await submit(body, form); }
      finally { if (form.isConnected) button.disabled = false; }
    };
    modals.show(form);
    this.trackModalLease();
    form.querySelector('input').focus();
  }

  async promoteParcel(drawing) {
    const generation = this.generation;
    this.busy = true;
    this.updateButtons();
    try {
      const {data} = await fetchJSON(API + this.regionId + '/parcel-form/');
      if (!this.current(generation)) return;
      const form = renderModalForm(data.html);
      this.trackModalLease();
      wireParcelMetadataGovernance(form);
      const select = form.elements.parcel_id;
      const fields = form.querySelector('fieldset');
      if (select) select.onchange = () => { fields.hidden = fields.disabled = !!select.value; };
      form.querySelector('[data-action=cancel]').onclick = modals.dismiss;
      form.onsubmit = async event => {
        event.preventDefault();
        const body = Object.fromEntries(new FormData(form));
        await this.write('parcel', {...body, id: drawing.id, version: drawing.version, parts: drawing.parts,
          parcel_version: select?.selectedOptions[0]?.dataset.version}, form);
      };
      (select || form.elements.name).focus();
    } catch {
      if (this.current(generation)) modals.showError(S.ERROR_NETWORK);
    } finally {
      if (this.current(generation)) { this.busy = false; this.updateButtons(); }
    }
  }

  showImport() {
    const generation = this.generation;
    const modal = cloneTemplate('tmpl-cartography-import').firstElementChild;
    const uploads = modal.querySelector('#cartography-uploads');
    const sources = modal.querySelector('#cartography-sources');
    fill(uploads, this.state.uploads, sourceLabel);
    fill(sources, this.state.sources, sourceLabel);
    const regionId = this.regionId;
    wireDrawingImportTabs(modal, {
      current: () => modal.isConnected && this.current(generation),
      save: (action, body, form) => this.write(action, body, form),
      saveFiles: (entries, current, report) => this.importFiles(entries, current, report),
      loadSurveys: async () => (await fetchJSON(`${API}${regionId}/surveys/`)).data.surveys,
    });
    wireCancelButtons(modal, modals.dismiss);
    const ipso = modal.querySelector('.modal-tab-body[data-path=ipso]');
    for (const button of ipso.querySelectorAll('[data-action]:not([data-action=cancel])')) {
      const {action} = button.dataset;
      const select = action === 'import' ? uploads : sources;
      button.disabled = !select.options.length;
      button.onclick = () => {
        const id = Number(select.value);
        modals.dismiss();
        if (!this.current(generation)) return;
        if (action === 'forget') {
          const source = this.state.sources.find(row => row.id === id);
          showConfirmModal(S.CARTOGRAPHY_FORGET(source.name), () => {
            if (this.current(generation)) return this.write(action, {source_id: id});
          });
        } else {
          this.write(action, action === 'import' ? {upload_id: id} : {source_id: id});
        }
      };
    }
    modals.show(modal);
    (uploads.options.length ? uploads : sources.options.length ? sources
      : ipso.querySelector('[data-action=cancel]')).focus();
  }

  async act(button) {
    const {action} = button.dataset;
    const target = button.closest('[data-kind]')?.dataset;
    let row = this.selected;
    if (!this.draft && ['edit-region', 'parcel-properties', 'road-properties', 'boundaries',
      'points', 'new-drawing', 'edit', 'promote'].includes(action)) {
      if (!await this.acquireEdit()) return;
      row = this.selected;
    }
    switch (action) {
      case 'open-help':
        showHelpModal('tmpl-cartography-help', button);
        break;
      case 'refresh-terrain':
        this.refreshTerrainStatus(this.generation, true);
        break;
      case 'terrain-data':
        showTerrainData(this.regionId);
        break;
      case 'select-item':
        this.select(target.kind, target.id.startsWith('unlinked:') ? target.id : Number(target.id), true);
        break;
      case 'toggle-item':
      case 'choose-matching':
      case 'toggle-group': {
        const {kind, id} = target;
        const state = this.listStates[kind];
        if (action === 'toggle-item') state.setChosen(id, button.checked);
        else if (action === 'toggle-group') state.groupVisible = button.checked;
        else state.setMatching(button.checked);
        this.applyVisibility();
        if (this.draft) this.refreshEdit();
        else this.map.select(this.kind, this.selected);
        this.updateButtons();
        break;
      }
      case 'new-region':
      case 'edit-region': {
        const generation = this.generation;
        this.busy = true;
        this.updateButtons();
        try {
          await showRegionForm(API, action === 'new-region' ? null : this.regionId,
            () => this.current(generation), id => { this.lease = null; return this.regionChanged(id); }, this.lease);
        } finally {
          if (this.current(generation)) { this.busy = false; this.updateButtons(); }
        }
        break;
      }
      case 'parcel-properties':
        await this.showParcelProperties(row);
        break;
      case 'road-properties':
        this.showRoadProperties(row);
        break;
      case 'boundaries':
        await this.editBoundaries(row);
        break;
      case 'points':
        this.startEdit({kind: 'road', id: row.id, version: row.version,
          parts: [structuredClone(row.geometry)], active: 0});
        break;
      case 'open-import':
        this.showImport();
        break;
      case 'new-drawing':
        this.startEdit({parts: [], active: 0, returnSelection: {kind: this.kind, id: row?.id}});
        break;
      case 'line':
      case 'polygon':
        Object.assign(this.draft, {
          tool: action === 'line' ? 'LineString' : 'Polygon', vertices: [], vertex: null, join: null,
          traceReady: false, following: false,
        });
        this.refreshEdit();
        break;
      case 'follow-boundary':
        this.draft.following = !this.draft.following;
        this.refreshEdit();
        break;
      case 'edit':
        this.startEdit({id: row.id, version: row.version, parts: structuredClone(row.parts), active: 0});
        break;
      case 'reduce-vertices':
        if (reduceActivePart(this.draft, distanceMeters)) this.selectPart(this.draft.active);
        break;
      case 'break-link':
        this.breakSelectedPart();
        break;
      case 'join-link':
        this.draft.join = this.draft.join ? null : {first: null};
        this.draft.vertex = null;
        this.draft.traceReady = false;
        this.refreshEdit();
        break;
      case 'remove-vertex':
        this.removeSelection();
        break;
      case 'undo': {
        const d = this.draft;
        if (undoEdit(d)) this.selectPart(d.active, d.vertex);
        break;
      }
      case 'cancel': {
        const d = this.draft;
        const selection = d.returnSelection ?? {kind: d.kind || 'drawing', id: d.id};
        const message = d.kind === 'parcel' ? S.CARTOGRAPHY_CANCEL_BOUNDARIES :
          d.kind === 'road' ? S.CARTOGRAPHY_CANCEL_POINTS : S.CARTOGRAPHY_CANCEL;
        showConfirmModal(message, async () => {
          if (d.tool && !d.returnSelection) {
            cancelSketch(d);
            this.refreshEdit();
            return;
          }
          drafts.delete(this.regionId);
          this.draft = null;
          this.busy = true;
          await this.lease?.close();
          this.lease = null;
          this.busy = false;
          if (this.life.signal.aborted) return;
          this.map.render(this.state);
          this.applyVisibility();
          this.select(selection.kind, selection.id);
          this.status.textContent = '';
          if (d.refreshOnCancel) {
            try { await this.reload(this.generation, selection); }
            catch { modals.showError(S.ERROR_NETWORK); }
          }
        }, {confirmLabel: S.CARTOGRAPHY_DISCARD});
        break;
      }
      case 'save': {
        const {kind, parcelId, review, edits, added, parts} = this.draft;
        if (kind !== 'parcel') {
          this.saveFeature(kind || 'drawing', kind === 'road' ? 'road-points' : 'adjust');
          break;
        }
        const save = () => this.write('parcel-boundaries', {id: parcelId, review, edits, added});
        if (parts.some(part => part.type !== 'Polygon')) {
          showConfirmModal(S.CARTOGRAPHY_SAVE_OPEN_BOUNDARIES, save, {confirmLabel: S.SAVE, intent: 'confirm'});
        } else {
          save();
        }
        break;
      }
      case 'finish':
        this.finishSketch();
        break;
      case 'promote': {
        const drawing = this.draft || row;
        if (drawing.parts[0].type === 'Polygon') {
          await this.promoteParcel(drawing);
          break;
        }
        this.form('tmpl-cartography-road', (body, form) => this.write('road', {
          ...body, id: drawing.id, version: drawing.version, parts: drawing.parts,
        }, form));
        break;
      }
      case 'remove-item': {
        const {kind, id} = target;
        const item = kind === 'parcel' ? this.state.parcels.find(parcel => parcel.id === Number(id))
          : this.state[kind === 'road' ? 'roads' : 'drawings'].find(entry => entry.id === Number(id));
        showConfirmModal(S.DELETE_REFERENCE_CONFIRM(item.name),
          () => this.write(`remove-${kind}`, {id: item.id, version: item.version}));
        break;
      }
      case 'clear': {
        this.listMenu.open = false;
        const snapshot = versions(this.state.drawings);
        const name = this.region.selectedOptions[0].textContent;
        showConfirmModal(S.CARTOGRAPHY_CLEAR(name, snapshot.length), () => this.write(action, {versions: snapshot}));
        break;
      }

    }
  }

  async regionChanged(id) {
    const generation = ++this.generation;
    this.busy = true;
    this.updateButtons();
    try {
      await this.loadCatalog(cache.get('terreni') || cache.load('terreni'));
      if (!this.current(generation)) return;
      this.map?.destroy();
      this.map = this.state = this.selected = this.regionId = null;
      for (const kind of Object.keys(this.lists)) this.renderList(kind, []);
      this.status.textContent = '';
      this.navigate(id || this.catalog.regions[0]?.id);
    } catch {
      if (this.current(generation)) modals.showError(S.ERROR_NETWORK);
    } finally {
      if (this.current(generation)) { this.busy = false; this.updateButtons(); }
    }
  }

  async importFiles(entries, current, report) {
    if (this.busy || !current()) return;
    const generation = this.generation;
    const url = `${API}${this.regionId}/import-file/`;
    const firstImport = !this.state.drawings.length && !this.state.roads.length && !this.map.parcelLayers.size;
    this.busy = true;
    this.updateButtons();
    try {
      for (const entry of entries) {
        if (!current()) break;
        if (entry.error) { report(); continue; }
        const {blob, format, name, epsg, nonce} = entry;
        let message;
        if (!['geojson', 'gpx', 'dxf', 'shp'].includes(format)) {
          message = S.CARTOGRAPHY_IMPORT_FILE_TYPE;
        } else {
          try {
            const file = await fileToBase64(blob);
            const prj = entry.prj ? await fileToBase64(entry.prj) : undefined;
            if (!current()) break;
            const {data, status} = await postJSON(url, {file, format, name, epsg, nonce, prj});
            if (status >= 400) message = data.message || S.ERROR_GENERIC;
            else {
              entry.drawingId = data.drawing_id;
              entry.warnings = data.warnings || [];
            }
          } catch {
            message = S.CARTOGRAPHY_IMPORT_FILE_UNCONFIRMED;
          }
        }
        entry.error = message;
        if (current()) report();
      }
      const ids = entries.map(entry => entry.drawingId).filter(Boolean);
      if (this.current(generation) && ids.length) {
        await this.reload(generation, {kind: 'drawing', id: ids.at(-1)});
        if (this.current(generation)) {
          this.map.fitDrawings(ids, firstImport);
          this.status.textContent = S.CARTOGRAPHY_IMPORT_COUNT(ids.length);
        }
      }
    } finally {
      if (this.current(generation)) { this.busy = false; this.updateButtons(); }
    }
  }

  async write(action, body, form = null) {
    if (this.busy || this.life.signal.aborted) return;
    const generation = this.generation;
    const regionId = this.regionId, submitted = this.draft;
    this.busy = true;
    this.updateButtons();
    try {
      const path = this.regionId + '/' + action;
      const key = JSON.stringify([path, body]);
      const nonce = this.pendingWrite?.key === key ? this.pendingWrite.nonce : crypto.randomUUID();
      // A lost response can follow a successful commit. Keep its receipt
      // token available until the editor has processed a definite outcome.
      this.pendingWrite = {key, nonce};
      const lease = this.lease;
      const {data, status} = lease && !lease.closed
        ? await lease.postMutation(API + path + '/', {...body, nonce})
        : await postJSON(API + path + '/', {...body, nonce});
      if (status >= 400) {
        if (status < 500) this.pendingWrite = null;
        if (this.current(generation)) {
          if (form?.isConnected) {
            showFormError(form, data.message || S.ERROR_GENERIC);
          } else {
            if (this.draft) this.draft.refreshOnCancel = true;
            else await this.reload(generation);
            modals.showError(data.message || S.ERROR_GENERIC);
          }
        }
        return;
      }
      cache.applyResponseChanges(data);
      if (lease?.closed && this.lease === lease) this.lease = null;
      if (action === 'import') updateInboxDot(data);
      if (['adjust', 'road', 'create', 'parcel', 'road-points', 'parcel-boundaries',
        'remove-drawing', 'remove-road'].includes(action) && drafts.get(regionId) === submitted) {
        drafts.delete(regionId);
      }
      if (!this.current(generation)) return;
      if (form?.isConnected) modals.dismiss();
      let selection = data.drawing_id && {kind: 'drawing', id: data.drawing_id};
      if (action === 'adjust') selection = {kind: 'drawing', id: body.id};
      if (data.road_id) selection = {kind: 'road', id: data.road_id};
      if (data.parcel_id || data.parcel_map_changed) {
        const geo = await cache.load('terreni');
        if (!this.current(generation)) return;
        this.geo = sortFeaturesByArea(geo);
        this.showRegionMap(this.catalog.regions.find(region => region.id === this.regionId), true);
        if (data.parcel_id) selection = {kind: 'parcel', id: data.parcel_id};
      }
      const firstImport = !this.state.drawings.length && !this.state.roads.length
        && !this.map.parcelLayers.size;
      await this.reload(generation, selection);
      if (!this.current(generation)) return;
      if (!this.draft) this.status.textContent = data.added == null ? '' : S.CARTOGRAPHY_IMPORT_COUNT(data.added);
      if (data.parcel_id) this.map.frame('parcel', data.parcel_id);
      if (data.added) this.map.fitSource(this.state.drawings, data.source_id || body.source_id, firstImport);
      if (action === 'import-survey') {
        this.map.frame('drawing', data.drawing_id, firstImport);
      }
      this.pendingWrite = null;
    } catch (error) {
      if (this.current(generation)) {
        if (form?.isConnected) showFormError(form, error.userMessage || S.ERROR_NETWORK);
        else modals.showError(error.userMessage || S.ERROR_NETWORK);
      }
    } finally {
      if (this.current(generation)) { this.busy = false; this.updateButtons(); }
    }
  }

  destroy() {
    clearTimeout(this.terrainPoll);
    this.life.abort();
    if (this.lease && !this.draft) this.lease.close();
    if (this.lease) this.lease.onChange = null;
    this.map?.destroy();
  }
}
