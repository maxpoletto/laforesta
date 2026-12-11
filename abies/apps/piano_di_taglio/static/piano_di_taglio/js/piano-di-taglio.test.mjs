import { csvImportTemplate } from '../../../../../test/js-csv-modal.mjs';
import { copyGeodesicVendor } from '../../../../../test/js-static.mjs';
import '../../../../../test/js/map-css.mjs';
// Regression tests for Piano di taglio async item-view state.
// Run with: node apps/piano_di_taglio/static/piano_di_taglio/js/piano-di-taglio.test.mjs

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'abies-pdt-js-'));
const staticRoot = path.join(tmpRoot, 'static');
fs.mkdirSync(path.join(staticRoot, 'piano_di_taglio'), { recursive: true });
fs.mkdirSync(path.join(staticRoot, 'base'), { recursive: true });
fs.cpSync(here, path.join(staticRoot, 'piano_di_taglio', 'js'), { recursive: true });
fs.cpSync(path.resolve(here, '../../../../base/static/base/js'),
          path.join(staticRoot, 'base', 'js'), { recursive: true });
copyGeodesicVendor(staticRoot);
process.on('exit', () => fs.rmSync(tmpRoot, { recursive: true, force: true }));
const staticModule = rel => pathToFileURL(path.join(staticRoot, rel)).href;

let passed = 0;
let failed = 0;
function check(ok, msg) {
  if (ok) passed++;
  else { failed++; console.error(`FAIL ${msg}`); }
}
function eq(actual, expected, msg) {
  const a = JSON.stringify(actual);
  const e = JSON.stringify(expected);
  check(a === e, `${msg}: expected ${e}, got ${a}`);
}

class MockElement {
  constructor(tag) {
    this.tagName = tag.toLowerCase();
    this.children = [];
    this.parentNode = null;
    this.dataset = {};
    this.className = '';
    this.id = '';
    this.textContent = '';
    this.value = '';
    this.hidden = false;
    this.href = '';
    this.rel = '';
    this.type = '';
    this.download = '';
    this.disabled = false;
    this.removed = false;
    this._listeners = {};
    this.style = { setProperty: (k, v) => { this.style[k] = v; } };
    this.classList = {
      add: (...names) => this._setClasses(new Set([...this._classes(), ...names])),
      remove: (...names) => {
        const next = this._classes();
        for (const name of names) next.delete(name);
        this._setClasses(next);
      },
      contains: name => this._classes().has(name),
      toggle: (name, force) => {
        const next = this._classes();
        const shouldAdd = force === undefined ? !next.has(name) : Boolean(force);
        if (shouldAdd) next.add(name);
        else next.delete(name);
        this._setClasses(next);
        return shouldAdd;
      },
    };
  }
  _classes() { return new Set(this.className.split(/\s+/).filter(Boolean)); }
  _setClasses(classes) { this.className = [...classes].join(' '); }
  setAttribute(name, value) {
    if (name.startsWith('data-')) this.dataset[name.slice(5)] = String(value);
    else this[name] = String(value);
  }
  getAttribute(name) {
    return name.startsWith('data-') ? this.dataset[name.slice(5)] : this[name];
  }
  removeAttribute(name) {
    if (name.startsWith('data-')) delete this.dataset[name.slice(5)];
    else delete this[name];
  }
  appendChild(child) {
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  before(child) {
    const parent = this.parentNode;
    if (!parent) return;
    child.remove();
    child.parentNode = parent;
    parent.children.splice(parent.children.indexOf(this), 0, child);
  }
  append(...children) { for (const child of children) this.appendChild(child); }
  replaceChildren(...children) {
    this.children = [];
    for (const child of children) this.appendChild(child);
  }
  remove() {
    this.removed = true;
    if (this.parentNode) {
      this.parentNode.children = this.parentNode.children.filter(c => c !== this);
      this.parentNode = null;
    }
  }
  focus() { this.focused = true; }
  addEventListener(type, fn) { (this._listeners[type] ||= []).push(fn); }
  removeEventListener(type, fn) {
    this._listeners[type] = (this._listeners[type] || []).filter(f => f !== fn);
  }
  dispatchEvent(event) {
    event.target ||= this;
    for (const fn of this._listeners[event.type] || []) fn(event);
    return true;
  }
  click() {
    const event = { target: this, stopped: false, preventDefault() {},
      stopPropagation() { this.stopped = true; } };
    let node = this;
    while (node && !event.stopped) {
      for (const fn of node._listeners?.click || []) fn(event);
      node = node.parentNode;
    }
  }
  matches(sel) {
    if (sel.startsWith('#')) return this.id === sel.slice(1);
    if (sel.startsWith('.')) return this.classList.contains(sel.slice(1));
    const attr = sel.match(/^\[([^=\]]+)(?:="([^"]*)")?\](?:\.([A-Za-z0-9_-]+))?$/);
    if (attr) {
      const [, rawName, expected, cls] = attr;
      const actual = rawName.startsWith('data-') ? this.dataset[rawName.slice(5)] : this[rawName];
      if (expected !== undefined && actual !== expected) return false;
      if (expected === undefined && actual === undefined) return false;
      return !cls || this.classList.contains(cls);
    }
    return this.tagName === sel.toLowerCase();
  }
  closest(sel) {
    let node = this;
    while (node) {
      if (node.matches(sel)) return node;
      node = node.parentNode;
    }
    return null;
  }
  contains(target) {
    if (target === this) return true;
    return this.children.some(child => child.contains?.(target));
  }
  querySelector(sel) { return this._find(sel); }
  querySelectorAll(sel) { return this._findAll(sel); }
  _find(sel) {
    if (sel.includes(' ')) {
      const [head, ...tail] = sel.split(/\s+/);
      for (const el of this._findAll(head)) {
        const found = el._find(tail.join(' '));
        if (found) return found;
      }
      return null;
    }
    if (this.matches(sel)) return this;
    for (const child of this.children) {
      const found = child._find?.(sel);
      if (found) return found;
    }
    return null;
  }
  _findAll(sel) {
    const out = [];
    if (sel.includes(' ')) {
      const [head, ...tail] = sel.split(/\s+/);
      for (const el of this._findAll(head)) out.push(...el._findAll(tail.join(' ')));
      return out;
    }
    if (this.matches(sel)) out.push(this);
    for (const child of this.children) out.push(...(child._findAll?.(sel) || []));
    return out;
  }
  cloneNode(deep) {
    const clone = new MockElement(this.tagName);
    clone.dataset = { ...this.dataset };
    clone.className = this.className;
    clone.id = this.id;
    clone.textContent = this.textContent;
    clone.value = this.value;
    clone.name = this.name;
    clone.hidden = this.hidden;
    clone.href = this.href;
    clone.rel = this.rel;
    clone.type = this.type;
    clone.download = this.download;
    clone.disabled = this.disabled;
    if (deep) for (const child of this.children) clone.appendChild(child.cloneNode(true));
    return clone;
  }
}

function el(tag, { id = '', className = '', dataset = {}, type = '', disabled = false } = {}, children = []) {
  const node = new MockElement(tag);
  node.id = id;
  node.className = className;
  node.dataset = { ...dataset };
  node.type = type;
  node.disabled = disabled;
  for (const child of children) node.appendChild(child);
  return node;
}

function section(key) {
  const header = el('div', { className: 'collapsible-header', dataset: { section: key } });
  const body = el('div', { className: 'collapsible-body', dataset: { section: key } });
  return [header, body];
}

function buildTableSummaryTemplate() {
  const label = el('strong');
  label.textContent = 'Totali';
  return el('fragment', {}, [label]);
}

function buildPageTemplate() {
  const frag = el('fragment');
  const headerLeft = el('div', { className: 'pdt-header-left' }, [
    el('label', { className: 'pdt-pulldown-label' }),
    el('select', { id: 'pdt-plan-select' }),
  ]);
  frag.appendChild(el('div', { className: 'pdt-header' }, [
    headerLeft,
    el('button', { dataset: { action: 'edit-plan' } }),
    el('button', { dataset: { action: 'delete-plan' } }),
  ]));
  frag.appendChild(el('div', { dataset: { target: 'description' } }));
  frag.appendChild(el('div', { dataset: { target: 'no-plans' } }));
  for (const key of ['f', 'c']) {
    const [header, body] = section(key);
    body.appendChild(el('div', { dataset: { target: `table-${key}` } }));
    body.appendChild(el('div', { dataset: { target: `empty-${key}` } }));
    frag.append(header, body);
  }
  return frag;
}

function buildItemViewTemplate() {
  return el('fragment', {}, [
    el('div', { className: 'pdt-item-card' }, [
      el('div', { className: 'pdt-item-header' }, [
        el('div', { className: 'pdt-item-header-left' }, [
          el('h2', { className: 'pdt-item-title', dataset: { field: 'title' } }),
        ]),
        el('div', { className: 'pdt-item-header-actions' }, [
          el('button', { dataset: { action: 'export-item' } }),
          el('button', { disabled: true, dataset: { action: 'previous-item' } }),
          el('button', { disabled: true, dataset: { action: 'next-item' } }),
          el('button', { dataset: { action: 'close-item' } }),
        ]),
      ]),
      el('dl', { dataset: { target: 'metadata' } }),
      el('div', { dataset: { target: 'transitions' } }),
      el('div', { dataset: { target: 'subsections' } }),
    ]),
  ]);
}

function buildSubsectionTemplate() {
  return el('fragment', {}, [
    el('div', { className: 'collapsible-header' }, [
      el('span', { dataset: { field: 'title' } }),
    ]),
    el('div', { className: 'collapsible-body' }),
  ]);
}

function buildDendrometrySummaryTemplate() {
  const summary = el('section', { className: 'tree-dendrometry-summary' });
  summary.appendChild(el('div', { className: 'tree-dendrometry-summary-header' }, [
    el('h3'),
    el('button', { className: 'btn btn-export', dataset: { action: 'export-dendrometry' } }),
  ]));
  const allParcels = el('option');
  allParcels.textContent = 'Tutte';
  const parcelControl = el('label', {
    className: 'tree-dendrometry-parcels', dataset: { target: 'dendrometry-parcels' },
  }, [el('select', { dataset: { target: 'dendrometry-parcel-select' } }, [allParcels])]);
  parcelControl.hidden = true;
  summary.appendChild(parcelControl);
  summary.appendChild(el('p', { dataset: { target: 'dendrometry-status' } }));
  summary.appendChild(el('div', {
    className: 'dendrometry-species-row', dataset: { target: 'dendrometry-species-row' },
  }, [
    el('span', { className: 'dendrometry-species-label' }),
    el('div', {
      className: 'dendrometry-species-legend', dataset: { target: 'dendrometry-species' },
    }),
  ]));
  const grid = el('div', {
    className: 'dendrometry-chart-grid', dataset: { target: 'dendrometry-chart-grid' },
  });
  for (const [chartTarget, infoTarget] of [
    ['dendrometry-tree-count-chart', 'dendrometry-tree-count-info'],
    ['dendrometry-volume-chart', 'dendrometry-volume-info'],
    ['dendrometry-basal-area-chart', 'dendrometry-basal-area-info'],
  ]) {
    grid.appendChild(el('div', { className: 'dendrometry-chart-panel' }, [
      el('h3'),
      el('div', { className: 'dendrometry-chart-canvas' }, [
        el('canvas', { dataset: { target: chartTarget } }),
      ]),
      el('div', {
        className: 'dendrometry-chart-info', dataset: { target: infoTarget },
      }),
    ]));
  }
  summary.appendChild(grid);
  return el('fragment', {}, [summary]);
}

function buildConfirmTemplate() {
  const frag = el('fragment');
  frag.appendChild(el('p', { dataset: { field: 'message' } }));
  const actions = el('div', { className: 'form-actions' });
  actions.appendChild(el('button', { dataset: { action: 'cancel' } }));
  actions.appendChild(el('button', { dataset: { action: 'confirm' } }));
  frag.appendChild(actions);
  return frag;
}

function buildEditPlanTemplate() {
  const form = el('form', { dataset: { role: 'details-form' } });
  for (const [id, name, type] of [
    ['pdt-edit-name', 'name', 'text'], ['pdt-edit-desc', 'description', 'text'],
    ['pdt-edit-y1', 'year_start', 'number'], ['pdt-edit-y2', 'year_end', 'number'],
    ['pdt-edit-active', 'active', 'checkbox'],
  ]) {
    const input = el('input', {id, type});
    input.name = name;
    input.checked = false;
    form.appendChild(input);
  }
  form.appendChild(el('button', {dataset: {action: 'cancel'}}));
  return el('fragment', {}, [form]);
}

function buildCascadeTemplate() {
  const frag = el('fragment');
  frag.appendChild(el('h2', { dataset: { field: 'title' } }));
  frag.appendChild(el('p', { dataset: { field: 'warning' } }));
  frag.appendChild(el('p', { dataset: { field: 'export-required' } }));
  const actions = el('div', { className: 'form-actions' });
  actions.appendChild(el('button', { dataset: { action: 'cancel' } }));
  actions.appendChild(el('button', { dataset: { action: 'export' } }));
  actions.appendChild(el('button', {
    disabled: true, dataset: { action: 'delete' },
  }));
  frag.appendChild(actions);
  return frag;
}

function buildMarkPopoverTemplate() {
  const frag = el('fragment');
  frag.appendChild(el('div', { className: 'pdt-mark-popover-fields', dataset: { target: 'fields' } }));
  const actions = el('div', { className: 'form-actions' });
  actions.appendChild(el('button', { dataset: { action: 'cancel' } }));
  actions.appendChild(el('button', { className: 'btn btn-save', dataset: { action: 'edit-mark' } }));
  actions.appendChild(el('button', { className: 'btn btn-delete', dataset: { action: 'delete-mark' } }));
  frag.appendChild(actions);
  return frag;
}

const contentEl = el('main');
const modalEl = el('div', { id: 'modal-container' });
const links = [];
const templates = {
  'tmpl-csv-import-modal': {content: csvImportTemplate(tag => el(tag))},
  'tmpl-pdt-page': { content: buildPageTemplate() },
  'tmpl-pdt-edit-plan': { content: buildEditPlanTemplate() },
  'tmpl-table-summary-label': { content: buildTableSummaryTemplate() },
  'tmpl-pdt-item-view': { content: buildItemViewTemplate() },
  'tmpl-pdt-item-subsection': { content: buildSubsectionTemplate() },
  'tmpl-tree-dendrometry-summary': { content: buildDendrometrySummaryTemplate() },
  'tmpl-pdt-mark-popover': { content: buildMarkPopoverTemplate() },
  'tmpl-confirm-modal': { content: buildConfirmTemplate() },
  'tmpl-delete-selected-modal': { content: el('fragment', {}, [
    el('p', { dataset: { field: 'message' } }),
    el('ul', { dataset: { target: 'records' } }),
    el('button', { dataset: { action: 'cancel' } }),
    el('button', { dataset: { action: 'confirm' } }),
  ]) },
  'tmpl-cascade-delete-modal': { content: buildCascadeTemplate() },
};

const documentListeners = {};

globalThis.document = {
  documentElement: { lang: 'it' },
  body: el('body', { dataset: { csrf: 'csrf-token', role: 'reader' } }),
  head: { appendChild: link => links.push(link) },
  createElement: tag => el(tag),
  createTextNode: text => { const node = el('#text'); node.textContent = text; return node; },
  createDocumentFragment: () => el('fragment'),
  addEventListener(type, fn) { (documentListeners[type] ||= []).push(fn); },
  removeEventListener(type, fn) {
    documentListeners[type] = (documentListeners[type] || []).filter(f => f !== fn);
  },
  dispatchEvent(event) {
    event.target ||= this.body;
    for (const fn of documentListeners[event.type] || []) fn(event);
  },
  getElementById(id) {
    if (id === 'content') return contentEl;
    if (id === 'modal-container') return modalEl;
    return templates[id] || null;
  },
  querySelector(sel) {
    const href = sel.match(/^link\[href="([^"]+)"\]$/)?.[1];
    return href ? links.find(link => link.href === href && !link.removed) || null : null;
  },
  querySelectorAll() { return []; },
};

globalThis.location = { pathname: '/piano-di-taglio', search: '' };
globalThis.history = {
  replaceState(_state, _title, url) {
    const u = new URL(url, 'https://example.test');
    globalThis.location = { pathname: u.pathname, search: u.search };
  },
  pushState(_state, _title, url) {
    const u = new URL(url, 'https://example.test');
    globalThis.location = { pathname: u.pathname, search: u.search };
  },
};

const tableInstances = [];
function appendMockControls(opts) {
  if (!opts.controlsStart && !opts.controlsEnd) return;
  const controls = el('div', { className: 'sortable-table-controls sortable-table-controls-combined' });
  if (opts.controlsStart) {
    opts.controlsStart.classList.add('sortable-table-controls-start');
    controls.appendChild(opts.controlsStart);
  }
  controls.appendChild(el('div', { className: 'sortable-table-pagination' }));
  if (opts.controlsEnd) {
    opts.controlsEnd.classList.add('sortable-table-controls-end');
    controls.appendChild(opts.controlsEnd);
  }
  opts.container.appendChild(controls);
}
class MockSortableTable {
  constructor(opts) {
    this.container = opts.container;
    this._allData = opts.data;
    this.data = opts.data;
    this.columns = opts.columns;
    this.currentSort = opts.sort || { column: opts.columns.find(c => !c.hidden)?.key, ascending: true };
    this.rowsPerPage = opts.rowsPerPage;
    this.onSort = opts.onSort;
    this.destroyed = false;
    appendMockControls(opts);
    const wrapper = el('div', { className: 'sortable-table-wrapper' });
    const table = el('table', { className: 'sortable-table' });
    const head = el('thead', { className: 'sortable-table-head' });
    for (const column of opts.columns.filter(value => !value.hidden)) {
      head.appendChild(el('th', {
        className: `sortable-table-header ${column.className || ''}`,
        dataset: { column: column.key },
      }));
    }
    table.appendChild(head);
    wrapper.appendChild(table);
    opts.container.appendChild(wrapper);
    this.currentPage = 1;
    tableInstances.push(this);
  }
  get totalPages() { return Math.max(1, Math.ceil(this.data.length / this.rowsPerPage)); }
  updateTable() {}
  setData(rows) { this._allData = rows; this.data = rows; }
  filter(fn) { this.data = this._allData.filter(fn); }
  clearFilter() { this.data = this._allData; }
  sort(column, _type, ascending) {
    this.currentSort = { column, ascending };
    this.onSort?.(column, ascending);
  }
  destroy() { this.destroyed = true; }
}

let browserConfirmCalls = 0;
globalThis.confirm = () => { browserConfirmCalls += 1; return false; };
const chartInstances = [];
class MockChart {
  constructor(_canvas, config) {
    this.data = config.data;
    this.options = config.options;
    this.destroyed = false;
    chartInstances.push(this);
  }
  update() {}
  destroy() { this.destroyed = true; }
}
globalThis.window = {
  SortableTable: MockSortableTable,
  Chart: MockChart,
  addEventListener() {},
};

function deferred() {
  let resolve;
  const promise = new Promise(r => { resolve = r; });
  return { promise, resolve };
}
const flushAsyncWork = () => new Promise(resolve => setTimeout(resolve, 0));
async function flushSeveral(times = 4) {
  for (let i = 0; i < times; i++) await flushAsyncWork();
}

const S = await import(staticModule('base/js/strings.js'));
const {
  COL_COPPICE, FIELD_CHECK_ONLY, MESSAGE, ROW_ID, VERSION,
} = await import(staticModule('base/js/constants.js'));

const planColumns = [ROW_ID, S.COL_NAME, S.COL_DESCRIPTION, S.COL_YEAR_START, S.COL_YEAR_END,
  VERSION, S.COL_ACTIVE];
const planDigest = { columns: planColumns, rows: [[10, 'Piano', '', 2026, 2029, 1, false]] };
const planSaves = [];
const speciesDigest = {
  columns: [ROW_ID, S.COL_NAME],
  rows: [[1, 'Abete bianco'], [2, 'Castagno'], [3, 'Faggio']],
};
const itemColumns = [
  ROW_ID, VERSION, S.COL_HARVEST_PLAN,
  S.COL_YEAR_PLANNED, S.COL_YEAR_ACTUAL, S.COL_REGION, S.COL_PARCEL,
  S.COL_PARCEL_AREA_HA, S.COL_TYPE, COL_COPPICE, S.COL_STATE, S.COL_NOTE,
  S.COL_VOLUME_PLANNED, S.COL_VOLUME_MARKED, S.COL_VOLUME_ACTUAL,
  S.COL_INTERVENTION_AREA_HA, S.COL_PERIOD_Y, S.COL_EXTRA_NOTE,
];

function itemRow(id, {
  region, parcel, year, state = S.STATE_MARKED, coppice = false,
  flagNote = '', extraNote = '',
}) {
  return [
    id, 1, 10,
    year, null, region, parcel, coppice ? 10 : 12.5,
    coppice ? S.TYPE_COPPICE : '', coppice, state, flagNote,
    coppice ? null : 100, coppice ? null : 20, 0,
    coppice ? 3 : null, coppice ? 12 : null, extraNote,
  ];
}

const itemRows = [
  itemRow(1, {
    region: 'A', parcel: '1', year: 2026,
    flagNote: 'Catastrofato', extraNote: 'Alberi sul confine.',
  }),
  itemRow(2, { region: 'B', parcel: '2', year: 2027 }),
  itemRow(11, { region: 'C', parcel: '11', year: 2026 }),
  itemRow(12, { region: 'D', parcel: '12', year: 2027 }),
  itemRow(13, { region: 'C', parcel: 'X', year: 2028, coppice: null }),
  itemRow(21, { region: 'E', parcel: '21', year: 2026, state: S.STATE_OPEN, coppice: true }),
  itemRow(22, { region: 'F', parcel: '22', year: 2027, state: S.STATE_OPEN, coppice: true }),
  itemRow(31, { region: 'G', parcel: '31', year: 2028, state: S.STATE_CLOSED }),
];
const itemsDigest = { columns: itemColumns, rows: itemRows };

const itemLoads = new Map();
const markLoads = new Map();
const markDataOverrides = new Map();
const prelieviLoads = [];
const fetchUrls = [];
const calendarImports = [];
let calendarImportStatus = 400;
const deletionChecks = new Map();
let exportedDendrometryRowIds = null;
let dendrometryExportCalls = 0;
let markDeleteResponse = null;
function deferItem(id) { const d = deferred(); itemLoads.set(`/api/piano-di-taglio/item/data/${id}/`, d); return d; }
function deferMarks(id) { const d = deferred(); markLoads.set(`/api/piano-di-taglio/mark-trees/${id}/`, d); return d; }
function deferPrelievi() { const d = deferred(); prelieviLoads.push(d); return d; }
function itemPayload(id) {
  return { record: itemRows.find(row => row[0] === id), transition_records: [] };
}
function markDigest(id, overrides = {}) {
  const row = [
    id * 100 + 1, 1, '2026-01-01', '11', 1, 'Abete bianco', 30, 20,
    true, 1.2, 8.5, 38.1, 16.2, 4, 'Operatore',
  ];
  const columns = [
    ROW_ID, VERSION, S.COL_DATE, S.COL_PARCEL, S.COL_NUMBER, S.COL_SPECIES,
    S.COL_D_CM, S.COL_H_M, S.COL_H_MEASURED, S.COL_V_M3, S.COL_MASS_Q,
    S.COL_LAT, S.COL_LON, S.COL_ACC_M, S.COL_OPERATOR,
  ];
  for (const [name, value] of Object.entries(overrides)) {
    row[columns.indexOf(name)] = value;
  }
  return { columns, rows: [row] };
}
function prelieviDigest() {
  return {
    columns: [ROW_ID, VERSION, S.COL_WORKSITE, S.COL_DATE, S.COL_VOLUME_M3],
    rows: [[2101, 1, 21, '2026-01-01', 1.1], [2201, 1, 22, '2026-01-02', 2.2]],
  };
}
function response(data, lastModified = 'v1', status = 200) {
  return {
    status,
    ok: status >= 200 && status < 300,
    headers: { get: h => h === 'Last-Modified' ? lastModified : null },
    json: async () => data,
  };
}

function terreniGeojson() {
  return {
    type: 'FeatureCollection',
    features: [{
      type: 'Feature',
      properties: { layer: 'A', name: 'A-1', coppice: false },
      geometry: {
        type: 'Polygon',
        coordinates: [[[16, 38], [17, 38], [17, 39], [16, 39], [16, 38]]],
      },
    }],
  };
}

let leafletMaps = [];
let leafletMarkerGroups = [];
function installLeafletMock() {
  leafletMaps = [];
  leafletMarkerGroups = [];

  function fakeClassList(node) {
    return {
      add: (...names) => node._setClasses(new Set([...node._classes(), ...names])),
      remove: (...names) => {
        const next = node._classes();
        for (const name of names) next.delete(name);
        node._setClasses(next);
      },
      toggle: (name, force) => {
        const next = node._classes();
        const shouldAdd = force === undefined ? !next.has(name) : Boolean(force);
        if (shouldAdd) next.add(name);
        else next.delete(name);
        node._setClasses(next);
        return shouldAdd;
      },
      contains: name => node._classes().has(name),
    };
  }

  function fakeMap(container) {
    const handlers = {};
    return {
      handlers,
      controls: [],
      on(ev, cb) { (handlers[ev] ||= []).push(cb); return this; },
      off(ev, cb) { handlers[ev] = (handlers[ev] || []).filter(h => h !== cb); return this; },
      fire(ev, payload) { (handlers[ev] || []).forEach(cb => cb(payload)); },
      addControl(control) { this.controls.push(control); control.onAdd?.(this); return this; },
      removeControl(control) { this.controls = this.controls.filter(c => c !== control); return this; },
      removeLayer(layer) { layer.removed = true; return this; },
      fitBounds(bounds, opts) { this.fitted = { bounds, opts }; return this; },
      setView(center, zoom) { this.view = { center, zoom }; return this; },
      getCenter() { return { lat: 38.5, lng: 16.5 }; },
      getZoom() { return 12; },
      getContainer() { return container; },
      getPane() { return null; },
      createPane() { return {style: {}}; },
      invalidateSize() {},
      locate() { return this; },
      stopLocate() { return this; },
      distance() { return 1; },
      remove() { this.removed = true; },
    };
  }

  function layerGroup() {
    const group = {
      layers: [],
      addTo() { return this; },
      addLayer(layer) { this.layers.push(layer); layer.group = this; },
      clearLayers() { this.layers = []; },
    };
    leafletMarkerGroups.push(group);
    return group;
  }

  function marker(latlng, style) {
    return {
      latlng,
      getLatLng() { return {lat: latlng[0], lng: latlng[1]}; },
      style,
      handlers: {},
      bindTooltip(content, options) { this.tooltip = { content, options }; return this; },
      on(ev, cb) { this.handlers[ev] = cb; return this; },
      addTo(layer) { layer.addLayer(this); return this; },
      setStyle(next) { this.style = { ...this.style, ...next }; },
      bringToFront() { this.front = true; },
      click() { this.handlers.click?.({}); },
    };
  }

  globalThis.L = {
    latLngBounds(points) {
      const extent = points.length ? [Math.min(...points.map(p => p.lat)), Math.min(...points.map(p => p.lng)),
        Math.max(...points.map(p => p.lat)), Math.max(...points.map(p => p.lng))] : [];
      return {extent, isValid: () => !!points.length,
        equals: other => JSON.stringify(extent) === JSON.stringify(other?.extent)};
    },
    map(container) { const map = fakeMap(container); leafletMaps.push(map); return map; },
    tileLayer() { return { addTo(map) { this.map = map; return this; } }; },
    control: Object.assign(() => ({
      addTo(map) { this.map = map; map.addControl(this); return this; },
      remove() { this.map.removeControl(this); },
    }), {
      zoom: () => ({ addTo(map) { map.addControl(this); return this; } }),
      scale: () => ({ addTo(map) { map.addControl(this); return this; } }),
    }),
    Control: {
      extend(proto) {
        return function Control(...args) {
          Object.assign(this, proto);
          this.options = { ...(proto.options || {}) };
          this.initialize?.(...args);
        };
      },
    },
    DomUtil: {
      create(tag, cls, parent) {
        const node = el(tag, { className: cls || '' });
        node.style = {};
        node.classList = fakeClassList(node);
        parent?.appendChild?.(node);
        return node;
      },
    },
    DomEvent: {
      on(node, ev, cb) { node.addEventListener?.(ev, cb); },
      off() {},
      stop() {},
      stopPropagation() {},
      preventDefault() {},
      disableClickPropagation() {},
    },
    geoJSON(data, opts) {
      const layer = {
        addTo() { return this; },
        on() {},
        getBounds() { return { isValid: () => true }; },
        tooltips: [],
      };
      for (const feature of data.features || []) {
        const lyr = {
          bindTooltip(content, options) { layer.tooltips.push({ content, options }); return this; },
          on() {},
        };
        opts.onEachFeature?.(feature, lyr);
      }
      return layer;
    },
    layerGroup,
    circleMarker: marker,
    polyline: () => ({ addTo() { return this; } }),
    marker: () => ({ addTo() { return this; } }),
    circle: () => ({ addTo() { return this; } }),
    divIcon: () => ({}),
  };
}

function latestTreeMarkers() {
  return leafletMarkerGroups.at(-1)?.layers || [];
}

globalThis.fetch = async (url, options = {}) => {
  fetchUrls.push(String(url));
  if (url === '/api/piano-di-taglio/plan/save/' && options.method === 'POST') {
    const body = JSON.parse(options.body);
    planSaves.push(body);
    const saved = [...planDigest.rows[0]];
    saved[planColumns.indexOf(VERSION)] = Number(body.version) + 1;
    saved[planColumns.indexOf(S.COL_ACTIVE)] = body.active;
    return response({patches: [{data_id: 'harvest_plans', row_id: 10, record: saved}]}, 'v2');
  }
  if (url === '/api/piano-di-taglio/plan/import-csv/' && options.method === 'POST') {
    calendarImports.push(JSON.parse(options.body));
    return response(calendarImportStatus === 200 ? {row_id:10} :
      {status:'validation_error', errors:['Riga 2: Anno non valido.']}, 'v2', calendarImportStatus);
  }
  if (url === '/api/piano-di-taglio/plans/data/') return response(planDigest);
  if (url === '/api/piano-di-taglio/items/data/') return response(itemsDigest);
  if (url === '/api/impostazioni/hypso-params/data/') return response({ columns: [], rows: [] });
  if (url === '/api/species/data/') return response(speciesDigest);
  if (url === '/api/geo/map.geojson') return response(terreniGeojson());
  if (options.method === 'POST' && (
    String(url).includes('/plan/delete/') || String(url).includes('/item/delete/')
  )) {
    const body = JSON.parse(options.body || '{}');
    if (body[FIELD_CHECK_ONLY]) {
      const check = deletionChecks.get(url) || { data: {}, status: 200 };
      return response(check.data, 'v1', check.status);
    }
  }
  if (url === '/api/piano-di-taglio/mark/delete/' && options.method === 'POST') {
    if (markDeleteResponse) return response(markDeleteResponse.data, 'v2', markDeleteResponse.status);
    const body = JSON.parse(options.body || '{}');
    const ids = body.rows ? body.rows.map(row => Number(row.row_id)) : [Number(body[ROW_ID])];
    const itemId = Number(body.harvest_plan_item_id || Math.floor((ids[0] - 1) / 100));
    const dataId = `mark_trees_${itemId}`;
    const source = cache.get(dataId) || markDigest(itemId);
    const retained = source.rows.filter(row => !ids.includes(row[0]));
    markDataOverrides.set(`/api/piano-di-taglio/mark-trees/${itemId}/`, { ...source, rows: retained });
    const parent = [...cache.get('harvest_plan_items').rows.find(row => row[0] === itemId)];
    parent[itemColumns.indexOf(S.COL_VOLUME_MARKED)] = retained.length
      ? retained.reduce((total, row) => total + (row[source.columns.indexOf(S.COL_V_M3)] || 0), 0) : null;
    return response({ deletes: ids.map(row_id => ({ data_id: dataId, row_id })),
      patches: [{ data_id: 'harvest_plan_items', row_id: itemId, record: parent }] });
  }
  if (String(url).startsWith('/api/piano-di-taglio/mark/dendrometry/export/') &&
      options.method === 'POST') {
    dendrometryExportCalls += 1;
    exportedDendrometryRowIds = JSON.parse(options.body || '{}').row_ids ?? null;
    return {
      status: 200,
      ok: true,
      headers: { get: h => h === 'Content-Disposition'
        ? 'attachment; filename="riassunto.zip"' : null },
      blob: async () => new Blob(['zip']),
    };
  }
  if (itemLoads.has(url)) return response(await itemLoads.get(url).promise);
  if (markDataOverrides.has(url)) return response(markDataOverrides.get(url), 'v2');
  if (markLoads.has(url)) return response(await markLoads.get(url).promise);
  if (url === '/api/prelievi/data/') return response(await prelieviLoads.shift().promise);
  if (String(url).startsWith('/api/piano-di-taglio/mark/form/')) {
    return { status: 404, ok: false, headers: { get: () => null }, json: async () => ({}) };
  }
  throw new Error(`unexpected fetch ${url}`);
};

const pdt = await import(staticModule('piano_di_taglio/js/piano-di-taglio.js'));
const cache = await import(staticModule('base/js/cache.js'));

// Volume totals use only the supplied result rows.
{
  eq(pdt.harvestItemVolumeTotals(itemColumns, [itemRows[0], itemRows[1]]),
     { planned: 200, marked: 40, actual: 0 },
     'volume totals sum the supplied result rows');
  eq(pdt.harvestItemVolumeTotals(itemColumns, []),
     { planned: 0, marked: 0, actual: 0 },
     'empty search results have zero totals');
}

// Navigation is chronological, deterministic within a year, and plan-scoped.
{
  const otherPlan = itemRow(99, { region: 'Z', parcel: '99', year: 2025 });
  otherPlan[itemColumns.indexOf(S.COL_HARVEST_PLAN)] = 11;
  const digest = {
    columns: itemColumns,
    rows: [itemRows[1], itemRows[2], otherPlan, itemRows[0]],
  };
  let nav = pdt.harvestPlanItemNavigation(digest, 1);
  eq([nav.previous?.[0] ?? null, nav.next?.[0] ?? null], [null, 11],
     'first item has only a chronological successor');
  nav = pdt.harvestPlanItemNavigation(digest, 11);
  eq([nav.previous?.[0], nav.next?.[0]], [1, 2],
     'same-year items use ID as a deterministic tie-breaker');
  nav = pdt.harvestPlanItemNavigation(digest, 2);
  eq([nav.previous?.[0] ?? null, nav.next?.[0] ?? null], [11, null],
     'last item has only a chronological predecessor');
  eq(digest.rows.map(row => row[0]), [2, 11, 99, 1],
     'navigation does not mutate optimistic digest row order');
}

function titleText() {
  return contentEl.querySelector('[data-field="title"]')?.textContent || '';
}
function expectedTitle(id) {
  const row = itemRows.find(r => r[0] === id);
  const c = itemColumns;
  return `${S.VIEW_ITEM_TITLE} del Piano, anno ${row[c.indexOf(S.COL_YEAR_PLANNED)]}, ${row[c.indexOf(S.COL_REGION)]}/${row[c.indexOf(S.COL_PARCEL)]}`;
}

async function mountItem(id) {
  await pdt.mount({ i: String(id) });
}
async function switchItem(id) {
  pdt.onQueryChange({ i: String(id) });
}
async function finish() {
  pdt.unmount();
  contentEl.replaceChildren();
  modalEl.replaceChildren();
  tableInstances.length = 0;
  chartInstances.length = 0;
  exportedDendrometryRowIds = null;
  dendrometryExportCalls = 0;
  markDataOverrides.clear();
  markDeleteResponse = null;
  deletionChecks.clear();
  delete globalThis.L;
  leafletMaps = [];
  leafletMarkerGroups = [];
  await flushAsyncWork();
}

// Exercise the real edit-modal handler with both stored values. An unchecked
// checkbox must send explicit false so the server can deactivate the plan.
{
  const previousRole = document.body.dataset.role;
  const previousFormData = globalThis.FormData;
  const originalPlan = [...planDigest.rows[0]];
  globalThis.FormData = class {
    constructor(form) { this.form = form; }
    get(name) { return this.form.querySelector(`[name="${name}"]`)?.value ?? null; }
  };
  document.body.dataset.role = 'writer';
  try {
    for (const active of [false, true]) {
      planDigest.rows[0] = [...originalPlan];
      planDigest.rows[0][planColumns.indexOf(S.COL_ACTIVE)] = active;
      cache.set('harvest_plans', planDigest);
      await pdt.mount({});
      contentEl.querySelector('[data-action="edit-plan"]').click();
      const form = modalEl.querySelector('[data-role="details-form"]');
      const checkbox = form.querySelector('#pdt-edit-active');
      eq(checkbox.checked, active, `edit modal initializes active=${active} from its plan`);
      checkbox.checked = !active;
      for (const submit of form._listeners.submit || []) await submit({preventDefault() {}});
      eq(planSaves.at(-1).active, !active, `edit modal submits explicit active=${!active}`);
      eq(planSaves.at(-1).row_id, '10', 'checkbox submission targets the plan being edited');
      eq(planSaves.at(-1).version, '1', 'checkbox submission includes the current edit version');
      check(!modalEl.classList.contains('open'), 'successful activation save dismisses the modal');
      contentEl.querySelector('[data-action="edit-plan"]').click();
      eq(modalEl.querySelector('#pdt-edit-active').checked, !active,
         'reopening the modal uses the saved activation state');
      modalEl.querySelector('[data-action="cancel"]').click();
      await finish();
    }
  } finally {
    globalThis.FormData = previousFormData;
    document.body.dataset.role = previousRole;
    planDigest.rows[0] = originalPlan;
    cache.set('harvest_plans', planDigest);
  }
}

// Calendar tables show cadastral parcel/region area as the fifth visible column.
{
  const previousRole = document.body.dataset.role;
  document.body.dataset.role = 'writer';
  await pdt.mount({});
  const expectedLeading = [
    S.COL_YEAR_PLANNED, S.COL_YEAR_ACTUAL, S.COL_REGION,
    S.COL_PARCEL, S.COL_PARCEL_AREA_HA, S.COL_STATE,
  ];
  const fustaiaVisible = tableInstances[0].columns
    .filter(col => !col.hidden)
    .map(col => col.key);
  const ceduoVisible = tableInstances[1].columns
    .filter(col => !col.hidden)
    .map(col => col.key);
  eq(
    fustaiaVisible.slice(0, expectedLeading.length),
    expectedLeading,
    'fustaia table shows area as fifth visible column',
  );
  eq(
    ceduoVisible.slice(0, expectedLeading.length),
    expectedLeading,
    'ceduo table shows area as fifth visible column',
  );
  const controls = contentEl.querySelector('[data-target="table-f"] .sortable-table-controls');
  const actionGroup = controls.querySelector('.table-toolbar-actions');
  check(Boolean(controls.querySelector('.table-search')), 'calendar search is rendered in TableWrapper controls');
  eq(
    actionGroup.children.filter(child => child.tagName === 'button')
      .map(child => child.textContent),
    ['Esporta', 'Importa CSV', '+ Nuovo intervento'],
    'calendar toolbar orders export, import and new intervention',
  );
  for (const [section, field, kind] of [['f','fustaia_file','fustaia'], ['c','ceduo_file','ceduo']]) {
    const host = contentEl.querySelector(`[data-target="table-${section}"]`);
    check(host.hidden === false, 'empty calendars retain their import/new controls');
    const buttons = host.querySelectorAll('.btn');
    const importButton = buttons.find(button => button.textContent === S.IMPORT_CSV);
    await importButton.click();
    check(modalEl.querySelector('[data-field="title"]').textContent.includes(kind),
      'calendar import identifies its forest type without a checkbox');
    check(!modalEl.querySelector('[name="is_ceduo"]'), 'calendar import has no type checkbox');
    const file = modalEl.querySelector('[name="file"]');
    file.files = [new Blob(['calendar rows'])];
    modalEl.querySelector('form').dispatchEvent({type:'submit',preventDefault(){}});
    await flushAsyncWork(); await flushAsyncWork();
    const body = calendarImports.at(-1);
    eq(body.harvest_plan_id, '10', 'calendar import stays scoped to the selected plan');
    check(Boolean(body[field]) && !body[field === 'fustaia_file' ? 'ceduo_file' : 'fustaia_file'],
      'the workspace supplies exactly one calendar type');
    check(Boolean(modalEl.querySelector('.csv-import-errors').children.length),
      'CSV validation errors stay in the standalone import dialog');
    check(modalEl.querySelector('[name="file"]') === file, 'CSV errors retain the selected file');
    await modalEl.querySelector('[data-action="cancel"]').click();
  }
  const fustaiaSummary = contentEl.querySelector(
    '[data-target="table-f"] .table-totals-row',
  );
  const summaryValues = [
    S.COL_VOLUME_PLANNED, S.COL_VOLUME_MARKED, S.COL_VOLUME_ACTUAL,
  ].map(column => fustaiaSummary.children
    .find(cell => cell.dataset.column === column)?.textContent);
  eq(summaryValues, ['600,00', '120,00', '0,00'],
     'fustaia summary totals all current plan rows in aligned columns');
  eq(fustaiaSummary.querySelector('strong')?.textContent, 'Totali',
     'fustaia summary uses the localized compact label');
  check(!contentEl.querySelector(
    '[data-target="table-c"] .table-totals-row',
  ), 'ceduo table omits the volume summary row');

  const planCheckUrl = '/api/piano-di-taglio/plan/delete/10/';
  deletionChecks.set(planCheckUrl, {
    status: 400,
    data: { [MESSAGE]: 'Elimina prima martellate e prelievi.' },
  });
  contentEl.querySelector('[data-action="delete-plan"]').click();
  await flushAsyncWork();
  eq(
    modalEl.querySelector('.modal-error')?.textContent,
    'Elimina prima martellate e prelievi.',
    'blocked plan deletion explains dependencies before offering export',
  );
  check(!modalEl.querySelector('[data-action="export"]'),
        'blocked plan deletion does not offer an incomplete calendar export');
  modalEl.querySelector('.form-actions')?.children[0]?.click();

  deletionChecks.set(planCheckUrl, { status: 200, data: {} });
  contentEl.querySelector('[data-action="delete-plan"]').click();
  await flushAsyncWork();
  eq(
    modalEl.querySelector('[data-field="title"]')?.textContent,
    S.DELETE_PLAN_TITLE,
    'eligible plan deletion enters the standard export-and-delete flow',
  );
  check(Boolean(modalEl.querySelector('[data-action="export"]')),
        'eligible plan deletion requires its calendar export');
  modalEl.querySelector('[data-action="cancel"]')?.click();

  const calendarTable = contentEl.querySelector('[data-target="table-f"] .table-scroll');
  const activeItemRow = el('tr', { className: 'sortable-table-row' });
  activeItemRow.dataset.index = '0';
  const deleteItem = el('span', { className: 'action-icon action-delete' });
  activeItemRow.appendChild(deleteItem);
  calendarTable.appendChild(activeItemRow);

  const itemCheckUrl = '/api/piano-di-taglio/item/delete/1/';
  deletionChecks.set(itemCheckUrl, {
    status: 400,
    data: { [MESSAGE]: 'Elimina prima martellate e prelievi associati.' },
  });
  deleteItem.click();
  await flushAsyncWork();
  eq(
    modalEl.querySelector('.modal-error')?.textContent,
    'Elimina prima martellate e prelievi associati.',
    'blocked item deletion explains dependencies before confirmation',
  );
  check(!modalEl.querySelector('[data-action="delete"]'),
        'blocked item deletion does not offer a destructive confirmation');
  modalEl.querySelector('.form-actions')?.children[0]?.click();

  deletionChecks.set(itemCheckUrl, { status: 200, data: {} });
  deleteItem.click();
  await flushAsyncWork();
  eq(
    modalEl.querySelector('[data-field="title"]')?.textContent,
    S.DELETE_ITEM_TITLE,
    'eligible advanced item enters the standard confirmation flow',
  );
  check(Boolean(modalEl.querySelector('[data-action="delete"]')),
        'advanced items remain deletable after their marks and harvests are removed');
  modalEl.querySelector('[data-action="cancel"]')?.click();
  await finish();
  document.body.dataset.role = previousRole;
}

// Detail arrows and arrow keys navigate within the active plan.
{
  const firstItem = deferItem(1);
  const firstMarks = deferMarks(1);
  await mountItem(1);
  firstItem.resolve(itemPayload(1));
  await flushAsyncWork();
  firstMarks.resolve(markDigest(1));
  await flushAsyncWork();

  const headerActions = contentEl.querySelector('.pdt-item-header-actions');
  eq(headerActions.children.map(child => child.dataset.action),
     ['export-item', 'previous-item', 'next-item', 'close-item'],
     'item navigation appears between export and close');
  const previousButton = headerActions.querySelector('[data-action="previous-item"]');
  const nextButton = headerActions.querySelector('[data-action="next-item"]');
  check(previousButton.disabled, 'previous is disabled at the chronological start');
  check(!nextButton.disabled, 'next is enabled before the chronological end');
  const metadata = contentEl.querySelector('[data-target="metadata"]');
  const noteIndex = metadata.children.findIndex(
    child => child.tagName === 'dt' && child.textContent === S.COL_NOTE,
  );
  eq(metadata.children[noteIndex + 1]?.textContent,
     'Catastrofato\nAlberi sul confine.',
     'item detail shows free text on a new line under Note');
  check(!metadata.children.some(
    child => child.tagName === 'dt' && child.textContent === S.COL_EXTRA_NOTE,
  ), 'item detail does not add a separate Altre note heading');

  const nextItem = deferItem(11);
  const nextMarks = deferMarks(11);
  nextButton.click();
  eq(new URLSearchParams(location.search).get('i'), '11',
     'next button updates the bookmarkable item URL');
  nextItem.resolve(itemPayload(11));
  await flushAsyncWork();
  nextMarks.resolve(markDigest(11));
  await flushAsyncWork();
  eq(titleText(), expectedTitle(11), 'next button renders the following item');

  let prevented = false;
  document.dispatchEvent({
    type: 'keydown', key: 'ArrowRight', target: el('input'),
    preventDefault() { prevented = true; },
  });
  check(!prevented && new URLSearchParams(location.search).get('i') === '11',
        'arrow keys do not navigate from editable fields');

  modalEl.classList.add('open');
  document.dispatchEvent({
    type: 'keydown', key: 'ArrowLeft', target: document.body,
    preventDefault() { prevented = true; },
  });
  modalEl.classList.remove('open');
  eq(new URLSearchParams(location.search).get('i'), '11',
     'arrow keys do not navigate behind an open modal');

  const returnedItem = deferItem(1);
  prevented = false;
  document.dispatchEvent({
    type: 'keydown', key: 'ArrowLeft', target: document.body,
    preventDefault() { prevented = true; },
  });
  check(prevented, 'handled arrow-key navigation prevents browser scrolling');
  eq(new URLSearchParams(location.search).get('i'), '1',
     'left arrow key updates the URL to the preceding item');
  returnedItem.resolve(itemPayload(1));
  await flushAsyncWork();
  eq(titleText(), expectedTitle(1), 'left arrow key renders the preceding item');

  prevented = false;
  document.dispatchEvent({
    type: 'keydown', key: 'ArrowLeft', target: document.body,
    preventDefault() { prevented = true; },
  });
  check(!prevented && new URLSearchParams(location.search).get('i') === '1',
        'left arrow key is inert at the chronological start');
  await finish();
}

// Per-tree parcels are useful only when the plan item covers a whole region.
{
  const scopedItem = deferItem(11);
  const scopedMarks = deferMarks(11);
  await mountItem(11);
  scopedItem.resolve(itemPayload(11));
  await flushAsyncWork();
  scopedMarks.resolve(markDigest(11));
  await flushAsyncWork();
  const scopedParcel = tableInstances.at(-1).columns.find(
    column => column.key === S.COL_PARCEL,
  );
  check(scopedParcel?.hidden,
        'parcel-scoped mark table hides the redundant parcel column');
  const markColumns = tableInstances.at(-1).columns;
  const headings = markColumns.filter(column => !column.hidden && column.key !== '_actions');
  eq(headings.map(column => column.label), ['Data', 'Numero', 'Specie', 'Diam (cm)', 'Alt (m)',
    'Misura alt', 'Vol (m3)', 'Massa (q)', 'Lat', 'Lon', 'Acc (m)', 'Operatore'],
  'the marked-tree table displays the abbreviated headings in order');
  const markAccColumn = markColumns.find(column => column.key === S.COL_ACC_M);
  const markLonIndex = markColumns.findIndex(column => column.key === S.COL_LON);
  eq(markColumns.indexOf(markAccColumn), markLonIndex + 1,
     'mark accuracy is immediately after longitude');
  eq(markAccColumn.formatter(null), '-',
     'mark null accuracy is displayed as a dash');
  eq(markAccColumn.formatter(4), '4',
     'mark accuracy is displayed as integer meters');
  await finish();

  const regionItem = deferItem(13);
  const regionMarks = deferMarks(13);
  await mountItem(13);
  regionItem.resolve(itemPayload(13));
  await flushAsyncWork();
  const digest = markDigest(13);
  regionMarks.resolve(digest);
  await flushAsyncWork();
  const regionParcel = tableInstances.at(-1).columns.find(
    column => column.key === S.COL_PARCEL,
  );
  check(regionParcel && !regionParcel.hidden,
        'region-wide mark table shows the per-tree parcel column');
  eq(regionParcel.type, 'natural', 'mark parcels opt into natural sorting');
  eq(regionParcel.searchMatch, 'exact', 'mark parcel filters opt into whole-value matching');
  const parcelIdx = digest.columns.indexOf(S.COL_PARCEL);
  eq(tableInstances.at(-1).data[0][parcelIdx], '11',
     'region-wide mark table retains the imported parcel value');
  await finish();
}

// Only admins see the backward transition for a closed cantiere.
{
  const previousRole = document.body.dataset.role;
  document.body.dataset.role = 'admin';
  const item = deferItem(31);
  const marks = deferMarks(31);
  const prelievi = deferPrelievi();
  await mountItem(31);
  item.resolve(itemPayload(31));
  await flushAsyncWork();
  marks.resolve(markDigest(31));
  prelievi.resolve(prelieviDigest());
  await flushSeveral();
  const actions = contentEl.querySelector('[data-target="transitions"]');
  eq(actions.children.map(child => child.textContent),
     [S.LABEL_REOPEN_WORKSITE],
     'admin sees Riapri cantiere for a closed item');
  await finish();

  document.body.dataset.role = 'writer';
  const writerItem = deferItem(31);
  const writerMarks = deferMarks(31);
  const writerPrelievi = deferPrelievi();
  await mountItem(31);
  writerItem.resolve(itemPayload(31));
  await flushAsyncWork();
  writerMarks.resolve(markDigest(31));
  writerPrelievi.resolve(prelieviDigest());
  await flushSeveral();
  const writerActions = contentEl.querySelector('[data-target="transitions"]');
  check(writerActions.hidden && writerActions.children.length === 0,
        'writer does not see Riapri cantiere for a closed item');
  await finish();
  document.body.dataset.role = previousRole;
}

// A stale item/data response must not replace the newer item view.
{
  const item1 = deferItem(1);
  const item2 = deferItem(2);
  await mountItem(1);
  await switchItem(2);
  item2.resolve(itemPayload(2));
  await flushAsyncWork();
  eq(titleText(), expectedTitle(2), 'newer item renders first');
  item1.resolve(itemPayload(1));
  await flushAsyncWork();
  eq(titleText(), expectedTitle(2), 'stale item response does not replace the active view');
  await finish();
}

// A plans refresh while an item is open must not rebuild back to the calendar.
{
  const item = deferItem(1);
  await mountItem(1);
  item.resolve(itemPayload(1));
  await flushAsyncWork();
  const title = titleText();

  cache.applyResponseChanges({
    patches: [{
      data_id: 'harvest_plans',
      row_id: 10,
      record: [10, 'Piano rinominato', 'Aggiornato', 2026, 2029],
    }],
  });
  await flushAsyncWork();

  eq(titleText(), title, 'plans refresh preserves the active item view');
  check(Boolean(contentEl.querySelector('.pdt-item-card')),
        'plans refresh leaves the item card mounted');
  await finish();
}

// A stale Martellate subsection load must not destroy the active item's table.
{
  const itemA = deferItem(11);
  const itemB = deferItem(12);
  const marksA = deferMarks(11);
  const marksB = deferMarks(12);
  await mountItem(11);
  itemA.resolve(itemPayload(11));
  await flushAsyncWork();
  await switchItem(12);
  itemB.resolve(itemPayload(12));
  await flushAsyncWork();
  marksB.resolve(markDigest(12));
  await flushAsyncWork();
  const activeTable = tableInstances.at(-1);
  eq(activeTable.data.map(row => row[0]), [1201], 'active mark table belongs to item B');
  marksA.resolve(markDigest(11));
  await flushAsyncWork();
  check(!activeTable.destroyed, 'stale mark load does not destroy active mark table');
  eq(tableInstances.at(-1).data.map(row => row[0]), [1201], 'stale mark load does not replace active mark table');
  await finish();
}

// Mark edit in the item detail view must request the form for the digest ROW_ID.
{
  const previousRole = document.body.dataset.role;
  document.body.dataset.role = 'writer';
  const item = deferItem(11);
  const marks = deferMarks(11);
  fetchUrls.length = 0;
  await mountItem(11);
  item.resolve(itemPayload(11));
  await flushAsyncWork();
  marks.resolve(markDigest(11));
  await flushAsyncWork();

  const tableEl = contentEl.querySelector('.table-scroll');
  const row = el('tr', { className: 'sortable-table-row' });
  row.dataset.index = '0';
  const edit = el('span', { className: 'action-icon action-edit' });
  row.appendChild(edit);
  tableEl.appendChild(row);
  edit.click();
  await flushAsyncWork();

  const markFormUrls = fetchUrls
    .filter(u => u.startsWith('/api/piano-di-taglio/mark/form/'));
  eq(markFormUrls.at(-1), '/api/piano-di-taglio/mark/form/1101/',
     'mark edit opens the form for the digest row_id');
  await finish();
  document.body.dataset.role = previousRole;
}

// Mark deletion in the item detail view must use the shared modal, not window.confirm().
{
  const previousRole = document.body.dataset.role;
  document.body.dataset.role = 'writer';
  const item = deferItem(11);
  const marks = deferMarks(11);
  browserConfirmCalls = 0;
  await mountItem(11);
  item.resolve(itemPayload(11));
  await flushAsyncWork();
  marks.resolve(markDigest(11));
  await flushAsyncWork();

  const tableEl = contentEl.querySelector('.table-scroll');
  const row = el('tr', { className: 'sortable-table-row' });
  row.dataset.index = '0';
  const del = el('span', { className: 'action-icon action-delete' });
  row.appendChild(del);
  tableEl.appendChild(row);
  del.click();

  eq(browserConfirmCalls, 0, 'mark delete does not call the browser confirm');
  check(Boolean(modalEl.querySelector('[data-action="confirm"]')),
        'mark delete opens the shared confirm modal');
  await finish();
  document.body.dataset.role = previousRole;
}

// Mark edit from the map popover must request the same digest ROW_ID as the table action.
{
  const previousRole = document.body.dataset.role;
  document.body.dataset.role = 'writer';
  installLeafletMock();
  const item = deferItem(11);
  const marks = deferMarks(11);
  fetchUrls.length = 0;
  await mountItem(11);
  item.resolve(itemPayload(11));
  await flushAsyncWork();
  marks.resolve(markDigest(11));
  await flushSeveral();

  eq(latestTreeMarkers().length, 1, 'mark map renders a geolocated digest row');
  latestTreeMarkers()[0].click();
  modalEl.querySelector('[data-action="edit-mark"]').click();
  await flushAsyncWork();

  const markFormUrls = fetchUrls
    .filter(u => u.startsWith('/api/piano-di-taglio/mark/form/'));
  eq(markFormUrls.at(-1), '/api/piano-di-taglio/mark/form/1101/',
     'mark map edit opens the form for the digest row_id');
  await finish();
  document.body.dataset.role = previousRole;
}

// A mark edit/save response must refresh both the detail table and map marker.
{
  installLeafletMock();
  const item = deferItem(11);
  const marks = deferMarks(11);
  await mountItem(11);
  item.resolve(itemPayload(11));
  await flushAsyncWork();
  marks.resolve(markDigest(11));
  await flushSeveral();

  const existingTable = tableInstances.at(-1);
  eq(existingTable.rowsPerPage, 20, 'Mark tree tables show twenty rows per page like surveys');
  const existingCard = contentEl.querySelector('.pdt-item-card');
  const existingMap = leafletMaps.at(-1);
  existingTable.sort(S.COL_NUMBER, 'number', false);
  const requestsBeforePatch = fetchUrls.length;
  const updated = markDigest(11, {
    [S.COL_D_CM]: 45,
    [S.COL_H_M]: 22.5,
    [S.COL_LAT]: 38.25,
    [S.COL_LON]: 16.35,
  });
  markDataOverrides.set('/api/piano-di-taglio/mark-trees/11/', updated);
  cache.applyResponseChanges({
    patches: [{ data_id: 'mark_trees_11', row_id: 1101, record: updated.rows[0] }],
  });
  await flushSeveral();

  check(tableInstances.at(-1) === existingTable, 'live mark edits keep the table instance');
  check(contentEl.querySelector('.pdt-item-card') === existingCard, 'live mark edits keep the detail card');
  check(leafletMaps.at(-1) === existingMap, 'live mark edits retain the map');
  eq(existingTable.currentSort, { column: S.COL_NUMBER, ascending: false },
     'live mark edits preserve the sort order');
  eq(fetchUrls.length, requestsBeforePatch, 'live mark patches need no follow-up GET');
  const latestTable = tableInstances.at(-1);
  const dCol = updated.columns.indexOf(S.COL_D_CM);
  eq(latestTable.data.map(row => row[dCol]), [45],
     'mark table reflects the edited digest row without re-rendering the detail page');
  eq(latestTreeMarkers().map(marker => marker.latlng), [[38.25, 16.35]],
     'mark map reflects the edited coordinates without re-rendering the detail page');
  await finish();
}

// The mark-table Filtra input drives the table, map, dendrometry, and ZIP rows.
{
  installLeafletMock();
  const item = deferItem(11);
  const marks = deferMarks(11);
  const digest = markDigest(11);
  const second = [...digest.rows[0]];
  second[digest.columns.indexOf(ROW_ID)] = 1102;
  second[digest.columns.indexOf(S.COL_NUMBER)] = 2;
  second[digest.columns.indexOf(S.COL_SPECIES)] = 'Faggio';
  second[digest.columns.indexOf(S.COL_D_CM)] = 40;
  second[digest.columns.indexOf(S.COL_V_M3)] = 2.4;
  second[digest.columns.indexOf(S.COL_MASS_Q)] = 15.4;
  second[digest.columns.indexOf(S.COL_LAT)] = 38.2;
  second[digest.columns.indexOf(S.COL_LON)] = 16.3;
  digest.rows.push(second);

  await mountItem(11);
  item.resolve(itemPayload(11));
  await flushAsyncWork();
  marks.resolve(digest);
  await flushSeveral();

  const totals = contentEl.querySelector('.subsection-totals');
  const unfilteredTotals = 'Valori totali: Numero alberi 2 · Volume 3,60 m³'
    + ' · Massa 24 q · Area basimetrica 0,20 m²';
  eq(totals.textContent, unfilteredTotals, 'mark header shows the four intervention totals');
  eq(latestTreeMarkers().length, 2, 'unfiltered mark map shows both trees');
  eq(chartInstances.length, 3, 'summary renders the three dendrometry charts');
  eq(chartInstances[0].data.datasets.map(dataset => dataset.label),
     ['Abete bianco', 'Faggio'], 'unfiltered dendrometry includes both species');
  eq(contentEl.querySelectorAll('.dendrometry-species-item').length, 2,
     'summary renders one shared species legend');
  eq(contentEl.querySelectorAll('.tree-dendrometry-summary input').length, 0,
     'species legend has no checkbox controls');
  eq(contentEl.querySelector('[data-target="dendrometry-parcels"]').hidden, true,
     'single-parcel marking does not offer a parcel selector');
  eq(contentEl.querySelectorAll('.pdt-dendrometry-table').length, 0,
     'summary does not render matrix tables');
  const chartInfo = contentEl.querySelectorAll('.dendrometry-chart-info');
  eq(chartInfo.map(info => info.children.map(line => line.textContent)), [
    ['Alberi totali: 2'],
    ['Volume totale: 3,60 m³'],
    ['Area totale: 0,20 m²', 'Diametro medio: 35,0, σ=5,0'],
  ], 'summary renders the same graph totals and stacked basal lines as Bosco');

  contentEl.querySelector('[data-action="export-dendrometry"]').click();
  await flushSeveral();
  eq(dendrometryExportCalls, 1, 'unfiltered dendrometry export is requested');
  eq(exportedDendrometryRowIds, null,
     'unfiltered dendrometry export lets the server select all marks');

  const search = contentEl.querySelector('.pdt-item-card .table-search');
  search.value = 'Faggio';
  search.dispatchEvent({ type: 'input' });
  await new Promise(resolve => setTimeout(resolve, 550));
  await flushSeveral();

  eq(tableInstances.at(-1).data.map(row => row[0]), [1102],
     'Filtra restricts the mark table');
  eq(totals.textContent, 'Valori filtrati: Numero alberi 1 · Volume 2,40 m³'
    + ' · Massa 15 q · Area basimetrica 0,13 m²',
  'Filtra updates the values and the common summary label');
  eq(latestTreeMarkers().map(marker => marker.latlng), [[38.2, 16.3]],
     'Filtra restricts the mark map');
  eq(chartInstances[0].data.datasets.map(dataset => dataset.label), ['Faggio'],
     'Filtra restricts the dendrometry charts');
  eq(contentEl.querySelectorAll('.dendrometry-species-item').length, 1,
     'Filtra restricts the shared species legend');
  eq(chartInfo[0].children.map(line => line.textContent), ['Alberi totali: 1'],
     'Filtra updates the graph summaries');

  contentEl.querySelector('[data-action="export-dendrometry"]').click();
  await flushSeveral();
  eq(dendrometryExportCalls, 2, 'filtered dendrometry export is requested');
  eq(exportedDendrometryRowIds, [1102],
     'dendrometry export submits only rows in the active filter');

  search.value = 'Specie inesistente';
  search.dispatchEvent({ type: 'input' });
  await new Promise(resolve => setTimeout(resolve, 550));
  eq(totals.textContent, 'Valori filtrati: Numero alberi 0 · Volume 0,00 m³'
    + ' · Massa 0 q · Area basimetrica 0,00 m²',
  'a filter with no matches shows zero for every mark total');

  search.value = '';
  search.dispatchEvent({ type: 'input' });
  await new Promise(resolve => setTimeout(resolve, 550));
  eq(totals.textContent, unfilteredTotals, 'clearing Filtra restores the intervention totals');
  await finish();
}

// A multi-parcel mark offers naturally ordered summary scopes; export keeps
// the complete table-filter scope, independent of the selected summary parcel.
{
  installLeafletMock();
  const item = deferItem(13);
  const marks = deferMarks(13);
  const digest = markDigest(13);
  const c = name => digest.columns.indexOf(name);
  const first = digest.rows[0];
  first[c(S.COL_PARCEL)] = '10';
  for (const [id, parcel, species, diameter, volume] of [
    [1302, '2a', 'Faggio', 40, null],
    [1303, '2', 'Abete bianco', 20, 0.3],
    [1304, '2', 'Abete bianco', 22, 0.5],
  ]) {
    const row = [...first];
    row[c(ROW_ID)] = id;
    row[c(S.COL_PARCEL)] = parcel;
    row[c(S.COL_SPECIES)] = species;
    row[c(S.COL_D_CM)] = diameter;
    row[c(S.COL_V_M3)] = volume;
    if (volume == null) {
      row[c(S.COL_H_M)] = null;
      row[c(S.COL_MASS_Q)] = null;
      row[c(S.COL_LAT)] = null;
      row[c(S.COL_LON)] = null;
    }
    digest.rows.push(row);
  }
  await mountItem(13);
  item.resolve(itemPayload(13));
  await flushAsyncWork();
  marks.resolve(digest);
  await flushSeveral();

  const control = contentEl.querySelector('[data-target="dendrometry-parcels"]');
  const select = control.querySelector('select');
  const info = contentEl.querySelectorAll('.dendrometry-chart-info');
  const exportButton = contentEl.querySelector('[data-action="export-dendrometry"]');
  const totals = contentEl.querySelector('.subsection-totals');
  const allParcelTotals = totals.textContent;
  eq(control.hidden, false, 'multi-parcel marking shows the summary selector');
  eq(select.children.map(option => option.textContent), ['Tutte', '2', '2a', '10'],
     'summary parcels are distinct and in natural order');
  eq(select.value, '', 'multi-parcel summary defaults to Tutte');
  eq(info[0].children.map(line => line.textContent), ['Alberi totali: 4'],
     'Tutte counts every marked tree, including the tree without coordinates');
  eq(info[1].children.map(line => line.textContent), ['Volume totale: 2,00 m³'],
     'Tutte sums volumes across all parcels');
  eq(info[2].children[0].textContent, 'Area totale: 0,27 m²',
     'Tutte sums basal area across all parcels');

  select.value = '2';
  select.dispatchEvent({ type: 'change' });
  eq(info[0].children.map(line => line.textContent), ['Alberi totali: 2'],
     'a parcel selection counts only that parcel');
  eq(info[1].children.map(line => line.textContent), ['Volume totale: 0,80 m³'],
     'a parcel selection sums only its volume');
  eq(info[2].children[0].textContent, 'Area totale: 0,07 m²',
     'a parcel selection sums its actual tree diameters');
  eq(chartInstances[0].data.datasets.map(dataset => dataset.label), ['Abete bianco'],
     'parcel selection updates the chart species');
  eq(latestTreeMarkers().length, 3, 'summary selection leaves the marked-tree map scope intact');
  eq(tableInstances.at(-1).data.length, 4, 'summary selection leaves the marked-tree table scope intact');
  eq(totals.textContent, allParcelTotals, 'the mark header follows the table across all parcels');

  exportButton.click();
  await flushSeveral();
  eq(exportedDendrometryRowIds, null,
     'a selected summary parcel still exports all parcel sets');

  const search = contentEl.querySelector('.pdt-item-card .table-search');
  search.value = 'Faggio';
  search.dispatchEvent({ type: 'input' });
  await new Promise(resolve => setTimeout(resolve, 550));
  await flushSeveral();
  eq(select.value, '2', 'table search preserves the selected summary parcel');
  eq(select.children.map(option => option.textContent), ['Tutte', '2', '2a', '10'],
     'table search retains the parcels involved in the full marking');
  eq(contentEl.querySelector('[data-target="dendrometry-chart-grid"]').hidden, true,
     'a selected parcel with no filtered trees shows an empty summary');
  eq(totals.textContent, 'Valori filtrati: Numero alberi 1 · Volume 0,00 m³'
    + ' · Massa 0 q · Area basimetrica 0,13 m²',
  'a mark without volume or mass still counts toward the number and basal area');
  eq(exportButton.disabled, false, 'export remains available for the complete search result');
  exportButton.click();
  await flushSeveral();
  eq(exportedDendrometryRowIds, [1302],
     'ZIP rows follow table search rather than the selected summary parcel');

  select.value = '';
  select.dispatchEvent({ type: 'change' });
  eq(info[0].children.map(line => line.textContent), ['Alberi totali: 1'],
     'Tutte shows the complete filtered marking');
  eq(info[1].children.map(line => line.textContent), ['Volume totale: 0,00 m³'],
     'an unknown-height tree contributes no volume');
  eq(info[2].children[0].textContent, 'Area totale: 0,13 m²',
     'an unknown-height tree still contributes basal area');
  await finish();
}

// Deleting a mark from the table must remove the corresponding map.
{
  const previousRole = document.body.dataset.role;
  document.body.dataset.role = 'writer';
  installLeafletMock();
  const item = deferItem(11);
  const marks = deferMarks(11);
  await mountItem(11);
  item.resolve(itemPayload(11));
  await flushAsyncWork();
  marks.resolve(markDigest(11));
  await flushSeveral();

  const existingTable = tableInstances.at(-1);
  const existingCard = contentEl.querySelector('.pdt-item-card');
  existingTable.sort(S.COL_NUMBER, 'number', false);
  const readsBeforeDelete = fetchUrls.filter(url => /\/item\/data\/|\/mark-trees\//.test(url)).length;
  const tableEl = contentEl.querySelector('.table-scroll');
  const row = el('tr', { className: 'sortable-table-row' });
  row.dataset.index = '0';
  const del = el('span', { className: 'action-icon action-delete' });
  row.appendChild(del);
  tableEl.appendChild(row);
  del.click();
  modalEl.querySelector('[data-action="confirm"]').click();
  await flushSeveral(6);

  check(tableInstances.at(-1) === existingTable, 'single deletion keeps the table instance');
  check(contentEl.querySelector('.pdt-item-card') === existingCard, 'single deletion keeps the detail card');
  eq(existingTable.currentSort, { column: S.COL_NUMBER, ascending: false },
     'single deletion preserves marking sort order');
  eq(fetchUrls.filter(url => /\/item\/data\/|\/mark-trees\//.test(url)).length,
     readsBeforeDelete, 'single deletion performs no follow-up item/mark GET');
  eq(tableInstances.at(-1).data, [], 'table delete refreshes the mark table to empty');
  check(!contentEl.querySelector('.tree-detail-map-host'),
        'table delete removes the mark map when no geolocated rows remain');
  await finish();
  document.body.dataset.role = previousRole;
}

// Deleting a mark from the map popover must remove it from the table.
{
  const previousRole = document.body.dataset.role;
  document.body.dataset.role = 'writer';
  installLeafletMock();
  const item = deferItem(11);
  const marks = deferMarks(11);
  await mountItem(11);
  item.resolve(itemPayload(11));
  await flushAsyncWork();
  marks.resolve(markDigest(11));
  await flushSeveral();

  latestTreeMarkers()[0].click();
  modalEl.querySelector('[data-action="delete-mark"]').click();
  modalEl.querySelector('[data-action="confirm"]').click();
  await flushSeveral(6);

  eq(tableInstances.at(-1).data, [], 'map delete refreshes the mark table to empty');
  check(!contentEl.querySelector('.tree-detail-map-host'),
        'map delete removes the mark map when no geolocated rows remain');
  await finish();
  document.body.dataset.role = previousRole;
}

// A stale Prelievi subsection load must not destroy the active item's table.
{
  const itemA = deferItem(21);
  const itemB = deferItem(22);
  const prelieviA = deferPrelievi();
  const prelieviB = deferPrelievi();
  await mountItem(21);
  itemA.resolve(itemPayload(21));
  await flushAsyncWork();
  await switchItem(22);
  itemB.resolve(itemPayload(22));
  await flushAsyncWork();
  prelieviB.resolve(prelieviDigest());
  await flushAsyncWork();
  const activeTable = tableInstances.at(-1);
  eq(activeTable.data.map(row => row[0]), [2201], 'active prelievi table belongs to item B');
  prelieviA.resolve(prelieviDigest());
  await flushAsyncWork();
  check(!activeTable.destroyed, 'stale prelievi load does not destroy active prelievi table');
  eq(tableInstances.at(-1).data.map(row => row[0]), [2201], 'stale prelievi load does not replace active prelievi table');
  await finish();
}

// Multi-row deletion retains the active view and all table state.
{
  const previousRole = document.body.dataset.role;
  document.body.dataset.role = 'writer';
  installLeafletMock();
  const item = deferItem(11), marks = deferMarks(11);
  const digest = markDigest(11);
  const seed = digest.rows[0];
  digest.rows = Array.from({ length: 32 }, (_, index) => {
    const row = [...seed]; row[0] = 1101 + index;
    row[digest.columns.indexOf(S.COL_NUMBER)] = index + 1;
    return row;
  });
  await mountItem(11); item.resolve(itemPayload(11)); await flushAsyncWork();
  marks.resolve(digest); await flushSeveral();
  const card = contentEl.querySelector('.pdt-item-card');
  const table = tableInstances.at(-1), map = leafletMaps.at(-1);
  table.sort(S.COL_NUMBER, 'number', false);
  const search = contentEl.querySelector('.table-search');
  search.value = 'Abete'; search.dispatchEvent({ type: 'input' });
  await new Promise(resolve => setTimeout(resolve, 550));
  table.currentPage = 2;
  const reads = fetchUrls.length;
  const tableEl = contentEl.querySelector('.table-scroll');
  tableEl.querySelector('.table-delete-toggle').click();
  for (const index of [0, 27]) {
    const row = el('tr', { className: 'sortable-table-row', dataset: { index: String(index) } });
    tableEl.appendChild(row); row.click();
  }
  contentEl.querySelector('.table-delete-selected').click();
  modalEl.querySelector('[data-action="confirm"]').click();
  await flushSeveral(6);
  check(contentEl.querySelector('.pdt-item-card') === card, 'multi-row deletion preserves the card');
  check(tableInstances.at(-1) === table && !table.destroyed, 'multi-row deletion retains its table');
  check(leafletMaps.at(-1) === map, 'multi-row deletion retains its map');
  eq(table.data.length, 30, 'multi-row deletion removes precisely its selection');
  eq(table.currentSort, { column: S.COL_NUMBER, ascending: false }, 'multi-row deletion preserves sorting');
  eq(table.currentPage, 2, 'multi-row deletion retains a still-valid page');
  eq(search.value, 'Abete', 'multi-row deletion preserves search text');
  eq(fetchUrls.length, reads + 1, 'multi-row deletion only needs its POST');
  const metadata = contentEl.querySelector('[data-target="metadata"]');
  const markedIndex = metadata.children.findIndex(child => child.textContent === S.COL_VOLUME_MARKED);
  eq(metadata.children[markedIndex + 1].textContent, '36,00 m³', 'parent marked total updates in place');
  eq(contentEl.querySelector('.subsection-totals').textContent,
    'Valori filtrati: Numero alberi 30 · Volume 36,00 m³'
    + ' · Massa 255 q · Area basimetrica 2,12 m²',
    'mark deletion updates all filtered totals across table pages');
  await finish(); document.body.dataset.role = previousRole;
}

// A conflict updates the table as well as the cache, without rebuilding the page.
{
  const previousRole = document.body.dataset.role;
  document.body.dataset.role = 'writer';
  const item = deferItem(11), marks = deferMarks(11);
  await mountItem(11); item.resolve(itemPayload(11)); await flushAsyncWork();
  marks.resolve(markDigest(11)); await flushSeveral();
  const table = tableInstances.at(-1), card = contentEl.querySelector('.pdt-item-card');
  const updated = markDigest(11, { [S.COL_D_CM]: 42 }); updated.rows[0][1] = 2;
  markDeleteResponse = { status: 400, data: { status: 'conflict', message: 'Aggiornato altrove',
    patches: [{ data_id: 'mark_trees_11', row_id: 1101, record: updated.rows[0] }] } };
  const tableEl = contentEl.querySelector('.table-scroll');
  tableEl.querySelector('.table-delete-toggle').click();
  const row = el('tr', { className: 'sortable-table-row', dataset: { index: '0' } });
  tableEl.appendChild(row); row.click();
  contentEl.querySelector('.table-delete-selected').click();
  modalEl.querySelector('[data-action="confirm"]').click(); await flushSeveral(6);
  check(tableInstances.at(-1) === table && contentEl.querySelector('.pdt-item-card') === card,
    'a version conflict retains the existing detail view');
  eq(table.data[0][1], 2, 'the visible table receives the conflict version');
  eq(table.data[0][updated.columns.indexOf(S.COL_D_CM)], 42, 'the visible table receives the conflict fields');
  check(contentEl.querySelector('.table-delete-selected').disabled,
    'the stale multi-row selection is cleared after a conflict');
  await finish(); document.body.dataset.role = previousRole;
}

// Source membership, distinct from filtering, refreshes parcel options and empty maps.
{
  installLeafletMock();
  const item = deferItem(13), marks = deferMarks(13);
  const digest = markDigest(13);
  const parcel = digest.columns.indexOf(S.COL_PARCEL);
  const base = digest.rows[0];
  digest.rows = ['10', '2', '2a'].map((name, index) => {
    const row = [...base]; row[0] = 1301 + index; row[parcel] = name; return row;
  });
  await mountItem(13); item.resolve(itemPayload(13)); await flushAsyncWork();
  marks.resolve(digest); await flushSeveral();
  const table = tableInstances.at(-1);
  const control = contentEl.querySelector('[data-target="dendrometry-parcels"]');
  const select = control.querySelector('select');
  select.value = '2'; select.dispatchEvent({ type: 'change' });
  cache.applyResponseChanges({ deletes: [{ data_id: 'mark_trees_13', row_id: 1303 }] });
  eq(select.value, '2', 'a source update preserves an available parcel choice');
  eq(select.children.map(option => option.textContent), ['Tutte', '2', '10'], 'deleted parcels leave the source selector');
  cache.applyResponseChanges({ deletes: [{ data_id: 'mark_trees_13', row_id: 1302 }] });
  eq(select.value, '', 'a removed parcel choice resets to Tutte');
  check(control.hidden, 'a single remaining parcel hides the selector');
  cache.applyResponseChanges({ deletes: [{ data_id: 'mark_trees_13', row_id: 1301 }] });
  check(!contentEl.querySelector('.tree-detail-map-host'), 'the final mark removes its empty map');
  const added = [...base]; added[0] = 1304;
  cache.applyResponseChanges({ patches: [{ data_id: 'mark_trees_13', row_id: 1304, record: added }] });
  await flushSeveral();
  check(Boolean(contentEl.querySelector('.tree-detail-map-host')), 'a first mark remounts the map');
  check(tableInstances.at(-1) === table, 'empty-to-populated updates preserve the table');
  eq(latestTreeMarkers().length, 1, 'the first restored mark is visible on the map');
  await finish();
}

console.log(`${passed} passed, ${failed} failed`);
process.exit(failed ? 1 : 0);
