// Regression tests for Ipso app-shell upload safety ordering.
// Run with: node apps/ipso/static/ipso/pwa/app.test.mjs

import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { buildBboxIndex, parcelIdentity } from '../../../../base/static/base/js/geo.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const styleSource = fs.readFileSync(path.join(here, 'style.css'), 'utf8');
const shellSource = fs.readFileSync(path.join(here, 'index.html'), 'utf8');
const mapLayersSource = fs.readFileSync(path.join(here, 'map-layers.js'), 'utf8');
const { Store: RealStore } = createRequire(import.meta.url)('./store.js');
const RealUpload = createRequire(import.meta.url)('./upload.js');
const RealIpso = createRequire(import.meta.url)('./ipso.js');
const { createLocator, createOverride } = createRequire(import.meta.url)('./parcel-locator.js');
const { createPointRecorder } = createRequire(import.meta.url)('./point-recorder.js');
const { GPS_GREEN_M } = createRequire(import.meta.url)('./constants.js');
const { S: catalog } = createRequire(import.meta.url)('./strings_it.js');
const appSource = fs.readFileSync(path.join(here, 'app.js'), 'utf8') + `\n` +
  `globalThis.__ipsoAppTest = { State, boot, onSave, onEnd, onDeleteTree, updateSaveEnabled, ` +
  `showResumeModal, prefillNumber, currentRecord, currentObservationRecord, renderTreesTable, ` +
  `renderObservationsTable, onObservationPhotosPicked, renderGpsStatus, ` +
  `captureCameraPhotoPosition, wireModeSelection, wirePreSession, wireMap, ensureMap, onHeightMeasuredToggle, recomputeAutoH, ` +
  `shouldAutoHeight, populateSpeciesOptions, validateReference, validateParcelFeatures, ` +
  `validateHistoryItem, validateHistoryDetail, formatHistoryMapRecordText, ` +
  `showScreen, wireHistory, showHistoryScreen, loadHistoryDetail, ` +
  `restoreCachedBootResources, refreshBootResources, fetchMapOverlays, refreshMapOverlaySnapshot, wireAppUpdateButton, ` +
  `registerServiceWorker, watchServiceWorkerUpdates, activatePendingAppUpdate, ` +
  `showResumeDiscardModal, confirmResumeDiscard, hideResumeDiscardModal, ` +
  `loadBearerToken, bearerHeaders };\n`;

let pass = 0;
const failures = [];
function check(ok, msg) {
  if (ok) pass += 1;
  else failures.push(msg);
}
function eq(actual, expected, msg) {
  const a = JSON.stringify(actual);
  const e = JSON.stringify(expected);
  check(a === e, `${msg}: expected ${e}, got ${a}`);
}

check(/\bmain\s*\{[^}]*\bpadding:\s*8px\s*;/.test(styleSource),
      'the Ipso main area has 8px padding');
const landingMarkup = shellSource.match(/<section id="screen-mode"[^>]*>([\s\S]*?)<\/section>/)[1];
check(!landingMarkup.includes('<h1'), 'the landing page uses the Ipso title in the app bar');
check(/\.mode-list\s*\{[^}]*\bflex:\s*1\s*;/.test(styleSource),
      'the landing button list fills its available height');
check(!shellSource.includes('id="btn-map-center"'), 'the map uses separate GPS and framing controls');

class MockElement {
  constructor(tag, id = '') {
    this.tagName = tag.toLowerCase();
    this.id = id;
    this.children = [];
    this.parentNode = null;
    this.className = '';
    this.textContent = '';
    this.dataset = {};
    this.type = '';
    this.value = '';
    this.hidden = false;
    this.checked = false;
    this.disabled = false;
    this._listeners = {};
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
        const add = force === undefined ? !next.has(name) : force;
        if (add) next.add(name); else next.delete(name);
        this._setClasses(next);
      },
    };
  }
  get options() { return this.children; }
  _classes() { return new Set(this.className.split(/\s+/).filter(Boolean)); }
  _setClasses(classes) { this.className = [...classes].join(' '); }
  appendChild(child) {
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  append(...children) {
    for (const child of children) this.appendChild(child);
  }
  remove() {
    if (this.parentNode) {
      this.parentNode.children = this.parentNode.children.filter(c => c !== this);
      this.parentNode = null;
    }
  }
  replaceChildren(...children) {
    this.children = [];
    for (const child of children) this.appendChild(child);
  }
  setAttribute(name, value) { this[name] = String(value); }
  getAttribute(name) { return this[name] ?? null; }
  closest() { return { hidden: false }; }
  querySelector() { return null; }
  reset() {}
  focus() {}
  addEventListener(type, fn) { (this._listeners[type] ||= []).push(fn); }
  async click() {
    for (const fn of this._listeners.click || []) {
      await fn({ target: this, preventDefault() {} });
    }
  }
  input(value) {
    this.value = value;
    for (const fn of this._listeners.input || []) fn({target: this});
  }
  change(checked) {
    this.checked = checked;
    for (const fn of this._listeners.change || []) fn({target: this});
  }
}

function makeHarness({ storedToken = 'test-token', hash = '', serviceWorker = null } = {}) {
  const events = [];
  const elements = new Map();
  const buttons = [];
  const element = (id) => {
    if (!elements.has(id)) elements.set(id, new MockElement('div', id));
    return elements.get(id);
  };
  element('modal-confirm-end');
  element('modal-confirm-discard').className = 'hidden';
  element('discard-title');
  element('discard-body');
  element('discard-cancel');
  element('discard-confirm');
  element('modal-resume').className = 'hidden';
  element('banner-reference').className = 'banner hidden';
  element('banner-storage').className = 'banner hidden';
  element('btn-app-update').className = 'hidden';
  element('resume-title');
  element('resume-body');
  element('resume-list');
  element('resume-footer');
  element('toast');

  const localValues = new Map(storedToken ? [['ipso.bearer_token', storedToken]] : []);
  const modes = {
    martellate: {
      id: 'martellate', labelKey: 'MODE_MARTELLATE',
      buttonId: 'btn-mode-martellate', enabled: true,
    },
    points: {
      id: 'points', labelKey: 'MODE_POINTS', preTitleKey: 'MODE_POINTS',
      buttonId: 'btn-mode-points', enabled: true,
    },
    samples: {
      id: 'samples', labelKey: 'MODE_SAMPLES',
      buttonId: 'btn-mode-samples', enabled: true,
    },
    free_survey: {
      id: 'free_survey', labelKey: 'MODE_FREE_SURVEYS',
      preTitleKey: 'PRE_NEW_FREE_SURVEY', buttonId: 'btn-mode-free-survey',
      autoHeight: true, freeSurvey: true, enabled: true,
    },
    map: {
      id: 'map', labelKey: 'MODE_MAP', buttonId: 'btn-mode-map',
      mapOnly: true, enabled: true,
    },
  };
  const strings = new Proxy({
    APP_UPDATE: 'Aggiorna app',
    APP_UPDATING: 'Aggiornamento…',
    MODE_MARTELLATE: 'Martellate',
    MODE_SAMPLES: 'Rilevamento alberi',
    MODE_POINTS: 'Rilevamento punti',
    MODE_FREE_SURVEYS: 'Rilevamenti liberi',
    MODE_MAP: 'Mappa',
    MODE_HISTORY: 'Storico',
    HISTORY_TITLE: 'Storico',
    HISTORY_EMPTY: 'Nessuno storico',
    HISTORY_LOADING: 'Caricamento alberi…',
    HISTORY_NETWORK_REQUIRED: 'Connessione necessaria',
    HISTORY_INVALID: 'history invalid',
    HISTORY_MAP_COUNTS: (mapped, total) => `${mapped}/${total}`,
    HISTORY_TREE_DIAMETER: (value) => `D=${value} cm`,
    HISTORY_TREE_HEIGHT: (value) => `h=${value} m`,
    HISTORY_TREE_HEIGHT_MISSING: 'h=—',
    ERROR_GEO_UNAVAILABLE: 'geo unavailable',
    ERROR_HTTP_STATUS: (status) => `HTTP ${status}`,
    ERROR_TOKEN_MISSING: 'token missing',
    ERROR_REFERENCE_INVALID: 'invalid reference',
    ERROR_GEOJSON_INVALID: 'invalid geojson',
    TOAST_REFERENCE_LOAD_ERROR: (msg) => `reference error: ${msg}`,
    TOAST_TERRENI_LOAD_ERROR: (msg) => `terreni error: ${msg}`,
    TOAST_DB_OPEN_ERROR: (msg) => `db error: ${msg}`,
    TOAST_BOOT_CACHE_ERROR: (msg) => `cache error: ${msg}`,
    TOAST_HISTORY_LOAD_ERROR: (msg) => `history error: ${msg}`,
    TOAST_REFERENCE_REQUIRED: 'reference required',
    TOAST_SESSION_START_ERROR: catalog.TOAST_SESSION_START_ERROR,
    REC_OBSERVATION_PHOTO_OK: 'ok',
    REC_OBSERVATION_PHOTO_ERROR: 'errore',
    TOAST_PHOTO_PROCESS_ERROR: (msg) => `photo error: ${msg}`,
    TOAST_UPLOAD_SIZE_WARNING: (size, limit) => `upload size ${size}/${limit}`,
    REC_OBSERVATION_PHOTOS_PROCESSING: (count) => `processing ${count}`,
    REFERENCE_OFFLINE_WARNING: 'offline reference',
    STORAGE_WARNING: 'storage warning',
    TOAST_DUPLICATE_NUMBER: (number) => `duplicate ${number}`,
    TOAST_SAVE_ERROR: detail => `save error: ${detail}`,
    TOAST_SAVE_FOLLOWUP_ERROR: detail => `saved; follow-up error: ${detail}`,
    GPS_PERMISSION_BANNER: 'gps denied',
    GPS_WARNING: catalog.GPS_WARNING,
    PRE_PICK_COMPRESA: 'pick region',
    PRE_PICK_SURVEY: 'pick survey',
    PRE_NEW_FREE_SURVEY: 'Nuovo rilevamento libero',
    REC_H_MEASURED: 'h misurata',
    REC_PRESERVED: 'Albero da preservare',
    SPECIES_OTHER: 'Altro',
    DONE_TITLE: 'Sessione esportata',
    DONE_BODY: (n) => `${n} alberi salvati su CSV.`,
    TOAST_EXPORT_ERROR: (msg) => `export error: ${msg}`,
    UPLOAD_RESUME_TITLE: 'Upload sospeso',
    RESUME_TITLE: 'Riprendi',
    RESUME_BODY: 'body',
    UPLOAD_RESUME_DO_NOW: 'Carica',
    UPLOAD_RESUME_KEEP_LOCAL: 'Mantieni locale',
    RESUME_RESUME: 'Riprendi',
    RESUME_EXPORT: 'Esporta',
    RESUME_DISCARD: 'Scarta',
    RESUME_DISCARD_TITLE: 'Scarta sessione',
    CANCEL: 'Annulla',
    RESUME_ARCHIVE_TITLE: 'Archivio locale',
    RESUME_ARCHIVE_BODY: 'archive body',
    RESUME_STATUS_EXPORTED: 'esportata',
    RESUME_STATUS_ABANDONED: 'scartata',
    RESUME_CLOSE: 'Continua',
    RESUME_DISCARD_CONFIRM: 'confirm discard',
    where: (sess) => sess.compresa || '',
  }, {
    get(target, property) {
      return Object.prototype.hasOwnProperty.call(target, property)
        ? target[property]
        : String(property);
    },
  });
  const context = {
    console,
    setTimeout: () => 0,
    clearTimeout: () => {},
    URLSearchParams,
    APP_VERSION: 'test',
    IPSO_BEARER_STORAGE_KEY: 'ipso.bearer_token',
    IPSO_OPERATOR_STORAGE_KEY: 'ipso.operatore',
    IPSO_SPECIES_STORAGE_KEY: 'ipso.specie',
    GPS_GREEN_M,
    GPS_STALE_MS: 10000,
    SAVE_COOLDOWN_MS: 300,
    SAVE_COOLDOWN_RECHECK_MS: 320,
    IPSO_SECRET_HASH_PARAM: 'secret',
    IPSO_REF_SPECIES: 'species',
    IPSO_REF_PARCELS: 'parcels',
    FIELD_REGIONS: 'regions',
    IPSO_REF_HYPSOMETRY: 'ipsometrica',
    IPSO_REF_SAMPLING: 'sampling',
    IPSO_REF_SURVEYS: 'surveys',
    IPSO_REF_SAMPLE_AREAS: 'sample_areas',
    IPSO_REF_SAMPLE_AREA_MAX_NUMBERS: 'sample_area_max_numbers',
    IPSO_REF_PAI: 'pai',
    IPSO_REF_PRESERVED_TREES: 'preserved_trees',
    IPSO_REF_OBSERVATION_CATEGORIES: 'observation_categories',
    IPSO_REF_UPLOAD: 'upload',
    IPSO_REF_HISTORY: 'history',
    IPSO_HISTORY_MARK: 'mark',
    IPSO_HISTORY_SURVEY: 'survey',
    HISTORY_CACHE_TTL_MS: 3600000,
    FIELD_ID: 'id',
    FIELD_KIND: 'kind',
    FIELD_LABEL: 'label',
    FIELD_YEAR: 'year',
    FIELD_DETAIL_URL: 'detail_url',
    FIELD_TREE_COUNT: 'tree_count',
    FIELD_MAPPED_TREE_COUNT: 'mapped_tree_count',
    FIELD_TREES: 'trees',
    RECORDS: 'records',
    FIELD_SURVEY_ID: 'survey_id',
    FIELD_SAMPLE_GRID_ID: 'sample_grid_id',
    FIELD_SAMPLE_AREA_ID: 'sample_area_id',
    FIELD_MAX_TREE_NUMBER: 'max_tree_number',
    FIELD_REGION_ID: 'region_id',
    FIELD_PARCEL_ID: 'parcel_id',
    FIELD_SPECIES: 'species',
    FIELD_SPECIES_ID: 'species_id',
    FIELD_SELECTABLE: 'selectable',
    FIELD_D_CM: 'd_cm',
    FIELD_H_M: 'h_m',
    FIELD_CSV_TEXT: 'csv_text',
    FIELD_CLIENT_PHOTO_ID: 'client_photo_id',
    FIELD_CONTENT_TYPE: 'content_type',
    FIELD_SIZE_BYTES: 'size_bytes',
    FIELD_MAX_BYTES: 'max_bytes',
    FIELD_WIDTH_PX: 'width_px',
    FIELD_HEIGHT_PX: 'height_px',
    FIELD_ORIGINAL_SIZE_BYTES: 'original_size_bytes',
    FIELD_ORIGINAL_WIDTH_PX: 'original_width_px',
    FIELD_ORIGINAL_HEIGHT_PX: 'original_height_px',
    FIELD_CONVERSION_STATUS: 'conversion_status',
    FIELD_CONVERSION_REASON: 'conversion_reason',
    FIELD_ORIGINAL_FILENAME: 'original_filename',
    PHOTO_CONVERSION_CONVERTED: 'converted',
    PHOTO_CONVERSION_ORIGINAL: 'original',
    PHOTO_CONVERSION_UNAVAILABLE: 'unavailable',
    PHOTO_CONVERSION_FAILED: 'failed',
    FIELD_LAT: 'lat',
    FIELD_LON: 'lon',
    FIELD_ACC_M: 'acc_m',
    FIELD_TAKEN_AT: 'taken_at',
    FIELD_TEXT: 'text',
    FIELD_CATEGORIES: 'categories',
    FIELD_CATEGORY_IDS: 'category_ids',
    FIELD_PHOTOS: 'photos',
    FIELD_DATE: 'date',
    ipsoPositiveInt(value) {
      return Number.isInteger(value) && value > 0 ? value : null;
    },
    FIELD_COPPICE: 'coppice',
    FIELD_PRESERVED: 'preserved',
    IPSO_WORK_PACKAGE_SAMPLING_SURVEY_PREFIX: 'sampling_survey:',
    window: {
      AbiesGeoReady: Promise.resolve(),
      location: {
        hash, pathname: '/ipso/', search: '',
        reload() { events.push('reload'); },
      },
      history: { replaceState(_state, _title, url) { events.push(['replaceState', url]); } },
      addEventListener() {},
      confirm() { events.push('confirm'); return true; },
    },
    navigator: serviceWorker ? { serviceWorker, onLine: true } : { onLine: true },
    localStorage: {
      getItem(key) { return localValues.get(key) || ''; },
      setItem(key, value) { localValues.set(key, value); },
    },
    document: {
      createElement(tag) {
        const el = new MockElement(tag);
        if (tag === 'button') buttons.push(el);
        return el;
      },
      createElementNS(_ns, tag) { return new MockElement(tag); },
      getElementById: element,
      querySelectorAll: () => [],
      addEventListener() {},
      visibilityState: 'visible',
    },
    S: strings,
    IpsoModes: {
      MARTELLATE: 'martellate',
      POINTS: 'points',
      SAMPLES: 'samples',
      FREE_SURVEY: 'free_survey',
      OBSERVATIONS: 'observations',
      get(id) { events.push(['modeGet', id]); return modes[id] || modes.martellate; },
      defaultMode() { return modes.martellate; },
      all() {
        return [
          modes.samples, modes.points, modes.martellate,
          modes.map,
        ];
      },
    },
    session: {
      nextNumberDefault(trees) {
        const numbers = trees.map(tree => tree.numero)
          .filter(number => Number.isInteger(number));
        return numbers.length ? Math.max(...numbers) + 1 : null;
      },
    },
    Store: {
      numberExists: (...args) => RealStore.numberExists(...args),
      STATUS_PENDING_UPLOAD: 'pending_upload',
      STATUS_OPEN: 'open',
      STATUS_EXPORTED: 'exported',
      STATUS_ABANDONED: 'abandoned',
      UPLOAD_STATUS_LOCAL_ONLY: 'local_only',
      uuid() { return `uuid-${events.length}`; },
      async openDb() { events.push('openDb'); return {}; },
      async getCachedBootResources() {
        events.push('getCachedBootResources');
        return { reference: null, terreni: null };
      },
      async cacheReference(_db, value) { events.push(['cacheReference', value]); },
      async cacheTerreni(_db, value) { events.push(['cacheTerreni', value]); },
      async getCachedHistoryDetail() { events.push('getCachedHistoryDetail'); return null; },
      async cacheHistoryDetail(_db, kind, id, value) {
        events.push(['cacheHistoryDetail', kind, id, value]);
      },
      async listResumableSessions() { events.push('listResumableSessions'); return []; },
      async listRecoverableSessions() { events.push('listRecoverableSessions'); return []; },
      async listTrees() {
        events.push('listTrees');
        return [{ id: 1, seq: 1, specie: 'Abete' }];
      },
      async addTree() { events.push('addTree'); return { seq: 1, gruppo: '' }; },
      async deleteTree(_db, sessionId, treeId) { events.push(['deleteTree', sessionId, treeId]); },
      async getSession(_db, sessionId) { events.push(['getSession', sessionId]); return { ...session, id: sessionId }; },
      async setSessionStatus() { events.push('setSessionStatus'); },
      async setSessionPendingUpload(_db, sessionId, payload, count) {
        events.push(['setSessionPendingUpload', sessionId, payload, count]);
      },
      async freezePendingPayload(_db, _id, payload) { return payload; },
      async setSessionUploadStatus() { events.push('setSessionUploadStatus'); },
    },
    csv: {
      formatFile() { events.push('csv'); return 'csv-text'; },
      filename() { return 'final.csv'; },
      formatDate: (ymd) => ymd,
    },
    upload: {
      validatePhotoLimits: RealUpload.validatePhotoLimits,
      planUploadPages: RealUpload.planUploadPages,
      uploadMaxBytes() { return 30 * 1024 * 1024; },
      distanceMeters() { return 0; },
      buildUploadPayload() {
        events.push('buildPayload');
        throw new Error('validation failed');
      },
    },
    IpsoPhotos: {
      async prepareObservationPhoto(file) {
        return {
          blob: file,
          contentType: file.type || '',
          sizeBytes: file.convertedSize || file.size || 0,
          originalFilename: file.name || '',
          width_px: file.width_px || null,
          height_px: file.height_px || null,
          original_size_bytes: file.size || 0,
          original_width_px: file.original_width_px || null,
          original_height_px: file.original_height_px || null,
          conversion_status: file.conversion_status || 'converted',
          conversion_reason: file.conversion_reason || '',
        };
      },
      formatBytes(bytes) { return `${bytes} B`; },
    },
    IpsoFormat: {
      fmtDecimal: (v, n) => v.toFixed(n).replace('.', ','),
      fmtCoord(value) { return Number(value).toFixed(6); },
      fmtInt(value) { return String(Number(value)); },
      fmtDecimal2(value) { return Number(value).toFixed(2).replace('.', ','); },
    },
    ipso: {
      lookupReference: RealIpso.lookupReference,
      lookup(ipsometrica, compresa, specie) {
        return ipsometrica && ipsometrica[compresa]
          ? ipsometrica[compresa][specie] || null : null;
      },
      computeH(eq, d) { return eq ? Math.round(eq.a * Math.log(d) + eq.b) : null; },
    },
    createUploadFlow() {
      return {
        enter(sessionId, payload, count) {
          events.push(['uploadEnter', sessionId, payload, count]);
        },
        wire() {},
      };
    },
    createNumpad() {
      return { mount() {}, value() { return ''; }, setValue() {} };
    },
    downloadText() { events.push('download'); },
    fetch: async () => { throw new Error('offline'); },
  };
  vm.createContext(context);
  vm.runInContext(mapLayersSource, context, { filename: 'map-layers.js' });
  vm.runInContext(appSource, context, { filename: 'app.js' });
  return { context, events, elements, buttons, localValues };
}

function referenceFixture(version = 'cached') {
  return {
    reference_version: version,
    species: [{ id: 10, common: 'Abete' }],
    parcels: [{ region_id: 1, parcel_id: 100, compresa: 'Serra', particella: '1' }],
    ipsometrica: {},
    sampling: { surveys: [], sample_areas: [] },
    pai: { preserved_trees: [] },
    observation_categories: [],
  };
}

const session = {
  id: 's1',
  status: 'pending_upload',
  mode: 'martellate',
  data: '2026-06-17',
  compresa: 'Serra',
  operatore: 'Mario',
  tree_count: 1,
};

// The position control and the framing control use separate map targets.
{
  const { context, elements } = makeHarness();
  const app = context.__ipsoAppTest;
  const calls = [];
  app.State.map = {
    ready: () => true, invalidate() {},
    setParcelsVisible(visible) { calls.push(['parcels', visible]); },
    renderOverlays(scope) { calls.push(['overlays', scope]); },
    renderRecords() {},
  };
  const road = (id) => ({
    properties: {region_id: 1, road_type_id: id, road_type: 'Strada ' + id, sort_order: id},
  });
  app.State.mapStandalone = true;
  app.State.mapOverlays = {data: {roads: {features: [road(1), road(2)]}}};
  app.wireMap();
  app.showScreen('screen-map');
  await elements.get('btn-map-layers')?.click();
  eq(app.State.currentScreen, 'screen-map-layers', 'the layers button opens display settings');
  if (app.State.currentScreen === 'screen-map-layers') {
    const master = elements.get('map-layer-roads');
    const [, second] = elements.get('map-road-types').children;
    second.children[0].change(false);
    master.change(false);
    check(elements.get('map-road-controls').disabled, 'an off master disables its subcontrols');
    master.change(true);
    check(!second.children[0].checked, 're-enabling roads preserves individual road types');
    check(calls.length === 0, 'the layer choices are a draft until confirmation');
    await elements.get('map-layers-confirm').click();
    eq(calls.at(-1), ['overlays', {roads: [road(1)], drawings: []}], 'confirmation redraws the filtered overlay');
    await elements.get('btn-map-layers').click();
    elements.get('map-layer-parcels').change(false);
    await elements.get('map-layers-cancel').click();
    check(JSON.parse(context.localStorage.getItem('ipso.map_layers')).parcels,
          'cancel keeps the previous parcel visibility');
  }
}

// Map layer edits remain a draft until confirmed.
{
  const { context, elements } = makeHarness();
  const app = context.__ipsoAppTest;
  const calls = [];
  app.State.map = {
    ready: () => true,
    center(options = {}) { calls.push(options); return true; },
    fitRecords(records) { calls.push(records); return true; },
  };
  app.State.lastFix = {lat: 38, lon: 16};
  app.wireMap();
  for (const id of ['btn-map-position', 'btn-map-frame']) await elements.get(id)?.click();
  eq(calls, [{fix: app.State.lastFix}, {}], 'GPS centers on a fix and framing ignores it');
  app.State.mapHistory = true;
  app.State.historyDetail = {trees: [{lat: 38.5, lon: 16.5}]};
  await elements.get('btn-map-frame')?.click();
  eq(calls.at(-1), app.State.historyDetail.trees, 'the framing button fits the selected history trees');
}

// The app bar follows screen and recording context.
{
  const { context, elements } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.session = {mode: 'points', compresa: 'Serra', point_set_name: 'Strada nord'};
  app.showScreen('screen-rec');
  eq([elements.get('app-section')?.textContent, elements.get('app-session')?.textContent],
     ['Rilevamento punti', 'Strada nord'], 'recording breadcrumbs show the workflow and survey name');
  app.State.mapStandalone = true;
  app.State.mapHistory = true;
  app.showScreen('screen-map');
  eq(elements.get('app-section')?.textContent, 'Storico', 'history map retains its workflow context');
  app.State.mapHistory = false;
  app.showScreen('screen-map');
  eq(elements.get('app-section')?.textContent, 'Mappa', 'standalone map has its own breadcrumb');
  app.showScreen('screen-mode');
  check(elements.get('sub-status')?.hidden, 'the landing page has no breadcrumb after Ipso');
}

// Both field survey entry points are reachable from the landing page.
{
  const { context, elements } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.reference = referenceFixture();
  app.wireModeSelection();
  const trees = elements.get('btn-mode-samples');
  check(trees.textContent === 'Rilevamento alberi', 'tree survey landing label');
  await trees.click();
  check(!elements.get('field-sample-survey').hidden &&
        elements.get('in-sample-survey').options[0].value === '',
        'free survey is the first tree survey option');
  const points = elements.get('btn-mode-points');
  check(points.textContent === 'Rilevamento punti', 'point survey landing label');
  await points.click();
  let invalid = false;
  try { app.validateReference({...referenceFixture(), regions: [{id: null, name: 'Serra'}]}); }
  catch { invalid = true; }
  check(invalid, 'malformed region catalog is rejected before replacing the offline reference');
  check(!elements.get('field-point-name').hidden && elements.get('in-point-name').required,
        'point surveys ask for a name');

  context.createPointRecorder = createPointRecorder;
  context.createGps = () => ({ start() {} });
  context.Store.startSession = async (_db, fields) => ({ id: 'point-1', status: 'open', ...fields });
  const element = context.document.getElementById;
  element('in-operatore').value = 'Mario';
  element('in-data').value = '2026-06-17';
  element('in-compresa').value = 'Serra';
  element('in-point-name').value = 'Strada nord';
  app.wirePreSession();
  const [submit] = element('pre-form')._listeners.submit;
  await submit({ preventDefault() {} });
  eq(app.State.currentScreen, 'screen-rec', 'a point survey opens the recorder');
  eq(element('rec-where').textContent, 'Serra', 'the point recorder shows the region in its header');
}

// Parcel-backed sessions open the recorder and use the same names on the map.
{
  const { context } = makeHarness();
  const app = context.__ipsoAppTest;
  const element = context.document.getElementById;
  const region = 'Serra-Nord';
  const parcel = { region_id: 1, parcel_id: 100, compresa: region, particella: '7a' };
  const feature = {
    type: 'Feature', properties: { layer: region, name: `${region}-7a`, region_id: 1, parcel_id: 100 },
    geometry: { type: 'Polygon', coordinates: [[[16, 38], [16.01, 38], [16, 38.01], [16, 38]]] },
  };
  Object.assign(context, { buildBboxIndex, parcelIdentity, createLocator, createOverride });
  context.createGps = () => ({ start() {} });
  context.Store.startSession = async (_db, fields) => ({ id: 'mark-1', status: 'open', ...fields });
  context.session.validateTree = () => [];
  app.State.numpad = { clear() {}, setFocus() {}, value() { return ''; } };
  app.State.reference = {
    ...referenceFixture(), parcels: [parcel, { ...parcel, parcel_id: 101, particella: '8' }],
  };
  app.State.parcelFeatures = [feature];
  element('in-operatore').value = 'Mario';
  element('in-data').value = '2026-06-17';
  element('in-compresa').value = region;
  app.wirePreSession();
  const [submit] = element('pre-form')._listeners.submit;
  await submit({ preventDefault() {} });
  eq(app.State.currentScreen, 'screen-rec', 'a parcel-backed martellata opens the recorder');
  eq(element('toast').textContent, '', 'starting a parcel-backed session shows no error');
  eq(app.State.session?.region_id, 1, 'the recording session keeps the selected region ID');
  eq(element('in-particella-rec').options.map(option => option.value), ['__auto__', '7a'],
     'the recorder offers the mapped parcel even when the region name contains a hyphen');

  context.createOrientationMap = options => {
    eq(options.featureName(feature), '7a', 'the orientation map uses the same parcel label');
    eq(options.featureName({ properties: { layer: region, name: `${region}-8` } }), '8',
       'the orientation map labels older GeoJSON without IDs');
    return {};
  };
  app.ensureMap();
}

// A previously provisioned device keeps using the bearer secret stored before
// the upgrade unless a fresh provisioning fragment explicitly replaces it.
{
  const { context, localValues } = makeHarness({ storedToken: 'old-shared-secret' });
  const app = context.__ipsoAppTest;
  app.State.bearerToken = app.loadBearerToken();
  check(app.State.bearerToken === 'old-shared-secret',
        'upgrade reuses the stored shared Ipso secret');
  eq(app.bearerHeaders(), { Authorization: 'Bearer old-shared-secret' },
     'stored shared secret is sent as the bearer token');
  check(localValues.get('ipso.bearer_token') === 'old-shared-secret',
        'reading the stored secret does not rewrite it');
}

{
  const { context, localValues, events } = makeHarness({
    storedToken: 'old-shared-secret',
    hash: '#secret=new-shared-secret',
  });
  const app = context.__ipsoAppTest;
  check(app.loadBearerToken() === 'new-shared-secret',
        'provisioning fragment intentionally replaces the stored shared secret');
  check(localValues.get('ipso.bearer_token') === 'new-shared-secret',
        'new provisioning secret is persisted for later launches');
  check(events.some(event => Array.isArray(event) && event[0] === 'replaceState' &&
        !event[1].includes('secret=')),
        'provisioning fragment is removed from the address bar');
}

// In free surveys an unchecked h_measured box means h is derived from the
// region/species regression, not manually entered.
{
  const { context } = makeHarness();
  const app = context.__ipsoAppTest;
  context.session.validateTree = () => [];
  app.State.reference = {
    ...referenceFixture(),
    ipsometrica: { Serra: { Abete: { a: 0, b: 18, hypso_param_set_id: 44 } } },
  };
  app.State.session = { ...session, status: 'open', mode: 'free_survey', region_id: 1 };
  app.State.speciesName = 'Abete';
  app.State.override = { resolve: () => '1' };
  let hValue = '';
  app.State.numpad = {
    value(field) { return { d: '42', h: hValue, numero: '' }[field] || ''; },
    setValue(field, value) { if (field === 'h') hValue = value; },
  };

  const measured = context.document.getElementById('in-h-measured');
  measured.checked = false;
  app.onHeightMeasuredToggle();
  check(app.shouldAutoHeight(), 'unchecked free-survey h_measured enables auto height');
  check(hValue === '18', 'unchecked free-survey h_measured computes h');
  let record = app.currentRecord();
  check(record.h_measured === 0, 'derived free-survey h is recorded as unmeasured');
  check(record.hypso_param_set_id === 44,
        'derived free-survey h records the regression parameter set');

  measured.checked = true;
  app.onHeightMeasuredToggle();
  check(hValue === '', 'checking h_measured clears the derived height');
  record = app.currentRecord();
  check(record.h_measured === 1, 'checked free-survey h is recorded as measured');
}

// Free-survey rows preserve the explicit h_measured and preserved flags.
{
  const { context } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.reference = referenceFixture();
  app.State.session = { ...session, status: 'open', mode: 'free_survey', region_id: 1 };
  app.State.speciesName = 'Abete';
  app.State.override = { resolve: () => '1' };
  app.State.numpad = {
    value(field) { return { d: '42', h: '22', numero: '' }[field] || ''; },
  };
  context.document.getElementById('in-h-measured').checked = false;
  context.document.getElementById('in-preserved').checked = true;

  const record = app.currentRecord();
  check(record.numero === null, 'free-survey tree number is optional');
  eq([record.specie, record.particella, record.gruppo], ['Abete', '1', ''],
     'transient UI names still produce the stored name snapshots and group');
  check(record.h_measured === 0, 'free-survey row preserves h_measured false');
  check(record.preserved === true, 'free-survey row preserves the PAI flag');
}

// Canonical IDs are captured with each observation; names remain display/CSV
// data and are not deferred until upload time.
{
  const { context } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.reference = referenceFixture();
  app.State.session = { ...session, status: 'open', region_id: 1 };
  app.State.speciesName = 'Abete';
  app.State.override = { resolve: () => '1' };
  app.State.numpad = {
    value(field) { return { d: '42', h: '22', numero: '7' }[field] || ''; },
  };
  context.document.getElementById('in-gruppo').value = 'A';
  const record = app.currentRecord();
  check(record.region_id === 1, 'record captures canonical region ID');
  check(record.parcel_id === 100, 'record captures canonical parcel ID');
  check(record.species_id === 10, 'record captures canonical species ID');
  check(record.specie === 'Abete' && record.particella === '1',
        'record retains names for display and CSV export');
}

// A parcel's management class never determines the recorded tree morphology.
{
  const { context } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.reference = {
    ...referenceFixture(),
    sampling: {
      surveys: [{ survey_id: 7, sample_grid_id: 70 }],
      sample_areas: [{
        sample_area_id: 123, sample_grid_id: 70,
        region_id: 1, parcel_id: 100, compresa: 'Serra', particella: '1',
        number: 'A1', coppice: true,
      }],
    },
  };
  app.State.session = {
    ...session, status: 'open', mode: 'samples', region_id: 1,
    work_package_id: 'sampling_survey:7',
  };
  app.State.speciesName = 'Abete';
  app.State.override = {
    getMode: () => 'manual', getManual: () => '123',
  };
  app.State.numpad = {
    value(field) { return { d: '42', h: '22', numero: '7' }[field] || ''; },
  };

  const sampleRecord = app.currentRecord();
  check(sampleRecord.coppice === false,
        'sample recording stays high forest in a coppice-managed parcel');
}

// A waiting service worker is exposed as an explicit footer update action.
{
  const workerMessages = [];
  const waiting = {
    postMessage(message) { workerMessages.push(message); },
  };
  const registration = {
    waiting,
    async update() {},
    addEventListener() {},
  };
  const swListeners = {};
  const serviceWorker = {
    controller: {},
    async register(url, options) {
      eq([url, options.updateViaCache], ['./sw.js', 'none'],
         'service worker registration bypasses the browser cache');
      return registration;
    },
    addEventListener(type, handler) { swListeners[type] = handler; },
  };
  const { context, elements, events } = makeHarness({ serviceWorker });
  const app = context.__ipsoAppTest;
  app.wireAppUpdateButton();
  app.registerServiceWorker();
  await Promise.resolve();

  const button = elements.get('btn-app-update');
  check(!button.classList.contains('hidden'),
        'waiting service worker shows the update button');
  check(button.textContent === 'Aggiorna app',
        'update button uses the localized label');
  app.showScreen('screen-rec');
  check(elements.get('app-footer')?.hidden, 'the version footer is hidden during recording');
  await button.click();
  eq(workerMessages, [], 'recording blocks direct activation of a waiting worker');
  workerMessages.length = 0;
  app.showScreen('screen-mode');
  check(elements.get('app-footer')?.hidden === false, 'the version footer appears on the landing page');
  await button.click();
  eq(workerMessages, [{ type: 'SKIP_WAITING' }],
     'update button asks the waiting worker to activate');
  check(button.disabled, 'update button is disabled while activation is pending');
  check(button.textContent === 'Aggiornamento…',
        'update button switches to the localized pending label');
  app.showScreen('screen-rec');
  swListeners.controllerchange();
  check(!events.includes('reload'), 'a worker change during recording does not reload Ipso');
  app.showScreen('screen-mode');
  eq(events.filter(event => event === 'reload'), ['reload'],
     'the pending worker change reloads Ipso on return to the landing page');
}

// Installing workers only expose the update action once they reach installed.
{
  const workerListeners = {};
  const installing = {
    state: 'installing',
    addEventListener(type, handler) { workerListeners[type] = handler; },
  };
  const registrationListeners = {};
  const registration = {
    waiting: null,
    installing: null,
    async update() {},
    addEventListener(type, handler) { registrationListeners[type] = handler; },
  };
  const serviceWorker = {
    controller: {},
    async register() { return registration; },
    addEventListener() {},
  };
  const { context, elements } = makeHarness({ serviceWorker });
  const app = context.__ipsoAppTest;
  app.wireAppUpdateButton();
  app.registerServiceWorker();
  await Promise.resolve();

  const button = elements.get('btn-app-update');
  check(button.classList.contains('hidden'),
        'installing service worker does not show the update button');
  registration.installing = installing;
  registrationListeners.updatefound();
  installing.state = 'installed';
  registration.waiting = installing;
  workerListeners.statechange();
  check(!button.classList.contains('hidden'),
        'installed service worker shows the update button');
}

// Overlay snapshots survive failed revalidation and invalid downloads.
{
  const { context } = makeHarness();
  const app = context.__ipsoAppTest;
  const collection = {type: 'FeatureCollection', features: []};
  const cached = {
    data: {roads: collection, drawings: collection},
    etag: 'W/"prior"',
  };
  context.Store.getCachedBootResources = async () => ({reference: null, terreni: null, mapOverlays: cached});
  await app.restoreCachedBootResources();
  eq(app.State.mapOverlays, cached, 'cold start restores the last good map overlays');
  app.State.bearerToken = 'map-token';
  context.fetch = async (url, options) => {
    eq([url, options.cache, options.headers.Authorization, options.headers['If-None-Match']],
       ['map-overlays.json', 'no-store', 'Bearer map-token', cached.etag],
       'map overlay refresh conditionally fetches bearer-protected data');
    return {status: 304};
  };
  if (app.fetchMapOverlays) {
    eq(await app.fetchMapOverlays(), cached, 'a 304 retains cached overlay geometry');
  } else {
    check(false, 'map overlay refresh supports conditional validation');
  }
  context.fetch = async () => ({ok: true, json: async () => ({drawings: []})});
  await app.refreshMapOverlaySnapshot();
  eq(app.State.mapOverlays, cached, 'invalid downloads leave the last good overlay snapshot in use');
}

// History filters, cache, and detail validation.
{
  const { context, elements } = makeHarness();
  const app = context.__ipsoAppTest;
  const mark = {
    kind: 'mark', id: 7, year: 2026, tree_count: 1,
    label: 'Martellata: Piano Serra/1 2026 (1 albero)',
    detail_url: '/api/ipso/history/mark/7/',
  };
  const survey = {
    kind: 'survey', id: 9, year: 2025, tree_count: 1,
    label: 'Rilevamento: Inventàrio (1 albero)',
    detail_url: '/api/ipso/history/survey/9/',
  };
  app.State.reference = { ...referenceFixture(), history: [mark, survey] };
  app.wireHistory();
  app.showHistoryScreen();
  eq(
    elements.get('history-list').children.map((child) => child.textContent),
    [mark.label, survey.label],
    'history screen preserves the server-provided reverse-year ordering',
  );
  check(app.State.currentScreen === 'screen-history', 'history list is a top-level screen');
  const search = elements.get('history-search');
  const visibleLabels = () => elements.get('history-list').children
    .filter(row => !row.hidden).map(row => row.textContent);
  if (search) search.input('INVENTARIO 2025');
  eq(visibleLabels(), [survey.label], 'history search matches name and year without case or accents');
  if (search) search.input('no match');
  eq(visibleLabels(), [], 'history search hides all entries when there is no match');
  check(elements.get('history-empty')?.hidden === false, 'history search shows its empty state');
  app.showHistoryScreen();
  eq(visibleLabels(), [mark.label, survey.label], 'entering history from home clears the previous search');

  const detail = {
    ...mark, mapped_tree_count: 1,
    trees: [{
      species_id: 1, species: 'Abete', d_cm: 31, h_m: '18.25',
      lat: 38.5, lon: 16.1,
    }],
  };
  app.State.db = {};
  context.Store.getCachedHistoryDetail = async () => detail;
  context.fetch = async () => { throw new Error('fresh history cache must skip fetch'); };
  eq(await app.loadHistoryDetail(mark), detail, 'fresh history detail loads from IndexedDB');

  let request = null;
  context.Store.getCachedHistoryDetail = async () => null;
  context.fetch = async (url, options) => {
    request = { url, options };
    return { ok: true, json: async () => detail };
  };
  app.State.bearerToken = 'history-token';
  eq(await app.loadHistoryDetail(mark), detail, 'history cache miss loads from Abies');
  check(request.url === mark.detail_url, 'history fetch uses the reference detail URL');
  check(request.options.cache === 'no-store', 'history fetch bypasses HTTP and service-worker caches');
  check(request.options.headers.Authorization === 'Bearer history-token',
        'history fetch carries the Ipso bearer');

  let mismatchRejected = false;
  try { app.validateHistoryDetail({ ...detail, id: 8 }, mark); }
  catch (_) { mismatchRejected = true; }
  check(mismatchRejected, 'history detail identity mismatches are rejected');
  check(
    !app.validateHistoryItem({
      ...mark, detail_url: '/api/ipso/history/survey/7/',
    }),
    'history items cannot redirect the bearer to a mismatched API route',
  );

  const validTree = detail.trees[0];
  for (const [name, tree] of [
    ['missing species identity', { ...validTree, species_id: undefined }],
    ['blank species label', { ...validTree, species: '   ' }],
    ['nonpositive diameter', { ...validTree, d_cm: 0 }],
    ['nonnumeric canonical height', { ...validTree, h_m: 'not-a-number' }],
    ['half-present coordinates', { ...validTree, lon: null }],
  ]) {
    let rejected = false;
    try { app.validateHistoryDetail({ ...detail, trees: [tree] }, mark); }
    catch (_) { rejected = true; }
    check(rejected, `history detail rejects ${name}`);
  }
  eq(
    app.formatHistoryMapRecordText(validTree),
    'Abete · D=31 cm · h=18,25 m',
    'history map labels localize canonical height decimals at display time',
  );
}

// Cached protected resources are validated and restored before network work.
{
  const { context } = makeHarness();
  const app = context.__ipsoAppTest;
  const reference = referenceFixture();
  const terreni = [{ type: 'Feature', properties: { particella: '1' } }];
  app.State.db = {};
  context.Store.getCachedBootResources = async () => ({ reference, terreni });
  await app.restoreCachedBootResources();
  eq(app.State.reference, reference, 'boot restores the last-good reference snapshot');
  eq(app.State.parcelFeatures, terreni, 'boot restores the last-good parcel geometry');

  let invalidRejected = false;
  try { app.validateReference({ parcels: [] }); } catch (_) { invalidRejected = true; }
  check(invalidRejected, 'invalid reference snapshots are rejected');
}

// A successful online refresh validates, persists, and adopts both resources.
{
  const { context, events } = makeHarness();
  const app = context.__ipsoAppTest;
  const reference = referenceFixture('fresh');
  const terreni = [{ type: 'Feature', properties: { particella: '2' } }];
  app.State.db = {};
  app.State.bearerToken = 'test-token';
  const resources = { 'reference.json': reference, 'map.geojson': { type: 'FeatureCollection', features: terreni } };
  const requests = new Map();
  context.fetch = async (url, options) => {
    requests.set(url, options);
    return { ok: Object.hasOwn(resources, url), json: async () => resources[url] };
  };
  const result = await app.refreshBootResources();
  eq(requests.get('map.geojson')?.headers.Authorization, 'Bearer test-token',
     'Ipso requests the database map with the operator token');
  eq(result, { reference: true, terreni: true }, 'online refresh reports both resources fresh');
  eq(app.State.reference, reference, 'online refresh adopts the fresh reference');
  eq(app.State.parcelFeatures, terreni, 'online refresh adopts fresh parcel geometry');
  check(events.some((event) => Array.isArray(event) && event[0] === 'cacheReference'),
        'online refresh persists the validated reference');
  check(events.some((event) => Array.isArray(event) && event[0] === 'cacheTerreni'),
        'online refresh persists validated parcel geometry');
}

// Failed refresh leaves last-good data in place and makes staleness visible.
{
  const { context, elements } = makeHarness();
  const app = context.__ipsoAppTest;
  const reference = referenceFixture();
  const terreni = [{ type: 'Feature', properties: { particella: '1' } }];
  app.State.db = {};
  app.State.bearerToken = 'test-token';
  app.State.reference = reference;
  app.State.parcelFeatures = terreni;
  context.fetch = async () => ({ ok: false, status: 503 });
  const result = await app.refreshBootResources();
  eq(result, { reference: false, terreni: false }, 'offline refresh reports cached resources');
  eq(app.State.reference, reference, 'offline refresh preserves the cached reference');
  eq(app.State.parcelFeatures, terreni, 'offline refresh preserves cached parcel geometry');
  check(elements.get('banner-reference').textContent === 'offline reference',
        'offline refresh shows a persistent stale-data warning');
  check(!elements.get('banner-reference').classList.contains('hidden'),
        'offline stale-data warning is visible');
}

// Cold-start with cached resources must not await the opportunistic network
// refresh; IndexedDB and resumable sessions are read before fetch begins.
{
  const { context, events, elements } = makeHarness();
  const app = context.__ipsoAppTest;
  const reference = referenceFixture();
  const terreni = [{ type: 'Feature', properties: { particella: '1' } }];
  context.Store.openDb = async () => { events.push('openDb'); return {}; };
  context.Store.getCachedBootResources = async () => {
    events.push('getCachedBootResources');
    return { reference, terreni };
  };
  context.Store.listResumableSessions = async () => {
    events.push('listResumableSessions');
    return [{ ...session, status: 'open' }];
  };
  context.fetch = (url) => {
    events.push('fetch:' + url);
    return new Promise(() => {});
  };
  await app.boot();
  const firstFetch = events.findIndex((event) =>
    typeof event === 'string' && event.startsWith('fetch:')
  );
  check(events.indexOf('openDb') < firstFetch, 'cold boot opens IndexedDB before network fetch');
  check(events.indexOf('getCachedBootResources') < firstFetch,
        'cold boot restores protected resources before network fetch');
  check(events.indexOf('listResumableSessions') < firstFetch,
        'cold boot lists resumable sessions before network fetch');
  check(!elements.get('modal-resume').classList.contains('hidden'),
        'cold boot exposes locally stored resumable sessions immediately');
}

// Devices upgraded with an already-open session may not have a resource
// snapshot yet. Even then, failed network bootstrap must expose export/discard
// actions instead of returning before the resume modal is built.
{
  const { context, elements, buttons } = makeHarness();
  const app = context.__ipsoAppTest;
  context.Store.listResumableSessions = async () => [
    { ...session, status: 'open' },
  ];
  context.fetch = async () => ({ ok: false, status: 503 });
  await app.boot();
  check(!elements.get('modal-resume').classList.contains('hidden'),
        'upgraded offline device still exposes its pre-cache session');
  const resume = buttons.find((button) => button.textContent === 'Riprendi');
  await resume.click();
  check(app.State.session === null, 'recording cannot resume without valid reference data');
  check(elements.get('toast').textContent === 'reference required',
        'missing reference explains why recording cannot resume');
}

// Ending a live session must download the local CSV before payload validation.
{
  const { context, events } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.db = {};
  app.State.reference = {};
  app.State.session = { ...session, status: 'open' };
  await app.onEnd();
  check(events.indexOf('download') >= 0, 'onEnd downloads CSV even when payload validation throws');
  check(events.indexOf('download') < events.indexOf('buildPayload'),
        'onEnd downloads CSV before building the upload payload');
  check(!events.includes('setSessionStatus'), 'onEnd does not mark pending after payload validation fails');
  check(!events.some(e => Array.isArray(e) && e[0] === 'setSessionPendingUpload'),
        'onEnd does not persist a pending upload payload after payload validation fails');
}

// Photo-limit validation must leave an observation session editable.
{
  const { context, events } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.db = {};
  app.State.reference = { ...referenceFixture(), upload: { photo_limits: { max_per_observation: 1 } } };
  app.State.session = { ...session, status: 'open', mode: 'observations' };
  const record = { id: 1, seq: 1, photos: [{ size_bytes: 1 }, { size_bytes: 1 }] };
  context.Store.listTrees = async () => [record];
  context.upload.buildUploadPayload = RealUpload.buildUploadPayload;
  await app.onEnd();
  check(app.State.session.status === 'open', 'photo limit rejection leaves the session editable');
  check(!events.some(e => Array.isArray(e) && e[0] === 'setSessionPendingUpload'),
        'photo limit rejection occurs before pending-upload storage');
  check(record.photos.length === 2, 'photo limit rejection preserves local photo records');
}

// Ending a free-survey session now follows the normal staged-upload path.
{
  const { context, events } = makeHarness();
  const app = context.__ipsoAppTest;
  const payload = { records: [{ client_record_id: 'free-1' }], csv_text: 'csv-text' };
  app.State.db = {};
  app.State.reference = referenceFixture();
  app.State.session = { ...session, status: 'open', mode: 'free_survey' };
  context.Store.listTrees = async () => [{
    id: 1, seq: 1, particella: '1', specie: 'Abete', d_cm: 42, h_m: 22,
    h_measured: 1, preserved: true, lat: 38.5, lon: 16.3, acc_m: 5,
  }];
  context.upload.buildUploadPayload = () => {
    events.push('buildPayload');
    return payload;
  };

  await app.onEnd();

  check(events.includes('download'), 'free-survey end downloads the local CSV');
  check(events.includes('buildPayload'),
        'free-survey end builds an upload payload');
  check(events.some(e => Array.isArray(e) && e[0] === 'setSessionPendingUpload'),
        'free-survey end persists the pending upload');
  check(events.some(e => Array.isArray(e) && e[0] === 'uploadEnter'),
        'free-survey end enters the upload screen');
}


// Free-survey preserved rows use the same per-parcel next-number source as PAI.
{
  const { context } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.db = {};
  app.State.reference = {
    ...referenceFixture(),
    pai: { preserved_trees: [{ parcel_id: 100, number: 8 }] },
  };
  app.State.session = { ...session, status: 'open', mode: 'free_survey' };
  app.State.override = { resolve: () => '1' };
  context.document.getElementById('in-preserved').checked = true;
  let numberValue = '';
  app.State.numpad = {
    value(field) { return field === 'numero' ? numberValue : ''; },
    setValue(field, value) { if (field === 'numero') numberValue = value; },
  };
  context.Store.listTrees = async () => [
    { numero: 9, particella: '1', parcel_id: 100, preserved: true },
    { numero: 14, particella: '2', parcel_id: 101, preserved: true },
  ];

  await app.prefillNumber();

  check(numberValue === '10',
        'free-survey preserved numbering advances within the selected parcel');
}

// A successful session end persists the exact upload payload before entering upload.
{
  const { context, events } = makeHarness();
  const app = context.__ipsoAppTest;
  const payload = { records: [{ client_record_id: 'r1' }], csv_text: 'csv-text' };
  app.State.db = {};
  app.State.reference = {};
  app.State.session = { ...session, status: 'open' };
  context.upload.buildUploadPayload = () => {
    events.push('buildPayload');
    return payload;
  };
  await app.onEnd();

  const persisted = events.find(e => Array.isArray(e) && e[0] === 'setSessionPendingUpload');
  const entered = events.find(e => Array.isArray(e) && e[0] === 'uploadEnter');
  eq(persisted, ['setSessionPendingUpload', 's1', payload, 1],
     'onEnd stores the exact payload and tree count on the pending session');
  eq(entered, ['uploadEnter', 's1', payload, 1],
     'onEnd enters upload with the exact payload it persisted');
}

// Retrying a legacy pending upload from the resume modal has the same safety ordering.
{
  const { context, events, buttons } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.db = {};
  app.State.reference = {};
  app.showResumeModal([{ ...session }]);
  const carica = buttons.find(b => b.textContent === 'Carica');
  check(Boolean(carica), 'resume modal renders the pending-upload Carica button');
  await carica.click();
  check(events.indexOf('download') >= 0, 'resume upload downloads CSV even when payload validation throws');
  check(events.indexOf('download') < events.indexOf('buildPayload'),
        'resume upload downloads CSV before building the upload payload');
}

// Retrying a new pending upload reuses the previously persisted payload verbatim.
{
  const { context, events, buttons } = makeHarness();
  const app = context.__ipsoAppTest;
  const payload = { records: [{ client_record_id: 'r1' }], csv_text: 'persisted csv' };
  app.State.db = {};
  app.State.reference = { changed: true };
  app.showResumeModal([{ ...session, upload_payload: payload, upload_tree_count: 1 }]);
  const carica = buttons.find(b => b.textContent === 'Carica');
  await carica.click();

  const entered = events.find(e => Array.isArray(e) && e[0] === 'uploadEnter');
  check(events.includes('download'), 'stored pending upload still downloads a local CSV copy');
  check(!events.includes('listTrees'), 'stored pending upload does not reread local tree rows');
  check(!events.includes('buildPayload'), 'stored pending upload does not rebuild against current reference data');
  eq(entered, ['uploadEnter', 's1', payload, 1],
     'stored pending upload enters upload with the persisted payload');
}

// Terminal sessions must not interrupt startup; only open or pending-upload
// rows require an operator decision on launch.
{
  const { context, elements, buttons } = makeHarness();
  const app = context.__ipsoAppTest;
  context.Store.listResumableSessions = async () => [
    { ...session, status: 'exported' },
    { ...session, id: 's2', status: 'abandoned' },
  ];
  context.fetch = async () => ({ ok: false, status: 503 });
  await app.boot();
  check(elements.get('modal-resume').classList.contains('hidden'),
        'cold boot ignores terminal local sessions');
  check(!buttons.some(b => b.textContent === 'Esporta'),
        'terminal local sessions do not render archive export buttons on startup');
}

// Resume-time export marks exported only after CSV generation/download starts.
{
  const { context, events, elements, buttons } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.db = {};
  app.State.reference = {};
  context.Store.setSessionStatus = async (_db, _id, status) => {
    events.push(['setSessionStatus', status]);
  };
  app.showResumeModal([{ ...session, status: 'open' }]);

  const exp = buttons.find(b => b.textContent === 'Esporta');
  await exp.click();

  const downloadIndex = events.indexOf('download');
  const statusIndex = events.findIndex(
    e => Array.isArray(e) && e[0] === 'setSessionStatus',
  );
  check(downloadIndex >= 0, 'resume export starts a download');
  check(statusIndex > downloadIndex, 'resume export marks status after download starts');
  eq(events[statusIndex], ['setSessionStatus', 'exported'],
     'resume export marks the session exported');
  check(elements.get('modal-resume').classList.contains('hidden'),
        'exporting the last active session closes the startup modal');
}

// If CSV generation fails, export must not hide the session by changing status.
{
  const { context, events, elements, buttons } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.db = {};
  app.State.reference = {};
  context.csv.formatFile = () => { throw new Error('format failed'); };
  context.Store.setSessionStatus = async (_db, _id, status) => {
    events.push(['setSessionStatus', status]);
  };
  app.showResumeModal([{ ...session, status: 'open' }]);

  const exp = buttons.find(b => b.textContent === 'Esporta');
  await exp.click();

  check(!events.some(e => Array.isArray(e) && e[0] === 'setSessionStatus'),
        'failed resume export does not mark the session exported');
  check(elements.get('toast').textContent === 'export error: format failed',
        'failed resume export reports the formatting error');
}

// Discard opens an in-app confirmation modal before abandoning a session.
{
  const { context, events, elements, buttons } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.db = {};
  app.State.reference = {};
  context.Store.setSessionStatus = async (_db, _id, status) => {
    events.push(['setSessionStatus', status]);
  };
  app.showResumeModal([{ ...session, status: 'open' }]);

  const discard = buttons.find(b => b.textContent === 'Scarta');
  await discard.click();

  check(!elements.get('modal-confirm-discard').classList.contains('hidden'),
        'resume discard opens the confirmation modal');
  check(!events.some(e => Array.isArray(e) && e[0] === 'setSessionStatus'),
        'opening resume discard confirmation does not abandon the session');

  await elements.get('discard-cancel').click();
  check(elements.get('modal-confirm-discard').classList.contains('hidden'),
        'cancelled resume discard closes the confirmation modal');
  check(!events.some(e => Array.isArray(e) && e[0] === 'setSessionStatus'),
        'cancelled resume discard does not abandon the session');
}

// Confirmed discard resolves the active session and closes the modal.
{
  const { context, events, elements, buttons } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.db = {};
  app.State.reference = {};
  context.Store.setSessionStatus = async (_db, _id, status) => {
    events.push(['setSessionStatus', status]);
  };
  app.showResumeModal([{ ...session, status: 'open' }]);

  const discard = buttons.find(b => b.textContent === 'Scarta');
  await discard.click();
  await elements.get('discard-confirm').click();

  check(events.some(e => Array.isArray(e) && e[1] === 'abandoned'),
        'confirmed resume discard marks the session abandoned');
  check(elements.get('modal-confirm-discard').classList.contains('hidden'),
        'confirmed resume discard closes the confirmation modal');
  check(elements.get('modal-resume').classList.contains('hidden'),
        'discarding the last active session closes the startup modal');
}

// Marking a pending upload as local-only also resolves the last active session.
{
  const { context, events, elements, buttons } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.db = {};
  context.Store.setSessionUploadStatus = async (_db, _id, status) => {
    events.push(['setSessionUploadStatus', status]);
  };
  context.Store.setSessionStatus = async (_db, _id, status) => {
    events.push(['setSessionStatus', status]);
  };
  app.showResumeModal([{ ...session, status: 'pending_upload' }]);

  const local = buttons.find(b => b.textContent === 'Mantieni locale');
  await local.click();

  check(events.some(e => Array.isArray(e) && e[1] === 'local_only'),
        'local-only pending upload records the upload status');
  check(events.some(e => Array.isArray(e) && e[1] === 'exported'),
        'local-only pending upload marks the session exported');
  check(elements.get('modal-resume').classList.contains('hidden'),
        'local-only pending upload closes the startup modal');
}

// A prefill based on an older tree list must not replace a newer proposal when
// overlapping IndexedDB reads resolve out of order.
{
  const { context } = makeHarness();
  const app = context.__ipsoAppTest;
  const pending = [];
  let numberValue = '';

  app.State.db = {};
  app.State.session = { id: 's1', mode: 'martellate' };
  app.State.numpad = {
    value: () => numberValue,
    setValue: (_field, value) => { numberValue = value; },
  };
  context.Store.listTrees = () => new Promise(resolve => pending.push(resolve));

  const stalePrefill = app.prefillNumber();
  const freshPrefill = app.prefillNumber();
  pending[1]([{ numero: 1 }, { numero: 2 }]);
  await freshPrefill;
  eq(numberValue, '3', 'newer prefill proposes the post-save number');

  pending[0]([{ numero: 1 }]);
  await stalePrefill;
  eq(numberValue, '3', 'older prefill cannot replace the newer proposal');
}

// Save returns before writing when validation reports a missing required GPS fix.
{
  const { context, events, elements } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.db = {};
  app.State.reference = referenceFixture();
  app.State.session = { ...session, id: 's1', status: 'open', region_id: 1 };
  app.State.speciesName = 'Abete';
  app.State.override = { resolve: () => '1' };
  app.State.numpad = {
    value(field) { return { d: '42', h: '22', numero: '7' }[field] || ''; },
    setValue() {},
  };
  context.session.validateTree = () => ['gps'];

  await app.onSave();

  check(!events.includes('addTree'), 'onSave does not persist when GPS validation fails');
  check(elements.get('gps-text').textContent === 'REC_GPS_WAITING',
        'onSave refreshes GPS status after a GPS validation failure');
}

// Save rejects duplicate numbers in the current local parcel before persisting.
{
  const { context, events, elements } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.db = {};
  app.State.reference = referenceFixture();
  app.State.session = { ...session, id: 's1', status: 'open', region_id: 1 };
  app.State.speciesName = 'Abete';
  app.State.override = { resolve: () => '1' };
  app.State.numpad = {
    value(field) { return { d: '42', h: '22', numero: '7' }[field] || ''; },
    setValue() {},
  };
  context.session.validateTree = () => [];
  context.Store.listTrees = async () => [
    { numero: 7, particella: '1', region_id: 1, parcel_id: 100 },
  ];

  await app.onSave();

  check(!events.includes('addTree'), 'onSave does not persist a duplicate number');
  check(elements.get('toast').textContent === 'duplicate 7',
        'onSave reports the duplicate number immediately');
}





function recordingHarness() {
  const harness = makeHarness();
  const { context } = harness, app = context.__ipsoAppTest;
  const values = { d: '42', h: '22', numero: '7' };
  app.State.db = {};
  app.State.reference = referenceFixture();
  app.State.session = { ...session, id: 's1', status: 'open', region_id: 1 };
  app.State.speciesName = 'Abete';
  app.State.override = { resolve: () => '1' };
  app.State.numpad = {
    value: field => values[field] || '', setValue() {}, setFocus() {},
    clear() { Object.keys(values).forEach(key => { values[key] = ''; }); },
  };
  context.session.validateTree = () => [];
  context.session.shouldBackup = () => false;
  return { ...harness, app, values };
}

// Acquire the guard before the first await, even for unnumbered trees.
for (const blank of [false, true]) {
  const { context, app, events, values, elements } = recordingHarness();
  if (blank) values.numero = '';
  const pending = [];
  context.Store.listTrees = () => new Promise(resolve => pending.push(resolve));
  const first = app.onSave(), second = app.onSave();
  app.updateSaveEnabled();
  check(elements.get('btn-save').disabled, 'save remains disabled while a write is in progress');
  pending.slice().forEach(resolve => resolve([]));
  await Promise.all([first, second]);
  eq(events.filter(e => e === 'addTree').length, 1,
     `overlapping saves persist one record (blank number: ${blank})`);
  context.Store.listTrees = async () => [];
  values.d = '42'; values.h = '22'; values.numero = '8';
  await app.onSave();
  eq(events.filter(e => e === 'addTree').length, 1, 'completed save enforces its cooldown');
}

// A failed follow-up after the durable insert must not look like a failed save
// or leave the submitted measurements available for another insert.
for (const failure of ['session-refresh', 'preference', 'backup']) {
  const { context, app, events, values, elements } = recordingHarness();
  context.Store.addTree = async () => { events.push('addTree'); return { seq: 20 }; };
  if (failure === 'session-refresh') context.Store.getSession = async () => { throw Error(failure); };
  if (failure === 'preference') context.localStorage.setItem = () => { throw Error(failure); };
  if (failure === 'backup') {
    context.session.shouldBackup = () => true;
    context.csv.formatFile = () => { throw Error(failure); };
  }
  await app.onSave();
  eq(events.filter(e => e === 'addTree').length, 1, `${failure}: record is persisted`);
  eq(values.d, '', `${failure}: saved measurements are consumed`);
  check(elements.get('toast').textContent.startsWith('saved;'),
        `${failure}: acknowledgement distinguishes saved data from a follow-up failure`);
}

{
  const { context, app, values } = recordingHarness();
  let release, target;
  context.Store.listTrees = () => new Promise(resolve => { release = resolve; });
  context.Store.addTree = async (_db, sessionId) => { target = sessionId; return { seq: 1 }; };
  const saving = app.onSave();
  app.State.session = { ...session, id: 'other-session', status: 'open' };
  values.d = '99';
  release([]);
  await saving;
  eq(target, 's1', 'save retains its original session across asynchronous preflight');
  eq(values.d, '99', 'completed save does not clear a different session\'s form');
}

{
  const { context, app, values, elements } = recordingHarness();
  context.Store.addTree = async () => { throw Error('disk full'); };
  await app.onSave();
  eq(values.d, '42', 'failed durable save preserves measurements for retry');
  check(elements.get('toast').textContent.startsWith('save error:'), 'write failure is reported as unsaved');
  check(!app.State.saveInProgress, 'failed write releases the in-progress guard');
}

// Observation saves use the same in-progress guard and durable acknowledgement.
{
  const { context, app, events, elements } = recordingHarness();
  app.State.session.mode = 'observations';
  app.State.pendingObservationPosition = { lat: 38, lon: 16, acc_m: 4 };
  context.document.getElementById('in-observation-text').value = 'sentiero';
  context.document.querySelectorAll = selector => selector.includes('in-observation-categories')
    ? [{ value: '1', checked: true, dataset: { name: 'viabilità' } }] : [];
  context.Store.getSession = async () => ({ ...app.State.session });
  let release;
  context.Store.addObservation = () => {
    events.push('addObservation');
    return new Promise(resolve => { release = resolve; });
  };
  const first = app.onSave(), second = app.onSave();
  release({ seq: 1 });
  await Promise.all([first, second]);
  eq(events.filter(e => e === 'addObservation').length, 1, 'overlapping observation saves write once');
  eq(elements.get('in-observation-text').value, '', 'saved observation text is consumed');
}

// Observations cannot be saved without at least one selected category.
{
  const { context, events } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.db = {};
  app.State.session = { ...session, id: 's1', status: 'open', mode: 'observations', region_id: 1 };
  app.State.pendingObservationPosition = { lat: 38.0, lon: 16.0, acc_m: 4 };
  context.document.getElementById('in-observation-text').value = 'sentiero';
  context.document.querySelectorAll = (selector) =>
    selector.includes(':checked') ? [] : [];
  context.Store.addObservation = async () => {
    events.push('addObservation');
    return { seq: 1 };
  };

  await app.onSave();

  check(!events.includes('addObservation'),
        'observation save requires at least one category');
}

// The recording readout, map header and warning agree at the rounding boundary.
{
  const { context } = makeHarness();
  const app = context.__ipsoAppTest;
  const warning = context.document.getElementById('gps-warning');
  const fix = { lat: 38, lon: 16, t: 1000, acc: 5.5 };
  app.renderGpsStatus({ fix, age: 0, tier: 'yellow' });
  check(!warning.hidden && warning.textContent.includes('±5 m'),
        'a fix rounded to six metres shows the five-metre warning');
  const gpsText = context.document.getElementById('gps-text');
  const mapText = context.document.getElementById('map-sub');
  check(gpsText.textContent.endsWith('±6 m') && mapText.textContent === gpsText.textContent,
        'both GPS readouts display six metres when the warning appears');
  app.renderGpsStatus({ fix: { ...fix, acc: 5.49 }, age: 0, tier: 'green' });
  check(warning.hidden && gpsText.textContent.endsWith('±5 m') && mapText.textContent === gpsText.textContent,
        'a fix rounded to five metres displays five and clears the warning');
  app.renderGpsStatus({ fix, age: context.GPS_STALE_MS, tier: 'red' });
  check(warning.hidden, 'a stale fix does not show a live accuracy warning');
}

// Observation GPS captured when the observation starts remains authoritative.
// Save-time GPS is only a fallback, and photo metadata is ignored for the
// observation position once that point has been captured.
{
  const { context } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.session = { ...session, mode: 'observations', region_id: 1 };
  context.document.getElementById('in-observation-text').value = 'foto vecchia';
  app.renderGpsStatus({
    tier: 'green',
    age: 0,
    fix: { lat: 38.0, lon: 16.0, acc: 4, t: 1 },
  });
  let rec = app.currentObservationRecord();
  eq(
    { lat: rec.lat, lon: rec.lon, acc_m: rec.acc_m },
    { lat: 38.0, lon: 16.0, acc_m: 4 },
    'renderGpsStatus captures the initial observation GPS',
  );

  app.renderGpsStatus({
    tier: 'green',
    age: 0,
    fix: { lat: 39.0, lon: 17.0, acc: 2, t: 2 },
  });
  rec = app.currentObservationRecord();
  eq(
    { lat: rec.lat, lon: rec.lon, acc_m: rec.acc_m },
    { lat: 38.0, lon: 16.0, acc_m: 4 },
    'renderGpsStatus does not move an existing observation GPS',
  );

  app.State.observationPhotos = [{ lat: 38.5, lon: 16.25 }];
  app.State.gps = { snapshot() { return null; } };
  rec = app.currentObservationRecord();
  eq(
    { lat: rec.lat, lon: rec.lon, acc_m: rec.acc_m },
    { lat: 38.0, lon: 16.0, acc_m: 4 },
    'currentObservationRecord ignores photo coordinates after GPS capture',
  );
}

// Observation photo inputs share the same ingestion path. Gallery selection
// may include multiple files; camera capture usually contributes one at a time.
{
  const { context, elements } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.session = { ...session, mode: 'observations' };
  app.State.observationPhotos = [];
  const input = {
    files: [
      {
        name: 'galleria.jpg', type: 'image/jpeg', size: 7000000,
        convertedSize: 500000, original_width_px: 4000,
        original_height_px: 3000, width_px: 2000, height_px: 1500,
      },
      { name: 'camera.png', type: 'image/png', size: 9 },
    ],
    value: 'selected',
  };

  await app.onObservationPhotosPicked({ target: input });

  check(app.State.observationPhotos.length === 2,
        'observation photo picker stores all selected files');
  check(app.State.observationPhotos[0].original_filename === 'galleria.jpg',
        'observation photo picker records original filenames');
  const photoRow = elements.get('observation-photo-list')
    .children[0].textContent;
  check(photoRow.includes('7000000 B -> 500000 B'),
        'observation photo picker displays before/after byte size');
  check(photoRow.includes('ok'),
        'observation photo picker displays simplified upload status');
  check(!('lat' in app.State.observationPhotos[0]) &&
        !('lon' in app.State.observationPhotos[0]) &&
        !('taken_at' in app.State.observationPhotos[0]),
        'observation photo picker leaves gallery photos location-free');
  check(input.value === '', 'observation photo picker resets the file input');
}

// Camera photos inherit the device GPS snapshot captured before the browser
// opens the camera app.
{
  const { context } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.session = { ...session, mode: 'observations' };
  app.State.observationPhotos = [];
  app.State.gps = {
    snapshot() { return { lat: 38.25, lon: 16.5, acc_m: 4 }; },
  };
  app.captureCameraPhotoPosition();

  const input = {
    id: 'in-observation-photos-camera',
    files: [{ name: 'scatto.jpg', type: 'image/jpeg', size: 8 }],
    value: 'selected',
  };

  await app.onObservationPhotosPicked({ target: input });

  const photo = app.State.observationPhotos[0];
  check(photo.lat === 38.25 && photo.lon === 16.5,
        'camera photo picker stores pre-launch device GPS coordinates');
  check(typeof photo.taken_at === 'string' && photo.taken_at.includes('T'),
        'camera photo picker stores a photo position timestamp');
  check(app.State.pendingCameraPhotoPosition === null,
        'camera photo picker clears the pending photo GPS snapshot');
  let rec = app.currentObservationRecord();
  eq(
    { lat: rec.lat, lon: rec.lon, acc_m: rec.acc_m },
    { lat: 38.25, lon: 16.5, acc_m: null },
    'first camera photo GPS seeds an otherwise missing observation position',
  );

  app.State.gps = {
    snapshot() { return { lat: 39.25, lon: 17.5, acc_m: 3 }; },
  };
  app.captureCameraPhotoPosition();
  input.files = [{ name: 'secondo.jpg', type: 'image/jpeg', size: 9 }];
  input.value = 'selected';
  await app.onObservationPhotosPicked({ target: input });
  rec = app.currentObservationRecord();
  eq(
    { lat: rec.lat, lon: rec.lon, acc_m: rec.acc_m },
    { lat: 38.25, lon: 16.5, acc_m: null },
    'later camera photos do not move the observation position',
  );
}

// Observation data rows render as wrapped cards instead of narrow table columns.
{
  const { context, elements } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.session = { ...session, mode: 'observations' };

  app.renderObservationsTable([{
    id: 77,
    seq: 1,
    text: 'testo molto lungo dell\'osservazione',
    categories: ['viabilità', 'rifiuti'],
    photos: [{ original_filename: 'foto.jpg' }],
    lat: 38.123456,
    lon: 16.654321,
  }]);

  const table = elements.get('data-trees-table');
  const tbody = table.children[0];
  const row = tbody.children[0];
  const card = row.children[0].children[0];
  check(table.className === 'data-table observation-table',
        'observation data view switches to card table styling');
  check(card.className === 'observation-card',
        'observation data view renders a card per row');
  check(card.children[0].textContent.includes('testo molto lungo'),
        'observation data card shows wrapped text as the primary content');
}

// The data-table delete button is wired to onDeleteTree and refreshes the view.
{
  const { context, events, buttons, elements } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.db = {};
  app.State.reference = referenceFixture();
  app.State.session = { ...session, id: 's1', status: 'open', region_id: 1 };
  app.State.speciesName = 'Abete';
  app.State.override = { resolve: () => '1' };
  app.State.numpad = {
    value(field) { return { d: '42', h: '22', numero: '' }[field] || ''; },
    setValue(field, value) { events.push(['setValue', field, value]); },
  };
  context.session.validateTree = () => [];
  context.Store.getSession = async (_db, sessionId) => {
    events.push(['getSession', sessionId]);
    return { ...app.State.session, tree_count: 0 };
  };
  context.Store.listTrees = async () => [];

  app.renderTreesTable([
    { id: 77, seq: 1, numero: 7, specie: 'Abete', particella: '1', gruppo: '', d_cm: 42, h_m: 22 },
  ]);
  const deleteButton = buttons.find(button => button.className === 'tree-delete-btn');
  await deleteButton.click();

  check(events.some(event => JSON.stringify(event) === JSON.stringify(['deleteTree', 's1', 77])),
        'data-table delete button calls Store.deleteTree with the row id');
  check(elements.get('data-trees-table').children.length === 1,
        'onDeleteTree re-renders the tree table after deletion');
}

// Legacy metadata stays available, but never appears in a new-tree selector,
// even when an updated shell is booting with an old offline snapshot/sticky.
{
  const { context, elements } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.reference = {
    ...referenceFixture(),
    species: [
      { id: 1, common: 'Altro', sort_order: 999 },
      { id: 2, common: 'Altra conifera', sort_order: 997, selectable: true },
      { id: 3, common: 'Altra latifoglia', sort_order: 998, selectable: true },
      { id: 4, common: 'Abete', sort_order: 10, selectable: true },
      { id: 5, common: 'Inactive', sort_order: 11, selectable: false },
    ],
  };
  context.localStorage.setItem('ipso.specie', 'Altro');
  app.populateSpeciesOptions();
  eq(elements.get('in-specie').options.slice(1).map(option => option.value),
     ['Abete', 'Altra conifera', 'Altra latifoglia'],
     'species selector excludes legacy and unselectable metadata and keeps ordering');
  check(app.State.speciesName === '', 'legacy sticky default is not selected');
  check(app.State.reference.species.some(row => row.common === 'Altro'),
        'selector does not erase legacy IDs from the reference bundle');
  context.localStorage.setItem('ipso.specie', 'Altra latifoglia');
  app.populateSpeciesOptions();
  check(app.State.speciesName === 'Altra latifoglia', 'new catch-all sticky default is restored');
}

// Missing equations block saving only until a manual height is supplied.
{
  const { context } = makeHarness();
  const app = context.__ipsoAppTest;
  context.session.validateTree = () => [];
  app.State.reference = referenceFixture();
  app.State.reference.ipsometrica = {};
  context.IpsoModes.get('martellate').autoHeight = true;
  app.State.session = { ...session, status: 'open', mode: 'martellate', region_id: 1 };
  app.State.speciesName = 'Abete';
  app.State.override = { resolve: () => '1' };
  let height = '';
  app.State.numpad = {
    value(field) { return { d: '42', h: height, numero: '1' }[field] || ''; },
    setValue(field, value) { if (field === 'h') height = value; },
  };
  const hint = context.document.getElementById('hint-autoh');
  app.recomputeAutoH();
  check(!hint.hidden, 'missing equation explains why height must be entered');
  check(hint.classList.contains('error'), 'missing-height equation hint is an error');
  height = '22';
  app.State.hMeasured = true;
  app.updateSaveEnabled();
  check(hint.hidden, 'manual height clears the missing-equation error');
}

if (failures.length) {
  console.error(failures.join('\n'));
  process.exit(1);
}
console.log(`${pass} app-shell tests passed`);
