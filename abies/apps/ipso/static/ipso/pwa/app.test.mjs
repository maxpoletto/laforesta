// Regression tests for Ipso's session lifecycle, offline data and upload safety.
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
const numpadSource = fs.readFileSync(path.join(here, 'numpad.js'), 'utf8');
const { Store: RealStore } = createRequire(import.meta.url)('./store.js');
const RealUpload = createRequire(import.meta.url)('./upload.js');
const RealIpso = createRequire(import.meta.url)('./ipso.js');
const {IpsoPalette} = createRequire(import.meta.url)('./palette.js');
const { createLocator, createOverride } = createRequire(import.meta.url)('./parcel-locator.js');
const { createPointRecorder } = createRequire(import.meta.url)('./point-recorder.js');
const { GPS_GREEN_M } = createRequire(import.meta.url)('./constants.js');
const Wire = createRequire(import.meta.url)('./constants.js');
const RealSession = createRequire(import.meta.url)('./session.js');
const { S: catalog } = createRequire(import.meta.url)('./strings_it.js');
const appSource = fs.readFileSync(path.join(here, 'app.js'), 'utf8') + `\n` +
  `globalThis.__ipsoAppTest = { State, boot, onSave, onEnd, onPause, onDeleteTree, updateSaveEnabled, ` +
  `enterPreSession, resumeSession, recordingDraft, restoreRecordingDraft, wireRecording, ` +
  `showResumeModal, prefillNumber, currentRecord, currentObservationRecord, renderTreesTable, ` +
  `renderObservationsTable, onObservationPhotosPicked, renderGpsStatus, startGps, ` +
  `captureCameraPhotoPosition, wireModeSelection, wirePreSession, wireMap, ensureMap, onHeightMeasuredToggle, recomputeAutoH, ` +
  `shouldAutoHeight, populateSpeciesOptions, validateReference, validateParcelFeatures, ` +
  `validateHistoryItem, validateHistoryDetail, formatHistoryMapRecordText, ` +
  `showScreen, wireHistory, showHistoryScreen, loadHistoryDetail, ` +
  `restoreCachedBootResources, refreshBootResources, fetchMapOverlays, refreshMapOverlaySnapshot, requestPersist, wireAppUpdateButton, ` +
  `registerServiceWorker, watchServiceWorkerUpdates, activatePendingAppUpdate, ` +
  `showResumeDiscardModal, confirmResumeDiscard, hideResumeDiscardModal, ` +
  `enterDataScreen, showDataTab, showHistoryTab, renderHistoryTreesTable, exitMapScreen, wirePoints, updatePointControls, refreshParcelSelect, loadBearerToken, bearerHeaders, ` +
  `renderMapRecords, updateMapColorControls, formatMapRecordText, computeNextNumberDefault };\n`;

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
check(!shellSource.includes('id="data-tabs"'), 'field destinations do not contain tabs');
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
    this.style = {setProperty(name, value) { this[name] = value; }};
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
  prepend(child) { child.parentNode = this; this.children.unshift(child); }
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
  removeAttribute(name) { delete this[name]; }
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
      id: 'points', labelKey: 'MODE_POINTS', preTitleKey: 'PRE_NEW_SURVEY',
      buttonId: 'btn-mode-points', enabled: true,
    },
    samples: {
      id: 'samples', labelKey: 'MODE_SAMPLES', preTitleKey: 'PRE_NEW_SURVEY',
      buttonId: 'btn-mode-samples', enabled: true,
      numberRequired: true,
    },
    free_survey: {
      id: 'free_survey', labelKey: 'MODE_FREE_SURVEYS',
      preTitleKey: 'PRE_NEW_FREE_SURVEY', buttonId: 'btn-mode-free-survey',
      autoHeight: true, freeSurvey: true, enabled: true,
      firstNumber: 1, numberRequired: true,
    },
    observations: {
      id: 'observations', labelKey: 'MODE_OBSERVATIONS', preTitleKey: 'PRE_NEW_OBSERVATION',
      buttonId: 'btn-mode-observations', observations: true, enabled: true,
    },
    map: {
      id: 'map', labelKey: 'MODE_MAP', buttonId: 'btn-mode-map',
      mapOnly: true, enabled: true,
    },
  };
  const strings = new Proxy({
    APP_UPDATE: 'Aggiorna app',
    APP_FREE_SURVEY_TITLE: catalog.APP_FREE_SURVEY_TITLE,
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
    TOAST_STATE_SAVE_ERROR: detail => `state error: ${detail}`,
    STORE_ERROR_SESSION_NOT_OPEN: 'session not open',
    PRE_NEW_SURVEY: catalog.PRE_NEW_SURVEY,
    PRE_CONTINUE_SURVEYS: catalog.PRE_CONTINUE_SURVEYS,
    PRE_CONTINUE_OBSERVATIONS: catalog.PRE_CONTINUE_OBSERVATIONS,
    PRE_CONTINUE_MARKS: catalog.PRE_CONTINUE_MARKS,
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
    PRE_ACTIVE_HARVEST_PLAN: catalog.PRE_ACTIVE_HARVEST_PLAN,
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
    END_BODY: catalog.END_BODY,
    END_BODY_OBSERVATIONS: catalog.END_BODY_OBSERVATIONS,
    END_POINTS: catalog.END_POINTS,
    TRACE_SAVED: catalog.TRACE_SAVED,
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
    IpsoPalette,
    ...Wire,
    console,
    setTimeout: () => 0,
    clearTimeout: () => {},
    URL, URLSearchParams,
    APP_VERSION: 'test',
    APP_INSTANCE: 'local',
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
    IPSO_REF_OPERATOR_MAX_NUMBERS: 'operator_max_numbers',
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
        hash, pathname: '/ipso/', search: '', origin: 'https://abies.example.org',
        href: 'https://abies.example.org/ipso/' + hash,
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
      body: new MockElement('body'),
      cookie: '',
      createElement(tag) {
        const el = new MockElement(tag);
        if (tag === 'button') buttons.push(el);
        return el;
      },
      createElementNS(_ns, tag) { return new MockElement(tag); },
      createTextNode(text) { const node = new MockElement('#text'); node.textContent = text; return node; },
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
      markParcelMatches: RealSession.markParcelMatches,
      nextNumberDefault(trees) {
        const numbers = trees.map(tree => tree.numero)
          .filter(number => Number.isInteger(number));
        return numbers.length ? Math.max(...numbers) + 1 : null;
      },
    },
    Store: {
      markInterventionId: RealStore.markInterventionId,
      normalizeOperator: RealStore.normalizeOperator,
      async getNextMarkNumber() { return null; },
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
      async lastTree() { return null; },
      async saveSessionDraft(_db, id, draft) { events.push(['saveSessionDraft', id, draft]); },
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
    createOverride, createPointRecorder,
    createGps() { return { start() {}, snapshot: () => null, stop() { events.push('stopGps'); } }; },
    downloadText() { events.push('download'); },
    fetch: async () => { throw new Error('offline'); },
  };
  vm.createContext(context);
  vm.runInContext(numpadSource, context, { filename: 'numpad.js' });
  vm.runInContext(mapLayersSource, context, { filename: 'map-layers.js' });
  vm.runInContext(fs.readFileSync(path.join(here,'mark-editor.js'),'utf8'), context, {filename:'mark-editor.js'});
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
    harvest_plan: { id: 1, name: 'Piano attivo', items: [{ id: 77, label: 'Serra 1',
      region_id: 1, region_name: 'Serra', parcel_id: 100, parcel_name: '1', damaged: true }] },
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

// Color changes recolor saved markers locally, without loading or reframing.
for (const history of [false, true]) {
  const {context, elements, events} = makeHarness(), app = context.__ipsoAppTest;
  const trees = history
    ? [{species:'Faggio', group:'A'}, {species:'Abete', group:''}]
    : [{specie:'Faggio', gruppo:'A'}, {specie:'Abete', gruppo:''}];
  app.State.reference = {...referenceFixture(), species_names:['Abete', 'Castagno', 'Faggio']};
  app.State.session = {id:'colored-session', mode:'martellate'};
  app.State.mapHistory = app.State.mapStandalone = history;
  app.State.historyDetail = {kind:'mark', id:7, trees};
  app.State.currentScreen = 'screen-map';
  let reads = 0, colorForRecord;
  context.Store.listTrees = async () => { reads++; return trees; };
  app.State.map = {ready:()=>true,
    renderRecords(_trees, options) { colorForRecord = options.colorForRecord; },
    setRecordColors(colorer) { colorForRecord = colorer; }};
  app.wireMap();
  await app.renderMapRecords();
  check(!elements.get('btn-map-colors').hidden, 'marks show the palette control');
  eq(colorForRecord(trees[0]), IpsoPalette.chartSeriesColor(2), 'maps default to Bosco species colors');
  const initialReads = reads;
  await elements.get('btn-map-colors').click();
  eq(colorForRecord(trees[0]), IpsoPalette.groupColor('A'), 'palette toggles to group colors');
  eq(colorForRecord(trees[1]), IpsoPalette.unassignedColor(), 'unassigned map trees stay yellow');
  eq(reads, initialReads, 'toggling reuses markers without reading storage');
  eq(events.filter(event => !Array.isArray(event) || event[0] !== 'modeGet'), [],
     'toggling causes no storage or map navigation');
  app.updateMapColorControls();
  await app.renderMapRecords();
  eq(colorForRecord(trees[0]), IpsoPalette.groupColor('A'), 'returning to the operation keeps its color mode');
  if (history) app.State.historyDetail.id = 8;
  else app.State.session.id = 'another-session';
  await app.renderMapRecords();
  eq(colorForRecord(trees[0]), IpsoPalette.chartSeriesColor(2), 'a different operation defaults to species');
  app.State.mapHistory = false;
  app.State.mapStandalone = false;
  app.State.session.mode = 'samples';
  await app.renderMapRecords();
  check(elements.get('btn-map-colors').hidden && elements.get('map-color-caption').hidden,
        'surveys omit mark-only color controls');
  eq(colorForRecord, null, 'surveys keep existing semantic marker colors');
  if (!history) {
    delete app.State.session.mode;
    await app.renderMapRecords();
    check(!elements.get('btn-map-colors').hidden, 'legacy sessions without a mode retain mark coloring');
  }
  if (history) {
    app.State.mapHistory = true;
    app.State.historyDetail.trees = [{species:'Faggio'}];
    await app.renderMapRecords();
    check(elements.get('btn-map-colors').disabled, 'old cached history without groups disables the group toggle');
    eq(colorForRecord(app.State.historyDetail.trees[0]), IpsoPalette.chartSeriesColor(2),
       'unavailable groups retain species colors rather than implying unassigned trees');
  }
}

// The app bar follows screen and recording context.
{
  const { context, elements } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.session = {mode: 'points', compresa: 'Serra', point_set_name: 'Strada nord'};
  app.showScreen('screen-rec');
  eq([elements.get('app-section')?.textContent, elements.get('app-session')?.textContent],
     ['Rilevamento punti', 'Strada nord'], 'recording breadcrumbs show the workflow and survey name');
  app.State.session = { mode: 'free_survey', compresa: 'Serra' };
  for (const screen of ['screen-rec', 'screen-data', 'screen-map', 'screen-map-layers']) {
    app.showScreen(screen);
    check(elements.get('app-section').textContent === catalog.APP_FREE_SURVEY_TITLE &&
          elements.get('app-session').hidden,
          `${screen}: free tree surveys use one descriptive title after Ipso`);
  }
  app.State.reference = referenceFixture();
  app.State.reference.sampling.surveys = [{ survey_id: 7, name: 'Campionamento autunnale' }];
  app.State.session = { mode: 'samples', survey_id: 7, survey_name: 'Campionamento precedente' };
  for (const screen of ['screen-rec', 'screen-data', 'screen-map', 'screen-map-layers']) {
    app.showScreen(screen);
    check(elements.get('app-section').textContent === 'Campionamento autunnale' &&
          elements.get('app-session').hidden,
          `${screen}: structured tree surveys show their current name directly after Ipso`);
  }
  app.State.reference.sampling.surveys = [];
  app.showScreen('screen-rec');
  eq(elements.get('app-section').textContent, 'Campionamento precedente',
     'a resumed survey uses its saved name when the reference no longer contains it');
  app.State.session = null;
  app.State.mode = context.IpsoModes.get('samples');
  app.showScreen('screen-pre');
  eq(elements.get('app-section').textContent, 'Rilevamento alberi',
     'the tree survey setup screen keeps its general workflow title');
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
  context.createOrientationMap = () => ({ready: () => false, ensure: async () => { throw Error('test map unavailable'); }});
  context.Store.startSession = async (_db, fields) => ({ id: 'point-1', status: 'open', ...fields });
  const element = context.document.getElementById;
  element('in-operatore').value = 'Mario';
  element('in-data').value = '2026-06-17';
  element('in-compresa').value = 'Serra';
  element('in-point-name').value = 'Strada nord';
  app.wirePreSession();
  const [submit] = element('pre-form')._listeners.submit;
  await submit({ preventDefault() {} });
  eq(app.State.currentScreen, 'screen-map', 'a point survey opens its recording map');
  check(!element('point-controls').hidden && element('screen-map').classList.contains('point-recording'),
    'point recording controls belong to the map');
  context.Store.addPosition = async () => 1;
  app.State.mapPointSessionId = app.State.session.id;
  app.State.map = {ready: () => true, appendPointRecord() {throw Error('renderer failed');}};
  app.State.pointRecorder.begin({lat: 38, lon: 16, acc: 3, t: Date.now()});
  await app.State.pointRecorder.save('Saved point');
  check(!app.State.pointRecorder.editing && app.State.session.tree_count === 1,
    'a map display failure cannot offer to save an already committed point again');
  check(element('toast').textContent.includes('renderer failed'), 'a failed map update reports a saved follow-up error');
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
  app.State.reference.harvest_plan.items[0].region_name = region;
  app.State.reference.harvest_plan.items[0].parcel_name = '7a';
  element('in-operatore').value = 'Mario';
  element('in-data').value = '2026-06-17';
  element('in-compresa').value = region;
  app.wirePreSession();
  const [submit] = element('pre-form')._listeners.submit;
  await submit({ preventDefault() {} });
  check(!app.State.session, 'mark creation requires an explicit intervention choice');
  element('in-harvest-item').value = '77';
  await submit({ preventDefault() {} });
  eq(app.State.currentScreen, 'screen-rec', 'a parcel-backed martellata opens the recorder');
  eq(element('toast').textContent, '', 'starting a parcel-backed session shows no error');
  eq(app.State.session?.region_id, 1, 'the recording session keeps the selected region ID');
  eq(app.State.session.work_package_id, 'harvest:77', 'new mark session captures its destination hint');
  check(app.State.session.catastrofata, 'damaged status is derived from the intervention');
  eq(app.State.session.harvest_item, app.State.reference.harvest_plan.items[0],
     'new mark session captures the intervention scope and display name');
  app.State.reference.harvest_plan.items[0].parcel_id = 999;
  eq(app.State.session.harvest_item.parcel_id, 100, 'session scope is independent of later reference changes');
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

// Old bundles and missing/empty active plans block only new mark creation.
for (const plan of [undefined, null, { id: 2, name: 'Empty', items: [] }]) {
  const { context, elements } = makeHarness(), app = context.__ipsoAppTest;
  app.State.db = {};
  app.State.reference = referenceFixture();
  if (plan === undefined) delete app.State.reference.harvest_plan;
  else app.State.reference.harvest_plan = plan;
  app.validateReference(app.State.reference);
  context.session.validateTree = RealSession.validateTree;
  app.wireRecording();
  context.Store.listResumableSessions = async () => [{ ...session, status: 'open' }];
  context.Store.getSession = async () => ({ ...session, status: 'open' });
  await app.enterPreSession('martellate');
  check(elements.get('btn-start').disabled, 'missing eligible interventions disable new marks');
  check(!elements.get('pre-harvest-status').hidden, 'unavailable context has an explanation');
  check(elements.get('field-compresa').hidden && !elements.get('field-harvest-item').hidden,
        'mark start shows intervention instead of compresa');
  eq(elements.get('pre-continue-list').children.length, 1, 'legacy continuation remains available');
  await elements.get('pre-continue-list').children[0].click();
  eq(app.State.currentScreen, 'screen-rec', 'legacy session resumes without a current active plan');
  check(!app.State.session.harvest_item, 'legacy resume does not acquire a destination');
  await app.enterPreSession('observations');
  check(!elements.get('btn-start').disabled && !elements.get('field-compresa').hidden,
        'other modes can still start without a harvest plan');
}

for (const rejected of [false, true]) {
  const {context, elements} = makeHarness();
  context.navigator.storage = {persist: async () => {
    if (rejected) throw new TypeError('Storage unavailable');
    return false;
  }};
  let failure;
  await context.__ipsoAppTest.requestPersist().catch(error => { failure = error; });
  check(!failure, 'refused or unavailable persistence does not reject the startup request');
  check(!elements.get('banner-storage').classList.contains('hidden'),
        'refused or unavailable persistence displays the storage warning');
}

{
  const {context, elements} = makeHarness();
  context.navigator.storage = {persist: async () => true};
  elements.get('banner-storage').classList.remove('hidden');
  await context.__ipsoAppTest.requestPersist();
  check(elements.get('banner-storage').classList.contains('hidden'),
        'granted persistence clears a previous storage warning');
}

// iOS copies cookies into a new Home Screen app, but not localStorage.
// Once recovered, the secret must survive cookie expiry without any renewal.
{
  const {context, localValues} = makeHarness({storedToken: ''});
  context.document.cookie = 'unrelated=1; ipso.install_secret=phone%2Bsecret; another=2';
  const app = context.__ipsoAppTest;
  eq(app.loadBearerToken(), 'phone+secret', 'installed app recovers the cookie secret');
  eq(localValues.get('ipso.bearer_token'), 'phone+secret', 'recovered secret is saved in localStorage');
  context.document.cookie = '';
  eq(app.loadBearerToken(), 'phone+secret', 'cookie expiry does not lose enrollment');
  eq(context.document.cookie, '', 'loading the saved secret does not renew the cookie');
}

{
  const {context} = makeHarness({storedToken: 'current-secret'});
  context.document.cookie = 'ipso.install_secret=older-secret';
  eq(context.__ipsoAppTest.loadBearerToken(), 'current-secret', 'saved credentials precede an old install cookie');
}

for (const cookie of ['', 'ipso.install_secret_old=wrong', 'ipso.install_secret=', 'ipso.install_secret=%ZZ']) {
  const {context} = makeHarness({storedToken: ''});
  context.document.cookie = cookie;
  let error;
  try { context.__ipsoAppTest.loadBearerToken(); } catch (e) { error = e; }
  check(error?.message === 'token missing', 'missing or malformed cookies retain the missing-token error');
}

for (const protocol of ['https:', 'http:']) {
  const secret = 'shared; +=/%';
  const {context, localValues, events} = makeHarness({hash: '#secret=' + encodeURIComponent(secret)});
  context.window.location.href = protocol + '//abies.example.org/ipso/index.html';
  eq(context.__ipsoAppTest.loadBearerToken(), secret, 'provisioning URL retains its original secret');
  eq(localValues.get('ipso.bearer_token'), secret, 'provisioning retains the localStorage copy');
  const cookie = context.document.cookie;
  check(cookie.startsWith('ipso.install_secret=' + encodeURIComponent(secret) + ';'),
        'the install cookie safely encodes delimiters and whitespace');
  check(cookie.includes('Path=/ipso/;') && cookie.includes('SameSite=Strict')
        && cookie.includes('Max-Age=31536000'), 'cookie has a scoped path and explicit lifetime');
  eq(cookie.includes('; Secure'), protocol === 'https:', 'HTTPS cookies are Secure, local HTTP stays usable');
  check(!cookie.includes('Domain='), 'cookie stays on the instance host');
  check(events.some(event => Array.isArray(event) && event[0] === 'replaceState'
        && !event[1].includes('secret=')), 'the provisioning fragment is cleared');
}

for (const storedToken of ['', 'existing-secret']) {
  const {context, localValues} = makeHarness({storedToken, hash: storedToken ? '' : '#secret=new-secret'});
  Object.defineProperty(context.document, 'cookie', {
    get() { throw new Error('Cookies blocked'); },
    set() { throw new Error('Cookies blocked'); },
  });
  const expected = storedToken || 'new-secret';
  eq(context.__ipsoAppTest.loadBearerToken(), expected, 'blocked cookies do not break existing provisioning');
  eq(localValues.get('ipso.bearer_token'), expected, 'blocked cookies preserve the saved secret');
}

{
  const {context, elements} = makeHarness({storedToken: ''});
  context.Store.listResumableSessions = async () => [{...session, status: 'pending_upload'}];
  await context.__ipsoAppTest.boot();
  eq(context.__ipsoAppTest.State.currentScreen, 'screen-mode', 'missing credentials retain the landing page');
  check(!elements.get('modal-resume').classList.contains('hidden'), 'missing credentials retain local recovery');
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
    value(field) { return { d: '42', h: '22', numero: '3' }[field] || ''; },
  };
  context.document.getElementById('in-h-measured').checked = false;
  context.document.getElementById('in-preserved').checked = true;

  const record = app.currentRecord();
  check(record.numero === 3, 'free-survey row captures the supplied tree number');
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
      lat: 38.5, lon: 16.1, group: '',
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

  const legacy = structuredClone(detail);
  delete legacy.trees[0].group;
  context.Store.getCachedHistoryDetail = async () => legacy;
  let refreshed = false;
  context.fetch = async () => { refreshed = true; return {ok:true, json:async()=>detail}; };
  eq(await app.loadHistoryDetail(mark), detail, 'old history is refreshed to obtain group data');
  check(refreshed, 'legacy group-less cache triggers a download');
  context.fetch = async () => {throw Error('offline');};
  eq(await app.loadHistoryDetail(mark), legacy, 'fresh legacy history stays usable offline');
  const validTree = detail.trees[0];
  for (const [name, tree] of [
    ['missing species identity', { ...validTree, species_id: undefined }],
    ['blank species label', { ...validTree, species: '   ' }],
    ['nonpositive diameter', { ...validTree, d_cm: 0 }],
    ['nonnumeric canonical height', { ...validTree, h_m: 'not-a-number' }],
    ['half-present coordinates', { ...validTree, lon: null }],
    ['invalid mark group', {...validTree, group:'AA'}],
    ['negative stored volume', {...validTree, volume_m3: -1}],
    ['noncanonical stored volume', {...validTree, volume_m3: '1.2345'}],
    ['nonfinite stored volume', {...validTree, volume_m3: Infinity}],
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

// Every history tab shares one downloaded dataset. The table is read-only,
// includes unmapped trees, and never requires a live field session.
{
  const {context, elements, events} = makeHarness(), app = context.__ipsoAppTest;
  const trees = [
    {id: 1, number: 7, group:'A', parcel: 'Serra/1', species_id: 1, species: '<unsafe>', d_cm: 30,
      h_m: '20.00', volume_m3: 1.2345, lat: 38.5, lon: 16.3},
    {id: 2, number: null, group:'', parcel: 'Serra/2', species_id: 1, species: 'Abete', d_cm: 25,
      h_m: null, volume_m3: 0, lat: null, lon: null},
  ];
  const detail = {kind: 'mark', id: 7, year: 2026, label: 'History', tree_count: 2,
    mapped_tree_count: 1, detail_url: '/api/ipso/history/mark/7/', diameter_class_mode: 'shifted_up', trees};
  app.State.reference = referenceFixture();
  context.summarizeMarkGroups = createRequire(import.meta.url)('./groups.js').summarizeMarkGroups;
  context.historyDendrometryValues = rows => rows.map(t=>({volume:t.volume_m3}));
  app.State.historyDetail = detail;
  app.State.historyScrollTop = 137;
  app.State.mapHistory = app.State.mapStandalone = true;
  app.State.mapReturnScreen = 'screen-history';
  context.fetch = () => { throw Error('changing tabs must not fetch'); };
  context.createDendrometrySummary = (_root, options) => {
    eq(options, {history: true, prefix: 'history'}, 'history chooses stored volumes and its own chart hosts');
    return {render(rows, ref) { events.push(['history-summary', rows, ref.diameter_class_mode]); },
      destroy() { events.push('destroy-history-summary'); }};
  };
  app.wireHistory();
  app.renderHistoryTreesTable(trees);
  app.showScreen('screen-map');
  check(!elements.get('map').hidden && elements.get('history-panel-list').hidden &&
        elements.get('map').getAttribute('role') === 'tabpanel' &&
        elements.get('map').getAttribute('aria-labelledby') === 'history-tab-map',
        'history starts on its existing map view');
  await elements.get('history-tab-list').click();
  check(elements.get('map').hidden && !elements.get('history-panel-list').hidden,
        'list tab shows the read-only table');
  const body = elements.get('history-trees-table').children[1];
  eq(body.children.length, 2, 'the list includes trees without coordinates');
  eq(body.children[0].children.map(cell => cell.textContent), ['7', 'A', '<unsafe>', 'Serra/1', '30', '20,00', '1,23'],
     'history list uses text cells and localized stored values');
  eq(body.children[1].children.at(-1).textContent, '0,00', 'zero volume remains visible');
  check(body.children.every(row => row.children.every(cell => cell.children.every(child => child.tagName !== 'button'))),
        'history rows expose no edit or delete buttons');
  eq(body.children[0].children[1].children[0].style['--ipso-dot-color'], IpsoPalette.groupColor('A'),
     'history list group dot matches the map');
  eq(body.children[1].children[1].children[0].style['--ipso-dot-color'], IpsoPalette.unassignedColor(),
     'unassigned history groups have a yellow dot');
  await elements.get('history-tab-groups').click();
  check(!elements.get('history-panel-groups').hidden && elements.get('history-panel-groups').children.length > 0, 'mark history exposes its group summary');
  const groupTable = elements.get('history-panel-groups').children[1];
  eq(groupTable.children[1].children.at(-1).children.map(c=>c.textContent), ['GROUP_TOTAL','2','1,23'], 'history group totals include unassigned trees and stored volume');
  check(groupTable.children[1].children[0].children[0].children.length === 1 &&
        groupTable.children[1].children.at(-1).children[0].children.length === 0,
        'group summaries show color dots on groups, without a dot on totals');
  await elements.get('history-tab-summary').click();
  eq(events.filter(event => Array.isArray(event) && event[0] === 'history-summary').at(-1),
     ['history-summary', trees, 'shifted_up'], 'the summary receives all trees and the history class setting');
  await elements.get('history-tab-map').click();
  check(!elements.get('map').hidden && events.includes('destroy-history-summary'),
        'returning to the map releases charts');
  await elements.get('history-tab-summary').click();
  app.exitMapScreen();
  eq(app.State.currentScreen, 'screen-history', 'back returns to the operation list');
  eq(elements.get('history-list').scrollTop, 137, 'back preserves the operation-list scroll');
  check(app.State.historySummary === null, 'leaving history releases the summary');
  app.showScreen('screen-map');
  check(elements.get('history-detail-tabs').hidden && !elements.get('map').hidden &&
        elements.get('map').getAttribute('role') === 'application' &&
        elements.get('map').getAttribute('aria-labelledby') === null,
        'ordinary map views keep their existing controls without history tabs');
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
  check(elements.get('modal-resume').classList.contains('hidden'),
        'open sessions do not block startup when cached references are available');
  await app.enterPreSession('martellate');
  check(!elements.get('pre-continue').hidden && elements.get('pre-continue-list').children.length === 1,
        'cold boot exposes locally stored open sessions in their mode');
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


// Starting defaults use the intervention/operator pair, never an operator's
// unrelated work, and compare local work with downloaded Abies maxima.
{
  const {context, elements} = makeHarness(), app = context.__ipsoAppTest;
  app.State.db = {};
  context.IpsoModes.get('martellate').persistNumber = true;
  app.State.reference = referenceFixture();
  app.State.reference.harvest_plan.items[0].operator_max_numbers = {mario:40, luigi:200};
  app.State.session = {...session, status:'open', operatore:' MARIO ', work_package_id:'harvest:77',
    harvest_item:{id:77, operator_max_numbers:{mario:20}}};
  let localNext = 9;
  context.Store.getNextMarkNumber = async (_db, sess) => RealStore.markInterventionId(sess)===77 &&
    RealStore.normalizeOperator(sess.operatore)==='mario' ? localNext : null;
  eq(await app.computeNextNumberDefault([{numero:2}]), 41,
     'an intervention/operator default includes Abies marks beyond this session');
  localNext = 60;
  eq(await app.computeNextNumberDefault([{numero:2}]), 60,
     'a populated session also respects the pair maximum from other local sessions');
  localNext = 9;
  app.State.session.operatore = 'Luigi';
  eq(await app.computeNextNumberDefault([]), 201, 'another operator uses its own server maximum');
  app.State.session.operatore = 'Anna';
  eq(await app.computeNextNumberDefault([]), null, 'an operator without numbered marks starts blank');
  app.State.session = {...app.State.session, operatore:'Mario', work_package_id:'harvest:78', harvest_item:{id:78}};
  eq(await app.computeNextNumberDefault([]), null, 'a new pair starts blank');
  app.State.session = {...app.State.session, work_package_id:'harvest:77',
    harvest_item:{id:77, operator_max_numbers:{mario:20}}};
  app.State.reference.harvest_plan = {id:99, name:'Another plan', items:[]};
  eq(await app.computeNextNumberDefault([]), 21, 'a paused operation can use its captured reference maximum');
  delete app.State.session.work_package_id;
  delete app.State.session.harvest_item;
  eq(await app.computeNextNumberDefault([]), null, 'legacy work without intervention does not acquire a counter');
  eq(await app.computeNextNumberDefault([{numero:7}]), 8, 'legacy work still continues its own local numbers');
  app.State.session.mode = 'free_survey';
  context.IpsoModes.get('free_survey').firstNumber = 1;
  context.document.getElementById('in-preserved').checked = false;
  eq(await app.computeNextNumberDefault([]), 1, 'a fresh ordinary free survey starts at 1');
  eq(await app.computeNextNumberDefault([{numero:500,preserved:true}]), 1,
     'PAI identifiers do not start an ordinary free-survey counter');
  eq(await app.computeNextNumberDefault([{numero:3,preserved:false,particella:'1'},
    {numero:7,preserved:false,particella:'2'}, {numero:500,preserved:true}]), 8,
     'ordinary numbering spans parcels in its session and ignores PAI numbers');
}

// Structured numbering keeps the local-area, downloaded-area, then 1 priority.
{
  const {context, app} = recordingHarness();
  app.State.session.mode = 'samples';
  app.State.session.work_package_id = 'sampling_survey:9';
  context.IpsoModes.get('samples').firstNumber = 1;
  app.State.sampleAreaId = 12;
  app.State.override = {getMode:()=> 'manual', getManual:()=> '12'};
  app.State.reference.sampling = {surveys:[{survey_id:9,sample_grid_id:7,
    sample_area_max_numbers:{12:40}}], sample_areas:[{sample_area_id:12,sample_grid_id:7,
      compresa:'Serra',particella:'1',region_id:1,parcel_id:100,number:'1'}]};
  eq(await app.computeNextNumberDefault([{sample_area_id:13,numero:99}]), 41,
     'a fresh area continues its downloaded maximum, ignoring another local area');
  eq(await app.computeNextNumberDefault([{sample_area_id:12,numero:5}]), 6,
     'existing local area numbers retain their current priority');
  app.State.reference.sampling.surveys[0].sample_area_max_numbers = {};
  eq(await app.computeNextNumberDefault([]), 1, 'a new structured area starts at 1');
}

// Old reference bundles remain usable; malformed optional number maxima do not.
for (const maxima of [null, {}, {mario:9}, {mario:'9'}, {mario:0}, {mario:-1}, []]) {
  const {app} = recordingHarness();
  app.State.reference.harvest_plan.items[0].operator_max_numbers = maxima;
  let rejected = false;
  try { app.validateReference(app.State.reference); } catch { rejected = true; }
  eq(rejected, Array.isArray(maxima) || (maxima?.mario != null &&
    (!Number.isInteger(maxima.mario) || maxima.mario <= 0)), 'reference maxima have positive canonical numbers');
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
    { numero: 999, particella: '1', parcel_id: 100, preserved: false },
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
  app.State.currentScreen = 'screen-rec';
  app.State.reference = referenceFixture();
  app.State.session = { ...session, id: 's1', status: 'open', region_id: 1 };
  app.State.speciesName = 'Abete';
  app.State.override = { resolve: () => '1', getMode: () => 'manual', getManual: () => '1' };
  app.State.numpad = {
    value: field => values[field] || '', setValue() {}, setFocus() {}, getFocus: () => 'd',
    clear() { Object.keys(values).forEach(key => { values[key] = ''; }); },
  };
  context.session.validateTree = () => [];
  context.session.shouldBackup = () => false;
  return { ...harness, app, values };
}

// Editing uses a separate draft and retains the unfinished recording entry.
{
  const {app,context,elements,values}=recordingHarness();
  context.findContainingParcel=()=>null; context.parcelIdentity=parcelIdentity;
  context.S.EDIT_ERROR=catalog.EDIT_ERROR;
  app.wireRecording();
  let tree={id:1,seq:1,numero:1,gruppo:'A',specie:'Abete',species_id:10,particella:'1',parcel_id:100,region_id:1,d_cm:30,h_m:20,h_measured:1,lat:38.6,lon:16.3,acc_m:3};
  context.Store.listTrees=async()=>[tree];
  let writes=0;
  context.Store.updateTree=async(_db,_sess,_id,row)=>{writes++;tree=row;return row;};
  await app.enterDataScreen();
  context.openMarkEditor(tree);
  elements.get('edit-group').value='B';
  await context.saveMarkEdit({preventDefault(){}});
  eq(tree.gruppo,'B','pencil saves selected group');
  eq(values,{d:'42',h:'22',numero:'7'},'editing preserves the unfinished next entry');
  check(app.State.editingMark===null && tree.lat===38.6 && tree.lon===16.3,'successful edit closes and retains GPS');
  context.openMarkEditor(tree);
  context.closeMarkEditor();
  eq(writes,1,'cancel writes nothing');
  context.openMarkEditor(tree);
  context.Store.updateTree=async()=>{throw Error('disk full');};
  await context.saveMarkEdit({preventDefault(){}});
  check(app.State.editingMark!==null && elements.get('edit-mark-error').textContent.includes('disk full'),'failed save keeps editor open');
  context.closeMarkEditor();
}

// Estimated heights retain their provenance until a calculation input changes.
{
  const {app, context, elements} = recordingHarness();
  context.findContainingParcel = () => null;
  context.parcelIdentity = parcelIdentity;
  app.wireRecording();
  let lookups = 0;
  context.ipso.lookupReference = () => { lookups++; return {hypso_param_set_id:42}; };
  context.ipso.computeH = () => 25;
  const tree = {id:1, numero:7, specie:'Abete', species_id:10, particella:'1',
    parcel_id:100, region_id:1, d_cm:30, h_m:20, h_measured:0, hypso_param_set_id:9};
  context.openMarkEditor(tree);
  eq(lookups, 0, 'opening an editor does not reestimate the saved height');
  eq(app.State.editingMark.height.paramSetId, 9, 'opening retains the saved equation');
  elements.get('edit-d').value = '35';
  context.updateMarkEditHeight();
  eq(elements.get('edit-h').value, 25, 'changing diameter recalculates estimated height');
  eq(app.State.editingMark.height.paramSetId, 42, 'recalculated height records the new equation');
  context.ipso.computeH = () => null;
  context.updateMarkEditHeight();
  check(elements.get('edit-h').value === '' && !elements.get('edit-height-notice').hidden,
        'missing equation requires a measured height');
  app.State.editingMark.height = {measured:true, paramSetId:null};
  elements.get('edit-h').value = '23';
  context.updateMarkEditHeight();
  eq(elements.get('edit-h').value, '23', 'measured height survives calculation-input changes');
  context.closeMarkEditor();
}

// Field destinations open directly and return to the unfinished entry.
for (const mode of ['martellate', 'samples', 'free_survey']) {
  const {app, context, elements, events, values} = recordingHarness();
  app.State.session.mode = mode;
  app.wireRecording();
  let trees = [{id:1, seq:1, numero:1, specie:'Abete', d_cm:30, h_m:20}];
  context.Store.listTrees = async () => trees;
  context.createDendrometrySummary = () => ({
    render(rows) {events.push(['summary', rows.length]);},
    destroy() {events.push('destroy-summary');},
  });
  await elements.get('btn-view-summary').click();
  check(app.State.currentScreen === 'screen-data' && !elements.get('data-panel-summary').hidden,
    `${mode}: footer opens summary directly`);
  eq(events.at(-1), ['summary',1], `${mode}: summary uses saved trees`);
  await elements.get('btn-data-back').click();
  eq(app.State.currentScreen, 'screen-rec', `${mode}: top-left back returns to recording`);
  eq(values, {d:'42',h:'22',numero:'7'}, `${mode}: navigation preserves unfinished measurements`);
  check(events.includes('destroy-summary'), `${mode}: leaving summary releases charts`);
  trees=[];
  await elements.get('btn-view-data').click();
  check(!elements.get('data-panel-list').hidden && app.State.dataSummary === null,
    `${mode}: Elenco opens directly without tabs`);
  check(elements.get('btn-view-groups').hidden === (mode !== 'martellate'), `${mode}: only marks offer groups`);
}

for (const mode of ['observations']) {
  const {app, context, elements} = recordingHarness();
  app.State.session.mode = mode;
  context.Store.listTrees = async () => [];
  context.createDendrometrySummary = () => { throw Error('non-tree modes must not load charts'); };
  await app.enterDataScreen();
  check(!elements.get('data-panel-list').hidden && elements.get('data-panel-summary').hidden,
        `${mode}: existing data view remains available without tree charts`);
}

// Point recording stays on the map, with an exclusive Save/Cancel entry mode.
{
  const {app, context, elements, events} = recordingHarness();
  app.State.session.mode = 'points';
  app.State.currentScreen = 'screen-map';
  app.State.lastFix = {lat: 38, lon: 16, acc: 4, t: Date.now()};
  app.State.pointRecorder = createPointRecorder({newId: () => 'segment',
    append: async row => events.push(['point', row]), onError() {}});
  elements.get('modal-confirm-end').classList.add('hidden');
  app.wireRecording();
  app.wirePoints();
  await elements.get('point-add').click();
  check(!elements.get('point-entry').hidden && elements.get('point-actions').hidden &&
    elements.get('point-end').hidden && elements.get('btn-map-back').disabled,
    'an unfinished note replaces recording/end controls and blocks Back');
  app.exitMapScreen();
  check(elements.get('modal-confirm-end').classList.contains('hidden'),
    'Back cannot discard an unfinished note');
  await elements.get('point-cancel').click();
  check(elements.get('point-entry').hidden && !elements.get('point-actions').hidden &&
    !elements.get('point-end').hidden && !elements.get('btn-map-back').disabled,
    'Cancel restores map recording controls');
  app.exitMapScreen();
  eq(app.State.currentScreen, 'screen-map', 'Back stays on the recording map');
  check(!elements.get('modal-confirm-end').classList.contains('hidden'), 'Back opens the end confirmation');
  await elements.get('end-cancel').click();
  await elements.get('point-end').click();
  check(!elements.get('modal-confirm-end').classList.contains('hidden'), 'Fine opens the same confirmation');
  await elements.get('end-cancel').click();
  await app.enterDataScreen();
  eq(app.State.currentScreen, 'screen-map', 'point surveys have no separate list destination');
}

// Delayed map snapshots must not replace a newer survey snapshot.
{
  const {app, context} = recordingHarness();
  app.State.session.mode = 'points';
  app.State.mode = context.IpsoModes.get('points');
  app.State.map = {ready: () => true, renderRecords() {}};
  const reads = [];
  context.Store.listTrees = () => new Promise(resolve => reads.push(resolve));
  const first = app.renderMapRecords();
  const second = app.renderMapRecords();
  reads[1]([{seq: 2, lat: 38, lon: 16}]);
  await second;
  reads[0]([{seq: 1, lat: 38, lon: 16}]);
  await first;
  eq(app.State.mapRecords.map(row => row.seq), [2], 'a delayed read cannot discard newer mapped fixes');
  eq(app.State.mapPointSessionId, app.State.session.id, 'the loaded map belongs to its point session');
}

{
  const {app, context} = recordingHarness();
  app.wireRecording();
  const savedSession = {...app.State.session};
  let trees = [1, 2].map(id => ({id, seq: id, numero: id, specie: 'Abete', d_cm: 30, h_m: 20}));
  context.Store.listTrees = async () => trees;
  context.Store.deleteTree = async (_db, _id, id) => { trees = trees.filter(tree => tree.id !== id); };
  context.Store.getSession = async () => savedSession;
  const counts = [];
  let created = 0;
  context.createDendrometrySummary = () => {
    created += 1;
    return {render: rows => counts.push(rows.length), destroy() {}};
  };
  await app.enterDataScreen();
  await app.showDataTab('summary');
  await app.onDeleteTree(1);
  eq(counts, [2, 1], 'deleting a tree updates the visible summary immediately');
  eq(created, 1, 'deletion reuses the visible summary controller');
}

for (const change of [
  reference => { reference.species[0].volume_coefficients = [0, NaN]; },
  reference => { reference.species[0].volume_coefficients = [1]; },
  reference => { reference.diameter_class_mode = 'invalid'; },
  reference => { reference.species_names = 'invalid'; },
]) {
  const {context} = makeHarness(), reference = referenceFixture();
  change(reference);
  let rejected = false;
  try { context.__ipsoAppTest.validateReference(reference); } catch (_) { rejected = true; }
  check(rejected, 'invalid chart reference metadata cannot replace the last-good offline snapshot');
}

// Native phone pickers can redraw or reset scrolling when their options,
// selection or classes are rewritten by GPS callbacks, even to the same value.
for (const mode of ['martellate', 'free_survey', 'samples']) {
  const {app, context, elements} = recordingHarness();
  app.State.session.mode = mode;
  app.State.session.survey_id = 3;
  app.State.session.work_package_id = 'sampling_survey:3';
  app.State.reference.sampling = {
    surveys: [{survey_id: 3, sample_grid_id: 7}],
    sample_areas: [{sample_area_id: 12, sample_grid_id: 7, compresa: 'Serra', particella: '1', number: 2,
      lat: 38, lon: 16, r_m: 12}],
  };
  context.parcelIdentity = parcelIdentity;
  app.State.override = createOverride();
  let feature = {properties: {region_id: 1, parcel_id: 100, layer: 'Serra', name: 'Serra-1'}};
  app.State.locator = {getCommitted: () => feature};
  app.State.lastFix = {lat: 38, lon: 16, acc: 3};
  app.wireRecording();
  const picker = elements.get('in-particella-rec');
  const automatic = context.document.createElement('option');
  picker.querySelector = () => automatic;
  app.refreshParcelSelect();
  eq(mode === 'samples' ? app.State.sampleAreaId : app.State.parcelName, mode === 'samples' ? 12 : '1',
     `${mode}: the initial GPS selection is valid`);
  const writes = [];
  for (const [object, key] of [[picker, 'value'], [automatic, 'textContent']]) {
    let value = object[key];
    Object.defineProperty(object, key, {
      get: () => value,
      set(next) { writes.push(key); value = next; },
    });
  }
  const toggle = picker.classList.toggle;
  picker.classList.toggle = (...args) => { writes.push('class'); return toggle(...args); };
  for (let i = 0; i < 10; i++) app.refreshParcelSelect();
  eq(writes, [], `${mode}: unchanged GPS does not rewrite the idle picker`);
  context.document.activeElement = picker;
  for (const listener of picker._listeners.focus) listener();
  const openLabel = automatic.textContent;
  const manualValue = mode === 'samples' ? '12' : '1';
  picker.value = manualValue; // A native picker may expose an uncommitted highlight.
  writes.length = 0;
  feature = {properties: {region_id: 1, parcel_id: 101, layer: 'Serra', name: 'Serra-8'}};
  app.State.lastFix = null;
  for (let i = 0; i < 10; i++) app.refreshParcelSelect();
  eq(writes, [], `${mode}: GPS changes do not mutate a focused picker`);
  eq(picker.value, manualValue, `${mode}: GPS preserves the pending selection`);
  eq(automatic.textContent, openLabel, `${mode}: the open automatic label stays stable`);
  check(mode === 'samples' ? app.State.sampleAreaId === null : app.State.parcelName === '8',
        `${mode}: GPS still updates the underlying automatic selection`);
  context.document.activeElement = null;
  for (const listener of picker._listeners.blur) listener();
  eq(picker.value, '__auto__', `${mode}: dismissing the picker keeps automatic mode`);
  eq(automatic.textContent, mode === 'samples' ? context.S.REC_SAMPLE_AREA_PLACEHOLDER : '8',
     `${mode}: blur shows the latest automatic GPS context`);
  context.document.activeElement = picker;
  for (const listener of picker._listeners.focus) listener();
  picker.value = manualValue;
  app.refreshParcelSelect();
  for (const listener of picker._listeners.change) listener();
  eq(app.State.override.getManual(), manualValue, `${mode}: the manual choice is committed`);
  context.document.activeElement = null;
  for (const listener of picker._listeners.blur) listener();
  eq(picker.value, manualValue, `${mode}: blur preserves the manual choice`);
  writes.length = 0;
  app.refreshParcelSelect();
  eq(writes, [], `${mode}: repeated refresh after blur leaves the picker unchanged`);
}

// A red parcel is advisory. Fresh GPS and valid measurements may still save.
{
  const { app, context, elements, events } = recordingHarness();
  context.parcelIdentity = parcelIdentity;
  app.State.session.harvest_item = { region_id: 1, parcel_id: 999 };
  app.State.override = createOverride();
  const feature = { properties: { region_id: 1, parcel_id: 100, layer: 'Serra', name: 'Serra-1' } };
  app.State.locator = { getCommitted: () => feature, onFix() {} };
  app.State.gps = { snapshot: () => ({ lat: 38.5, lon: 16.3, acc: 3 }) };
  app.State.lastFix = { lat: 38.5, lon: 16.3, acc: 3 };
  context.Store.listTrees = async () => [];
  context.session.validateTree = RealSession.validateTree;
  app.refreshParcelSelect();
  check(elements.get('in-particella-rec').classList.contains('error'), 'wrong target parcel is red');
  app.updateSaveEnabled();
  check(!elements.get('btn-save').disabled, 'red target mismatch permits save');
  await app.onSave();
  check(events.includes('addTree'), 'red target mismatch persists the measured tree');
  app.State.session.harvest_item = { region_id: 1, parcel_id: 100 };
  app.refreshParcelSelect();
  check(!elements.get('in-particella-rec').classList.contains('error'), 'GPS/input/target agreement clears red');
  app.renderGpsStatus({ fix: null, tier: 'red' });
  check(elements.get('in-particella-rec').classList.contains('error'), 'lost GPS makes a retained parcel red');
}

// Only marks may save a blank number; both kinds of free-survey tree require one.
for (const [mode, preserved] of [
  ['martellate', false], ['samples', false],
  ['free_survey', false], ['free_survey', true],
]) {
  const { app, context, elements, events, values } = recordingHarness();
  app.State.session.mode = mode;
  app.State.gps = { snapshot: () => ({ lat: 38.5, lon: 16.3, acc: 100 }) };
  context.session.validateTree = RealSession.validateTree;
  context.Store.listTrees = async () => [];
  context.document.getElementById('in-preserved').checked = preserved;
  const label = `${mode}, preserved=${preserved}`;
  values.numero = '';
  app.updateSaveEnabled();
  eq(elements.get('btn-save').disabled, mode !== 'martellate',
     `${label}: only marks enable Save with a blank number`);
  await app.onSave();
  eq(events.includes('addTree'), mode === 'martellate',
     `${label}: the save handler enforces the same blank-number rule`);
  app.State.saveLockUntil = 0;
  values.d = '42'; values.h = '22'; values.numero = '1';
  app.updateSaveEnabled();
  check(!elements.get('btn-save').disabled, `${label}: a positive number permits Save`);
  await app.onSave();
  eq(events.filter(event => event === 'addTree').length, mode === 'martellate' ? 2 : 1,
     `${label}: a supplied positive number is saved`);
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
  const mapText = context.document.getElementById('map-gps-text');
  const gpsDot = context.document.getElementById('gps-dot');
  const mapDot = context.document.getElementById('map-gps-dot');
  check(gpsText.textContent.endsWith('±6 m') && mapText.textContent === gpsText.textContent,
        'both GPS readouts display six metres when the warning appears');
  check(gpsDot.classList.contains('yellow') && mapDot.className === gpsDot.className,
        'both GPS readouts show the yellow accuracy dot above five metres');
  app.renderGpsStatus({ fix: { ...fix, acc: 5.49 }, age: 0, tier: 'green' });
  check(warning.hidden && gpsText.textContent.endsWith('±5 m') && mapText.textContent === gpsText.textContent,
        'a fix rounded to five metres displays five and clears the warning');
  check(gpsDot.classList.contains('green') && mapDot.className === gpsDot.className,
        'both GPS readouts show the green accuracy dot at five metres');
  app.renderGpsStatus({ fix: { ...fix, acc: 30.5 }, age: 0, tier: 'red' });
  check(gpsText.textContent.endsWith('±31 m') && mapText.textContent === gpsText.textContent &&
        gpsDot.classList.contains('red') && mapDot.className === gpsDot.className,
        'both GPS readouts agree on poor accuracy and the red dot');
  app.renderGpsStatus({ fix, age: context.GPS_STALE_MS, tier: 'red' });
  check(warning.hidden, 'a stale fix does not show a live accuracy warning');
  check(gpsText.textContent === context.S.REC_GPS_WAITING && mapText.textContent === gpsText.textContent &&
        gpsDot.classList.contains('red') && mapDot.className === gpsDot.className,
        'a stale fix switches both readouts to waiting with a red dot');
  context.S.GPS_DENIED = catalog.GPS_DENIED;
  app.renderGpsStatus({ fix: null, error: 'denied', tier: 'red' });
  check(gpsText.textContent === catalog.GPS_DENIED && mapText.textContent === gpsText.textContent &&
        gpsDot.classList.contains('red') && mapDot.className === gpsDot.className,
        'denied permission uses the same message and red dot in both readouts');
  app.renderGpsStatus({ fix: { ...fix, acc: 3 }, age: 0, tier: 'green' });
  app.startGps();
  check(gpsText.textContent === context.S.REC_GPS_WAITING && mapText.textContent === gpsText.textContent &&
        gpsDot.classList.contains('red') && mapDot.className === gpsDot.className,
        'a new GPS watcher clears the previous coordinates and accuracy dot in both readouts');
}

// Every field map uses the same GPS header. Only history adds operation
// details below it, and GPS heartbeats must preserve those details.
{
  const { context } = makeHarness();
  const app = context.__ipsoAppTest;
  const el = context.document.getElementById;
  const st = { fix: { lat: 38, lon: 16, acc: 3, t: 1000 }, age: 0, tier: 'green' };
  for (const mode of ['samples', 'free_survey', 'martellate', 'observations', 'points']) {
    app.State.session = { ...session, mode, status: 'open', point_set_name: 'Strada nord' };
    app.renderGpsStatus(st);
    check(el('map-details').hidden && el('map-title').textContent === '' && el('map-sub').textContent === '' &&
          el('map-gps-text').textContent === el('gps-text').textContent,
          `${mode}: the map header shows GPS without region or session labels`);
  }
  app.State.mapHistory = true;
  app.State.historyDetail = { label: 'Inventario', mapped_tree_count: 4, tree_count: 8 };
  app.renderGpsStatus(st);
  check(!el('map-details').hidden && el('map-title').textContent === 'Inventario' && el('map-sub').textContent === '4/8' &&
        el('map-gps-dot').classList.contains('green') &&
        el('map-gps-text').textContent === el('gps-text').textContent,
        'a history map keeps its tree counts and the live GPS accuracy strip');
  app.State.mapHistory = false;
  app.renderGpsStatus(st);
  check(el('map-details').hidden && el('map-title').textContent === '' && el('map-sub').textContent === '',
        'leaving history clears its description and counts from other map views');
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

// Continuations are mode-specific, include empty sessions and exclude closed
// or frozen uploads. Free and predefined tree surveys share one list.
{
  const { context, elements } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.reference = referenceFixture();
  context.Store.listResumableSessions = async () => [
    { id: 'old', mode: 'samples', status: 'open', data: '2026-10-01', compresa: 'Serra', survey_name: 'Inventario' },
    { id: 'new', mode: 'free_survey', status: 'open', data: '2026-11-30', compresa: 'Fabrizia', tree_count: 0 },
    { id: 'point', mode: 'points', status: 'open', data: '2026-11-29', compresa: 'Serra', point_set_name: 'Strada nord' },
    { id: 'obs', mode: 'observations', status: 'open', data: '2026-11-28', compresa: 'Serra' },
    { id: 'mark', mode: 'martellate', status: 'open', data: '2026-11-27', compresa: 'Serra' },
    ...['exported', 'abandoned', 'pending_upload'].map(status => ({ id: status, mode: 'samples', status })),
  ];
  await app.enterPreSession('samples');
  eq(elements.get('pre-continue-list').children.map(button => button.textContent),
     ['2026-11-30 · Fabrizia', '2026-10-01 · Serra · Inventario'],
     'tree continuations include free surveys and preserve date/region/name ordering');
  eq(elements.get('pre-title').textContent, 'Nuovo rilevamento', 'tree setup uses the new survey title');
  for (const [mode, title, labels] of [
    ['points', 'Rilevamenti da continuare', ['2026-11-29 · Serra · Strada nord']],
    ['observations', 'Osservazioni da continuare', ['2026-11-28 · Serra']],
    ['martellate', 'Martellate da continuare', ['2026-11-27 · Serra']],
  ]) {
    await app.enterPreSession(mode);
    eq(elements.get('pre-continue-title').textContent, title, `${mode}: continuation title`);
    eq(elements.get('pre-continue-list').children.map(button => button.textContent), labels,
       `${mode}: only matching operations are listed`);
  }
  context.Store.listResumableSessions = async () => [];
  await app.enterPreSession('points');
  check(elements.get('pre-continue').hidden, 'empty continuation section is hidden');
  eq(elements.get('pre-title').textContent, 'Nuovo rilevamento', 'point setup uses the new survey title');
}

// Pause waits for durable storage and restores the particular session's entry,
// even after another operation changed the shared recording form.
{
  const { context, app, events, elements } = recordingHarness();
  app.wireRecording();
  app.State.override = createOverride();
  app.State.override.setManual('1');
  app.State.numpad.setValue('d', '42');
  app.State.numpad.setValue('h', '22');
  app.State.numpad.setValue('numero', '71');
  app.State.numpad.setFocus('h');
  app.State.hMeasured = true;
  app.State.autoNumberValue = '71';
  context.document.getElementById('in-gruppo').value = 'C';
  app.State.gps = context.createGps();
  app.State.wakeLock = { release() { events.push('releaseWakeLock'); } };
  const originalTarget = { ...app.State.reference.harvest_plan.items[0] };
  app.State.session.harvest_item = originalTarget;
  app.State.session.work_package_id = 'harvest:77';
  let release, stored;
  context.Store.saveSessionDraft = (_db, _id, draft) => new Promise(resolve => {
    stored = { ...app.State.session, recording_draft: structuredClone(draft) };
    release = resolve;
  });
  const pausing = app.onPause();
  check(app.State.session?.id === 's1' && !events.includes('stopGps') && !events.includes('releaseWakeLock'),
        'pause keeps the recorder and wake lock until its draft commits');
  check(elements.get('btn-save').disabled && elements.get('end-pause').disabled,
        'pause disables recording and repeated pause clicks while saving');
  await app.onPause();
  await app.onSave();
  await app.onEnd();
  release();
  await pausing;
  eq(app.State.currentScreen, 'screen-mode', 'durable pause returns to mode selection');
  check(events.includes('stopGps') && events.includes('releaseWakeLock') && !events.includes('download') && !events.includes('buildPayload') &&
        !events.some(event => Array.isArray(event) && event[0] === 'uploadEnter'),
        'pause stops sensors without export or upload');
  eq(stored.status, 'open', 'paused session remains open');
  app.State.reference.harvest_plan = { id: 99, name: 'Different active plan', items: [] };
  context.Store.getSession = async () => stored;
  app.State.numpad.clear();
  app.State.speciesName = '';
  await app.enterPreSession('martellate');
  context.Store.listResumableSessions = async () => [stored];
  await app.enterPreSession('martellate');
  await elements.get('pre-continue-list').children[0].click();
  eq(app.State.session.id, 's1', 'continuation opens its existing session');
  eq(app.State.session.harvest_item, originalTarget, 'pause/resume preserves scope after active plan changes');
  eq(RealUpload.buildUploadPayload(app.State.session, [], app.State.reference, '').session.work_package_id,
     'harvest:77', 'upload keeps the original intervention after active plan changes');
  eq(['d', 'h', 'numero'].map(field => app.State.numpad.value(field)), ['42', '22', '71'],
     'resume restores unfinished measurements and the exact number');
  eq([app.State.speciesName, elements.get('in-gruppo').value, app.State.override.getManual(),
      app.State.hMeasured, app.State.numpad.getFocus()], ['Abete', 'C', '1', true, 'h'],
     'resume restores species, group, manual parcel, height state and keypad focus');
}

// Reloading the shell preserves an unfinished observation, including its blobs
// and original GPS; no observation row is inserted just to pause it.
{
  const first = recordingHarness();
  const { app, context } = first;
  app.State.session.mode = 'observations';
  const checkbox = { value: '3', checked: true, dataset: { name: 'Viabilità' } };
  const categories = selector => selector.includes('in-observation-categories') &&
    (!selector.includes(':checked') || checkbox.checked) ? [checkbox] : [];
  context.document.querySelectorAll = categories;
  context.document.getElementById('in-observation-text').value = 'Sentiero da controllare';
  app.State.pendingObservationPosition = { lat: 38, lon: 16, acc_m: 3 };
  app.State.observationPhotos = [{ blob: new Blob(['photo bytes']), original_filename: 'sentiero.jpg', size_bytes: 11 }];
  let stored;
  context.Store.saveSessionDraft = async (_db, _id, draft) => {
    stored = structuredClone({ ...app.State.session, recording_draft: draft });
  };
  await app.onPause();
  check(!first.events.includes('addTree') && !first.events.includes('addObservation'),
        'pausing an observation does not insert a record');

  const second = makeHarness();
  const resumed = second.context.__ipsoAppTest;
  resumed.State.db = {};
  resumed.State.reference = { ...referenceFixture(), observation_categories: [{ id: 3, name: 'Viabilità' }] };
  second.context.Store.getSession = async () => structuredClone(stored);
  second.context.Store.saveSessionDraft = async (_db, _id, draft) => { stored.recording_draft = structuredClone(draft); };
  second.context.document.querySelectorAll = categories;
  resumed.wireRecording();
  await resumed.resumeSession('s1');
  eq(resumed.State.currentScreen, 'screen-rec', 'observation resumes after a fresh shell load');
  eq(second.elements.get('in-observation-text').value, 'Sentiero da controllare', 'observation draft text survives reload');
  check(checkbox.checked, 'observation draft categories survive reload');
  eq(resumed.State.pendingObservationPosition, { lat: 38, lon: 16, acc_m: 3 }, 'draft retains its original GPS');
  eq(await resumed.State.observationPhotos[0].blob.text(), 'photo bytes', 'draft photo blobs survive reload');
  second.context.document.getElementById('in-observation-text').value = '';
  checkbox.checked = false;
  resumed.State.observationPhotos = [];
  await resumed.onPause();
  await resumed.resumeSession('s1');
  eq(second.elements.get('in-observation-text').value, '', 'a second pause restores cleared observation text');
  check(!checkbox.checked && resumed.State.observationPhotos.length === 0,
        'a second pause does not resurrect removed categories or photos');
}

// Survey-specific flags and manual area choices survive a pause, even when
// resume's asynchronous numbering lookup returns after the draft is restored.
for (const mode of ['samples', 'free_survey']) {
  const { context, app, elements } = recordingHarness();
  app.State.session = { ...app.State.session, mode, survey_id: 3, work_package_id: 'sampling_survey:3' };
  app.State.reference.sampling = {
    surveys: [{ survey_id: 3, sample_grid_id: 7 }],
    sample_areas: [{ sample_area_id: 12, sample_grid_id: 7, compresa: 'Serra', particella: '1', number: 2 }],
  };
  app.wireRecording();
  app.State.override = createOverride();
  if (mode === 'samples') app.State.override.setManual('12');
  context.document.getElementById('in-h-measured').checked = false;
  context.document.getElementById('in-preserved').checked = mode === 'free_survey';
  app.State.numpad.setValue('d', '42');
  app.State.inAutoFill = true;
  app.State.numpad.setValue('h', '22');
  app.State.inAutoFill = false;
  app.State.hMeasured = false;
  app.State.numpad.setValue('numero', '');
  app.State.autoNumberValue = null;
  let stored;
  context.Store.saveSessionDraft = async (_db, _id, draft) => {
    stored = structuredClone({ ...app.State.session, recording_draft: draft });
  };
  await app.onPause();
  context.navigator.onLine = false;
  context.fetch = () => { throw Error('resume must not require network access'); };
  context.Store.getSession = async () => structuredClone(stored);
  const prefills = [];
  context.Store.listTrees = () => new Promise(resolve => prefills.push(resolve));
  await app.resumeSession('s1');
  check(prefills.length > 0, `${mode}: resume has a pending next-number lookup`);
  for (const resolve of prefills) resolve([{ numero: 99, sample_area_id: 12 }]);
  await new Promise(resolve => setImmediate(resolve));
  eq(app.State.numpad.value('numero'), '', `${mode}: late numbering lookup preserves a deliberately blank draft number`);
  eq([app.State.hMeasured, elements.get('in-h-measured').checked, elements.get('in-preserved').checked],
     [false, false, mode === 'free_survey'], `${mode}: height origin and preserved-tree flags are restored`);
  eq([app.State.override.getMode(), app.State.override.getManual(), app.State.sampleAreaId],
     mode === 'samples' ? ['manual', '12', 12] : ['auto', '', null],
     `${mode}: resume restores manual sample-area or automatic parcel selection`);
  eq(app.State.currentScreen, 'screen-rec', `${mode}: a cached reference permits offline resume`);
}

// Cancelling Fine does not persist or close the operation, and keeps sensors
// active so recording can continue immediately.
{
  const { context, app, events, elements } = recordingHarness();
  app.wireRecording();
  app.State.gps = context.createGps();
  app.State.wakeLock = { release() { events.push('releaseWakeLock'); } };
  await elements.get('btn-end').click();
  await elements.get('end-cancel').click();
  check(elements.get('modal-confirm-end').classList.contains('hidden') && app.State.session?.id === 's1',
        'cancelling Fine returns to the same live session');
  check(!events.includes('stopGps') && !events.includes('releaseWakeLock') &&
        !events.some(event => Array.isArray(event) && event[0] === 'saveSessionDraft'),
        'cancelling Fine leaves storage, GPS and wake lock untouched');
}

// The real point recorder must propagate a failed final-window write to the
// pause handler; the app must not claim to have saved or leave the session.
{
  const { context, app, events, elements } = recordingHarness();
  app.State.session.mode = 'points';
  app.State.gps = context.createGps();
  app.State.wakeLock = { release() { events.push('releaseWakeLock'); } };
  app.State.pointRecorder = createPointRecorder({
    newId: () => 'segment', append: async () => { throw Error('trace quota exceeded'); }, onError() {},
  });
  app.State.pointRecorder.toggle();
  app.State.pointRecorder.onFix({ lat: 38, lon: 16, acc: 3, t: Date.now() });
  await app.onPause();
  check(app.State.currentScreen === 'screen-rec' && app.State.session?.id === 's1' && !app.State.closingSession,
        'failed trace flush retains the recording session and releases the pause guard');
  check(!events.includes('stopGps') && !events.includes('releaseWakeLock') &&
        !events.some(event => Array.isArray(event) && event[0] === 'saveSessionDraft'),
        'failed trace flush does not persist a pause or stop sensors');
  check(elements.get('toast').textContent.includes('trace quota exceeded') && !elements.get('end-pause').disabled,
        'failed trace flush reports its error and restores pause controls');
}

// Old saved sessions have no draft. They must get a fresh entry rather than
// inherit unfinished values from the operation used immediately beforehand.
{
  const { context, app } = recordingHarness();
  app.wireRecording();
  app.State.numpad.setValue('d', '99');
  app.State.numpad.setValue('h', '33');
  app.State.numpad.setValue('numero', '71');
  context.IpsoModes.get('samples').firstNumber = 1;
  context.Store.getSession = async () => ({ ...session, id: 'legacy', status: 'open', mode: 'samples' });
  context.Store.listTrees = async () => [];
  await app.resumeSession('legacy');
  await new Promise(resolve => setImmediate(resolve));
  eq(['d', 'h', 'numero'].map(field => app.State.numpad.value(field)), ['', '', '1'],
     'a legacy survey without a draft resumes with a fresh entry and normal number default');
}

// An unfinished point note blocks pause so its frozen GPS fix and typed note
// remain available to Save/Cancel rather than disappearing with navigation.
{
  const { app, events } = recordingHarness();
  app.State.session.mode = 'points';
  app.State.pointRecorder = createPointRecorder({ newId: () => 'segment', append() {}, onError() {} });
  app.State.pointRecorder.begin({ lat: 38, lon: 16, acc: 3, t: Date.now() });
  await app.onPause();
  check(app.State.pointRecorder.editing && app.State.session?.id === 's1' &&
        !events.some(event => Array.isArray(event) && event[0] === 'saveSessionDraft'),
        'pause cannot discard an unfinished point-note entry');
}

// A trace's final write commits before the pause, and resume stays stopped.
{
  const { context, app, events } = recordingHarness();
  app.State.session.mode = 'points';
  let flush;
  app.State.pointRecorder = { stop: () => new Promise(resolve => { flush = resolve; }) };
  const pausing = app.onPause();
  check(!events.some(event => Array.isArray(event) && event[0] === 'saveSessionDraft'),
        'point pause waits for the current trace window');
  flush();
  await pausing;
  check(events.some(event => Array.isArray(event) && event[0] === 'saveSessionDraft'),
        'point pause saves after flushing');
  context.Store.getSession = async () => ({ ...session, status: 'open', mode: 'points', point_set_name: 'Strada nord' });
  await app.resumeSession(session.id);
  check(!app.State.pointRecorder.tracing, 'resumed point survey starts with tracing stopped');
}

// Save/photo work blocks pause, and disk failures retain the live entry.
for (const guard of ['saveInProgress', 'photoProcessingCount']) {
  const { context, app, events, values, elements } = recordingHarness();
  app.State[guard] = 1;
  await app.onPause();
  check(!events.some(event => Array.isArray(event) && event[0] === 'saveSessionDraft'), `${guard}: pause is blocked`);
  app.State[guard] = 0;
  context.Store.saveSessionDraft = async () => { throw Error('disk full'); };
  await app.onPause();
  check(app.State.session?.id === 's1' && values.d === '42' && !app.State.closingSession,
        'failed pause retains the session, entry and retry controls');
  check(!elements.get('btn-save').disabled, 'failed pause restores the save control immediately');
  check(elements.get('toast').textContent.startsWith('state error:'), 'failed pause reports a storage error');
}

// A session completed in another tab cannot be resumed from an older list.
{
  const { context, elements } = makeHarness();
  const app = context.__ipsoAppTest;
  app.State.reference = referenceFixture();
  context.Store.getSession = async () => ({ ...session, status: 'exported' });
  await app.resumeSession(session.id);
  check(app.State.session === null && elements.get('toast').textContent.includes('session not open'),
        'continuation rechecks the current session status before recording');
}

if (failures.length) {
  console.error(failures.join('\n'));
  process.exit(1);
}
console.log(`${pass} app-shell tests passed`);
