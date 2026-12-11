// ipso — app shell and state machine.
//
// The state machine lives in this file, but the heavy lifting is delegated
// to the pure modules (csv, ipso, session) and the side-effectful modules
// (store, gps, numpad). This file is mostly UI wiring.
'use strict';

// APP_VERSION and APP_INSTANCE are defined in version.js (loaded first).


let prefillNumberGeneration = 0;
let preSessionGeneration = 0;
const OBSERVATION_CAMERA_INPUT_ID = 'in-observation-photos-camera';

const State = {
  mode: null,         // current IpsoModes entry
  reference: null,    // parsed reference.json
  parcelFeatures: null, // parsed parcel features for all regions
  mapOverlays: null,   // validated display geometry with its ETag
  mapOverlaysStale: false,
  bearerToken: '',    // non-public bearer from authenticated Abies bootstrap
  db: null,           // open IDBDatabase
  session: null,      // current session row (null until pre_session submits)
  speciesName: '',
  hMeasured: false,   // flips true once the user touches the h field
  inAutoFill: false,  // true while recomputeAutoH() is writing to h
  saveLockUntil: 0,   // ms timestamp; Salva is disabled while now < this
  saveInProgress: false,
  closingSession: false,
  restoringDraft: false,
  resumingSession: false,
  gps: null,          // GPS controller
  locator: null,      // parcel-locator instance (one per recording session)
  numpad: null,       // numpad controller
  autoNumberValue: null, // current number value filled by prefillNumber()
  inAutoNumberFill: false,
  lastGroup: '',      // most-recent tree group in the current session
  wakeLock: null,     // active WakeLockSentinel during recording (or null)
  currentScreen: null, // id of the visible screen
  lastFix: null,       // most recent fresh GPS fix, { lat, lon, acc, heading, t }
  pointRecorder: null,
  sampleAreaId: null,  // selected/inferred sample-area id in sample mode
  parcelName: null,    // selected/inferred parcel name in parcel-based modes
  map: null,           // lazy orientation map controller
  mapLayerPreferences: null,
  mapLayerSettings: null,
  mapReturnScreen: 'screen-rec',
  mapStandalone: false,
  mapGpsStandalone: false,
  mapPendingCenterOnFix: false,
  mapHistory: false,
  mapColorModes: new Map(), // chosen mode per operation for this app lifetime
  mapRecords: [],
  mapRecordGeneration: 0,
  mapPointSessionId: null,
  historyItem: null,
  historyDetail: null,
  historyLoadGeneration: 0,
  historyScrollTop: 0,
  historyTab: 'map',
  historySummary: null,
  historyMapNeedsFrame: false,
  pendingObservationPosition: null, // GPS position captured for current observation
  pendingCameraPhotoPosition: null, // GPS position captured before camera opens
  observationPhotos: [],
  photoProcessingCount: 0,
  pendingResumeDiscard: null,
  resumeDiscardModalWired: false,
  direction: null,
  heading: null,
  bootReady: false,    // true once controls are wired and may be refreshed
  appUpdateRegistration: null, // SW registration with a waiting update
  appReloadPending: false,
  dataTab: 'list',
  dataSessionId: null,
  dataTrees: [],
  dataSummary: null,
  editingMark: null,
};

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------

function wireAppUpdateButton() {
  const button = document.getElementById('btn-app-update');
  if (!button) return;
  button.textContent = S.APP_UPDATE;
  button.addEventListener('click', activatePendingAppUpdate);
}

function registerServiceWorker() {
  if (!('serviceWorker' in navigator)) return;

  let hadController = !!navigator.serviceWorker.controller;
  if (navigator.serviceWorker.addEventListener) {
    navigator.serviceWorker.addEventListener('controllerchange', () => {
      if (!hadController) {
        hadController = true;
        return;
      }
      State.appReloadPending = true;
      reloadAppOnLanding();
    });
  }

  navigator.serviceWorker.register('./sw.js', { updateViaCache: 'none' }).then(
    (registration) => {
      watchServiceWorkerUpdates(registration);
      requestServiceWorkerUpdate(registration);
      wireServiceWorkerUpdateChecks(registration);
    }
  ).catch(() => {
    // Quietly ignore; the app works without one (just no offline).
  });
}

function requestServiceWorkerUpdate(registration) {
  if (registration && registration.update) {
    registration.update().catch(() => {});
  }
}

function wireServiceWorkerUpdateChecks(registration) {
  window.addEventListener('focus', () => {
    requestServiceWorkerUpdate(registration);
  });
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') {
      requestServiceWorkerUpdate(registration);
    }
  });
}

function watchServiceWorkerUpdates(registration) {
  if (registration.waiting && navigator.serviceWorker.controller) {
    showAppUpdateButton(registration);
  }
  if (!registration.addEventListener) return;

  registration.addEventListener('updatefound', () => {
    const worker = registration.installing;
    if (!worker || !worker.addEventListener) return;
    worker.addEventListener('statechange', () => {
      if (worker.state === 'installed' && navigator.serviceWorker.controller) {
        showAppUpdateButton(registration);
      }
    });
  });
}

function showAppUpdateButton(registration) {
  State.appUpdateRegistration = registration;
  const button = document.getElementById('btn-app-update');
  if (!button) return;
  button.disabled = false;
  button.textContent = S.APP_UPDATE;
  button.classList.remove('hidden');
}

function hideAppUpdateButton() {
  State.appUpdateRegistration = null;
  const button = document.getElementById('btn-app-update');
  if (!button) return;
  button.disabled = false;
  button.textContent = S.APP_UPDATE;
  button.classList.add('hidden');
}

function activatePendingAppUpdate() {
  if (State.currentScreen !== 'screen-mode') return;
  const registration = State.appUpdateRegistration;
  const worker = registration && registration.waiting;
  if (!worker || !worker.postMessage) {
    hideAppUpdateButton();
    return;
  }
  const button = document.getElementById('btn-app-update');
  if (button) {
    button.disabled = true;
    button.textContent = S.APP_UPDATING;
  }
  worker.postMessage({ type: 'SKIP_WAITING' });
}

function reloadAppOnLanding() {
  if (State.appReloadPending && State.currentScreen === 'screen-mode') {
    State.appReloadPending = false;
    window.location.reload();
  }
}

async function boot() {
  document.body.classList.toggle('abies-instance-dev', APP_INSTANCE === 'dev');
  if (!window.AbiesGeoReady) throw new Error(S.ERROR_GEO_UNAVAILABLE);
  await window.AbiesGeoReady;

  setMode(IpsoModes.MARTELLATE);
  document.getElementById('footer-version').textContent = APP_VERSION;
  wireAppUpdateButton();
  document.getElementById('btn-mode-history').textContent = S.MODE_HISTORY;
  document.getElementById('btn-history-back').textContent = S.MODE_BACK;
  document.getElementById('lbl-operatore').textContent = S.PRE_OPERATOR;
  document.getElementById('lbl-data').textContent = S.PRE_DATA;
  document.getElementById('lbl-compresa').textContent = S.PRE_COMPRESA;
  document.getElementById('lbl-sample-survey').textContent = S.PRE_SURVEY;
  document.getElementById('lbl-catastrofata').textContent = S.PRE_CATASTROFATA;
  document.getElementById('btn-start').textContent = S.PRE_START;
  document.getElementById('btn-pre-mode').textContent = S.MODE_BACK;
  document.getElementById('lbl-specie').textContent = S.REC_SPECIE;
  document.getElementById('lbl-numero').textContent = S.REC_NUMBER;
  document.getElementById('lbl-particella-rec').textContent = S.PRE_PARTICELLA;
  document.getElementById('lbl-gruppo').textContent = S.REC_GRUPPO;
  document.getElementById('lbl-h-measured').textContent = S.REC_H_MEASURED;
  document.getElementById('lbl-preserved').textContent = S.REC_PRESERVED;
  document.getElementById('lbl-d').textContent = S.REC_D;
  document.getElementById('lbl-h').textContent = S.REC_H;
  document.getElementById('lbl-observation-text').textContent =
    S.REC_OBSERVATION_TEXT;
  document.getElementById('lbl-observation-categories').textContent =
    S.REC_OBSERVATION_CATEGORIES;
  document.getElementById('lbl-observation-photos').textContent =
    S.REC_OBSERVATION_PHOTOS;
  document.getElementById('lbl-observation-photos-gallery').textContent =
    S.REC_OBSERVATION_PHOTOS_GALLERY;
  document.getElementById('lbl-observation-photos-camera').textContent =
    S.REC_OBSERVATION_PHOTOS_CAMERA;
  document.getElementById('btn-save').textContent = S.REC_SAVE;
  document.getElementById('btn-rec-map').textContent = S.REC_MAP;
  document.getElementById('btn-view-data').textContent = S.REC_VIEW_DATA;
  document.getElementById('btn-end').textContent = S.REC_END;
  configureRecordingNavigation();

  document.getElementById('data-trees-h').textContent = S.DATA_TREES;
  document.getElementById('btn-data-back').textContent = S.MODE_BACK;
  document.getElementById('btn-map-back').textContent = S.MODE_BACK;
  document.getElementById('map').setAttribute('aria-label', S.MODE_MAP);
  document.getElementById('resume-title').textContent = S.RESUME_TITLE;
  document.getElementById('resume-body').textContent = S.RESUME_BODY;
  document.getElementById('end-title').textContent = S.END_TITLE;
  document.getElementById('end-cancel').textContent = S.CANCEL;
  document.getElementById('end-pause').textContent = S.END_PAUSE;
  document.getElementById('end-pause-name').textContent = S.END_PAUSE;
  document.getElementById('end-pause-hint').textContent = S.END_PAUSE_HINT;
  document.getElementById('end-confirm').textContent = S.END_CONFIRM;
  document.getElementById('done-title').textContent = S.DONE_TITLE;
  document.getElementById('btn-new-session').textContent = S.DONE_NEW;

  // Register service worker but never block the UI on it.
  registerServiceWorker();

  // Open durable local state before touching the network. This keeps saved
  // sessions and the last-good reference bundle reachable after a reload or
  // device restart in the forest.
  try {
    State.db = await Store.openDb();
  } catch (e) {
    showToast(S.TOAST_DB_OPEN_ERROR(e.message));
    return;
  }

  try {
    await restoreCachedBootResources();
  } catch (e) {
    // A corrupt/unreadable resource snapshot must not hide the session store.
    showToast(S.TOAST_BOOT_CACHE_ERROR(e.message));
  }

  let resumable;
  try {
    const listSessions = Store.listResumableSessions || Store.listRecoverableSessions;
    resumable = startupActionSessions(await listSessions(State.db));
  } catch (e) {
    showToast(S.TOAST_DB_OPEN_ERROR(e.message));
    return;
  }

  let tokenError = null;
  try {
    State.bearerToken = loadBearerToken();
  } catch (e) {
    tokenError = e;
  }

  // A cached bundle makes refresh non-blocking. A newly provisioned device has
  // no cache yet, so its first online reference download remains a prerequisite.
  if (State.bearerToken) {
    const refresh = refreshBootResources();
    if (!State.reference) await refresh;
    else refresh.catch((e) => showToast(S.TOAST_BOOT_CACHE_ERROR(e.message)));
    refreshMapOverlaySnapshot();
  } else if (State.reference) {
    showReferenceWarning(S.REFERENCE_OFFLINE_WARNING);
  }
  if (!State.reference && tokenError) {
    showToast(S.TOAST_REFERENCE_LOAD_ERROR(tokenError.message));
  }

  wireModeSelection();
  wireHistory();
  wirePreSession();
  wireRecording();
  wirePoints();
  wireMap();
  wireUpload();
  wireDone();
  State.bootReady = true;
  populateOperator();
  populateRegionOptions();

  // Re-acquire the screen wake lock when the page returns to the
  // foreground (the Wake Lock API auto-releases on visibility loss).
  setupWakeLockVisibility();

  // Open sessions are listed in their mode's setup screen. Pending uploads
  // still need a decision; without references, retain local export recovery.
  showModeScreen();
  const pending = State.reference
    ? resumable.filter(s => s.status === Store.STATUS_PENDING_UPLOAD)
    : resumable;
  if (pending.length) showResumeModal(pending);

  // Request persistent storage (R2). Doesn't require a user gesture.
  requestPersist();

  // Check whether GPS permission was previously denied; banner if so.
  // The actual prompt is triggered from the Inizia click handler.
  checkGpsPermission();
}

function loadBearerToken() {
  const hashSecret = secretFromHash();
  if (hashSecret) {
    storeBearerToken(hashSecret);
    storeInstallSecret(hashSecret);
    clearSecretHash();
    return hashSecret;
  }
  const stored = storedBearerToken();
  if (stored) return stored;
  const installed = installSecret();
  if (installed) {
    storeBearerToken(installed);
    return installed;
  }
  throw new Error(S.ERROR_TOKEN_MISSING);
}

function storedBearerToken() {
  try { return localStorage.getItem(IPSO_BEARER_STORAGE_KEY) || ''; }
  catch (_) { return ''; }
}

function storeBearerToken(token) {
  try { localStorage.setItem(IPSO_BEARER_STORAGE_KEY, token); } catch (_) {}
}

// iOS copies cookies, but not localStorage, when creating a Home Screen app.
// This cookie bridges installation; the recovered localStorage copy outlives it.
function storeInstallSecret(secret) {
  try {
    const base = new URL('./', window.location.href);
    document.cookie = IPSO_INSTALL_COOKIE + '=' + encodeURIComponent(secret)
      + '; Path=' + base.pathname + '; Max-Age=' + IPSO_INSTALL_COOKIE_MAX_AGE_S
      + '; SameSite=Strict' + (base.protocol === 'https:' ? '; Secure' : '');
  } catch (_) { /* Cookie restrictions must not break local enrollment. */ }
}

function installSecret() {
  try {
    const prefix = IPSO_INSTALL_COOKIE + '=';
    const entry = document.cookie.split(';').map(part => part.trim())
      .find(part => part.startsWith(prefix));
    return entry ? decodeURIComponent(entry.slice(prefix.length)) : '';
  } catch (_) { return ''; }
}

function secretFromHash() {
  const params = new URLSearchParams((window.location.hash || '').replace(/^#/, ''));
  return params.get(IPSO_SECRET_HASH_PARAM) || '';
}

function clearSecretHash() {
  if (!window.location.hash) return;
  const params = new URLSearchParams(window.location.hash.replace(/^#/, ''));
  if (!params.has(IPSO_SECRET_HASH_PARAM)) return;
  params.delete(IPSO_SECRET_HASH_PARAM);
  const nextHash = params.toString();
  const nextUrl = window.location.pathname + window.location.search +
    (nextHash ? '#' + nextHash : '');
  window.history.replaceState(null, '', nextUrl);
}

function bearerHeaders() {
  if (!State.bearerToken) throw new Error(S.ERROR_TOKEN_MISSING);
  return { Authorization: 'Bearer ' + State.bearerToken };
}

function isObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function validateReference(value) {
  const sampling = value && value[IPSO_REF_SAMPLING];
  const pai = value && value[IPSO_REF_PAI];
  if (!isObject(value) ||
      !Array.isArray(value[IPSO_REF_SPECIES]) ||
      !Array.isArray(value[IPSO_REF_PARCELS]) ||
      (value[FIELD_REGIONS] != null && (!Array.isArray(value[FIELD_REGIONS]) ||
        !value[FIELD_REGIONS].every(r => isObject(r) && Number.isSafeInteger(r.id) && r.id > 0 &&
          typeof r.name === 'string' && r.name.trim()))) ||
      !isObject(value[IPSO_REF_HYPSOMETRY]) ||
      !isObject(sampling) ||
      !Array.isArray(sampling[IPSO_REF_SURVEYS]) ||
      !Array.isArray(sampling[IPSO_REF_SAMPLE_AREAS]) ||
      !isObject(pai) ||
      !Array.isArray(pai[IPSO_REF_PRESERVED_TREES]) ||
      !Array.isArray(value[IPSO_REF_OBSERVATION_CATEGORIES]) ||
      (value[IPSO_REF_HISTORY] != null &&
        (!Array.isArray(value[IPSO_REF_HISTORY]) ||
         !value[IPSO_REF_HISTORY].every(validateHistoryItem))) ||
      (value[IPSO_REF_UPLOAD] != null && !isObject(value[IPSO_REF_UPLOAD]))) {
    throw new Error(S.ERROR_REFERENCE_INVALID);
  }
  const plan = value[IPSO_REF_HARVEST_PLAN];
  const classMode = value[FIELD_DIAMETER_CLASS_MODE];
  if ((value[IPSO_REF_SPECIES_NAMES] != null && (!Array.isArray(value[IPSO_REF_SPECIES_NAMES]) ||
        !value[IPSO_REF_SPECIES_NAMES].every(name => typeof name === 'string'))) ||
      (classMode != null && !['centered', 'shifted_up', 'shifted_down'].includes(classMode)) ||
      !value[IPSO_REF_SPECIES].every(row => row && (row[FIELD_VOLUME_COEFFICIENTS] == null ||
        (Array.isArray(row[FIELD_VOLUME_COEFFICIENTS]) && [2, 3].includes(row[FIELD_VOLUME_COEFFICIENTS].length) &&
          row[FIELD_VOLUME_COEFFICIENTS].every(Number.isFinite))))) {
    throw new Error(S.ERROR_REFERENCE_INVALID);
  }
  if (plan != null && (!isObject(plan) || !ipsoPositiveInt(plan.id) || typeof plan.name !== 'string' ||
      !Array.isArray(plan.items) || !plan.items.every(item => isObject(item) && ipsoPositiveInt(item.id) &&
        typeof item.label === 'string' && ipsoPositiveInt(item.region_id) && typeof item.region_name === 'string' &&
        (item.parcel_id == null || ipsoPositiveInt(item.parcel_id)) && typeof item.parcel_name === 'string' &&
        typeof item.damaged === 'boolean' &&
        (item[IPSO_REF_OPERATOR_MAX_NUMBERS] == null ||
          (isObject(item[IPSO_REF_OPERATOR_MAX_NUMBERS]) &&
           Object.values(item[IPSO_REF_OPERATOR_MAX_NUMBERS]).every(n => Number.isSafeInteger(n) && n > 0)))))) {
    throw new Error(S.ERROR_REFERENCE_INVALID);
  }
  return value;
}

function validateHistoryItem(item) {
  return isObject(item) &&
    (item[FIELD_KIND] === IPSO_HISTORY_MARK ||
     item[FIELD_KIND] === IPSO_HISTORY_SURVEY) &&
    Number.isInteger(item[FIELD_ID]) && item[FIELD_ID] > 0 &&
    Number.isInteger(item[FIELD_YEAR]) && item[FIELD_YEAR] >= 0 &&
    Number.isInteger(item[FIELD_TREE_COUNT]) && item[FIELD_TREE_COUNT] >= 0 &&
    typeof item[FIELD_LABEL] === 'string' && !!item[FIELD_LABEL].trim() &&
    typeof item[FIELD_DETAIL_URL] === 'string' &&
    item[FIELD_DETAIL_URL] === '/api/ipso/history/' +
      item[FIELD_KIND] + '/' + item[FIELD_ID] + '/';
}

function validateHistoryDetail(value, item) {
  const validTree = (tree) => {
    if (!isObject(tree) ||
        !Number.isInteger(tree[FIELD_SPECIES_ID]) || tree[FIELD_SPECIES_ID] <= 0 ||
        typeof tree[FIELD_SPECIES] !== 'string' || !tree[FIELD_SPECIES].trim() ||
        !Number.isInteger(tree[FIELD_D_CM]) || tree[FIELD_D_CM] <= 0) return false;
    if (tree[FIELD_GROUP] != null && (typeof tree[FIELD_GROUP] !== 'string' || !/^[A-Z]?$/.test(tree[FIELD_GROUP]))) return false;
    if ((tree[FIELD_VOLUME_M3] != null && (!Number.isFinite(tree[FIELD_VOLUME_M3]) || tree[FIELD_VOLUME_M3] < 0)) ||
        (tree[FIELD_NUMBER] != null && !Number.isInteger(tree[FIELD_NUMBER])) ||
        (tree[FIELD_PARCEL] != null && typeof tree[FIELD_PARCEL] !== 'string')) return false;
    const height = tree[FIELD_H_M];
    if (height != null &&
        (typeof height !== 'string' || height !== height.trim() ||
         !Number.isFinite(Number(height)) || Number(height) <= 0)) return false;
    if (tree[FIELD_LAT] == null || tree[FIELD_LON] == null) {
      return tree[FIELD_LAT] == null && tree[FIELD_LON] == null;
    }
    return Number.isFinite(tree[FIELD_LAT]) &&
      tree[FIELD_LAT] >= -90 && tree[FIELD_LAT] <= 90 &&
      Number.isFinite(tree[FIELD_LON]) &&
      tree[FIELD_LON] >= -180 && tree[FIELD_LON] <= 180;
  };
  if (!validateHistoryItem(value) ||
      (value[FIELD_DIAMETER_CLASS_MODE] != null &&
        !['centered', 'shifted_up', 'shifted_down'].includes(value[FIELD_DIAMETER_CLASS_MODE])) ||
      value[FIELD_KIND] !== item[FIELD_KIND] ||
      value[FIELD_ID] !== item[FIELD_ID] ||
      !Number.isInteger(value[FIELD_MAPPED_TREE_COUNT]) ||
      !Array.isArray(value[FIELD_TREES]) ||
      value[FIELD_TREES].length !== value[FIELD_TREE_COUNT] ||
      !value[FIELD_TREES].every(validTree) ||
      value[FIELD_TREES].filter((tree) => tree[FIELD_LAT] != null).length !==
        value[FIELD_MAPPED_TREE_COUNT]) {
    throw new Error(S.HISTORY_INVALID);
  }
  return value;
}

function validateParcelFeatures(value) {
  if (!Array.isArray(value) || !value.every(isObject)) {
    throw new Error(S.ERROR_GEOJSON_INVALID);
  }
  return value;
}

function validateMapOverlays(data) {
  const validPosition = (p) => Array.isArray(p) && p.length >= 2 &&
    Number.isFinite(p[0]) && Math.abs(p[0]) <= 180 &&
    Number.isFinite(p[1]) && Math.abs(p[1]) <= 90;
  const validLine = (line) => Array.isArray(line) && line.length >= 2 && line.every(validPosition);
  const validPart = (part) => isObject(part) && (
    (part.type === 'Point' && validPosition(part.coordinates)) ||
    (part.type === 'LineString' && validLine(part.coordinates)) ||
    (part.type === 'Polygon' && Array.isArray(part.coordinates) && part.coordinates.length > 0 &&
      part.coordinates.every(ring => Array.isArray(ring) && ring.length >= 4 && ring.every(validPosition)))
  );
  const validIds = (feature) => feature?.type === 'Feature' &&
    ipsoPositiveInt(feature.id) && ipsoPositiveInt(feature.properties?.region_id) &&
    typeof feature.properties.name === 'string';
  const validCollection = (collection, check) => collection?.type === 'FeatureCollection' &&
    Array.isArray(collection.features) && collection.features.every(f => validIds(f) && check(f));

  if (!validCollection(data?.roads, (f) => f.geometry?.type === 'LineString' &&
      validPart(f.geometry) && ipsoPositiveInt(f.properties.road_type_id) &&
      typeof f.properties.road_type === 'string' && Number.isInteger(f.properties.sort_order)) ||
      !validCollection(data?.drawings, (f) => f.geometry?.type === 'GeometryCollection' &&
        Array.isArray(f.geometry.geometries) && f.geometry.geometries.every(validPart))) {
    throw new Error(S.ERROR_GEOJSON_INVALID);
  }
  return data;
}

async function restoreCachedBootResources() {
  const cached = await Store.getCachedBootResources(State.db);
  const errors = [];
  if (cached.reference !== null) {
    try {
      State.reference = validateReference(cached.reference);
    } catch (e) {
      errors.push(e.message);
    }
  }
  if (cached.terreni !== null) {
    try {
      State.parcelFeatures = validateParcelFeatures(cached.terreni);
    } catch (e) {
      errors.push(e.message);
    }
  }
  if (cached.mapOverlays) {
    try {
      State.mapOverlays = {...cached.mapOverlays, data: validateMapOverlays(cached.mapOverlays.data)};
    } catch (e) {
      State.mapOverlaysStale = true;
    }
  }
  if (errors.length) throw new Error(errors.join('; '));
}

async function refreshBootResources() {
  const [referenceResult, parcelFeaturesResult] = await Promise.all([
    fetchReference().then((value) => ({ value }), (error) => ({ error })),
    fetchParcelFeatures().then((value) => ({ value }), (error) => ({ error })),
  ]);

  if (referenceResult.value) {
    await persistBootResource(Store.cacheReference, referenceResult.value);
    if (!State.session) {
      State.reference = referenceResult.value;
      refreshReferenceControls();
    }
  }
  if (parcelFeaturesResult.value) {
    await persistBootResource(Store.cacheTerreni, parcelFeaturesResult.value);
    if (!State.session) {
      State.parcelFeatures = parcelFeaturesResult.value;
      refreshMapParcels();
    }
  }

  if (referenceResult.error || parcelFeaturesResult.error) {
    if (State.reference) showReferenceWarning(S.REFERENCE_OFFLINE_WARNING);
    if (referenceResult.error && !State.reference) {
      showToast(S.TOAST_REFERENCE_LOAD_ERROR(referenceResult.error.message));
    }
    if (parcelFeaturesResult.error && !State.parcelFeatures) {
      showToast(S.TOAST_TERRENI_LOAD_ERROR(parcelFeaturesResult.error.message));
    }
  } else {
    hideReferenceWarning();
  }
  return {
    reference: !referenceResult.error,
    terreni: !parcelFeaturesResult.error,
  };
}

async function persistBootResource(writer, value) {
  try {
    await writer(State.db, value);
  } catch (e) {
    showToast(S.TOAST_BOOT_CACHE_ERROR(e.message));
  }
}

function refreshReferenceControls() {
  if (!State.bootReady) return;
  populateRegionOptions();
  populateSampleSurveyOptions();
  populateHarvestItemOptions();
}

async function fetchReference() {
  const r = await fetch('reference.json', {
    cache: 'reload',
    headers: bearerHeaders(),
  });
  if (!r.ok) throw new Error(S.ERROR_HTTP_STATUS(r.status));
  return validateReference(await r.json());
}

async function fetchParcelFeatures() {
  const r = await fetch('map.geojson', {
    cache: 'reload',
    headers: bearerHeaders(),
  });
  if (!r.ok) throw new Error(S.ERROR_HTTP_STATUS(r.status));
  const gj = await r.json();
  if (!gj || !Array.isArray(gj.features)) throw new Error(S.ERROR_GEOJSON_INVALID);
  return validateParcelFeatures(gj.features);
}

async function fetchMapOverlays() {
  const cached = State.mapOverlays;
  const headers = bearerHeaders();
  if (cached?.etag) headers['If-None-Match'] = cached.etag;
  const response = await fetch('map-overlays.json', {cache: 'no-store', headers});
  if (response.status === 304 && cached) return cached;
  if (!response.ok) throw new Error(S.ERROR_HTTP_STATUS(response.status));
  return {data: validateMapOverlays(await response.json()), etag: response.headers.get('ETag')};
}

async function refreshMapOverlaySnapshot() {
  let changed = false;
  try {
    const value = await fetchMapOverlays();
    State.mapOverlaysStale = false;
    if (value !== State.mapOverlays) {
      State.mapOverlays = value;
      changed = true;
      await persistBootResource(Store.cacheMapOverlays, value);
    }
  } catch (_) {
    State.mapOverlaysStale = true;
  }
  if (changed && State.currentScreen === 'screen-map') renderMapOverlays();
  if (State.currentScreen === 'screen-map-layers') {
    if (changed) State.mapLayerSettings.refresh(...mapLayerSettingsContext());
    else State.mapLayerSettings.setStatus(mapOverlayStatus());
  }
}

async function requestPersist() {
  if (!navigator.storage || !navigator.storage.persist) return;
  try {
    const granted = await navigator.storage.persist();
    if (!granted) showBanner(S.STORAGE_WARNING);
    else document.getElementById('banner-storage').classList.add('hidden');
  } catch (_) {
    showBanner(S.STORAGE_WARNING);
  }
}

// Check geolocation permission state at boot; surface a banner if it
// was previously denied. The actual prompt is fired from the pre-session
// submit handler (see promptGps()) so the operator deals with it during
// setup rather than mid-mark.
async function checkGpsPermission() {
  if (!navigator.geolocation) return;
  if (!navigator.permissions || !navigator.permissions.query) return;
  try {
    const status = await navigator.permissions.query({ name: 'geolocation' });
    if (status.state === 'denied') showBanner(S.GPS_PERMISSION_BANNER);
  } catch (_) { /* unsupported -> no banner */ }
}

// Fires a one-shot geolocation request from the pre-session submit
// handler. Two effects, depending on the permission state:
//  - 'granted': retrieves a fix, warming the GPS chip so the real watcher
//    in the recording screen lands its first fix faster;
//  - 'prompt':  surfaces the OS permission dialog;
//  - 'denied':  immediately errors and surfaces the banner.
function promptGps() {
  if (!navigator.geolocation) return;
  navigator.geolocation.getCurrentPosition(
    () => {},
    (err) => {
      if (err && err.code === err.PERMISSION_DENIED) {
        showBanner(S.GPS_PERMISSION_BANNER);
      }
    },
    { enableHighAccuracy: true, timeout: 10000, maximumAge: 60000 }
  );
}

// ---------------------------------------------------------------------------
// Pre-session
// ---------------------------------------------------------------------------

function populateOperator() {
  const stored = localStorage.getItem(IPSO_OPERATOR_STORAGE_KEY) || '';
  document.getElementById('in-operatore').value = stored;
  const today = new Date();
  document.getElementById('in-data').value = formatYMD(today);
}

function formatYMD(d) {
  return d.getFullYear() + '-' +
    String(d.getMonth() + 1).padStart(2, '0') + '-' +
    String(d.getDate()).padStart(2, '0');
}

function sessionRegions() {
  if (currentMode().id === IpsoModes.POINTS && Array.isArray(State.reference?.[FIELD_REGIONS])) {
    return State.reference[FIELD_REGIONS];
  }
  // Older offline references and parcel-based modes derive their regions from parcels.
  return (State.reference?.[IPSO_REF_PARCELS] || []).map(p => ({id: p[FIELD_REGION_ID], name: p.compresa}));
}

function populateRegionOptions() {
  const sel = document.getElementById('in-compresa');
  const keep = sel.value;
  sel.replaceChildren();
  if (!State.reference || !Array.isArray(State.reference[IPSO_REF_PARCELS])) {
    appendOption(sel, '', S.PRE_PICK_COMPRESA, true);
    return;
  }
  const regionNames = [...new Set(sessionRegions().map(region => region.name))].sort();
  appendOption(sel, '', S.PRE_PICK_COMPRESA, true);
  for (const c of regionNames) appendOption(sel, c, c);
  if (keep && Array.from(sel.options).some((opt) => opt.value === keep)) {
    sel.value = keep;
  }
}

function appendOption(sel, value, label, selected) {
  const o = document.createElement('option');
  o.value = value;
  o.textContent = label;
  if (selected) o.selected = true;
  sel.appendChild(o);
}

function isSamplesMode() {
  const mode = State.session ? State.session.mode : currentMode().id;
  return mode === IpsoModes.SAMPLES;
}


function isFreeSurveyMode() {
  const mode = State.session ? State.session.mode : currentMode().id;
  return mode === IpsoModes.FREE_SURVEY;
}

function isObservationMode() {
  const mode = State.session ? State.session.mode : currentMode().id;
  return mode === IpsoModes.OBSERVATIONS;
}

function isPreservedEntry() {
  const checkbox = document.getElementById('in-preserved');
  return isFreeSurveyMode() && !!checkbox && checkbox.checked;
}

function usesParcelScopedNumberDefaults() {
  return isPreservedEntry();
}

function selectedSampleSurveyId() {
  const raw = document.getElementById('in-sample-survey').value;
  const id = parseInt(raw, 10);
  return Number.isInteger(id) ? id : null;
}

function sampleSurveyIdFromWorkPackage(workPackageId) {
  const raw = String(workPackageId || '');
  if (!raw.startsWith(IPSO_WORK_PACKAGE_SAMPLING_SURVEY_PREFIX)) return null;
  const id = parseInt(raw.slice(IPSO_WORK_PACKAGE_SAMPLING_SURVEY_PREFIX.length), 10);
  return Number.isInteger(id) ? id : null;
}

function currentSampleSurveyId() {
  if (State.session) return sampleSurveyIdFromWorkPackage(State.session.work_package_id);
  return selectedSampleSurveyId();
}

function samplingRows(kind) {
  return State.reference && State.reference[IPSO_REF_SAMPLING] &&
    Array.isArray(State.reference[IPSO_REF_SAMPLING][kind])
    ? State.reference[IPSO_REF_SAMPLING][kind]
    : [];
}

function sampleAreasForSurvey(surveyId, regionName) {
  const survey = samplingRows(IPSO_REF_SURVEYS).find((s) =>
    s && s[FIELD_SURVEY_ID] === surveyId
  );
  if (!survey) return [];
  const maxNumbers = survey[IPSO_REF_SAMPLE_AREA_MAX_NUMBERS] || {};
  return samplingRows(IPSO_REF_SAMPLE_AREAS)
    .filter((area) =>
      area && area[FIELD_SAMPLE_GRID_ID] === survey[FIELD_SAMPLE_GRID_ID] &&
      (!regionName || area.compresa === regionName)
    )
    .map((area) => {
      const maxNumber = maxNumbers[String(area[FIELD_SAMPLE_AREA_ID])];
      return Object.assign({}, area, {
        [FIELD_MAX_TREE_NUMBER]: Number.isInteger(maxNumber) ? maxNumber : null,
      });
    });
}

function sampleSurveys() {
  return samplingRows(IPSO_REF_SURVEYS).filter((survey) => survey);
}

function populateSampleSurveyOptions() {
  const sel = document.getElementById('in-sample-survey');
  if (!sel) return;
  const keep = sel.value;
  sel.replaceChildren();
  appendOption(sel, '', S.PRE_PICK_SURVEY, true);
  for (const survey of sampleSurveys()) {
    appendOption(sel, '' + survey[FIELD_SURVEY_ID], sampleSurveyLabel(survey));
  }
  if (keep && Array.from(sel.options).some((opt) => opt.value === keep)) {
    sel.value = keep;
  }
}

function sampleSurveyLabel(survey) {
  return [survey.name, survey.sample_grid_name].filter((v) => v).join(' - ');
}

function selectedHarvestItem() {
  const id = Number(document.getElementById('in-harvest-item').value);
  return State.reference?.[IPSO_REF_HARVEST_PLAN]?.items.find(item => item.id === id) || null;
}

function populateHarvestItemOptions() {
  const marks = currentMode().id === IpsoModes.MARTELLATE;
  const select = document.getElementById('in-harvest-item');
  const keep = select.value;
  select.replaceChildren();
  appendOption(select, '', S.PRE_PICK_HARVEST_ITEM, true);
  document.getElementById('lbl-harvest-item').textContent = S.PRE_HARVEST_ITEM;
  const plan = State.reference?.[IPSO_REF_HARVEST_PLAN];
  for (const item of plan?.items || []) appendOption(select, String(item.id), item.label);
  if (plan?.items.some(item => String(item.id) === keep)) select.value = keep;
  document.getElementById('pre-harvest-plan').textContent = plan ? S.PRE_ACTIVE_HARVEST_PLAN(plan.name) : '';
  const status = document.getElementById('pre-harvest-status');
  status.textContent = State.reference && !(IPSO_REF_HARVEST_PLAN in State.reference)
    ? S.PRE_HARVEST_REFERENCE_REQUIRED : !plan ? S.PRE_NO_ACTIVE_HARVEST_PLAN :
      !plan.items.length ? S.PRE_NO_HARVEST_ITEMS : '';
  status.hidden = !status.textContent;
  document.getElementById('btn-start').disabled = marks && !plan?.items.length;
}

function sampleAreasForCurrentSurvey() {
  if (!State.session) return [];
  return sampleAreasForSurvey(currentSampleSurveyId(), State.session.compresa);
}

function sampleAreaById(id) {
  return sampleAreasForCurrentSurvey().find((area) =>
    area && area[FIELD_SAMPLE_AREA_ID] === id
  ) || null;
}

function sampleAreaLabel(area) {
  if (!area) return '';
  return [area.particella, area.number]
    .filter((v) => v !== null && v !== undefined && v !== '')
    .join('/');
}

function currentAutoSampleArea() {
  if (!State.lastFix) return null;
  let best = null;
  let bestDistance = Infinity;
  for (const area of sampleAreasForCurrentSurvey()) {
    if (!area || area.lat == null || area.lon == null) continue;
    const distance = upload.distanceMeters(
      State.lastFix.lat, State.lastFix.lon, area.lat, area.lon
    );
    const radius = Number.isFinite(area[FIELD_R_M]) ? area[FIELD_R_M] : upload.DEFAULT_SAMPLE_RADIUS_M;
    if (distance <= radius && distance < bestDistance) {
      best = area;
      bestDistance = distance;
    }
  }
  return best;
}

function currentSampleArea() {
  if (!isSamplesMode() || !State.override) return null;
  if (State.override.getMode() === 'manual') {
    const id = parseInt(State.override.getManual(), 10);
    return Number.isInteger(id) ? sampleAreaById(id) : null;
  }
  return currentAutoSampleArea();
}

function currentMode() {
  return State.mode || IpsoModes.defaultMode();
}

function activeMode() {
  return State.session ? IpsoModes.get(State.session.mode) : currentMode();
}

function setMode(modeId) {
  State.mode = IpsoModes.get(modeId);
  const title = document.getElementById('pre-title');
  if (title) title.textContent = modeString('preTitleKey', S.PRE_NEW_SESSION);
  applyModeUi();
}

function applyModeUi() {
  const damagedInput = document.getElementById('in-catastrofata');
  const damagedField = damagedInput ? damagedInput.closest('label') : null;
  const surveyField = document.getElementById('field-sample-survey');
  const surveySelect = document.getElementById('in-sample-survey');
  const freeOptions = document.getElementById('field-free-survey-options');
  const observationOptions = document.getElementById('field-observation-options');
  const points = currentMode().id === IpsoModes.POINTS;
  const pointField = document.getElementById('field-point-name');
  pointField.hidden = !points;
  document.getElementById('in-point-name').required = points;
  const marks = currentMode().id === IpsoModes.MARTELLATE;
  const samples = currentMode().id === IpsoModes.SAMPLES;
  const freeSurvey = currentMode().id === IpsoModes.FREE_SURVEY;
  const observations = currentMode().id === IpsoModes.OBSERVATIONS;
  if (damagedField) damagedField.hidden = true;
  document.getElementById('field-compresa').hidden = marks;
  document.getElementById('in-compresa').required = !marks;
  document.getElementById('field-harvest-item').hidden = !marks;
  document.getElementById('in-harvest-item').required = marks;
  populateHarvestItemOptions();
  if (damagedInput && !marks) damagedInput.checked = false;
  if (surveyField) surveyField.hidden = !samples;
  if (surveySelect && !samples) surveySelect.value = '';
  if (freeOptions) freeOptions.hidden = !freeSurvey;
  if (observationOptions) observationOptions.hidden = !observations;
  if (samples) populateSampleSurveyOptions();
}

function modeString(field, fallback) {
  return modeStringFor(currentMode(), field, fallback);
}

function modeStringFor(mode, field, fallback) {
  const key = mode && mode[field];
  if (!key || !Object.prototype.hasOwnProperty.call(S, key)) return fallback;
  return S[key];
}


function isPointSession(sess = State.session) {
  return !!sess && sess.mode === IpsoModes.POINTS;
}

function isObservationSession(sess) {
  return !!sess && sess.mode === IpsoModes.OBSERVATIONS;
}

function countLabel(sess, n) {
  if (isPointSession(sess)) return S.POINT_FIX_COUNT(n);
  if (isObservationSession(sess)) {
    return `${n} osservazion${n === 1 ? 'e' : 'i'}`;
  }
  return `${n} alber${n === 1 ? 'o' : 'i'}`;
}

function endBody(sess, n) {
  if (isPointSession(sess)) return S.END_POINTS(n);
  return isObservationSession(sess) ? S.END_BODY_OBSERVATIONS(n) : S.END_BODY(n);
}

function doneBody(sess, n) {
  if (isPointSession(sess)) return S.POINT_DONE;
  return isObservationSession(sess) ? S.DONE_BODY_OBSERVATIONS(n) : S.DONE_BODY(n);
}

function uploadDoneBody(sess, n) {
  if (isPointSession(sess)) return S.POINT_UPLOADED;
  return isObservationSession(sess)
    ? S.UPLOAD_DONE_BODY_OBSERVATIONS(n)
    : S.UPLOAD_DONE_BODY(n);
}

function showModeScreen() {
  preSessionGeneration += 1;
  State.historyLoadGeneration += 1;
  State.session = null;
  State.historyItem = null;
  State.historyDetail = null;
  State.lastGroup = '';
  State.locator = null;
  State.override = null;
  State.sampleAreaId = null;
  State.parcelName = null;
  State.observationPhotos = [];
  setMode(IpsoModes.MARTELLATE);
  showScreen('screen-mode');
}

async function enterPreSession(modeId) {
  const mode = IpsoModes.get(modeId);
  if (!mode.enabled) return;
  if (!State.reference) {
    showToast(S.TOAST_REFERENCE_REQUIRED);
    return;
  }
  setMode(mode.id);
  document.getElementById('in-point-name').value = '';
  document.getElementById('in-sample-survey').value = '';
  populateSampleSurveyOptions();
  populateRegionOptions();
  const generation = ++preSessionGeneration;
  document.getElementById('pre-continue').hidden = true;
  showScreen('screen-pre');
  try {
    const sessions = await Store.listResumableSessions(State.db);
    if (generation !== preSessionGeneration || State.currentScreen !== 'screen-pre') return;
    renderContinuationSessions(sessions, mode.id);
  } catch (e) {
    showToast(S.TOAST_STATE_SAVE_ERROR(e.message));
  }
}

function renderContinuationSessions(sessions, modeId) {
  const treeSurvey = id => id === IpsoModes.SAMPLES || id === IpsoModes.FREE_SURVEY;
  const rows = sessions.filter(s => s.status === Store.STATUS_OPEN &&
    (treeSurvey(modeId) ? treeSurvey(s.mode) : (s.mode || IpsoModes.MARTELLATE) === modeId));
  rows.sort((a, b) => String(b.data).localeCompare(String(a.data)) ||
    String(b.started_at || '').localeCompare(String(a.started_at || '')) ||
    a.id.localeCompare(b.id));
  document.getElementById('pre-continue-title').textContent =
    modeId === IpsoModes.OBSERVATIONS ? S.PRE_CONTINUE_OBSERVATIONS :
      modeId === IpsoModes.MARTELLATE ? S.PRE_CONTINUE_MARKS : S.PRE_CONTINUE_SURVEYS;
  const list = document.getElementById('pre-continue-list');
  list.replaceChildren();
  for (const sess of rows) {
    const surveyId = sess[FIELD_SURVEY_ID] ?? sampleSurveyIdFromWorkPackage(sess.work_package_id);
    const name = sess.point_set_name || sess.survey_name || sess.harvest_item?.label ||
      sampleSurveys().find(row => row[FIELD_SURVEY_ID] === surveyId)?.name || '';
    const label = [formatItalianDate(sess.data), sess.compresa, name].filter(Boolean).join(' · ');
    const button = mkBtn(label, 'btn-secondary history-item', async () => {
      button.disabled = true;
      try { await resumeSession(sess.id); }
      finally { button.disabled = false; }
    });
    list.appendChild(button);
  }
  document.getElementById('pre-continue').hidden = rows.length === 0;
}

async function resumeSession(id) {
  if (State.resumingSession) return;
  if (!State.reference) {
    showToast(S.TOAST_REFERENCE_REQUIRED);
    return;
  }
  const generation = ++preSessionGeneration;
  State.resumingSession = true;
  try {
    const sess = await Store.getSession(State.db, id);
    if (!sess || sess.status !== Store.STATUS_OPEN) throw new Error(S.STORE_ERROR_SESSION_NOT_OPEN);
    const last = await Store.lastTree(State.db, id);
    if (generation !== preSessionGeneration) return;
    State.session = sess;
    setMode(sess.mode);
    State.lastGroup = last?.gruppo || '';
    hideModal('modal-resume');
    enterRecording(sess.recording_draft);
  } catch (e) {
    showToast(S.TOAST_STATE_SAVE_ERROR(e.message));
  } finally {
    State.resumingSession = false;
  }
}

function wireModeSelection() {
  for (const mode of IpsoModes.all()) {
    const button = document.getElementById(mode.buttonId);
    if (!button) continue;
    button.textContent = modeStringFor(mode, 'labelKey', mode.id);
    button.disabled = !mode.enabled;
    button.addEventListener('click', () => {
      if (!mode.enabled) return;
      if (mode.mapOnly) enterMapScreen('screen-mode', { standalone: true });
      else return enterPreSession(mode.id);
    });
  }
}

function wireHistory() {
  document.getElementById('btn-mode-history').addEventListener('click', showHistoryScreen);
  document.getElementById('btn-history-back').addEventListener('click', showModeScreen);
  const search = document.getElementById('history-search');
  search.placeholder = S.HISTORY_SEARCH;
  search.setAttribute('aria-label', S.HISTORY_SEARCH);
  search.addEventListener('input', filterHistory);
  for (const [tab, text] of [['list', S.DATA_LIST_TAB], ['map', S.MODE_MAP], ['summary', S.DATA_SUMMARY_TAB], ['groups', S.DATA_GROUPS]]) {
    const button = document.getElementById('history-tab-' + tab);
    button.textContent = text;
    button.addEventListener('click', () => showHistoryTab(tab));
    button.addEventListener('keydown', event => {
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
      event.preventDefault();
      const tabs = ['list', 'map', 'summary', ...(State.historyDetail?.kind === IPSO_HISTORY_MARK ? ['groups'] : [])];
      const index = event.key === 'Home' ? 0 : event.key === 'End' ? tabs.length - 1 :
        (tabs.indexOf(tab) + (event.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length;
      document.getElementById('history-tab-' + tabs[index]).focus();
      showHistoryTab(tabs[index]);
    });
  }
}

function historySearchKey(text) {
  return text.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase();
}

function filterHistory() {
  const words = historySearchKey(document.getElementById('history-search').value).trim().split(/\s+/);
  const list = document.getElementById('history-list');
  let hasResult = false;
  for (const button of list.children) {
    button.hidden = !words.every(word => button.dataset.historySearch.includes(word));
    hasResult ||= !button.hidden;
  }
  const empty = document.getElementById('history-empty');
  empty.hidden = hasResult;
  empty.textContent = list.children.length ? S.HISTORY_NO_MATCH : S.HISTORY_EMPTY;
  list.hidden = !hasResult;
}

function showHistoryScreen() {
  State.session = null;
  State.historyItem = null;
  State.historyDetail = null;
  const list = document.getElementById('history-list');
  document.getElementById('history-search').value = '';
  list.replaceChildren();
  const rows = State.reference && Array.isArray(State.reference[IPSO_REF_HISTORY])
    ? State.reference[IPSO_REF_HISTORY] : [];
  for (const item of rows) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'btn-secondary history-item';
    button.textContent = item[FIELD_LABEL];
    button.dataset.historySearch = historySearchKey(item[FIELD_LABEL] + ' ' + item[FIELD_YEAR]);
    button.addEventListener('click', () => openHistoryItem(item, button));
    list.appendChild(button);
  }
  filterHistory();
  showScreen('screen-history');
  list.scrollTop = 0;
}

async function openHistoryItem(item, button) {
  const generation = ++State.historyLoadGeneration;
  const oldText = button.textContent;
  button.disabled = true;
  button.textContent = S.HISTORY_LOADING;
  try {
    const detail = await loadHistoryDetail(item);
    if (generation !== State.historyLoadGeneration) return;
    State.historyItem = item;
    State.historyDetail = detail;
    State.historyTab = 'map';
    renderHistoryTreesTable(detail[FIELD_TREES]);
    State.historyScrollTop = document.getElementById('history-list').scrollTop;
    await enterMapScreen('screen-history', { history: true });
  } catch (e) {
    const message = navigator.onLine === false ? S.HISTORY_NETWORK_REQUIRED : e.message;
    showToast(S.TOAST_HISTORY_LOAD_ERROR(message));
  } finally {
    button.disabled = false;
    button.textContent = oldText;
  }
}

async function loadHistoryDetail(item) {
  let cached = null;
  try {
    cached = await Store.getCachedHistoryDetail(
      State.db, item[FIELD_KIND], item[FIELD_ID], HISTORY_CACHE_TTL_MS
    );
    if (cached) {
      cached = validateHistoryDetail(cached, item);
      if (item.kind !== IPSO_HISTORY_MARK || cached.trees.every(tree => typeof tree.group === 'string')) return cached;
    }
  } catch (_) {
    // A missing/corrupt cache row should not prevent an online refresh.
    cached = null;
  }
  try {
    const response = await fetch(item[FIELD_DETAIL_URL], {
      cache: 'no-store',
      headers: bearerHeaders(),
    });
    if (!response.ok) throw new Error(S.ERROR_HTTP_STATUS(response.status));
    const detail = validateHistoryDetail(await response.json(), item);
    try {
      await Store.cacheHistoryDetail(
        State.db, item[FIELD_KIND], item[FIELD_ID], detail
      );
    } catch (e) {
      showToast(S.TOAST_BOOT_CACHE_ERROR(e.message));
    }
    return detail;
  } catch (error) {
    if (cached) return cached;
    throw error;
  }
}

function renderHistoryTreesTable(trees) {
  const table = document.getElementById('history-trees-table');
  const mark = State.historyDetail?.kind === IPSO_HISTORY_MARK;
  const speciesColor = mark ? IpsoPalette.markColorer(trees, State.reference, 'species') : null;
  const header = document.createElement('thead');
  const row = document.createElement('tr');
  for (const [column, label] of [S.DATA_COL_NUMBER, ...(mark ? [S.DATA_COL_GRUPPO] : []), S.DATA_COL_SPECIE, S.DATA_COL_PARTICELLA,
    S.REC_D, S.REC_H, S.HISTORY_COL_VOLUME].entries()) {
    const cell = document.createElement('th');
    if (column === 0 || column >= (mark ? 4 : 3)) cell.className = 'num';
    cell.textContent = label;
    row.appendChild(cell);
  }
  header.appendChild(row);
  const body = document.createElement('tbody');
  for (const tree of trees) {
    const row = document.createElement('tr');
    for (const [column, value] of [tree[FIELD_NUMBER], ...(mark ? [tree[FIELD_GROUP]] : []), tree[FIELD_SPECIES], tree[FIELD_PARCEL], tree[FIELD_D_CM],
      tree[FIELD_H_M] == null ? null : IpsoFormat.fmtDecimal2(tree[FIELD_H_M]),
      tree[FIELD_VOLUME_M3] == null ? null : IpsoFormat.fmtDecimal2(tree[FIELD_VOLUME_M3])].entries()) {
      const cell = document.createElement('td');
      if (column === 0 || column >= (mark ? 4 : 3)) cell.className = 'num';
      cell.textContent = value == null ? S.DATA_MISSING : String(value);
      if (mark && column === 1 && typeof tree.group === 'string') {
        setColorLabel(cell, tree.group || S.DATA_MISSING, IpsoPalette.groupColor(tree.group));
        cell.title = tree.group || S.GROUP_UNASSIGNED;
      }
      if (mark && column === 2) setColorLabel(cell, cell.textContent, speciesColor(tree));
      row.appendChild(cell);
    }
    body.appendChild(row);
  }
  table.replaceChildren(header, body);
}

function destroyHistorySummary() {
  State.historySummary?.destroy();
  State.historySummary = null;
}

function showHistoryTab(tab) {
  const history = State.mapHistory && !!State.historyDetail;
  const groups = history && State.historyDetail.kind === IPSO_HISTORY_MARK;
  if (tab === 'groups' && !groups) tab = 'map';
  const map = !history || tab === 'map';
  State.historyTab = history ? tab : 'map';
  document.getElementById('screen-map').classList.toggle('history-detail', history);
  document.getElementById('history-detail-tabs').hidden = !history;
  document.getElementById('map-gps').hidden = !map;
  document.getElementById('btn-map-layers').hidden = !map;
  const canvas = document.getElementById('map');
  canvas.hidden = !map;
  canvas.setAttribute('role', history ? 'tabpanel' : 'application');
  if (history) canvas.setAttribute('aria-labelledby', 'history-tab-map');
  else canvas.removeAttribute('aria-labelledby');
  for (const name of ['list', 'map', 'summary', 'groups']) {
    const selected = history && name === tab;
    const button = document.getElementById('history-tab-' + name);
    if (name === 'groups') button.hidden = !groups;
    button.setAttribute('aria-selected', String(selected));
    button.tabIndex = selected ? 0 : -1;
    if (name !== 'map') document.getElementById('history-panel-' + name).hidden = !selected;
  }
  if (!history || tab !== 'summary') destroyHistorySummary();
  else {
    State.historySummary ||= createDendrometrySummary(document.getElementById('history-panel-summary'),
      {history: true, prefix: 'history'});
    const reference = {...State.reference, [FIELD_DIAMETER_CLASS_MODE]:
      State.historyDetail[FIELD_DIAMETER_CLASS_MODE] || State.reference?.[FIELD_DIAMETER_CLASS_MODE]};
    return State.historySummary.render(State.historyDetail[FIELD_TREES], reference);
  }
  if (history && tab === 'groups') return renderGroupsView(document.getElementById('history-panel-groups'), State.historyDetail.trees, true);
  if (map) setTimeout(() => {
    if (State.currentScreen !== 'screen-map' || State.historyTab !== 'map' || !State.map?.ready()) return;
    State.map.invalidate();
    if (State.mapHistory && State.historyMapNeedsFrame) {
      frameMap();
      State.historyMapNeedsFrame = false;
    }
  }, 0);
}

const groupViewGenerations = new WeakMap();
async function renderGroupsView(root, trees, history = false) {
  const generation = (groupViewGenerations.get(root) || 0) + 1;
  groupViewGenerations.set(root, generation);
  root.replaceChildren();
  const notice = document.createElement('p');
  notice.className = 'hint';
  notice.setAttribute('role', 'status');
  root.appendChild(notice);
  if (history && trees.some(tree => typeof tree.group !== 'string')) {
    notice.textContent = S.HISTORY_GROUPS_UNAVAILABLE;
    return;
  }
  notice.textContent = S.DATA_SUMMARY_LOADING;
  try {
    const values = history ? historyDendrometryValues(trees) : sessionDendrometryValues(
      trees, State.reference, (await import('/static/base/js/volume.js')).storedVolumeFromCoefficientsM3);
    if (groupViewGenerations.get(root) !== generation) return;
    const {groups, total} = summarizeMarkGroups(trees, values);
    const table = document.createElement('table');
    table.className = 'data-table group-table';
    const head = document.createElement('thead');
    const header = document.createElement('tr');
    for (const [i, label] of [S.DATA_COL_GRUPPO, S.GROUP_TREE_COUNT, S.GROUP_VOLUME].entries()) {
      const cell = document.createElement('th');
      cell.textContent = label;
      if (i) cell.className = 'num';
      header.appendChild(cell);
    }
    head.appendChild(header);
    table.appendChild(head);
    const body = document.createElement('tbody');
    for (const group of [...groups, total]) {
      const row = document.createElement('tr');
      if (group === total) row.className = 'group-total';
      const volume = group.count && group.missing === group.count ? S.DATA_MISSING : IpsoFormat.fmtDecimal2(group.volume);
      for (const [i, value] of [group === total ? S.GROUP_TOTAL : group.group || S.GROUP_UNASSIGNED,
        IpsoFormat.fmtInt(group.count), volume].entries()) {
        const cell = document.createElement('td');
        cell.textContent = value;
        if (!i && group !== total) setColorLabel(cell, value, IpsoPalette.groupColor(group.group));
        if (i) cell.className = 'num';
        row.appendChild(cell);
      }
      body.appendChild(row);
    }
    table.appendChild(body);
    root.appendChild(table);
    notice.textContent = total.missing ? (history ? S.HISTORY_VOLUME_MISSING : S.DATA_VOLUME_MISSING)(total.missing) : '';
    notice.hidden = !total.missing;
  } catch (_) {
    if (groupViewGenerations.get(root) === generation) notice.textContent = S.DATA_SUMMARY_ERROR;
  }
}

function wirePreSession() {
  document.getElementById('btn-pre-mode').addEventListener('click', showModeScreen);
  document.getElementById('in-compresa').addEventListener('change', populateSampleSurveyOptions);
  document.getElementById('in-harvest-item').addEventListener('change', () => {
    const item = selectedHarvestItem();
    document.getElementById('in-compresa').value = item?.region_name || '';
    document.getElementById('in-catastrofata').checked = !!item?.damaged;
  });
  document.getElementById('pre-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    if (State.resumingSession) return;
    const operator = document.getElementById('in-operatore').value.trim();
    const date = document.getElementById('in-data').value;
    const marks = currentMode().id === IpsoModes.MARTELLATE;
    const harvestItem = marks ? selectedHarvestItem() : null;
    if (marks && !harvestItem) return;
    const regionName = harvestItem?.region_name || document.getElementById('in-compresa').value;
    const damaged = harvestItem ? harvestItem.damaged : document.getElementById('in-catastrofata').checked;
    const sampleSurveyId = selectedSampleSurveyId();
    let modeId = currentMode().id;
    if (modeId === IpsoModes.SAMPLES && sampleSurveyId == null) modeId = IpsoModes.FREE_SURVEY;
    const points = modeId === IpsoModes.POINTS;
    const pointName = document.getElementById('in-point-name').value.trim();
    if (!operator || !date || !regionName || (points && !pointName)) return;

    // Fire the GPS permission prompt now (during setup, not mid-mark).
    // Runs in parallel with the rest of submit so the permission prompt
    // is visible before the operator reaches the first required GPS save.
    promptGps();

    localStorage.setItem(IPSO_OPERATOR_STORAGE_KEY, operator);

    try {
      const region = sessionRegions().find(row => row.name === regionName);
      if (points && (!Number.isSafeInteger(region?.id) || region.id <= 0)) {
        throw new Error(S.UPLOAD_ERROR_POINT_REGION_REQUIRED);
      }
      const sess = await Store.startSession(State.db, {
        mode: modeId,
        point_set_name: points ? pointName : undefined,
        survey_name: modeId === IpsoModes.SAMPLES
          ? sampleSurveys().find(row => row[FIELD_SURVEY_ID] === sampleSurveyId)?.name
          : undefined,
        reference_version: State.reference.reference_version || '',
        work_package_id: modeId === IpsoModes.SAMPLES
          ? IPSO_WORK_PACKAGE_SAMPLING_SURVEY_PREFIX + sampleSurveyId
          : harvestItem ? IPSO_WORK_PACKAGE_HARVEST_PREFIX + harvestItem.id : '',
        harvest_item: harvestItem ? { ...harvestItem } : undefined,
        [FIELD_REGION_ID]: harvestItem?.region_id ?? (Number.isInteger(region?.id) ? region.id : null),
        [FIELD_SURVEY_ID]: modeId === IpsoModes.SAMPLES ? sampleSurveyId : null,
        // Keep the existing stored-session shape at this boundary.
        data: date,
        compresa: regionName,
        operatore: operator,
        catastrofata: damaged,
      });
      State.session = sess;
      setMode(modeId);
      State.lastGroup = '';
      State.sampleAreaId = null;
      State.parcelName = null;
      enterRecording();
    } catch (err) {
      showToast(S.TOAST_SESSION_START_ERROR(err.message));
    }
  });
}

// ---------------------------------------------------------------------------
// Recording
// ---------------------------------------------------------------------------

function wireRecording() {
  const inD = document.getElementById('in-d');
  const inH = document.getElementById('in-h');
  const inNumber = document.getElementById('in-numero');
  State.numpad = createNumpad({
    container: document.getElementById('numpad'),
    inputs: { d: inD, h: inH, numero: inNumber },
    maxLen: { d: 3, h: 2, numero: 4 },
    onChange: (field) => {
      if (State.restoringDraft) return;
      if (field === 'numero' && !State.inAutoNumberFill) State.autoNumberValue = null;
      if (field === 'h' && !State.inAutoFill) {
        State.hMeasured = true;
        if (isFreeSurveyMode()) document.getElementById('in-h-measured').checked = true;
      }
      if (field === 'd' && shouldAutoHeight() && !State.hMeasured) recomputeAutoH();
      updateSaveEnabled();
    },
  });
  State.numpad.mount();

  document.getElementById('in-specie').addEventListener('change', (e) => {
    State.speciesName = e.target.value;
    if (shouldAutoHeight() && !State.hMeasured) recomputeAutoH();
    updateSaveEnabled();
  });
  document.getElementById('in-h-measured').addEventListener('change', onHeightMeasuredToggle);
  document.getElementById('in-preserved').addEventListener('change', onPreservedToggle);
  document.getElementById('in-observation-text').addEventListener('input', updateSaveEnabled);
  document.getElementById('in-observation-photos-gallery')
    .addEventListener('change', onObservationPhotosPicked);
  const observationCameraInput = document.getElementById(OBSERVATION_CAMERA_INPUT_ID);
  observationCameraInput.addEventListener('click', captureCameraPhotoPosition);
  observationCameraInput.addEventListener('change', onObservationPhotosPicked);
  document.getElementById('in-observation-categories').addEventListener('change', updateSaveEnabled);

  // Particella select: sticky-override transitions. The sentinel option
  // (value AUTO_SENTINEL) toggles auto mode; any other value enters
  // manual mode. Focus restores the "(automatica)" label on the open
  // picker; blur restores the closed-state display via refresh.
  const partSel = document.getElementById('in-particella-rec');
  partSel.addEventListener('focus', () => {
    const sentinel = partSel.querySelector('option[value="' + AUTO_SENTINEL + '"]');
    if (sentinel) {
      sentinel.textContent = isSamplesMode()
        ? S.REC_SAMPLE_AREA_AUTO
        : S.REC_PARTICELLA_AUTO;
    }
  });
  partSel.addEventListener('blur', refreshParcelSelect);
  partSel.addEventListener('change', () => {
    if (!State.override) return;
    if (partSel.value === AUTO_SENTINEL) State.override.setAuto();
    else State.override.setManual(partSel.value);
    if (isSamplesMode()) State.numpad.setValue('numero', '');
    refreshParcelSelect();
    if (isSamplesMode()) prefillNumber();
    updateSaveEnabled();
  });

  wireMarkEditor();
  document.getElementById('btn-save').addEventListener('click', onSave);
  for (const [id, view] of [['btn-view-data','list'], ['btn-view-summary','summary'], ['btn-view-groups','groups']]) {
    document.getElementById(id).addEventListener('click', () => enterDataScreen(view));
  }
  document.getElementById('btn-data-back').addEventListener('click', exitDataScreen);
  configureRecordingNavigation();
  document.getElementById('btn-end').addEventListener('click', confirmEndSession);

  document.getElementById('end-confirm').addEventListener('click', onEnd);
  document.getElementById('end-pause').addEventListener('click', onPause);
  document.getElementById('end-cancel').addEventListener('click', () => {
    hideModal('modal-confirm-end');
  });
}

function onPreservedToggle() {
  if (isFreeSurveyMode() && document.getElementById('in-preserved').checked) {
    prefillNumber();
  }
  updateSaveEnabled();
}

function onHeightMeasuredToggle() {
  if (!isFreeSurveyMode()) {
    updateSaveEnabled();
    return;
  }
  const checked = document.getElementById('in-h-measured').checked;
  if (checked) {
    State.hMeasured = true;
    State.numpad.setValue('h', '');
    const hint = document.getElementById('hint-autoh');
    if (hint) hint.hidden = true;
  } else {
    State.hMeasured = false;
    recomputeAutoH();
  }
  updateSaveEnabled();
}

function wirePoints() {
  const el = id => document.getElementById(id);
  window.visualViewport?.addEventListener('resize', updatePointViewport);
  for (const [id, label] of [
    ['lbl-point-name', S.POINT_NAME], ['lbl-point-note', S.POINT_NOTE],
    ['point-add', S.POINT_ADD], ['point-save', S.POINT_SAVE], ['point-cancel', S.CANCEL],
    ['point-end', S.REC_END],
  ]) el(id).textContent = label;
  el('point-end').addEventListener('click', confirmEndSession);
  el('trace-toggle').addEventListener('click', () => {
    if (State.closingSession) return;
    State.pointRecorder.toggle();
    State.pointRecorder.onFix(State.lastFix);
    updatePointControls();
  });
  el('point-add').addEventListener('click', () => {
    if (State.closingSession) return;
    State.pointRecorder.begin(State.lastFix);
    el('point-note').value = '';
    updatePointControls();
    el('point-note').focus();
  });
  el('point-cancel').addEventListener('click', () => {
    State.pointRecorder.cancel();
    updatePointControls();
  });
  el('point-save').addEventListener('click', async () => {
    const save = State.pointRecorder.save(el('point-note').value);
    updatePointControls();
    try { await save; }
    catch (error) { showToast(S.TOAST_SAVE_ERROR(error.message)); }
    updatePointControls();
  });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) State.pointRecorder?.interrupt();
  });
  window.addEventListener('pagehide', () => State.pointRecorder?.interrupt());
}

function updatePointViewport() {
  if (!isPointRecordingMap()) return;
  const height = window.visualViewport?.height;
  if (Number.isFinite(height)) {
    document.documentElement.style.setProperty('--ipso-point-viewport-height', `${height}px`);
  }
}

function updatePointControls() {
  const recorder = State.pointRecorder;
  if (!recorder) return;
  const toggle = document.getElementById('trace-toggle');
  const progress = document.getElementById('trace-progress');
  toggle.classList.toggle('tracing', recorder.tracing);
  let action = S.TRACE_START;
  if (recorder.tracing) action = recorder.editing ? S.TRACE_PAUSED : S.TRACE_PAUSE;
  document.getElementById('trace-action').textContent = action;
  progress.hidden = !recorder.tracing;
  progress.textContent = recorder.tracing ? S.TRACE_SAVED(recorder.savedFixes) : '';
  document.getElementById('point-entry').hidden = !recorder.editing;
  document.getElementById('point-actions').hidden = recorder.editing;
  document.getElementById('point-end').hidden = recorder.editing;
  document.getElementById('point-save').disabled = !recorder.canSave;
  document.getElementById('point-cancel').disabled = recorder.saving;
  for (const id of ['point-add', 'trace-toggle', 'btn-end', 'btn-view-data', 'btn-view-summary', 'btn-view-groups', 'btn-rec-map']) {
    document.getElementById(id).disabled = recorder.editing || State.closingSession;
  }
  updateSessionActions();
}

function wireMap() {
  State.mapLayerPreferences = IpsoMapLayers.load();
  State.mapLayerSettings = IpsoMapLayers.createSettings(closeMapLayers);
  document.getElementById('map-layers-title').textContent = S.MAP_LAYERS;
  document.getElementById('btn-rec-map').addEventListener('click', () => {
    enterMapScreen('screen-rec');
  });
  document.getElementById('btn-map-back').addEventListener('click', exitMapScreen);
  const colors = document.getElementById('btn-map-colors');
  colors.setAttribute('aria-label', S.MAP_TOGGLE_COLORS);
  colors.addEventListener('click', toggleMapColors);
  for (const [id, label, action] of [
    ['btn-map-position', S.MAP_POSITION, centerMapOnPosition],
    ['btn-map-frame', S.MAP_FRAME, frameMap],
    ['btn-map-layers', S.MAP_LAYERS, openMapLayers],
  ]) {
    const button = document.getElementById(id);
    button.setAttribute('aria-label', label);
    button.title = label;
    button.addEventListener('click', action);
  }
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && State.currentScreen === 'screen-map-layers') closeMapLayers(null);
  });
}

function enterRecording(draft = null) {
  const points = isPointSession();
  State.mapPointSessionId = null;
  ++State.mapRecordGeneration;
  State.pointRecorder = null;
  document.getElementById('point-controls').hidden = !points;
  document.getElementById('btn-save').hidden = points;
  if (points) {
    const sess = State.session;
    State.pointRecorder = createPointRecorder({
      newId: Store.uuid,
      append: async row => {
        sess.tree_count = await Store.addPosition(State.db, sess.id, row);
        if (State.session?.id !== sess.id || !isPointRecordingMap() || !State.map?.ready()) return;
        try {
          if (State.mapPointSessionId === sess.id && State.mapRecords.length === sess.tree_count - 1) {
            ++State.mapRecordGeneration;
            State.mapRecords.push(row);
            State.map.appendPointRecord(row);
          } else refreshMapRecords();
        } catch (error) {
          // A display failure must not turn a committed fix into a retry.
          State.mapPointSessionId = null;
          showToast(S.TOAST_SAVE_FOLLOWUP_ERROR(error.message));
        }
      },
      onTraceSaved: updatePointControls,
      onError: error => {
        showToast(S.TOAST_SAVE_ERROR(error.message));
        updatePointControls();
      },
    });
    applyRecordingModeUi();
    State.lastFix = State.locator = State.override = null;
    document.getElementById('rec-where').textContent = sess.compresa;
    updatePointControls();
    startGps();
    acquireWakeLock();
    enterMapScreen('screen-rec');
    return;
  }
  for (const id of ['btn-end', 'btn-view-data', 'btn-view-summary', 'btn-view-groups', 'btn-rec-map']) {
    document.getElementById(id).disabled = false;
  }
  if (!isObservationMode()) populateSpeciesOptions();
  populateGruppo();
  applyRecordingModeUi();
  document.getElementById('field-gruppo').hidden = activeMode().id !== IpsoModes.MARTELLATE;
  document.getElementById('in-gruppo').value = activeMode().id === IpsoModes.MARTELLATE ? State.lastGroup || '' : '';
  const where = S.where(State.session);
  State.lastFix = null;
  document.getElementById('rec-where').textContent = where;
  document.getElementById('lbl-particella-rec').textContent = isSamplesMode()
    ? S.REC_SAMPLE_AREA
    : S.PRE_PARTICELLA;
  State.sampleAreaId = null;
  State.parcelName = null;
  setupLocator();
  resetEntryFields();
  if (draft) restoreRecordingDraft(draft);
  startGps();
  acquireWakeLock();
  showScreen('screen-rec');
}

function recordingDraft() {
  if (isPointSession()) return null;
  if (isObservationMode()) {
    return {
      text: document.getElementById('in-observation-text').value,
      categoryIds: selectedObservationCategories().ids,
      photos: State.observationPhotos.slice(),
      position: State.pendingObservationPosition,
    };
  }
  return {
    speciesName: State.speciesName,
    group: document.getElementById('in-gruppo').value,
    diameter: State.numpad.value('d'),
    height: State.numpad.value('h'),
    number: State.numpad.value('numero'),
    focus: State.numpad.getFocus(),
    hMeasured: State.hMeasured,
    heightMeasuredChecked: document.getElementById('in-h-measured').checked,
    preserved: document.getElementById('in-preserved').checked,
    autoNumberValue: State.autoNumberValue,
    manualParcel: State.override?.getMode() === 'manual' ? State.override.getManual() : null,
  };
}

function restoreRecordingDraft(draft) {
  // resetEntryFields may have started an asynchronous next-number lookup.
  // It must not replace the number saved with this particular session.
  prefillNumberGeneration += 1;
  if (isObservationMode()) {
    document.getElementById('in-observation-text').value = draft.text || '';
    for (const checkbox of document.querySelectorAll('#in-observation-categories input[type="checkbox"]')) {
      checkbox.checked = (draft.categoryIds || []).includes(Number(checkbox.value));
    }
    State.observationPhotos = draft.photos || [];
    State.pendingObservationPosition = draft.position || null;
    renderObservationPhotoList();
  } else {
    State.restoringDraft = true;
    try {
      document.getElementById('in-specie').value = draft.speciesName || '';
      State.speciesName = document.getElementById('in-specie').value;
      document.getElementById('in-gruppo').value = draft.group || '';
      State.hMeasured = !!draft.hMeasured;
      document.getElementById('in-h-measured').checked = !!draft.heightMeasuredChecked;
      document.getElementById('in-preserved').checked = !!draft.preserved;
      if (draft.manualParcel != null) State.override.setManual(draft.manualParcel);
      refreshParcelSelect();
      State.numpad.setValue('d', draft.diameter);
      State.numpad.setValue('h', draft.height);
      State.numpad.setValue('numero', draft.number);
      State.numpad.setFocus(draft.focus || 'd');
      State.autoNumberValue = draft.autoNumberValue;
    } finally {
      State.restoringDraft = false;
      prefillNumberGeneration += 1;
    }
  }
  updateSaveEnabled();
}

// Auto-mode sentinel value for the recording-screen particella select.
// Real particella names are short alphanumeric strings (e.g. "7a"); the
// "__auto__" form is unambiguous as a non-particella token.
function configureRecordingNavigation() {
  const mark = activeMode().id === IpsoModes.MARTELLATE;
  document.getElementById('btn-view-data').textContent = S.REC_LIST;
  document.getElementById('btn-view-summary').textContent = S.DATA_SUMMARY_TAB;
  document.getElementById('btn-view-groups').textContent = S.DATA_GROUPS;
  document.getElementById('btn-view-summary').hidden = !hasDataSummary();
  document.getElementById('btn-view-groups').hidden = !mark;
  document.getElementById('field-gruppo').hidden = !mark;
  document.getElementById('field-navigation').classList.toggle('three-destinations', !mark && hasDataSummary());
}

function applyRecordingModeUi() {
  configureRecordingNavigation();
  const observation = isObservationMode();
  const hideTree = observation || isPointSession();
  for (const id of ['row-specie-number', 'row-parcel-group', 'row-dh']) {
    const el = document.getElementById(id);
    if (el) el.hidden = hideTree;
  }
  document.getElementById('numpad').hidden = hideTree;
  document.getElementById('field-observation-options').hidden = !observation;
  document.getElementById('hint-autoh').hidden = true;
  document.getElementById('field-free-survey-options').hidden =
    observation || !isFreeSurveyMode();
  if (observation) populateObservationCategories();
}

const AUTO_SENTINEL = '__auto__';

// Build the per-session parcel locator and sticky-override controllers:
// filter terreni to the session's compresa, bbox-index, populate the
// particella select, and subscribe a callback that keeps both
// #rec-where and the select in sync with each GPS commit.
function setupLocator() {
  State.locator = null;
  State.override = createOverride();
  if (isSamplesMode()) {
    populateParcelOptions(null);
    refreshParcelSelect();
    return;
  }
  if (!State.parcelFeatures || !State.session) {
    populateParcelOptions(null);
    refreshParcelSelect();
    return;
  }
  const regionName = State.session.compresa;
  const filtered = State.parcelFeatures.filter(
    (f) => f.properties && f.properties.layer === regionName
  );
  populateParcelOptions(filtered);
  if (filtered.length === 0) {
    refreshParcelSelect();
    return;
  }
  buildBboxIndex(filtered);
  State.locator = createLocator(filtered);
  State.locator.subscribe(onLocatorCommit);
  refreshParcelSelect();
}

function onLocatorCommit(feature) {
  updateRecWhere(feature);
  refreshParcelSelect();
  refreshMapParcels();
  updateMapHeader();
}

function updateRecWhere(feature) {
  document.getElementById('rec-where').textContent =
    feature ? formatParcelText(feature) : S.REC_OUT_OF_BOUNDS;
}

function formatParcelText(feature) {
  const label = parcelLabel(feature);
  if (!label) return '';
  return [label.title, label.type].filter((v) => v).join(' · ');
}

function parcelName(feature) {
  return parcelIdentity(feature).parcelName;
}

function currentAutoParcelName() {
  if (isSamplesMode()) {
    const area = currentAutoSampleArea();
    return area ? area.particella : '';
  }
  if (!State.locator) return '';
  return parcelName(State.locator.getCommitted());
}

function currentParcelName() {
  if (!State.override) return '';
  return State.override.resolve(currentAutoParcelName());
}

function currentParcelReference() {
  if (!State.reference || !State.session) return null;
  const parcel = currentParcelName();
  return State.reference[IPSO_REF_PARCELS].find((p) =>
    p && p.compresa === State.session.compresa && p.particella === parcel
  ) || null;
}

function populateParcelOptions(features) {
  const sel = document.getElementById('in-particella-rec');
  sel.replaceChildren();
  const sentinel = document.createElement('option');
  sentinel.value = AUTO_SENTINEL;
  sentinel.textContent = isSamplesMode()
    ? S.REC_SAMPLE_AREA_AUTO
    : S.REC_PARTICELLA_AUTO;
  sel.appendChild(sentinel);
  if (isSamplesMode()) {
    for (const area of sampleAreasForCurrentSurvey()) {
      appendOption(sel, '' + area[FIELD_SAMPLE_AREA_ID], sampleAreaLabel(area));
    }
    return;
  }
  // Use reference.json order for the option list — it's the curated
  // ordering the rest of the UI also uses. When polygons are available,
  // keep the list to polygon-backed parcels so manual picks can be
  // cross-checked against GPS. Without polygons, fall back to all known
  // parcels for the compresa so recording can still require a parcel.
  const known = features && features.length
    ? new Set(features.map(parcelName).filter((n) => n))
    : null;
  for (const p of State.reference[IPSO_REF_PARCELS]) {
    if (p.compresa !== State.session.compresa) continue;
    if (known && !known.has(p.particella)) continue;
    appendOption(sel, p.particella, p.particella);
  }
}

function renderParcelPicker(value, automaticLabel, mismatch) {
  const sel = document.getElementById('in-particella-rec');
  // Native phone pickers can redraw or reset scrolling on any DOM write.
  // GPS/model updates continue; blur applies their latest display state.
  if (!sel || document.activeElement === sel) return;
  if (sel.value !== value) sel.value = value;
  const sentinel = sel.querySelector('option[value="' + AUTO_SENTINEL + '"]');
  if (sentinel && sentinel.textContent !== automaticLabel) sentinel.textContent = automaticLabel;
  if (sel.classList.contains('error') !== mismatch) sel.classList.toggle('error', mismatch);
}

function refreshParcelSelect() {
  if (isSamplesMode()) {
    refreshSampleAreaSelect();
    return;
  }
  const ov = State.override;
  if (!ov) return;
  const autoParcelName = currentAutoParcelName();
  const selectedParcelName = ov.resolve(autoParcelName);
  const changed = State.parcelName !== selectedParcelName;
  State.parcelName = selectedParcelName;
  let mismatch = ov.isMismatch(autoParcelName);
  if (activeMode().id === IpsoModes.MARTELLATE) {
    const parcels = (State.reference?.[IPSO_REF_PARCELS] || []).filter(p => p.compresa === State.session?.compresa);
    const gpsParcel = State.lastFix ? parcels.find(p => p.particella === autoParcelName) : null;
    const inputParcel = parcels.find(p => p.particella === selectedParcelName);
    mismatch = !session.markParcelMatches(gpsParcel, inputParcel, State.session?.harvest_item);
  }
  const manual = ov.getMode() === 'manual';
  renderParcelPicker(manual ? ov.getManual() : AUTO_SENTINEL,
    manual ? S.REC_PARTICELLA_AUTO : autoParcelName || S.REC_PARTICELLA_PLACEHOLDER, mismatch);
  if (usesParcelScopedNumberDefaults() && changed &&
      State.numpad && shouldReplaceNumberDefault()) {
    prefillNumber();
  }
}

function refreshSampleAreaSelect() {
  const ov = State.override;
  if (!ov) return;
  const autoArea = currentAutoSampleArea();
  const selectedArea = currentSampleArea();
  const nextId = selectedArea ? selectedArea[FIELD_SAMPLE_AREA_ID] : null;
  const autoId = autoArea ? autoArea[FIELD_SAMPLE_AREA_ID] : null;
  const manualMismatch = ov.getMode() === 'manual' && nextId !== autoId;
  const changed = State.sampleAreaId !== nextId;
  State.sampleAreaId = nextId;
  const manual = ov.getMode() === 'manual';
  renderParcelPicker(manual ? ov.getManual() : AUTO_SENTINEL,
    manual ? S.REC_SAMPLE_AREA_AUTO : autoArea ? sampleAreaLabel(autoArea) : S.REC_SAMPLE_AREA_PLACEHOLDER,
    !selectedArea || manualMismatch);
  document.getElementById('rec-where').textContent = selectedArea
    ? sampleAreaLabel(selectedArea)
    : S.REC_SAMPLE_AREA_OUT_OF_BOUNDS;
  if (changed && State.numpad && shouldReplaceNumberDefault()) {
    prefillNumber();
  }
  refreshMapParcels();
  refreshMapSampleAreas();
  updateMapHeader();
}

function populateGruppo() {
  const sel = document.getElementById('in-gruppo');
  if (sel.options.length > 0) return;   // populate once per page life
  appendOption(sel, '', '—', true);
  for (let i = 0; i < 26; i++) {
    const letter = String.fromCharCode(65 + i);
    appendOption(sel, letter, letter);
  }
}

function populateSpeciesOptions() {
  const sel = document.getElementById('in-specie');
  sel.replaceChildren();
  appendOption(sel, '', S.REC_PICK_SPECIE, true);
  // Keep legacy reference metadata for queued records and PAI/history, but
  // never offer Altro for new records, including with a pre-release snapshot.
  const ordered = State.reference[IPSO_REF_SPECIES].filter(
    sp => sp[FIELD_SELECTABLE] !== false && sp.common !== S.SPECIES_OTHER
  ).sort(
    (a, b) => a.sort_order - b.sort_order
  );
  for (const sp of ordered) appendOption(sel, sp.common, sp.common);
  // Sticky: if a prior session set a default in localStorage, prefer that.
  const sticky = localStorage.getItem(IPSO_SPECIES_STORAGE_KEY) || '';
  if (sticky && ordered.some((s) => s.common === sticky)) {
    sel.value = sticky;
    State.speciesName = sticky;
  } else {
    State.speciesName = '';
  }
}

function resetEntryFields() {
  if (isObservationMode()) {
    resetObservationFields();
    updateSaveEnabled();
    return;
  }
  State.numpad.clear();
  State.numpad.setFocus('d');
  State.hMeasured = false;
  document.getElementById('in-h-measured').checked = isFreeSurveyMode();
  document.getElementById('in-preserved').checked = false;
  document.getElementById('field-free-survey-options').hidden = !isFreeSurveyMode();
  document.getElementById('hint-autoh').hidden = true;
  // Prefill the number field asynchronously from the tree list. The numpad
  // starts empty (above); we only fill if the operator hasn't started
  // typing yet.
  prefillNumber();
  updateSaveEnabled();
}

async function prefillNumber() {
  const generation = ++prefillNumberGeneration;
  const sessionId = State.session?.id;
  if (sessionId == null) return;
  try {
    const trees = await Store.listTrees(State.db, sessionId);
    if (!prefillNumberIsCurrent(generation, sessionId)) return;
    const next = await computeNextNumberDefault(trees);
    if (!prefillNumberIsCurrent(generation, sessionId)) return;
    if (next == null || !shouldReplaceNumberDefault()) return;
    setAutoNumberDefault(next);
  } catch (_) { /* leave blank on error */ }
}

function prefillNumberIsCurrent(generation, sessionId) {
  return generation === prefillNumberGeneration
    && State.session?.id === sessionId;
}

function shouldReplaceNumberDefault() {
  const current = State.numpad ? State.numpad.value('numero') : '';
  return current === '' || current === State.autoNumberValue;
}

function setAutoNumberDefault(number) {
  const value = number == null ? '' : '' + number;
  State.inAutoNumberFill = true;
  try {
    State.numpad.setValue('numero', value);
  } finally {
    State.inAutoNumberFill = false;
  }
  State.autoNumberValue = value;
}

// Samples and PAI retain their area/parcel rules. Ordinary free surveys use
// their own session sequence. Marks combine the intervention/operator maxima
// from this session, other saved local work and downloaded Abies references.
async function computeNextNumberDefault(trees) {
  const mode = activeMode();
  const sess = State.session;
  let rows = trees;
  if (isSamplesMode()) {
    rows = trees.filter((t) => t && t[FIELD_SAMPLE_AREA_ID] === State.sampleAreaId);
  } else if (usesParcelScopedNumberDefaults()) {
    const name = currentParcelName();
    rows = trees.filter((t) =>
      t && t.particella === name && (!isFreeSurveyMode() || t[FIELD_PRESERVED])
    );
  } else if (isFreeSurveyMode()) {
    rows = trees.filter(t => t && !t[FIELD_PRESERVED]);
  }
  const inSession = session.nextNumberDefault(rows);
  if (inSession != null && !mode.persistNumber) return inSession;
  if (isSamplesMode()) {
    const sampleArea = currentSampleArea();
    const maxNumber = sampleArea ? sampleArea[FIELD_MAX_TREE_NUMBER] : null;
    if (Number.isInteger(maxNumber)) return maxNumber + 1;
  }
  if (usesParcelScopedNumberDefaults()) {
    const parcel = currentParcelReference();
    if (parcel) {
      const maxNumber = upload.paiMaxNumberForParcel(
        State.reference, parcel[FIELD_PARCEL_ID]
      );
      if (Number.isInteger(maxNumber)) return maxNumber + 1;
    }
    return 1;
  }
  if (!sess || !mode.persistNumber) return mode.firstNumber ?? null;
  const next = [inSession, await Store.getNextMarkNumber(State.db, sess)].filter(Number.isInteger);
  const intervention = Store.markInterventionId(sess);
  const operator = Store.normalizeOperator(sess.operatore);
  if (intervention != null && operator) {
    const latest = State.reference?.[IPSO_REF_HARVEST_PLAN]?.items.find(item => item.id === intervention);
    for (const item of [latest, sess.harvest_item]) {
      if (item?.id !== intervention) continue;
      const maxima = item[IPSO_REF_OPERATOR_MAX_NUMBERS];
      const max = maxima && Object.hasOwn(maxima, operator) ? maxima[operator] : null;
      if (Number.isSafeInteger(max) && max > 0) next.push(max + 1);
    }
  }
  return next.length ? Math.max(...next) : null;
}

function startGps() {
  if (State.gps) State.gps.stop();
  renderGpsReadouts('red', S.REC_GPS_WAITING);
  State.gps = createGps((st) => {
    renderGpsStatus(st);
    updateSaveEnabled();
  });
  State.gps.start();
}

function gpsPositionText(fix) {
  return IpsoFormat.fmtCoord(fix.lat) + ' ' + IpsoFormat.fmtCoord(fix.lon) +
    ' ±' + IpsoFormat.fmtInt(Math.round(fix.acc)) + ' m';
}

function renderGpsReadouts(tier, text) {
  for (const prefix of ['', 'map-']) {
    document.getElementById(prefix + 'gps-dot').className = 'gps-dot ' + tier;
    document.getElementById(prefix + 'gps-text').textContent = text;
  }
}

function renderGpsStatus(st) {
  const warning = document.getElementById('gps-warning');
  const fresh = st.fix && (st.age == null || st.age < GPS_STALE_MS);
  warning.hidden = !fresh || st.tier === 'green';
  warning.textContent = warning.hidden ? '' : S.GPS_WARNING(GPS_GREEN_M);
  State.pointRecorder?.onFix(fresh && !document.hidden ? st.fix : null);
  renderGpsReadouts(fresh ? st.tier : 'red', fresh ? gpsPositionText(st.fix) :
    st.error === 'denied' ? S.GPS_DENIED : S.REC_GPS_WAITING);
  if (fresh) {
    State.lastFix = {
      lat: st.fix.lat,
      lon: st.fix.lon,
      acc: st.fix.acc,
      heading: Number.isFinite(st.fix.heading) ? st.fix.heading : null,
      t: st.fix.t,
    };
    if (isObservationMode() && !State.pendingObservationPosition) {
      State.pendingObservationPosition = observationPositionFromFix(st.fix);
    }
    if (State.locator) State.locator.onFix(st.fix);
    if (isSamplesMode()) refreshSampleAreaSelect();
    updateMapPosition();
    updateMapHeader();
    if (State.mapPendingCenterOnFix && State.currentScreen === 'screen-map' && State.map?.ready()) {
      centerMapOnPosition();
    }
  } else {
    State.lastFix = null;
    updateMapHeader();
  }
  if (!isSamplesMode()) refreshParcelSelect();
}

function isLocalOnlySession(sess) {
  return !!IpsoModes.get(sess && sess.mode).localOnly;
}

function currentGpsSnapshot() {
  return State.gps ? State.gps.snapshot() : null;
}

function observationPositionFromFix(fix) {
  if (!fix || !Number.isFinite(fix[FIELD_LAT]) || !Number.isFinite(fix[FIELD_LON])) {
    return null;
  }
  const acc = Number.isFinite(fix[FIELD_ACC_M])
    ? fix[FIELD_ACC_M]
    : Number.isFinite(fix.acc) ? Math.round(fix.acc) : null;
  return {
    [FIELD_LAT]: fix[FIELD_LAT],
    [FIELD_LON]: fix[FIELD_LON],
    [FIELD_ACC_M]: acc,
  };
}

function currentObservationGpsSnapshot() {
  const gps = currentGpsSnapshot();
  return observationPositionFromFix(gps);
}

function setObservationPositionFromPhotoIfMissing(position) {
  if (State.pendingObservationPosition || !position) return;
  State.pendingObservationPosition = observationPositionFromFix(position);
}

function cameraPhotoPositionFromFix(fix) {
  const position = observationPositionFromFix(fix);
  if (!position) return null;
  return {
    [FIELD_LAT]: position[FIELD_LAT],
    [FIELD_LON]: position[FIELD_LON],
    [FIELD_TAKEN_AT]: new Date().toISOString(),
  };
}

function captureCameraPhotoPosition() {
  State.pendingCameraPhotoPosition =
    cameraPhotoPositionFromFix(currentGpsSnapshot());
}

function observationPhotoPositionForInput(input) {
  if (!input || input.id !== OBSERVATION_CAMERA_INPUT_ID) return null;
  const position = State.pendingCameraPhotoPosition;
  State.pendingCameraPhotoPosition = null;
  return position;
}

// ---------------------------------------------------------------------------
// Wake lock
// ---------------------------------------------------------------------------

async function acquireWakeLock() {
  if (!('wakeLock' in navigator)) return;
  if (State.wakeLock) return;
  try {
    const lock = await navigator.wakeLock.request('screen');
    State.wakeLock = lock;
    lock.addEventListener('release', () => {
      // Auto-released on visibility loss; clear our reference and let the
      // visibilitychange handler re-acquire when we come back.
      if (State.wakeLock === lock) State.wakeLock = null;
    });
  } catch (_) {
    // Lock failures are non-fatal — recording still works without the
    // lock, the OS just gets to throttle us more aggressively.
  }
}

function releaseWakeLock() {
  if (!State.wakeLock) return;
  const lock = State.wakeLock;
  State.wakeLock = null;
  try { lock.release(); } catch (_) {}
}

function setupWakeLockVisibility() {
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState !== 'visible') return;
    // Only re-acquire while a recording session is active.
    if (State.session && !State.wakeLock) acquireWakeLock();
  });
}

function shouldAutoHeight() {
  const mode = activeMode();
  if (!mode.autoHeight) return false;
  if (!mode.freeSurvey) return true;
  const measured = document.getElementById('in-h-measured');
  return !!measured && !measured.checked;
}

function treeValidationOptions() {
  const mode = activeMode();
  return {
    dRequired: mode.dRequired !== false,
    hRequired: mode.hRequired !== false,
    numberRequired: !!mode.numberRequired,
    parcelRequired: !!mode.parcelRequired,
    sampleAreaRequired: !!mode.sampleAreaRequired,
    gpsRequired: true,
  };
}

function recomputeAutoH() {
  if (!shouldAutoHeight()) {
    const hint = document.getElementById('hint-autoh');
    if (hint) hint.hidden = true;
    return;
  }
  const eq = currentHeightEquation();
  const d = parseInt(State.numpad.value('d'), 10);
  const hint = document.getElementById('hint-autoh');

  State.inAutoFill = true;
  try {
    if (!State.speciesName) {
      State.numpad.setValue('h', '');
      hint.hidden = true;
      return;
    }
    if (!eq) {
      State.numpad.setValue('h', '');
      hint.textContent = S.REC_AUTO_H_MISSING;
      hint.classList.add('error');
      hint.hidden = false;
      return;
    }
    hint.hidden = true;
    if (Number.isFinite(d) && d > 0) {
      const h = ipso.computeH(eq, d);
      State.numpad.setValue('h', h == null ? '' : '' + h);
    } else {
      State.numpad.setValue('h', '');
    }
  } finally {
    State.inAutoFill = false;
  }
}

function resetObservationFields() {
  const text = document.getElementById('in-observation-text');
  if (text) text.value = '';
  for (const id of ['in-observation-photos-gallery', OBSERVATION_CAMERA_INPUT_ID]) {
    const photoInput = document.getElementById(id);
    if (photoInput) photoInput.value = '';
  }
  State.pendingObservationPosition = currentObservationGpsSnapshot();
  State.pendingCameraPhotoPosition = null;
  State.observationPhotos = [];
  renderObservationPhotoList();
  for (const checkbox of document.querySelectorAll(
    '#in-observation-categories input[type="checkbox"]'
  )) {
    checkbox.checked = false;
  }
}

function populateObservationCategories() {
  const host = document.getElementById('in-observation-categories');
  if (!host) return;
  host.replaceChildren();
  const rows = State.reference &&
    State.reference[IPSO_REF_OBSERVATION_CATEGORIES] || [];
  if (!rows.length) {
    const empty = document.createElement('p');
    empty.className = 'hint';
    empty.textContent = S.REC_OBSERVATION_NO_CATEGORIES;
    host.appendChild(empty);
    return;
  }
  for (const category of rows) {
    const id = category && category.id;
    if (!Number.isInteger(id)) continue;
    const label = document.createElement('label');
    label.className = 'check';
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.value = String(id);
    input.dataset.name = category.name || '';
    label.append(input, document.createTextNode(category.name || String(id)));
    host.appendChild(label);
  }
}

function selectedObservationCategories() {
  const ids = [];
  const names = [];
  for (const checkbox of document.querySelectorAll(
    '#in-observation-categories input[type="checkbox"]:checked'
  )) {
    const id = parseInt(checkbox.value, 10);
    if (Number.isInteger(id)) ids.push(id);
    if (checkbox.dataset.name) names.push(checkbox.dataset.name);
  }
  return { ids, names };
}

async function onObservationPhotosPicked(e) {
  const input = e.target;
  const files = Array.from(input.files || []);
  input.value = '';
  if (!files.length) {
    observationPhotoPositionForInput(input);
    return;
  }
  const photoPosition = observationPhotoPositionForInput(input);
  setObservationPositionFromPhotoIfMissing(photoPosition);
  State.photoProcessingCount += files.length;
  updateSaveEnabled();
  try {
    for (const file of files) {
      const prepared = await IpsoPhotos.prepareObservationPhoto(file);
      const photo = observationPhotoRecord(prepared, photoPosition);
      upload.validatePhotoLimits([
        { [FIELD_PHOTOS]: [...State.observationPhotos, photo] },
      ], State.reference);
      State.observationPhotos.push(photo);
      renderObservationPhotoList();
    }
    warnIfObservationPhotosLarge();
  } catch (err) {
    showToast(S.TOAST_PHOTO_PROCESS_ERROR(err.message || err));
  } finally {
    State.photoProcessingCount = Math.max(0, State.photoProcessingCount - files.length);
    renderObservationPhotoList();
    updateSaveEnabled();
  }
}

function observationPhotoRecord(prepared, position) {
  const record = {
    [FIELD_CLIENT_PHOTO_ID]: Store.uuid(),
    [FIELD_CONTENT_TYPE]: prepared.contentType || '',
    [FIELD_SIZE_BYTES]: prepared.sizeBytes || 0,
    [FIELD_WIDTH_PX]: ipsoPositiveInt(prepared[FIELD_WIDTH_PX]),
    [FIELD_HEIGHT_PX]: ipsoPositiveInt(prepared[FIELD_HEIGHT_PX]),
    [FIELD_ORIGINAL_SIZE_BYTES]: ipsoPositiveInt(
      prepared[FIELD_ORIGINAL_SIZE_BYTES]
    ),
    [FIELD_ORIGINAL_WIDTH_PX]: ipsoPositiveInt(
      prepared[FIELD_ORIGINAL_WIDTH_PX]
    ),
    [FIELD_ORIGINAL_HEIGHT_PX]: ipsoPositiveInt(
      prepared[FIELD_ORIGINAL_HEIGHT_PX]
    ),
    [FIELD_CONVERSION_STATUS]: prepared[FIELD_CONVERSION_STATUS] || '',
    [FIELD_CONVERSION_REASON]: prepared[FIELD_CONVERSION_REASON] || '',
    [FIELD_ORIGINAL_FILENAME]: prepared.originalFilename || '',
    blob: prepared.blob,
  };
  if (position) {
    record[FIELD_LAT] = position[FIELD_LAT];
    record[FIELD_LON] = position[FIELD_LON];
    record[FIELD_TAKEN_AT] = position[FIELD_TAKEN_AT] || '';
  }
  return record;
}

function renderObservationPhotoList() {
  const host = document.getElementById('observation-photo-list');
  if (!host) return;
  host.replaceChildren();
  for (const photo of State.observationPhotos) {
    const row = document.createElement('div');
    row.className = 'photo-row';
    row.textContent = [
      photo[FIELD_ORIGINAL_FILENAME] || S.REC_OBSERVATION_PHOTOS,
      photoSizeTransition(photo),
      photoUploadStatus(photo),
    ].filter(Boolean).join(' · ');
    host.appendChild(row);
  }
  if (State.photoProcessingCount > 0) {
    const row = document.createElement('div');
    row.className = 'photo-row';
    row.textContent = S.REC_OBSERVATION_PHOTOS_PROCESSING(State.photoProcessingCount);
    host.appendChild(row);
  }
}

function photoSizeTransition(photo) {
  const size = ipsoPositiveInt(photo && photo[FIELD_SIZE_BYTES]);
  const original = ipsoPositiveInt(
    photo && photo[FIELD_ORIGINAL_SIZE_BYTES]
  );
  if (!size) return '';
  const sizeText = IpsoPhotos.formatBytes(size);
  if (original) return `${IpsoPhotos.formatBytes(original)} -> ${sizeText}`;
  return sizeText;
}

function photoUploadStatus(photo) {
  const status = photo && photo[FIELD_CONVERSION_STATUS];
  return status === PHOTO_CONVERSION_FAILED ||
    status === PHOTO_CONVERSION_UNAVAILABLE
    ? S.REC_OBSERVATION_PHOTO_ERROR
    : S.REC_OBSERVATION_PHOTO_OK;
}


function warnIfObservationPhotosLarge() {
  const maxBytes = upload.uploadMaxBytes(State.reference);
  const bytes = State.observationPhotos.reduce(
    (total, photo) => total + (photo && photo[FIELD_SIZE_BYTES] || 0), 0
  );
  if (bytes > maxBytes) {
    showToast(S.TOAST_UPLOAD_SIZE_WARNING(
      IpsoPhotos.formatBytes(bytes), IpsoPhotos.formatBytes(maxBytes)
    ), 5000);
  }
}

function currentObservationRecord() {
  const gps = State.pendingObservationPosition || currentObservationGpsSnapshot();
  const categories = selectedObservationCategories();
  return {
    [FIELD_DATE]: State.session ? State.session.data : '',
    [FIELD_TEXT]: document.getElementById('in-observation-text').value.trim(),
    [FIELD_CATEGORY_IDS]: categories.ids,
    [FIELD_CATEGORIES]: categories.names,
    [FIELD_PHOTOS]: State.observationPhotos.slice(),
    [FIELD_REGION_ID]: State.session && Number.isInteger(State.session[FIELD_REGION_ID])
      ? State.session[FIELD_REGION_ID] : null,
    lat: gps ? gps.lat : null,
    lon: gps ? gps.lon : null,
    acc_m: gps ? gps.acc_m : null,
  };
}

function validateObservation(rec) {
  const errors = [];
  if (!rec || !rec[FIELD_TEXT]) errors.push(FIELD_TEXT);
  if (!Array.isArray(rec?.[FIELD_CATEGORY_IDS]) || !rec[FIELD_CATEGORY_IDS].length) {
    errors.push(FIELD_CATEGORY_IDS);
  }
  if (State.photoProcessingCount > 0) errors.push(FIELD_PHOTOS);
  if (!Number.isFinite(rec.lat) || !Number.isFinite(rec.lon)) {
    errors.push('gps');
  }
  return errors;
}

function currentRecord() {
  const d = parseInt(State.numpad.value('d'), 10);
  const h = parseInt(State.numpad.value('h'), 10);
  const nStr = State.numpad.value('numero');
  const n = nStr === '' ? null : parseInt(nStr, 10);
  const group = document.getElementById('in-gruppo').value || '';
  const sampleArea = currentSampleArea();
  const parcel = sampleArea || currentParcelReference();
  const species = State.reference && State.reference[IPSO_REF_SPECIES].find((row) =>
    row && row.common === State.speciesName
      && row[FIELD_SELECTABLE] !== false && row.common !== S.SPECIES_OTHER
  );
  const parcelName = sampleArea
    ? sampleArea.particella
    : State.override
      ? State.override.resolve(currentAutoParcelName())
      : '';
  const autoHeight = shouldAutoHeight();
  const freeSurvey = isFreeSurveyMode();
  const hMeasured = freeSurvey
    ? document.getElementById('in-h-measured').checked
    : autoHeight ? State.hMeasured : Number.isFinite(h);
  const preserved = freeSurvey && document.getElementById('in-preserved').checked;
  const gps = currentGpsSnapshot();
  return {
    specie: species ? State.speciesName : '',
    d_cm: Number.isFinite(d) ? d : null,
    h_m: Number.isFinite(h) ? h : null,
    h_measured: hMeasured ? 1 : 0,
    hypso_param_set_id: autoHeight && !hMeasured ? currentHypsoParamSetId() : null,
    numero: Number.isInteger(n) ? n : null,
    gruppo: activeMode().id === IpsoModes.MARTELLATE ? group : '',
    particella: parcelName,
    [FIELD_REGION_ID]: parcel && Number.isInteger(parcel[FIELD_REGION_ID])
      ? parcel[FIELD_REGION_ID]
      : State.session && Number.isInteger(State.session[FIELD_REGION_ID])
        ? State.session[FIELD_REGION_ID] : null,
    [FIELD_PARCEL_ID]: parcel && Number.isInteger(parcel[FIELD_PARCEL_ID])
      ? parcel[FIELD_PARCEL_ID] : null,
    [FIELD_SPECIES_ID]: species && Number.isInteger(species.id) ? species.id : null,
    [FIELD_PRESERVED]: !!preserved,
    lat: gps ? gps.lat : null,
    lon: gps ? gps.lon : null,
    acc_m: gps ? gps.acc_m : null,
    [FIELD_SAMPLE_AREA_ID]: sampleArea ? sampleArea[FIELD_SAMPLE_AREA_ID] : null,
    // Ipso currently records only single-stem high-forest trees. Parcel
    // management is not a tree-morphology property.
    [FIELD_COPPICE]: false,
  };
}


function currentHeightEquation() {
  if (!State.session || !State.reference) return null;
  const species = (State.reference[IPSO_REF_SPECIES] || []).find(sp => sp.common === State.speciesName);
  const region = (State.reference[IPSO_REF_PARCELS] || []).find(p => p.compresa === State.session.compresa);
  const regionId = Number.isInteger(State.session[FIELD_REGION_ID])
    ? State.session[FIELD_REGION_ID] : region && region[FIELD_REGION_ID];
  return ipso.lookupReference(State.reference, regionId, species && species.id,
    State.session.compresa, State.speciesName);
}

function currentHypsoParamSetId() {
  const eq = currentHeightEquation();
  return eq && Number.isInteger(eq.hypso_param_set_id)
    ? eq.hypso_param_set_id
    : null;
}

function updateSaveEnabled() {
  updateSessionActions();
  if (isPointSession()) { updatePointControls(); return; }
  const hint = document.getElementById('hint-autoh');
  if (hint && !isObservationMode()) {
    const height = Number(State.numpad?.value('h'));
    hint.hidden = !shouldAutoHeight() || !State.speciesName
      || Boolean(currentHeightEquation()) || (Number.isFinite(height) && height > 0);
    if (!hint.hidden) {
      hint.textContent = S.REC_AUTO_H_MISSING;
      hint.classList.add('error');
    }
  }
  const rec = isObservationMode() ? currentObservationRecord() : currentRecord();
  const errs = isObservationMode()
    ? validateObservation(rec)
    : session.validateTree(rec, treeValidationOptions());
  const btn = document.getElementById('btn-save');
  btn.disabled = State.saveInProgress || State.closingSession || errs.length > 0 || Date.now() < State.saveLockUntil;
}

async function onSave() {
  if (State.saveInProgress || State.closingSession || Date.now() < State.saveLockUntil || !State.session) return;
  State.saveInProgress = true;
  document.getElementById('btn-save').disabled = true;
  updateSessionActions();
  try {
    if (isObservationMode()) await onSaveObservation();
    else await onSaveTree();
  } catch (e) {
    showToast(S.TOAST_SAVE_ERROR(e.message));
  } finally {
    State.saveInProgress = false;
    updateSessionActions();
    setTimeout(updateSaveEnabled, SAVE_COOLDOWN_RECHECK_MS);
  }
}

async function onSaveTree() {
  const recordingSession = State.session;
  const rec = currentRecord();
  const validationErrors = session.validateTree(rec, treeValidationOptions());
  if (validationErrors.length > 0) {
    if (validationErrors.includes('gps')) {
      renderGpsStatus(State.gps ? State.gps.state() : { fix: null, tier: 'red' });
    }
    return;
  }

  // Small trees are not physically numbered in the field, so we force the
  // stored number blank regardless of what the operator typed. The counter
  // ignores blank-number trees, so the next visible tree continues the
  // sequence.
  if (currentMode().blankSmallNumber &&
      rec.d_cm != null && rec.d_cm <= session.NUMBER_BLANK_D_THRESHOLD) {
    rec.numero = null;
  }

  if (await numberExistsInSession(rec, recordingSession)) {
    showToast(S.TOAST_DUPLICATE_NUMBER(rec.numero));
    return;
  }

  await persistRecord(rec, false, recordingSession);
}


async function onSaveObservation() {
  const rec = currentObservationRecord();
  const validationErrors = validateObservation(rec);
  if (validationErrors.length > 0) {
    if (validationErrors.includes('gps')) {
      renderGpsStatus(State.gps ? State.gps.state() : { fix: null, tier: 'red' });
    }
    return;
  }
  await persistRecord(rec, true, State.session);
}

async function persistRecord(rec, observation, recordingSession) {
  const sessionId = recordingSession.id;
  const row = await (observation ? Store.addObservation : Store.addTree)(State.db, sessionId, rec);
  // Everything below follows a committed insert. Consume the submitted form
  // before fallible preferences, refreshes or backup; never label these as a
  // failed write or invite inserting the same measurement again.
  State.saveLockUntil = Date.now() + SAVE_COOLDOWN_MS;
  if (State.session?.id !== sessionId) return;
  State.session.tree_count = (State.session.tree_count || 0) + 1;
  State.session.last_seq = row.seq;
  State.lastGroup = row.gruppo || '';
  const errors = [];
  const followups = [
    () => resetEntryFields(),
    async () => {
      const updated = await Store.getSession(State.db, sessionId);
      if (State.session?.id === sessionId) State.session = updated;
    },
    () => { if (!observation) localStorage.setItem(IPSO_SPECIES_STORAGE_KEY, rec.specie); },
    () => refreshMapRecords(),
    () => { if (session.shouldBackup(row.seq)) return downloadBackup(row.seq); },
  ];
  for (const followup of followups) {
    if (State.session?.id !== sessionId) break;
    try { await followup(); } catch (e) { errors.push(e.message); }
  }
  if (errors.length) showToast(S.TOAST_SAVE_FOLLOWUP_ERROR(errors.join('; ')));
}

async function numberExistsInSession(rec, recordingSession) {
  if (!Number.isInteger(rec.numero)) return false;
  const trees = await Store.listTrees(State.db, recordingSession.id);
  return Store.numberExists(trees, rec, recordingSession.mode);
}

async function onDeleteTree(treeId) {
  if (!State.session || !Number.isInteger(treeId)) return;
  const sessionId = State.session.id;
  try {
    await Store.deleteTree(State.db, sessionId, treeId);
    State.session = await Store.getSession(State.db, State.session.id);
    const trees = await Store.listTrees(State.db, State.session.id);
    trees.sort((a, b) => a.seq - b.seq);
    const last = trees.length ? trees[trees.length - 1] : null;
    State.lastGroup = last && last.gruppo || '';
    const generation = ++prefillNumberGeneration;
    const next = await computeNextNumberDefault(trees);
    if (prefillNumberIsCurrent(generation, sessionId)) {
      setAutoNumberDefault(next);
    }
    if (State.dataTab === 'groups') renderGroupsView(document.getElementById('data-panel-groups'), trees);
    renderTreesTable(trees);
    State.dataTrees = trees;
    if (State.currentScreen === 'screen-data' && State.dataTab === 'summary') showDataTab('summary');
    updateSaveEnabled();
    refreshMapRecords();
  } catch (e) {
    showToast(S.TOAST_DELETE_ERROR(e.message));
  }
}

function sessionActionBlocked() {
  return !State.session || State.saveInProgress || !!State.editingMark || State.closingSession ||
    State.photoProcessingCount > 0 || !!State.pointRecorder?.editing;
}

function confirmEndSession() {
  if (sessionActionBlocked()) return;
  document.getElementById('end-body').textContent = endBody(State.session, State.session.tree_count);
  showModal('modal-confirm-end');
}

function isPointRecordingMap() {
  return isPointSession() && !State.mapStandalone && !State.mapHistory;
}

function updateSessionActions() {
  const disabled = sessionActionBlocked();
  for (const id of ['btn-end', 'point-end', 'end-pause', 'end-confirm']) {
    document.getElementById(id).disabled = disabled;
  }
  document.getElementById('end-cancel').disabled = State.closingSession;
  document.getElementById('btn-map-back').disabled = isPointRecordingMap() && disabled;
}

async function onPause() {
  if (sessionActionBlocked()) return;
  State.closingSession = true;
  try {
    updateSaveEnabled();
    if (State.pointRecorder) {
      updatePointControls();
      await State.pointRecorder.stop();
    }
    await Store.saveSessionDraft(State.db, State.session.id, recordingDraft());
    stopRecordingSensors();
    releaseWakeLock();
    hideModal('modal-confirm-end');
    showModeScreen();
  } catch (e) {
    showToast(S.TOAST_STATE_SAVE_ERROR(e.message));
  } finally {
    State.closingSession = false;
    if (State.currentScreen === 'screen-rec') updateSaveEnabled();
    else updateSessionActions();
    updatePointControls();
  }
}

async function onEnd() {
  if (sessionActionBlocked()) return;
  State.closingSession = true;
  updateSessionActions();
  hideModal('modal-confirm-end');
  try {
    if (State.pointRecorder) {
      updatePointControls();
      await State.pointRecorder.stop();
    }
    const trees = await Store.listTrees(State.db, State.session.id);
    trees.sort((a, b) => a.seq - b.seq);
    if (trees.length === 0) {
      await closeEmptySession(State.session);
      return;
    }
    // Always download the local CSV first — it is the trust anchor and
    // the operator must not lose data if validation or upload never succeeds.
    let csvText;
    try {
      csvText = downloadFinal(State.session, trees, State.reference);
    } catch (e) {
      showToast(S.TOAST_EXPORT_ERROR(e.message));
      return;
    }
    if (isLocalOnlySession(State.session)) {
      await Store.setSessionStatus(State.db, State.session.id, Store.STATUS_EXPORTED, trees);
      State.session.status = Store.STATUS_EXPORTED;
      stopRecordingSensors();
      releaseWakeLock();
      showUploadDone(trees.length, false);
      return;
    }
    const uploadPayload = upload.buildUploadPayload(
      State.session, trees, State.reference, csvText
    );
    await Store.setSessionPendingUpload(
      State.db, State.session.id, uploadPayload, trees.length
    );
    State.session.status = Store.STATUS_PENDING_UPLOAD;
    State.session.upload_payload = uploadPayload;
    State.session.upload_tree_count = trees.length;
    uploadFlow().enter(State.session.id, uploadPayload, trees.length);
  } catch (e) {
    showToast(S.TOAST_EXPORT_ERROR(e.message));
  } finally {
    State.closingSession = false;
    if (State.currentScreen === 'screen-rec') updateSaveEnabled();
    else updateSessionActions();
    updatePointControls();
  }
}

function downloadFinal(sess, trees, reference) {
  const text = csv.formatFile(sess, trees, reference);
  const name = csv.filename(sess, new Date(), 'final');
  downloadText(text, name);
  return text;
}

// ---------------------------------------------------------------------------
// Map screen
// ---------------------------------------------------------------------------

async function enterMapScreen(returnScreen, options) {
  const standalone = !!(options && options.standalone);
  const history = !!(options && options.history);
  if (!State.session && !standalone && !history) return;
  const allOverlays = IpsoMapLayers.forRegion(State.mapOverlays?.data, null);
  if (standalone && !history && !State.parcelFeatures?.length &&
      !allOverlays.roads.length && !allOverlays.drawings.length) {
    showToast(S.MAP_UNAVAILABLE);
    return;
  }
  if (typeof createOrientationMap === 'undefined') {
    showToast(S.MAP_UNAVAILABLE);
    return;
  }
  State.mapReturnScreen = returnScreen || 'screen-rec';
  State.mapStandalone = standalone || history;
  State.mapHistory = history;
  State.historyMapNeedsFrame = history;
  if (State.mapStandalone && !State.gps) State.lastFix = null;
  State.mapPendingCenterOnFix = false;
  if (State.mapStandalone && !State.gps) {
    startGps();
    State.mapGpsStandalone = true;
  } else {
    State.mapGpsStandalone = false;
  }
  startMapDirection();
  showScreen('screen-map');
  ensureMap();
  try {
    await State.map.ensure();
  } catch (_) {
    showToast(S.MAP_UNAVAILABLE);
    return;
  }
  renderMapParcels();
  renderMapOverlays();
  renderMapSampleAreas();
  await renderMapRecords();
  renderMapPai();
  updateMapPosition();
  updateMapDirection();
  updateMapHeader();
  setTimeout(() => {
    if (State.currentScreen !== 'screen-map' || !State.map?.ready()) return;
    if (State.mapHistory && State.historyTab !== 'map') return;
    State.map.invalidate();
    if (State.mapHistory) {
      if (State.historyMapNeedsFrame) frameMap();
      State.historyMapNeedsFrame = false;
    } else if (State.mapStandalone) frameMap();
    else centerMapOnContext();
  }, 0);
}

function exitMapScreen() {
  if (isPointRecordingMap()) {
    confirmEndSession();
    return;
  }
  stopMapDirection();
  if (State.mapStandalone && State.mapGpsStandalone && State.gps) {
    State.gps.stop();
    State.gps = null;
    State.lastFix = null;
    updateMapPosition();
  }
  State.mapStandalone = false;
  State.mapHistory = false;
  State.mapGpsStandalone = false;
  State.mapPendingCenterOnFix = false;
  showScreen(State.mapReturnScreen || 'screen-rec');
  if (State.currentScreen === 'screen-history') {
    document.getElementById('history-list').scrollTop = State.historyScrollTop;
  }
}

function ensureMap() {
  if (State.map) return;
  State.map = createOrientationMap({
    elementId: 'map',
    locationTools: document.getElementById('map-location-tools'),
    colorCaption: document.getElementById('map-color-caption'),
    formatFeatureLabel: formatParcelText,
    featureName: parcelName,
    formatRecordLabel: formatMapRecordText,
    formatPaiLabel: formatMapPaiText,
    formatSampleAreaLabel: sampleAreaLabel,
    sampleAreaDefaultRadius: upload.DEFAULT_SAMPLE_RADIUS_M,
    paiControlTitle: S.MAP_PAI_TOGGLE,
    getActiveName: currentAutoParcelName,
    getManualName() {
      if (isSamplesMode() && State.override && State.override.getMode() === 'manual') {
        const area = currentSampleArea();
        return area ? area.particella : '';
      }
      return State.override && State.override.getMode() === 'manual'
        ? State.override.getManual()
        : '';
    },
  });
}

function currentMapFeatures() {
  if (!State.parcelFeatures) return [];
  const region = mapSessionRegion();
  if (!region) return State.parcelFeatures;
  return State.parcelFeatures.filter(
    (f) => f.properties && f.properties.layer === region.name
  );
}

function mapSessionRegion() {
  if (State.mapStandalone || !State.session) return null;
  const id = ipsoPositiveInt(State.session[FIELD_REGION_ID]);
  const name = State.session.compresa;
  const region = mapRegionCatalog().find(row => id == null ? row.name === name : row.id === id);
  return region || {id, name};
}

function mapRegionCatalog() {
  return State.reference?.[FIELD_REGIONS] || sessionRegions();
}

function currentMapOverlays() {
  const region = mapSessionRegion();
  return IpsoMapLayers.forRegion(State.mapOverlays?.data, region ? region.id ?? undefined : null);
}

function renderMapOverlays() {
  if (!State.map?.ready()) return;
  const prefs = State.mapLayerPreferences;
  State.map.setParcelsVisible(prefs.parcels);
  State.map.renderOverlays(IpsoMapLayers.visible(currentMapOverlays(), prefs));
}

function mapOverlayStatus() {
  if (!State.mapOverlays) return S.MAP_OVERLAYS_UNAVAILABLE;
  return State.mapOverlaysStale ? S.MAP_OVERLAYS_STALE : '';
}

function mapLayerSettingsContext() {
  const regionNames = !mapSessionRegion()
    ? new Map(mapRegionCatalog().map(region => [region.id, region.name]))
    : null;
  return [currentMapOverlays(), regionNames, mapOverlayStatus()];
}

function openMapLayers() {
  if (State.currentScreen !== 'screen-map' || !State.map?.ready()) return;
  State.mapLayerSettings.open(State.mapLayerPreferences, ...mapLayerSettingsContext());
  showScreen('screen-map-layers');
  document.getElementById('map-layer-parcels').focus();
}

function closeMapLayers(prefs) {
  if (prefs) {
    State.mapLayerPreferences = prefs;
    IpsoMapLayers.save(prefs);
  }
  showScreen('screen-map');
  State.map.invalidate();
  renderMapOverlays();
  renderMapRecords();
  document.getElementById('btn-map-layers').focus();
}

function renderMapParcels() {
  if (!State.map || !State.map.ready()) return;
  State.map.renderParcels(currentMapFeatures());
}

function refreshMapParcels() {
  if (State.currentScreen !== 'screen-map') return;
  renderMapParcels();
}

function renderMapSampleAreas() {
  if (!State.map || !State.map.ready()) return;
  const enabled = State.session && State.session.mode === IpsoModes.SAMPLES;
  State.map.renderSampleAreas(enabled ? sampleAreasForCurrentSurvey() : [], enabled);
}

function refreshMapSampleAreas() {
  if (State.currentScreen !== 'screen-map') return;
  renderMapSampleAreas();
}

async function renderMapRecords() {
  if (!State.map || !State.map.ready()) return;
  const generation = ++State.mapRecordGeneration;
  State.mapPointSessionId = null;
  updateMapColorControls();
  if (State.mapHistory) {
    const trees = State.historyDetail && State.historyDetail[FIELD_TREES] || [];
    State.mapRecords = trees;
    State.map.renderRecords(trees, {popup:true, colorForRecord:mapRecordColorer(trees)});
    return;
  }
  if (!State.session) {
    State.mapRecords = [];
    State.map.renderRecords([]);
    return;
  }
  try {
    const sessionId = State.session.id;
    const kind = isObservationMode() ? 'observation' : isPointSession() ? 'point' : 'tree';
    const records = await Store.listTrees(State.db, sessionId);
    if (State.session?.id !== sessionId || State.mapHistory || generation !== State.mapRecordGeneration) return;
    records.sort((a, b) => a.seq - b.seq);
    State.mapRecords = records;
    State.mapPointSessionId = kind === 'point' ? sessionId : null;
    const colorForRecord = mapRecordColorer(records);
    State.map.renderRecords(records, {kind, popup:!!colorForRecord, colorForRecord});
  } catch (e) {
    showToast(S.TOAST_MAP_POINTS_LOAD_ERROR(e.message));
  }
}

function markMapColorKey() {
  if (State.mapHistory) return State.historyDetail?.kind === IPSO_HISTORY_MARK
    ? 'history:' + State.historyDetail.id : null;
  return !State.mapStandalone && State.session && activeMode().id === IpsoModes.MARTELLATE
    ? 'session:' + State.session.id : null;
}

function mapRecordColorer(records) {
  const key = markMapColorKey();
  return key ? IpsoPalette.markColorer(records, State.reference,
    mapGroupsAvailable() && State.mapColorModes.get(key) === 'group' ? 'group' : 'species') : null;
}

function mapGroupsAvailable() {
  return !State.mapHistory || (State.historyDetail?.trees || []).every(tree => typeof tree.group === 'string');
}

function updateMapColorControls() {
  const key = markMapColorKey();
  const available = mapGroupsAvailable();
  const groups = key && available && State.mapColorModes.get(key) === 'group';
  const button = document.getElementById('btn-map-colors');
  document.getElementById('map-color-control').hidden = button.hidden = !key;
  button.disabled = !available;
  button.title = !available ? S.HISTORY_GROUPS_UNAVAILABLE
    : groups ? S.MAP_COLOR_TO_SPECIES : S.MAP_COLOR_TO_GROUP;
  button.setAttribute('aria-pressed', groups ? 'true' : 'false');
  const caption = document.getElementById('map-color-caption');
  caption.hidden = !key;
  caption.textContent = groups ? S.MAP_COLORS_GROUP : S.MAP_COLORS_SPECIES;
}

function toggleMapColors() {
  const key = markMapColorKey();
  if (!key || !State.map?.ready() || !mapGroupsAvailable()) return;
  State.mapColorModes.set(key, State.mapColorModes.get(key) === 'group' ? 'species' : 'group');
  updateMapColorControls();
  State.map.setRecordColors(mapRecordColorer(State.mapRecords));
}

function refreshMapRecords() {
  if (State.currentScreen !== 'screen-map') return;
  renderMapRecords();
}

function renderMapPai() {
  if (!State.map || !State.map.ready()) return;
  const enabled = State.session && State.session.mode === IpsoModes.FREE_SURVEY;
  const records = enabled ? currentMapPaiRecords() : [];
  State.map.renderPai(records, enabled, currentPaiSpeciesColors());
}

function currentMapPaiRecords() {
  if (!State.reference || !State.reference[IPSO_REF_PAI] || !State.session) return [];
  const rows = State.reference[IPSO_REF_PAI][IPSO_REF_PRESERVED_TREES] || [];
  return rows.filter((r) => r && r.compresa === State.session.compresa);
}

function currentPaiSpeciesColors() {
  const rows = State.reference && State.reference[IPSO_REF_SPECIES] || [];
  return IpsoPalette.speciesColorById(rows);
}

function formatMapRecordText(rec) {
  if (!rec) return '';
  if (State.mapHistory) return formatHistoryMapRecordText(rec);
  if (isPointSession()) return rec.note || (rec.segment ? S.TRACE : S.POINT);
  if (isObservationMode()) {
    const text = rec[FIELD_TEXT] || '';
    const cats = Array.isArray(rec[FIELD_CATEGORIES])
      ? rec[FIELD_CATEGORIES].join(', ') : '';
    return [text, cats].filter((v) => v).join(' · ');
  }
  const bits = [];
  if (Number.isInteger(rec.numero)) bits.push('n. ' + rec.numero);
  if (rec.specie) bits.push(rec.specie);
  if (activeMode().id === IpsoModes.MARTELLATE) bits.push(mapGroupLabel(rec.gruppo));
  if (rec.d_cm != null) bits.push('D=' + rec.d_cm);
  if (rec.h_m != null) bits.push('h=' + rec.h_m);
  return bits.join(' · ');
}

function formatHistoryMapRecordText(rec) {
  if (!rec) return '';
  const bits = [];
  if (rec[FIELD_SPECIES]) bits.push(rec[FIELD_SPECIES]);
  if (State.historyDetail?.kind === IPSO_HISTORY_MARK && typeof rec.group === 'string') {
    bits.push(mapGroupLabel(rec.group));
  }
  if (rec[FIELD_D_CM] != null) {
    bits.push(S.HISTORY_TREE_DIAMETER(IpsoFormat.fmtInt(rec[FIELD_D_CM])));
  }
  bits.push(rec[FIELD_H_M] != null
    ? S.HISTORY_TREE_HEIGHT(IpsoFormat.fmtDecimal2(rec[FIELD_H_M]))
    : S.HISTORY_TREE_HEIGHT_MISSING);
  return bits.join(' · ');
}

function mapGroupLabel(group) {
  return group ? S.MAP_RECORD_GROUP(group) : S.GROUP_UNASSIGNED;
}

function formatMapPaiText(rec) {
  if (!rec) return '';
  const bits = [S.MODE_PAI];
  if (Number.isInteger(rec.number)) bits.push('n. ' + rec.number);
  const species = speciesNameById(rec.species_id);
  if (species) bits.push(species);
  if (rec.particella) bits.push(rec.particella);
  if (rec.d_cm != null) bits.push('D=' + rec.d_cm);
  if (rec.h_m != null) bits.push('h=' + rec.h_m);
  return bits.join(' · ');
}

function speciesNameById(id) {
  const rows = State.reference && State.reference[IPSO_REF_SPECIES] || [];
  const found = rows.find((sp) => sp && sp.id === id);
  return found ? found.common : '';
}

function updateMapPosition() {
  if (State.map && State.map.ready()) State.map.updatePosition(State.lastFix);
}

function updateMapDirection() {
  if (State.map && State.map.ready() && State.map.updateHeading) {
    State.map.updateHeading(State.heading);
  }
}

function startMapDirection() {
  if (typeof createDirection === 'undefined') return;
  if (!State.direction) {
    State.direction = createDirection((heading) => {
      State.heading = heading;
      updateMapDirection();
    });
  }
  State.direction.start();
  State.heading = State.direction.heading();
  updateMapDirection();
}

function stopMapDirection() {
  if (State.direction) State.direction.stop();
  State.heading = null;
  updateMapDirection();
}

function centerMapOnContext() {
  if (!State.map || !State.map.ready()) return;
  const ok = State.map.center({
    fix: State.lastFix,
    sampleArea: currentSampleArea(),
    committedFeature: State.locator ? State.locator.getCommitted() : null,
  });
  if (!ok && !fitMapOverlays()) showToast(S.MAP_NO_GEOMETRY);
}

function centerMapOnPosition() {
  if (!State.map?.ready()) return;
  State.mapPendingCenterOnFix = !State.lastFix;
  if (State.lastFix) State.map.center({fix: State.lastFix});
  else showToast(S.MAP_WAITING);
}

function frameMap() {
  if (!State.map?.ready()) return;
  State.mapPendingCenterOnFix = false;
  if (State.mapHistory && State.map.fitRecords(State.historyDetail?.[FIELD_TREES])) return;
  if (isPointRecordingMap() && State.map.fitRecords(State.mapRecords)) return;
  if (!State.map.center() && !fitMapOverlays()) showToast(S.MAP_NO_GEOMETRY);
}

function fitMapOverlays() {
  const {roads, drawings} = currentMapOverlays();
  return State.map.fitFeatures([...roads, ...drawings]);
}

function updateMapHeader() {
  const details = document.getElementById('map-details');
  const title = document.getElementById('map-title');
  const sub = document.getElementById('map-sub');
  if (!details || !title || !sub) return;
  details.hidden = !(State.mapHistory && State.historyDetail);
  if (State.mapHistory && State.historyDetail) {
    title.textContent = State.historyDetail[FIELD_LABEL];
    title.hidden = false;
    sub.textContent = S.HISTORY_MAP_COUNTS(
      State.historyDetail[FIELD_MAPPED_TREE_COUNT],
      State.historyDetail[FIELD_TREE_COUNT]
    );
    return;
  }
  title.textContent = '';
  title.hidden = true;
  sub.textContent = '';
}

// ---------------------------------------------------------------------------
// Visualizza dati raccolti screen
// ---------------------------------------------------------------------------

async function enterDataScreen(view = 'list') {
  if (!State.session || isPointSession() || State.closingSession || State.saveInProgress || State.pointRecorder?.editing) return;
  const sessionId = State.session.id;
  let trees;
  try {
    trees = await Store.listTrees(State.db, State.session.id);
  } catch (e) {
    showToast(S.TOAST_DATA_LOAD_ERROR(e.message));
    return;
  }
  if (State.session?.id !== sessionId) return;
  trees.sort((a, b) => a.seq - b.seq);
  State.dataTab = view;
  State.dataSessionId = sessionId;
  State.dataTrees = trees;

  if (isObservationMode()) renderObservationsTable(trees);
  else renderTreesTable(trees);
  showScreen('screen-data');
}

function exitDataScreen() {
  showScreen('screen-rec');
}

function hasDataSummary() {
  return !!State.session && [IpsoModes.MARTELLATE, IpsoModes.SAMPLES, IpsoModes.FREE_SURVEY]
    .includes(activeMode().id);
}

function destroyDataSummary() {
  State.dataSummary?.destroy();
  State.dataSummary = null;
}

function showDataTab(view) {
  if (view === 'summary' && !hasDataSummary()) view = 'list';
  if (view === 'groups' && activeMode().id !== IpsoModes.MARTELLATE) view = 'list';
  State.dataTab = view;
  document.getElementById('data-title').textContent = view === 'summary' ? S.DATA_SUMMARY_TAB : view === 'groups' ? S.DATA_GROUPS : S.REC_LIST;
  document.getElementById('data-trees-h').hidden = !isPointSession();
  for (const name of ['list', 'summary', 'groups']) {
    const panel = document.getElementById('data-panel-' + name);
    panel.hidden = name !== view;
    panel.setAttribute('role', 'region');
    panel.setAttribute('aria-labelledby', 'data-title');
  }
  if (view !== 'summary') destroyDataSummary();
  if (view === 'groups') return renderGroupsView(document.getElementById('data-panel-groups'), State.dataTrees);
  if (view !== 'summary') return;
  State.dataSummary ||= createDendrometrySummary(document.getElementById('data-panel-summary'));
  return State.dataSummary.render(State.dataTrees, State.reference);
}


function sampleAreaTextForTree(tree) {
  if (!tree || !Number.isInteger(tree[FIELD_SAMPLE_AREA_ID])) return tree && tree.particella || '';
  const area = sampleAreaById(tree[FIELD_SAMPLE_AREA_ID]);
  return area ? sampleAreaLabel(area) : (tree.particella || '');
}

function renderObservationsTable(rows) {
  const tbl = document.getElementById('data-trees-table');
  tbl.className = 'data-table observation-table';
  tbl.replaceChildren();
  if (!rows.length) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 2;
    td.className = 'empty';
    td.textContent = S.DATA_EMPTY_OBSERVATIONS;
    tr.appendChild(td);
    tbl.appendChild(tr);
    return;
  }
  const tbody = document.createElement('tbody');
  for (const row of rows) {
    const tr = document.createElement('tr');
    const cardTd = document.createElement('td');
    cardTd.className = 'observation-card-cell';
    cardTd.appendChild(observationDataCard(row));
    const deleteTd = document.createElement('td');
    deleteTd.className = 'tree-delete observation-delete';
    const deleteBtn = document.createElement('button');
    deleteBtn.className = 'tree-delete-btn';
    deleteBtn.type = 'button';
    deleteBtn.title = S.DATA_DELETE_OBSERVATION;
    deleteBtn.setAttribute('aria-label', S.DATA_DELETE_OBSERVATION);
    deleteBtn.appendChild(trashIcon());
    deleteBtn.addEventListener('click', () => onDeleteTree(row.id));
    deleteTd.appendChild(deleteBtn);
    tr.appendChild(cardTd);
    tr.appendChild(deleteTd);
    tbody.appendChild(tr);
  }
  tbl.appendChild(tbody);
}

function observationDataCard(row) {
  const card = document.createElement('div');
  card.className = 'observation-card';
  const title = document.createElement('div');
  title.className = 'observation-card-title';
  title.textContent = row[FIELD_TEXT] || S.DATA_EMPTY_OBSERVATIONS;
  card.appendChild(title);

  const photos = Array.isArray(row[FIELD_PHOTOS]) ? row[FIELD_PHOTOS] : [];
  const categories = Array.isArray(row[FIELD_CATEGORIES])
    ? row[FIELD_CATEGORIES].join(', ') : '';
  const coords = row.lat == null || row.lon == null
    ? '' : IpsoFormat.fmtCoord(row.lat) + ' ' + IpsoFormat.fmtCoord(row.lon);
  const meta = [
    ['#', row.seq],
    [S.DATA_COL_CATEGORIES, categories],
    [S.DATA_COL_PHOTOS, photos.length],
    [S.DATA_COL_COORDS, coords],
  ];
  for (const [label, value] of meta) {
    if (value == null || value === '') continue;
    const line = document.createElement('div');
    line.className = 'observation-card-meta';
    const key = document.createElement('span');
    key.className = 'observation-card-key';
    key.textContent = label;
    const val = document.createElement('span');
    val.textContent = String(value);
    line.appendChild(key);
    line.appendChild(val);
    card.appendChild(line);
  }
  return card;
}

function renderTreesTable(trees) {
  const tbl = document.getElementById('data-trees-table');
  tbl.className = 'data-table tree-table' + (activeMode().id === IpsoModes.MARTELLATE ? ' editable-mark-table' : '');
  tbl.replaceChildren();
  if (!trees.length) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = activeMode().id === IpsoModes.MARTELLATE ? 7 : 6;
    td.className = 'empty';
    td.textContent = S.DATA_EMPTY;
    tr.appendChild(td);
    tbl.appendChild(tr);
    return;
  }
  const showGroup = activeMode().id === IpsoModes.MARTELLATE;
  const speciesColor = showGroup ? IpsoPalette.markColorer(trees, State.reference, 'species') : null;
  const colgroup = document.createElement('colgroup');
  const colClasses = [
    'col-number', ...(showGroup ? ['col-gruppo'] : []), 'col-specie', 'col-particella',
    'col-d', 'col-h', 'col-delete',
  ];
  for (const cls of colClasses) {
    const col = document.createElement('col');
    col.className = cls;
    colgroup.appendChild(col);
  }
  tbl.appendChild(colgroup);
  const thead = document.createElement('thead');
  const trh = document.createElement('tr');
  const headers = [
    { label: S.DATA_COL_NUMBER, cls: 'num' },
    ...(showGroup ? [{ label: S.DATA_COL_GRUPPO, cls: '' }] : []),
    { label: S.DATA_COL_SPECIE, cls: '' },
    { label: S.DATA_COL_PARTICELLA, cls: '' },
    { label: S.DATA_COL_D, cls: 'num' },
    { label: S.DATA_COL_H, cls: 'num' },
    { label: '', cls: 'tree-delete' },
  ];
  for (const h of headers) {
    const th = document.createElement('th');
    th.textContent = h.label;
    if (h.cls) th.className = h.cls;
    trh.appendChild(th);
  }
  thead.appendChild(trh);
  tbl.appendChild(thead);
  const tbody = document.createElement('tbody');
  for (const t of trees) {
    const tr = document.createElement('tr');
    const cells = [
      { v: t.numero == null ? '' : '' + t.numero, cls: 'num tree-number' },
      ...(showGroup ? [{ v: t.gruppo || '', cls: 'tree-group' }] : []),
      { v: t.specie || '', cls: 'tree-species' },
      { v: isSamplesMode() ? sampleAreaTextForTree(t) : (t.particella || ''), cls: 'tree-parcel' },
      { v: t.d_cm == null ? '' : '' + t.d_cm, cls: 'num tree-d' },
      { v: t.h_m == null ? '' : '' + t.h_m, cls: 'num tree-h' },
    ];
    for (const c of cells) {
      const td = document.createElement('td');
      td.textContent = c.v;
      if (c.cls) td.className = c.cls;
      if (showGroup && c.cls === 'tree-group') {
        setColorLabel(td, t.gruppo || S.DATA_MISSING, IpsoPalette.groupColor(t.gruppo));
        td.title = t.gruppo || S.GROUP_UNASSIGNED;
      }
      if (showGroup && c.cls === 'tree-species') setColorLabel(td, c.v, speciesColor(t));
      tr.appendChild(td);
    }
    const deleteTd = document.createElement('td');
    deleteTd.className = 'tree-delete';
    const deleteBtn = document.createElement('button');
    deleteBtn.className = 'tree-delete-btn';
    deleteBtn.type = 'button';
    deleteBtn.title = S.DATA_DELETE_TREE;
    deleteBtn.setAttribute('aria-label', S.DATA_DELETE_TREE);
    deleteBtn.appendChild(trashIcon());
    deleteBtn.addEventListener('click', () => onDeleteTree(t.id));
    if (showGroup) {
      const editBtn = mkBtn('', 'tree-edit-btn', () => openMarkEditor(t));
      editBtn.title = S.EDIT_MARK;
      editBtn.setAttribute('aria-label', S.EDIT_MARK);
      const icon = document.createElement('img');
      icon.src = '/static/base/img/icons/pencil.webp'; icon.alt = '';
      editBtn.appendChild(icon);
      deleteTd.appendChild(editBtn);
    }
    deleteTd.appendChild(deleteBtn);
    tr.appendChild(deleteTd);
    tbody.appendChild(tr);
  }
  tbl.appendChild(tbody);
}

function setColorLabel(cell, label, color) {
  cell.textContent = label;
  cell.title = label;
  const dot = document.createElement('span');
  dot.className = 'ipso-color-dot';
  dot.setAttribute('aria-hidden', 'true');
  dot.style.setProperty('--ipso-dot-color', color);
  cell.prepend(dot);
}

function trashIcon() {
  const icon = document.createElement('img');
  icon.src = '/static/base/img/icons/trash.webp';
  icon.alt = '';
  return icon;
}

async function downloadBackup(seq) {
  const trees = await Store.listTrees(State.db, State.session.id);
  trees.sort((a, b) => a.seq - b.seq);
  const text = csv.formatFile(State.session, trees, State.reference);
  const name = csv.filename(State.session, new Date(), 'backup', seq);
  downloadText(text, name);
  showToast(isObservationMode()
    ? S.BACKUP_SAVED_OBSERVATIONS(seq)
    : S.BACKUP_SAVED(seq));
}

// ---------------------------------------------------------------------------
// Upload screen
// ---------------------------------------------------------------------------

function wireUpload() {
  uploadFlow().wire();
}

let uploadFlowInstance = null;
function uploadFlow() {
  if (!uploadFlowInstance) {
    uploadFlowInstance = createUploadFlow({
      db: () => State.db,
      uploadToken: () => State.bearerToken,
      reference: () => State.reference,
      uploadMaxBytes: () => upload.uploadMaxBytes(State.reference),
      stopRecording: stopRecordingSensors,
      acquireWakeLock,
      releaseWakeLock,
      showScreen,
      showToast,
      showDone: showUploadDone,
    });
  }
  return uploadFlowInstance;
}

function stopRecordingSensors() {
  State.pointRecorder = null;
  stopMapDirection();
  if (State.gps) {
    State.gps.stop();
    State.gps = null;
  }
}


async function closeEmptySession(sess) {
  await Store.setSessionStatus(State.db, sess.id, Store.STATUS_ABANDONED);
  if (State.session && State.session.id === sess.id) {
    State.session.status = Store.STATUS_ABANDONED;
  }
  stopRecordingSensors();
  releaseWakeLock();
  document.getElementById('done-title').textContent = S.DONE_EMPTY_TITLE;
  document.getElementById('done-body').textContent =
    isPointSession(sess) ? S.EMPTY_POINTS :
      isObservationSession(sess) ? S.DONE_EMPTY_BODY_OBSERVATIONS : S.DONE_EMPTY_BODY;
  showScreen('screen-done');
}

function showUploadDone(treeCount, uploaded) {
  document.getElementById('done-title').textContent = S.DONE_TITLE;
  document.getElementById('done-body').textContent = uploaded
    ? uploadDoneBody(State.session, treeCount)
    : doneBody(State.session, treeCount);
  showScreen('screen-done');
}

// ---------------------------------------------------------------------------
// Done screen
// ---------------------------------------------------------------------------

function wireDone() {
  document.getElementById('btn-new-session').addEventListener('click', () => {
    if (State.gps) { State.gps.stop(); State.gps = null; }
    document.getElementById('pre-form').reset();
    populateOperator();
    populateRegionOptions();
    populateSampleSurveyOptions();
    showModeScreen();
  });
}

// ---------------------------------------------------------------------------
// Resume modal
// ---------------------------------------------------------------------------

function wireResumeDiscardModal() {
  if (State.resumeDiscardModalWired) return;
  const title = document.getElementById('discard-title');
  const body = document.getElementById('discard-body');
  const cancel = document.getElementById('discard-cancel');
  const confirm = document.getElementById('discard-confirm');
  if (!title || !body || !cancel || !confirm) return;
  title.textContent = S.RESUME_DISCARD_TITLE;
  body.textContent = S.RESUME_DISCARD_CONFIRM;
  cancel.textContent = S.CANCEL;
  confirm.textContent = S.RESUME_DISCARD;
  cancel.addEventListener('click', hideResumeDiscardModal);
  confirm.addEventListener('click', confirmResumeDiscard);
  State.resumeDiscardModalWired = true;
}

function showResumeDiscardModal(session, sessions) {
  wireResumeDiscardModal();
  State.pendingResumeDiscard = { session, sessions };
  showModal('modal-confirm-discard');
}

function hideResumeDiscardModal() {
  State.pendingResumeDiscard = null;
  hideModal('modal-confirm-discard');
}

async function confirmResumeDiscard() {
  const pending = State.pendingResumeDiscard;
  if (!pending) return;
  const { session: sess, sessions } = pending;
  State.pendingResumeDiscard = null;
  await Store.setSessionStatus(State.db, sess.id, Store.STATUS_ABANDONED);
  sess.status = Store.STATUS_ABANDONED;
  hideModal('modal-confirm-discard');
  showResumeModal(sessions);
}

function showResumeModal(sessions) {
  sessions = startupActionSessions(sessions);
  if (sessions.length === 0) {
    hideModal('modal-resume');
    showModeScreen();
    return;
  }

  // Mixed list: STATUS_OPEN sessions need resume/export/discard; new
  // STATUS_PENDING_UPLOAD sessions need carica-ora / mantieni-solo-locale.
  const hasUpload = sessions.some(
    (s) => s.status === Store.STATUS_PENDING_UPLOAD
  );
  const hasOpen = sessions.some(
    (s) => s.status === Store.STATUS_OPEN
  );
  const hasActive = hasUpload || hasOpen;
  document.getElementById('resume-title').textContent = hasActive
    ? (hasUpload && !hasOpen ? S.UPLOAD_RESUME_TITLE : S.RESUME_TITLE)
    : S.RESUME_ARCHIVE_TITLE;
  document.getElementById('resume-body').textContent = hasActive
    ? S.RESUME_BODY
    : S.RESUME_ARCHIVE_BODY;

  const list = document.getElementById('resume-list');
  list.replaceChildren();
  const footer = document.getElementById('resume-footer');
  if (footer) footer.replaceChildren();
  for (const s of sessions) {
    const li = document.createElement('li');
    li.className = 'resume-item';
    const meta = document.createElement('div');
    meta.className = 'resume-meta';
    meta.textContent =
      formatItalianDate(s.data) + ' · ' + S.where(s) +
      ' · ' + (s.operatore || '—') + ' · ' +
      countLabel(s, s.tree_count || 0) + sessionStatusSuffix(s);
    li.appendChild(meta);

    const actions = document.createElement('div');
    actions.className = 'resume-actions';
    if (s.status === Store.STATUS_PENDING_UPLOAD) {
      const carica = mkBtn(S.UPLOAD_RESUME_DO_NOW, 'btn-primary', async () => {
        try {
          const { uploadPayload, treeCount } = await pendingUploadPayload(s);
          if (!uploadPayload) return;
          hideModal('modal-resume');
          State.session = s;
          setMode(s.mode);
          uploadFlow().enter(s.id, uploadPayload, treeCount);
        } catch (e) {
          showToast(S.TOAST_EXPORT_ERROR(e.message));
        }
      });
      const local = mkBtn(S.UPLOAD_RESUME_KEEP_LOCAL, 'btn-secondary', async () => {
        await Store.setSessionUploadStatus(State.db, s.id, Store.UPLOAD_STATUS_LOCAL_ONLY);
        await Store.setSessionStatus(State.db, s.id, Store.STATUS_EXPORTED);
        s.upload_status = Store.UPLOAD_STATUS_LOCAL_ONLY;
        s.status = Store.STATUS_EXPORTED;
        showResumeModal(sessions);
      });
      actions.appendChild(carica);
      actions.appendChild(local);
    } else if (s.status === Store.STATUS_OPEN) {
      const resume = mkBtn(S.RESUME_RESUME, 'btn-primary', () => resumeSession(s.id));
      const exp = mkBtn(S.RESUME_EXPORT, 'btn-secondary', async () => {
        try {
          const trees = await Store.listTrees(State.db, s.id);
          trees.sort((a, b) => a.seq - b.seq);
          downloadFinal(s, trees, State.reference);
          await Store.setSessionStatus(State.db, s.id, Store.STATUS_EXPORTED, trees);
          s.status = Store.STATUS_EXPORTED;
          showResumeModal(sessions);
        } catch (e) {
          showToast(S.TOAST_EXPORT_ERROR(e.message));
        }
      });
      const discard = mkBtn(S.RESUME_DISCARD, 'btn-danger', () => {
        showResumeDiscardModal(s, sessions);
      });
      actions.appendChild(resume);
      actions.appendChild(exp);
      actions.appendChild(discard);
    } else {
      const exp = mkBtn(S.RESUME_EXPORT, 'btn-secondary', async () => {
        try {
          const trees = await Store.listTrees(State.db, s.id);
          trees.sort((a, b) => a.seq - b.seq);
          downloadFinal(s, trees, State.reference);
        } catch (e) {
          showToast(S.TOAST_EXPORT_ERROR(e.message));
        }
      });
      actions.appendChild(exp);
    }
    li.appendChild(actions);
    list.appendChild(li);
  }
  if (!hasActive && footer) {
    footer.appendChild(mkBtn(S.RESUME_CLOSE, 'btn-primary', () => {
      hideModal('modal-resume');
      showModeScreen();
    }));
  }
  showModal('modal-resume');
}

function startupActionSessions(sessions) {
  return (sessions || []).filter(sessionNeedsStartupAction);
}

function sessionNeedsStartupAction(s) {
  return !!s && (
    s.status === Store.STATUS_OPEN ||
    s.status === Store.STATUS_PENDING_UPLOAD
  );
}

async function pendingUploadPayload(s) {
  if (s.upload_payload) {
    const csvText = s.upload_payload[FIELD_CSV_TEXT] || '';
    if (csvText) {
      downloadText(csvText, csv.filename(s, new Date(), 'final'));
    }
    const records = Array.isArray(s.upload_payload[RECORDS])
      ? s.upload_payload[RECORDS] : [];
    let payload = s.upload_payload;
    if (!payload.page_ends) {
      const ends = upload.planUploadPages(payload, State.reference);
      if (ends.length > 1) payload = await Store.freezePendingPayload(State.db, s.id, payload, ends);
    }
    return {
      uploadPayload: payload,
      treeCount: Number.isInteger(s.upload_tree_count)
        ? s.upload_tree_count : records.length,
    };
  }

  // Legacy pending-upload rows predate stored payloads. Fall back to the old
  // rebuild path, but new pending uploads persist and replay the exact payload.
  const trees = await Store.listTrees(State.db, s.id);
  trees.sort((a, b) => a.seq - b.seq);
  if (trees.length === 0) {
    hideModal('modal-resume');
    State.session = s;
    setMode(s.mode);
    await closeEmptySession(s);
    return { uploadPayload: null, treeCount: 0 };
  }
  let csvText;
  try {
    csvText = downloadFinal(s, trees, State.reference);
  } catch (e) {
    showToast(S.TOAST_EXPORT_ERROR(e.message));
    return { uploadPayload: null, treeCount: 0 };
  }
  const payload = upload.buildUploadPayload(s, trees, State.reference, csvText);
  return {
    uploadPayload: await Store.freezePendingPayload(State.db, s.id, payload, payload.page_ends || []),
    treeCount: trees.length,
  };
}

function sessionStatusSuffix(s) {
  if (s.status === Store.STATUS_EXPORTED) return ' · ' + S.RESUME_STATUS_EXPORTED;
  if (s.status === Store.STATUS_ABANDONED) return ' · ' + S.RESUME_STATUS_ABANDONED;
  return '';
}

function mkBtn(label, klass, handler) {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = klass;
  b.textContent = label;
  b.addEventListener('click', handler);
  return b;
}

function formatItalianDate(ymd) {
  try { return csv.formatDate(ymd); } catch (_) { return ymd; }
}

// ---------------------------------------------------------------------------
// UI primitives
// ---------------------------------------------------------------------------

function showScreen(id) {
  if (State.currentScreen === 'screen-data' && id !== 'screen-data') destroyDataSummary();
  if (id !== 'screen-map') destroyHistorySummary();
  State.currentScreen = id;
  const pointMap = isPointRecordingMap();
  document.getElementById('screen-map').classList.toggle('point-recording', pointMap);
  document.getElementById('point-controls').hidden = !pointMap;
  if (pointMap) updatePointViewport();
  updateAppBar(id);
  document.getElementById('app-footer').hidden = id !== 'screen-mode';
  if (!['screen-map', 'screen-map-layers', 'screen-rec', 'screen-data'].includes(id)) {
    document.getElementById('gps-warning').hidden = true;
  }
  for (const el of document.querySelectorAll('main > section.screen')) {
    el.hidden = el.id !== id;
  }
  if (id === 'screen-data') showDataTab(State.dataTab);
  if (id === 'screen-map') showHistoryTab(State.historyTab);
  reloadAppOnLanding();
}

function updateAppBar(screen) {
  const isMap = screen === 'screen-map' || screen === 'screen-map-layers';
  let section = '';
  let name = '';
  if (screen === 'screen-history' || (isMap && State.mapHistory)) {
    section = S.MODE_HISTORY;
  } else if (isMap && State.mapStandalone) {
    section = S.MODE_MAP;
  } else if (screen !== 'screen-mode') {
    const mode = activeMode();
    section = mode.freeSurvey ? S.APP_FREE_SURVEY_TITLE : modeStringFor(mode, 'labelKey', '');
    if (State.session && mode.id === IpsoModes.POINTS) {
      name = State.session.point_set_name || '';
    } else if (State.session && mode.id === IpsoModes.SAMPLES) {
      const surveyId = State.session[FIELD_SURVEY_ID] ?? currentSampleSurveyId();
      section = sampleSurveys().find(row => row[FIELD_SURVEY_ID] === surveyId)?.name
        || State.session.survey_name || S.MODE_SAMPLES;
    }
  }
  document.getElementById('sub-status').hidden = !section;
  document.getElementById('app-section').textContent = section;
  const sessionLabel = document.getElementById('app-session');
  sessionLabel.textContent = name;
  sessionLabel.hidden = !name;
}

function showModal(id) {
  document.getElementById(id).classList.remove('hidden');
}
function hideModal(id) {
  document.getElementById(id).classList.add('hidden');
}

let toastTimer = null;
function showToast(msg, ms) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.remove('hidden');
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.add('hidden'), ms || 2500);
}

function showBanner(msg) {
  const b = document.getElementById('banner-storage');
  b.textContent = msg;
  b.classList.remove('hidden');
}

function showReferenceWarning(msg) {
  const b = document.getElementById('banner-reference');
  b.textContent = msg;
  b.classList.remove('hidden');
}

function hideReferenceWarning() {
  document.getElementById('banner-reference').classList.add('hidden');
}

// ---------------------------------------------------------------------------
// Kickoff
// ---------------------------------------------------------------------------

window.addEventListener('DOMContentLoaded', () => {
  boot().catch((e) => showToast(S.TOAST_BOOT_ERROR(e.message)));
});
