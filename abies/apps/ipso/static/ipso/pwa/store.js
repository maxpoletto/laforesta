// IndexedDB wrapper for ipso.
//
// One database (`ipso`), three object stores:
//   sessions   keyPath id (uuid string), index by_status
//   trees      keyPath id (autoIncrement), indexes by_session, by_session_seq
//   meta       keyPath key
//
// All write helpers return a Promise that resolves on `tx.oncomplete`, never
// on `req.onsuccess`. This is the "synchronously before UI advances"
// guarantee in the plan: UI handlers `await` these helpers, and the await
// only returns once the data is durable.
'use strict';

if (typeof module !== 'undefined' && typeof require !== 'undefined' &&
    typeof UPLOAD_SCHEMA_VERSION === 'undefined') {
  Object.assign(globalThis, require('./constants.js'));
}

if (typeof module !== 'undefined' && typeof require !== 'undefined' &&
    typeof S === 'undefined') {
  Object.assign(globalThis, require('./strings_it.js'));
}

const DB_NAME = 'ipso';
// Bumped each time the on-disk row shape changes. IndexedDB tolerates
// missing/extra fields without a structural change, so the bump is the
// contract for "this code wrote/read vN-shaped rows" — not a migration
// trigger at the moment.
const SCHEMA_VERSION = 11;

const STORE_SESSIONS = 'sessions';
const STORE_TREES = 'trees';
const STORE_META = 'meta';

// Last-good protected resources used to cold-start the PWA without a network.
// The service worker deliberately does not cache bearer-protected responses;
// these application-owned snapshots live alongside the durable field data and
// are replaced only after app-level validation succeeds.
const META_KEY_REFERENCE = 'boot:reference';
const META_KEY_TERRENI = 'boot:terreni';
const META_KEY_MAP_OVERLAYS = 'boot:map-overlays';
const META_KEY_HISTORY_PREFIX = 'history:';

// Mark counters use next_number:harvest:<intervention>:<normalized operator>.
// Old next_number:martellate:<operator> values cannot identify an intervention
// and are deliberately ignored. Known saved sessions seed scoped counters.
const META_KEY_NEXT_NUMBER_PREFIX = 'next_number:';
const DEFAULT_NUMBER_MODE = IPSO_MODE_MARTELLATE;

const STATUS_OPEN = 'open';
const STATUS_PENDING_UPLOAD = 'pending_upload';
const STATUS_EXPORTED = 'exported';
const STATUS_ABANDONED = 'abandoned';

// upload_status enum (orthogonal to session status). Null on OPEN sessions
// and on pre-v5 rows.
const UPLOAD_STATUS_UPLOADED = 'uploaded';
const UPLOAD_STATUS_LOCAL_ONLY = 'local_only';

function isResumableStatus(s) {
  return s === STATUS_OPEN || s === STATUS_PENDING_UPLOAD;
}

function isTerminalStatus(s) {
  return s === STATUS_EXPORTED || s === STATUS_ABANDONED;
}

function isRecoverableStatus(s) {
  return isResumableStatus(s) || isTerminalStatus(s);
}

// Normalize the operator component of a scoped key: " Mario Rossi " and
// "mario rossi" share a counter within the same intervention.
function normalizeOperator(s) {
  return typeof s === 'string' ? s.trim().toLowerCase() : '';
}

function markInterventionId(sess) {
  if (!sess || (sess.mode || DEFAULT_NUMBER_MODE) !== IPSO_MODE_MARTELLATE) return null;
  const snapshot = sess.harvest_item?.id;
  const match = /^harvest:([1-9][0-9]*)$/.exec(sess.work_package_id || '');
  const hint = match ? Number(match[1]) : null;
  const valid = id => Number.isSafeInteger(id) && id > 0;
  if (snapshot != null && !valid(snapshot)) return null;
  if (hint != null && !valid(hint)) return null;
  if (snapshot != null && hint != null && snapshot !== hint) return null;
  return snapshot ?? hint;
}

function markNumberMetaKey(sess) {
  const intervention = markInterventionId(sess);
  const operator = normalizeOperator(sess?.operatore);
  return intervention && operator ? META_KEY_NEXT_NUMBER_PREFIX + 'harvest:' + intervention + ':' + operator : null;
}

async function readMarkCounter(t, sess) {
  const key = markNumberMetaKey(sess);
  const counter = {key, value:null, storedValue:null};
  if (!key) return counter;
  const stored = await req(t.objectStore(STORE_META).get(key));
  if (Number.isInteger(stored?.value) && stored.value > 0) {
    counter.value = counter.storedValue = stored.value;
    return counter;
  }
  // Recover pre-upgrade work once per numbered pair, without copying the old
  // global counter or changing any session, tree or frozen upload.
  const sessions = await req(t.objectStore(STORE_SESSIONS).getAll());
  for (const other of sessions) {
    if (markNumberMetaKey(other) !== key) continue;
    const rows = await req(t.objectStore(STORE_TREES).index('by_session').getAll(other.id));
    for (const row of rows) counter.value = nextNumberAfterSave(counter.value, row.numero);
  }
  return counter;
}

async function writeMarkCounter(t, counter, next) {
  if (counter.key && next != null && next !== counter.storedValue) {
    await req(t.objectStore(STORE_META).put({key:counter.key, value:next}));
  }
}

// Pure rules for evolving a pair's remembered next-number counter. Extracted
// from addTree / deleteTree so node tests can hit them directly without an
// IDB mock. `prior` is the current persisted value (null if no row yet);
// the return value is what the meta entry should hold afterwards (which may
// equal `prior` — call sites skip the write in that case).
function nextNumberAfterSave(prior, number) {
  if (!Number.isInteger(number)) return prior;
  const candidate = number + 1;
  if (prior == null || candidate > prior) return candidate;
  return prior;
}

function nextNumberAfterDelete(prior, remainingTrees) {
  let maxNumber = null;
  if (remainingTrees) {
    for (const r of remainingTrees) {
      if (r && Number.isInteger(r.numero) &&
          (maxNumber == null || r.numero > maxNumber)) {
        maxNumber = r.numero;
      }
    }
  }
  // Empty / all-blank session leaves the counter alone: that meta value
  // may carry cross-session memory we don't want to discard.
  if (maxNumber == null) return prior;
  const candidate = maxNumber + 1;
  if (prior == null || candidate > prior) return candidate;
  return prior;
}

function nextSeqAfterRows(rows) {
  let maxSeq = 0;
  if (rows) {
    for (const row of rows) {
      if (row && Number.isInteger(row.seq) && row.seq > maxSeq) maxSeq = row.seq;
    }
  }
  return maxSeq + 1;
}

function nextSeqForSession(sess, rows) {
  const lastSeq = sess && Number.isInteger(sess.last_seq) ? sess.last_seq : 0;
  return Math.max(lastSeq + 1, nextSeqAfterRows(rows));
}

function uuid() {
  // Prefer crypto.randomUUID; fall back to a v4-ish manual implementation
  // for ancient Android Chromes (Chrome 92+ has randomUUID — should be fine).
  if (typeof crypto !== 'undefined' && crypto.randomUUID) {
    return crypto.randomUUID();
  }
  const b = new Uint8Array(16);
  crypto.getRandomValues(b);
  b[6] = (b[6] & 0x0f) | 0x40;
  b[8] = (b[8] & 0x3f) | 0x80;
  const h = Array.from(b, (x) => x.toString(16).padStart(2, '0'));
  return `${h.slice(0, 4).join('')}-${h.slice(4, 6).join('')}-${h.slice(6, 8).join('')}-${h.slice(8, 10).join('')}-${h.slice(10).join('')}`;
}

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, SCHEMA_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_SESSIONS)) {
        const sessions = db.createObjectStore(STORE_SESSIONS, { keyPath: 'id' });
        sessions.createIndex('by_status', 'status');
      }
      if (!db.objectStoreNames.contains(STORE_TREES)) {
        const trees = db.createObjectStore(STORE_TREES, {
          keyPath: 'id', autoIncrement: true,
        });
        trees.createIndex('by_session', 'session_id');
        trees.createIndex('by_session_seq', ['session_id', 'seq']);
      }
      if (!db.objectStoreNames.contains(STORE_META)) {
        db.createObjectStore(STORE_META, { keyPath: 'key' });
      }
    };
    req.onsuccess = () => {
      const db = req.result;
      db.onversionchange = () => db.close();
      resolve(db);
    };
    req.onerror = () => reject(req.error);
    req.onblocked = () => reject(new Error(S.STORE_ERROR_DB_BLOCKED));
  });
}

// Helper: wrap a transaction in a Promise that resolves on oncomplete with
// the value returned by `body`. body receives the transaction.
function tx(db, stores, mode, body) {
  return new Promise((resolve, reject) => {
    const t = db.transaction(stores, mode);
    let result;
    try {
      result = body(t);
    } catch (e) {
      reject(e);
      try { t.abort(); } catch (_) {}
      return;
    }
    const resultPromise = Promise.resolve(result);
    resultPromise.catch((e) => {
      reject(e);
      try { t.abort(); } catch (_) {}
    });
    t.oncomplete = () => resultPromise.then(resolve, reject);
    t.onerror = () => reject(t.error);
    t.onabort = () => reject(t.error || new Error(S.STORE_ERROR_TX_ABORTED));
  });
}

// One-shot promise wrapper for an IDBRequest, used inside tx() bodies to
// read intermediate results before the transaction completes.
function req(r) {
  return new Promise((resolve, reject) => {
    r.onsuccess = () => resolve(r.result);
    r.onerror = () => reject(r.error);
  });
}

// ---------------------------------------------------------------------------
// Offline bootstrap resources
// ---------------------------------------------------------------------------

async function getCachedBootResources(db) {
  return tx(db, [STORE_META], 'readonly', async (t) => {
    const store = t.objectStore(STORE_META);
    const [referenceRow, terreniRow, overlaysRow] = await Promise.all([
      req(store.get(META_KEY_REFERENCE)),
      req(store.get(META_KEY_TERRENI)),
      req(store.get(META_KEY_MAP_OVERLAYS)),
    ]);
    return {
      reference: referenceRow ? referenceRow.value : null,
      terreni: terreniRow ? terreniRow.value : null,
      mapOverlays: overlaysRow ? overlaysRow.value : null,
    };
  });
}

async function cacheReference(db, reference) {
  await cacheBootResource(db, META_KEY_REFERENCE, reference);
}

async function cacheTerreni(db, terreni) {
  await cacheBootResource(db, META_KEY_TERRENI, terreni);
}

async function cacheMapOverlays(db, overlays) {
  await cacheBootResource(db, META_KEY_MAP_OVERLAYS, overlays);
}

async function cacheBootResource(db, key, value) {
  await tx(db, [STORE_META], 'readwrite', (t) => {
    t.objectStore(STORE_META).put({
      key,
      value,
    });
  });
}

function historyMetaKey(kind, id) {
  return META_KEY_HISTORY_PREFIX + kind + ':' + id;
}

async function getCachedHistoryDetail(db, kind, id, maxAgeMs, nowMs) {
  const key = historyMetaKey(kind, id);
  const now = Number.isFinite(nowMs) ? nowMs : Date.now();
  return tx(db, [STORE_META], 'readonly', async (t) => {
    const row = await req(t.objectStore(STORE_META).get(key));
    if (!row || !Number.isFinite(row.fetched_at_ms)) return null;
    const age = now - row.fetched_at_ms;
    if (age < 0 || age >= maxAgeMs) return null;
    return row.value;
  });
}

async function cacheHistoryDetail(db, kind, id, value, fetchedAtMs) {
  const fetchedAt = Number.isFinite(fetchedAtMs) ? fetchedAtMs : Date.now();
  await tx(db, [STORE_META], 'readwrite', (t) => {
    t.objectStore(STORE_META).put({
      key: historyMetaKey(kind, id),
      value,
      fetched_at_ms: fetchedAt,
    });
  });
}

// ---------------------------------------------------------------------------
// Sessions
// ---------------------------------------------------------------------------

async function startSession(db, fields) {
  // fields: {mode, reference_version, work_package_id, region_id, survey_id,
  //          data, compresa, operatore, catastrofata}
  const id = uuid();
  const damaged = !!fields.catastrofata;
  const row = {
    id,
    point_set_name: fields.point_set_name,
    survey_name: fields.survey_name,
    harvest_item: fields.harvest_item,
    schema_version: SCHEMA_VERSION,
    mode: fields.mode || IPSO_MODE_MARTELLATE,
    status: STATUS_OPEN,
    started_at: new Date().toISOString(),
    exported_at: null,
    data: fields.data,
    compresa: fields.compresa,
    catastrofata: damaged,
    operatore: fields.operatore || '',
    reference_version: fields.reference_version || '',
    work_package_id: fields.work_package_id || '',
    [FIELD_REGION_ID]: Number.isInteger(fields[FIELD_REGION_ID])
      ? fields[FIELD_REGION_ID] : null,
    [FIELD_SURVEY_ID]: Number.isInteger(fields[FIELD_SURVEY_ID])
      ? fields[FIELD_SURVEY_ID] : null,
    last_seq: 0,
    tree_count: 0,
    upload_status: null,
    uploaded_at: null,
  };
  await tx(db, [STORE_SESSIONS], 'readwrite', (t) => {
    t.objectStore(STORE_SESSIONS).add(row);
  });
  return row;
}

async function getSession(db, id) {
  return tx(db, [STORE_SESSIONS], 'readonly', (t) =>
    req(t.objectStore(STORE_SESSIONS).get(id))
  );
}

// Paused sessions stay open and editable. The draft includes unfinished entry
// fields and photo blobs, and commits before the UI leaves recording.
async function saveSessionDraft(db, id, draft) {
  await tx(db, [STORE_SESSIONS], 'readwrite', async (t) => {
    const sessions = t.objectStore(STORE_SESSIONS);
    const row = await req(sessions.get(id));
    requireOpenSession(row, id);
    row.recording_draft = draft;
    sessions.put(row);
  });
}

async function listResumableSessions(db) {
  // Returns all sessions in a status that wants operator follow-up:
  // STATUS_OPEN (resume the recording) or STATUS_PENDING_UPLOAD
  // (retry the upload or confirm local-only).
  return tx(db, [STORE_SESSIONS], 'readonly', async (t) => {
    const all = await req(t.objectStore(STORE_SESSIONS).getAll());
    return all.filter((row) => isResumableStatus(row.status));
  });
}

async function listRecoverableSessions(db) {
  return tx(db, [STORE_SESSIONS], 'readonly', async (t) => {
    const all = await req(t.objectStore(STORE_SESSIONS).getAll());
    return all.filter((row) => isRecoverableStatus(row.status));
  });
}

async function setSessionStatus(db, id, status, exportedRecords = null) {
  await tx(db, [STORE_SESSIONS, STORE_TREES], 'readwrite', async (t) => {
    const store = t.objectStore(STORE_SESSIONS);
    const row = await req(store.get(id));
    if (!row) throw new Error(S.STORE_ERROR_SESSION_NOT_FOUND(id));
    if (status === STATUS_EXPORTED && row.status === STATUS_OPEN) {
      const ids = Array.isArray(exportedRecords)
        ? exportedRecords.map(rec => String(rec.seq || rec.id)) : [];
      await checkRecordSnapshot(t, id, ids, exportedRecords?.length);
    }
    row.status = status;
    if (status !== STATUS_OPEN) delete row.recording_draft;
    if (status === STATUS_EXPORTED) {
      row.exported_at = new Date().toISOString();
    }
    store.put(row);
  });
}

async function setSessionPendingUpload(db, id, uploadPayload, treeCount) {
  await tx(db, [STORE_SESSIONS, STORE_TREES], 'readwrite', async (t) => {
    const store = t.objectStore(STORE_SESSIONS);
    const row = await req(store.get(id));
    requireOpenSession(row, id);
    const submitted = Array.isArray(uploadPayload.records) ? uploadPayload.records : [];
    await checkRecordSnapshot(t, id, submitted.map(rec => rec[FIELD_CLIENT_RECORD_ID]), treeCount);
    row.status = STATUS_PENDING_UPLOAD;
    delete row.recording_draft;
    row.upload_payload = uploadPayload;
    row.upload_tree_count = Number.isInteger(treeCount) ? treeCount : null;
    store.put(row);
  });
}

// Older pending sessions may predate frozen payloads or page boundaries.
async function freezePendingPayload(db, id, candidate, ends) {
  return tx(db, [STORE_SESSIONS], 'readwrite', async transaction => {
    const sessions = transaction.objectStore(STORE_SESSIONS);
    const row = await req(sessions.get(id));
    if (!row || row.status !== STATUS_PENDING_UPLOAD) throw new Error(S.STORE_ERROR_SESSION_CHANGED);
    const payload = row.upload_payload || candidate;
    if (!payload.page_ends && ends.length > 1) payload.page_ends = ends;
    row.upload_payload = payload;
    row.upload_tree_count = payload.records.length;
    sessions.put(row);
    return payload;
  });
}

async function setSessionUploadStatus(db, id, uploadStatus) {
  await tx(db, [STORE_SESSIONS], 'readwrite', async (t) => {
    const store = t.objectStore(STORE_SESSIONS);
    const row = await req(store.get(id));
    if (!row) throw new Error(S.STORE_ERROR_SESSION_NOT_FOUND(id));
    row.upload_status = uploadStatus;
    if (uploadStatus === UPLOAD_STATUS_UPLOADED) {
      row.uploaded_at = new Date().toISOString();
    }
    store.put(row);
  });
}

// ---------------------------------------------------------------------------
// Trees
// ---------------------------------------------------------------------------

function requireOpenSession(sess, id) {
  if (!sess) throw new Error(S.STORE_ERROR_SESSION_NOT_FOUND(id));
  if (sess.status !== STATUS_OPEN) throw new Error(S.STORE_ERROR_SESSION_NOT_OPEN);
}

async function checkRecordSnapshot(t, id, expectedIds, count) {
  const records = await req(t.objectStore(STORE_TREES).index('by_session').getAll(id));
  const ids = new Set(expectedIds);
  if (records.length !== count || expectedIds.length !== count || ids.size !== count ||
      records.some(rec => !ids.has(String(rec.seq || rec.id)))) {
    throw new Error(S.STORE_ERROR_SESSION_CHANGED);
  }
}

// Shared by the UI preflight and the authoritative IndexedDB write check.
function numberExists(trees, rec, mode) {
  if (!Number.isInteger(rec.numero)) return false;
  return trees.some(tree => {
    if (!tree || tree.numero !== rec.numero) return false;
    if (mode === IPSO_MODE_FREE_SURVEY) {
      if (!!tree[FIELD_PRESERVED] !== !!rec[FIELD_PRESERVED]) return false;
      if (!rec[FIELD_PRESERVED]) return true;
    }
    if (rec[FIELD_SAMPLE_AREA_ID] != null || tree[FIELD_SAMPLE_AREA_ID] != null) {
      return tree[FIELD_SAMPLE_AREA_ID] === rec[FIELD_SAMPLE_AREA_ID];
    }
    if (rec[FIELD_PARCEL_ID] != null || tree[FIELD_PARCEL_ID] != null) {
      return tree[FIELD_PARCEL_ID] === rec[FIELD_PARCEL_ID];
    }
    return (tree.particella || '') === (rec.particella || '');
  });
}

// Add a tree to a session. Allocates `seq` inside the same transaction from
// the session's persisted high-water mark, with a current-row fallback for
// sessions created before `last_seq` existed. Deleting the highest-seq row does
// not make future automatic sequence values collide.
// rec fields (caller supplies): display names plus canonical region, parcel,
// species and sample-area IDs captured from the session's reference bundle.
async function addTree(db, sessionId, rec) {
  return tx(db, [STORE_SESSIONS, STORE_TREES, STORE_META], 'readwrite', async (t) => {
    const sessStore = t.objectStore(STORE_SESSIONS);
    const sess = await req(sessStore.get(sessionId));
    requireOpenSession(sess, sessionId);

    const treesStore = t.objectStore(STORE_TREES);
    const existingTrees = await req(
      treesStore.index('by_session').getAll(sessionId)
    );
    if (numberExists(existingTrees, rec, sess.mode || DEFAULT_NUMBER_MODE)) {
      throw new Error(S.TOAST_DUPLICATE_NUMBER(rec.numero));
    }
    const seq = nextSeqForSession(sess, existingTrees);
    const row = {
      session_id: sessionId,
      seq,
      ts: new Date().toISOString(),
      specie: rec.specie,
      d_cm: rec.d_cm,
      h_m: rec.h_m,
      h_measured: rec.h_measured ? 1 : 0,
      hypso_param_set_id: rec.hypso_param_set_id == null ? null : rec.hypso_param_set_id,
      lat: rec.lat == null ? null : rec.lat,
      lon: rec.lon == null ? null : rec.lon,
      acc_m: rec.acc_m == null ? null : rec.acc_m,
      numero: Number.isInteger(rec.numero) ? rec.numero : null,
      gruppo: rec.gruppo || '',
      particella: rec.particella || '',
      [FIELD_REGION_ID]: Number.isInteger(rec[FIELD_REGION_ID]) ? rec[FIELD_REGION_ID] : null,
      [FIELD_PARCEL_ID]: Number.isInteger(rec[FIELD_PARCEL_ID]) ? rec[FIELD_PARCEL_ID] : null,
      [FIELD_SPECIES_ID]: Number.isInteger(rec[FIELD_SPECIES_ID]) ? rec[FIELD_SPECIES_ID] : null,
      [FIELD_PRESERVED]: !!rec[FIELD_PRESERVED],
      [FIELD_SAMPLE_AREA_ID]: Number.isInteger(rec[FIELD_SAMPLE_AREA_ID]) ? rec[FIELD_SAMPLE_AREA_ID] : null,
      [FIELD_COPPICE]: typeof rec[FIELD_COPPICE] === 'boolean' ? rec[FIELD_COPPICE] : null,
    };
    const id = await req(treesStore.add(row));
    row.id = id;

    sess.tree_count = existingTrees.length + 1;
    sess.last_seq = seq;
    delete sess.recording_draft;
    sessStore.put(sess);

    const counter = await readMarkCounter(t, sess);
    await writeMarkCounter(t, counter, nextNumberAfterSave(counter.value, row.numero));

    return row;
  });
}

// Edits share the write transaction and numbering lock used by appends.
async function updateTree(db, sessionId, treeId, changes) {
  return tx(db, [STORE_SESSIONS, STORE_TREES, STORE_META], 'readwrite', async t => {
    const sess = await req(t.objectStore(STORE_SESSIONS).get(sessionId));
    requireOpenSession(sess, sessionId);
    if ((sess.mode || DEFAULT_NUMBER_MODE) !== IPSO_MODE_MARTELLATE) throw new Error(S.STORE_ERROR_MARK_EDIT_ONLY);
    const trees = t.objectStore(STORE_TREES);
    const original = await req(trees.get(treeId));
    if (!original) throw new Error(S.STORE_ERROR_TREE_NOT_FOUND(treeId));
    if (original.session_id !== sessionId) throw new Error(S.STORE_ERROR_TREE_SESSION_MISMATCH);
    if ((original.revision || 0) !== (changes.revision || 0)) throw new Error(S.STORE_ERROR_EDIT_CONFLICT);
    const row = {...original};
    for (const field of ['numero','specie','species_id','particella','parcel_id','region_id',
      'gruppo','d_cm','h_m','h_measured','hypso_param_set_id']) {
      if (Object.hasOwn(changes, field)) row[field] = changes[field];
    }
    if (!Number.isInteger(row.d_cm) || row.d_cm < 1 || row.d_cm > 999 ||
        !Number.isInteger(row.h_m) || row.h_m < 1 || row.h_m > 99 ||
        (row.numero != null && (!Number.isInteger(row.numero) || row.numero <= 0)) ||
        !row.specie || !row.particella) throw new Error(S.EDIT_INVALID);
    if (typeof row.gruppo !== 'string' || !/^[A-Z]?$/.test(row.gruppo)) throw new Error(S.STORE_ERROR_GROUP_INVALID);
    const existing = await req(trees.index('by_session').getAll(sessionId));
    if (numberExists(existing.filter(tree => tree.id !== treeId), row, sess.mode || DEFAULT_NUMBER_MODE)) {
      throw new Error(S.TOAST_DUPLICATE_NUMBER(row.numero));
    }
    row.revision = (original.revision || 0) + 1;
    await req(trees.put(row));
    const counter = await readMarkCounter(t, sess);
    const next = nextNumberAfterSave(nextNumberAfterSave(counter.value, original.numero), row.numero);
    await writeMarkCounter(t, counter, next);
    return row;
  });
}

// Read/seed the pair's counter atomically with respect to other recording tabs.
async function getNextMarkNumber(db, sess) {
  if (!markNumberMetaKey(sess)) return null;
  return tx(db, [STORE_META, STORE_SESSIONS, STORE_TREES], 'readwrite', async t => {
    const counter = await readMarkCounter(t, sess);
    await writeMarkCounter(t, counter, counter.value);
    return counter.value;
  });
}

async function addObservation(db, sessionId, rec) {
  return tx(db, [STORE_SESSIONS, STORE_TREES], 'readwrite', async (t) => {
    const sessStore = t.objectStore(STORE_SESSIONS);
    const sess = await req(sessStore.get(sessionId));
    requireOpenSession(sess, sessionId);

    const recordsStore = t.objectStore(STORE_TREES);
    const existingRecords = await req(
      recordsStore.index('by_session').getAll(sessionId)
    );
    const seq = nextSeqForSession(sess, existingRecords);
    const row = {
      session_id: sessionId,
      seq,
      ts: new Date().toISOString(),
      [FIELD_DATE]: rec[FIELD_DATE] || sess.data,
      [FIELD_TEXT]: rec[FIELD_TEXT] || '',
      [FIELD_CATEGORY_IDS]: Array.isArray(rec[FIELD_CATEGORY_IDS])
        ? rec[FIELD_CATEGORY_IDS].slice() : [],
      [FIELD_CATEGORIES]: Array.isArray(rec[FIELD_CATEGORIES])
        ? rec[FIELD_CATEGORIES].slice() : [],
      [FIELD_PHOTOS]: Array.isArray(rec[FIELD_PHOTOS])
        ? rec[FIELD_PHOTOS].slice() : [],
      lat: rec.lat == null ? null : rec.lat,
      lon: rec.lon == null ? null : rec.lon,
      acc_m: rec.acc_m == null ? null : rec.acc_m,
      [FIELD_REGION_ID]: Number.isInteger(rec[FIELD_REGION_ID])
        ? rec[FIELD_REGION_ID] : null,
    };
    const id = await req(recordsStore.add(row));
    row.id = id;

    sess.tree_count = existingRecords.length + 1;
    sess.last_seq = seq;
    delete sess.recording_draft;
    sessStore.put(sess);
    return row;
  });
}

// Point sessions only append fixes; keep the sequence and count in the same
// transaction as each fix without scanning an entire walking track.
async function addPosition(db, sessionId, fix) {
  return tx(db, [STORE_SESSIONS, STORE_TREES], 'readwrite', async t => {
    const sessions = t.objectStore(STORE_SESSIONS);
    const sess = await req(sessions.get(sessionId));
    requireOpenSession(sess, sessionId);
    const seq = sess.last_seq + 1;
    await req(t.objectStore(STORE_TREES).add({ ...fix, session_id: sessionId, seq }));
    sess.last_seq = seq;
    sess.tree_count++;
    sessions.put(sess);
    return sess.tree_count;
  });
}

async function listTrees(db, sessionId) {
  return tx(db, [STORE_TREES], 'readonly', (t) =>
    req(t.objectStore(STORE_TREES).index('by_session').getAll(sessionId))
  );
}

async function deleteTree(db, sessionId, treeId) {
  await tx(db, [STORE_SESSIONS, STORE_TREES, STORE_META], 'readwrite', async (t) => {
    const sessStore = t.objectStore(STORE_SESSIONS);
    const sess = await req(sessStore.get(sessionId));
    requireOpenSession(sess, sessionId);
    const treesStore = t.objectStore(STORE_TREES);
    const row = await req(treesStore.get(treeId));
    if (!row) return;
    if (row.session_id !== sessionId) {
      throw new Error(S.STORE_ERROR_TREE_SESSION_MISMATCH);
    }
    const counter = await readMarkCounter(t, sess);
    await req(treesStore.delete(treeId));
    if (sess) {
      sess.tree_count = await req(
        treesStore.index('by_session').count(sessionId)
      );
      sessStore.put(sess);
    }

    // A deleted tree may still carry a physical tag, so keep the pair's
    // remembered counter monotonic across sessions.
    if (counter.key) {
      const remaining = await req(
        treesStore.index('by_session').getAll(sessionId)
      );
      await writeMarkCounter(t, counter, nextNumberAfterDelete(counter.value, remaining));
    }
  });
}

async function lastTree(db, sessionId) {
  return tx(db, [STORE_TREES], 'readonly', async (t) => {
    const idx = t.objectStore(STORE_TREES).index('by_session_seq');
    // openCursor with a bound range, descending, on [session_id, seq]:
    // upperBound is [session_id, +Infinity]; we want the largest seq.
    const range = IDBKeyRange.bound(
      [sessionId, -Infinity], [sessionId, Infinity]
    );
    const cur = await req(idx.openCursor(range, 'prev'));
    return cur ? cur.value : null;
  });
}

// ---------------------------------------------------------------------------
// Public surface
// ---------------------------------------------------------------------------

const Store = {
  DB_NAME, SCHEMA_VERSION,
  STATUS_OPEN, STATUS_PENDING_UPLOAD, STATUS_EXPORTED, STATUS_ABANDONED,
  UPLOAD_STATUS_UPLOADED, UPLOAD_STATUS_LOCAL_ONLY,
  isResumableStatus, isTerminalStatus, isRecoverableStatus,
  normalizeOperator, markInterventionId, markNumberMetaKey,
  nextNumberAfterSave, nextNumberAfterDelete, nextSeqAfterRows, nextSeqForSession,
  openDb,
  getCachedBootResources, cacheReference, cacheTerreni, cacheMapOverlays,
  historyMetaKey, getCachedHistoryDetail, cacheHistoryDetail,
  startSession, getSession, saveSessionDraft, listResumableSessions, listRecoverableSessions,
  setSessionStatus, setSessionPendingUpload, freezePendingPayload,
  setSessionUploadStatus,
  addTree, updateTree, addObservation, addPosition, listTrees, deleteTree, lastTree, numberExists,
  getNextMarkNumber,
  uuid,
};

if (typeof module !== 'undefined') module.exports = { Store };
