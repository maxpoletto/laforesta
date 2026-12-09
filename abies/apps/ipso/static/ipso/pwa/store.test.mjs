import { createRequire } from 'module';

const require = createRequire(import.meta.url);
const { Store } = require('./store.js');

let pass = 0;
const failures = [];

function check(ok, msg) {
  if (ok) pass += 1;
  else failures.push(msg);
}

function same(actual, expected) {
  return JSON.stringify(actual) === JSON.stringify(expected);
}

// openDb closes its connection when another tab needs a schema upgrade.
{
  const previousIndexedDB = globalThis.indexedDB;
  let closed = false;
  const db = {
    objectStoreNames: { contains: () => true },
    close() { closed = true; },
  };
  globalThis.indexedDB = {
    open(name, version) {
      check(name === Store.DB_NAME, 'openDb uses the Ipso database name');
      check(version === Store.SCHEMA_VERSION, 'openDb uses the current schema version');
      const request = { result: db, error: null };
      queueMicrotask(() => request.onsuccess());
      return request;
    },
  };

  const opened = await Store.openDb();
  opened.onversionchange();
  check(closed, 'openDb closes the connection on versionchange');
  if (previousIndexedDB === undefined) delete globalThis.indexedDB;
  else globalThis.indexedDB = previousIndexedDB;
}

function makeMetaDb() {
  const rows = new Map();
  return {
    transaction() {
      let pending = 0;
      let completed = false;
      const transaction = {
        error: null,
        objectStore() {
          return {
            get(key) {
              return request(() => rows.get(key));
            },
            put(row) {
              return request(() => {
                rows.set(row.key, row);
                return row.key;
              });
            },
          };
        },
        abort() {},
      };
      function request(action) {
        const result = {};
        pending += 1;
        queueMicrotask(() => {
          try {
            result.result = action();
            if (result.onsuccess) result.onsuccess();
          } catch (error) {
            result.error = error;
            transaction.error = error;
            if (result.onerror) result.onerror();
            if (transaction.onerror) transaction.onerror();
          } finally {
            pending -= 1;
            if (pending === 0) {
              setTimeout(() => {
                if (!completed && transaction.oncomplete) {
                  completed = true;
                  transaction.oncomplete();
                }
              }, 0);
            }
          }
        });
        return result;
      }
      return transaction;
    },
  };
}

function makeStoreDb({ sessions = [], trees = [], meta = [] } = {}, hooks = {}) {
  const data = {
    sessions: new Map(sessions.map(row => [row.id, structuredClone(row)])),
    trees: new Map(trees.map(row => [row.id, structuredClone(row)])),
    meta: new Map(meta.map(row => [row.key, structuredClone(row)])),
  };
  // IndexedDB serializes overlapping readwrite transactions. A second tab's
  // session read must not run until the first append transaction completes.
  let turn = Promise.resolve();
  const db = {
    ...data,
    transaction(names, mode) {
      // Requests see transaction-local copies. Only oncomplete publishes them;
      // an aborted transaction must leave every store unchanged.
      let working;
      const ready = turn.then(() => { working = structuredClone(data); });
      let release;
      turn = new Promise(resolve => { release = resolve; });
      let pending = 0;
      let completed = false;
      let committing = false;
      const transaction = {
        error: null,
        objectStore(name) {
          if (name === 'sessions') return objectStore(name, 'id');
          if (name === 'trees') return treeStore(name);
          if (name === 'meta') return objectStore(name, 'key');
          throw new Error(`unknown store ${name}`);
        },
        abort() {
          if (completed) return;
          completed = true;
          release();
          queueMicrotask(() => transaction.onabort?.());
        },
      };
      function commit() {
        if (completed) return;
        completed = true;
        if (mode === 'readwrite') {
          for (const name of names) {
            data[name].clear();
            for (const [key, row] of working[name]) data[name].set(key, row);
          }
        }
        transaction.oncomplete();
        release();
      }
      function request(action, storeName, method) {
        const result = {};
        pending += 1;
        ready.then(() => queueMicrotask(() => {
          if (completed) return;
          try {
            hooks.beforeRequest?.(storeName, method);
            result.result = action();
            if (result.onsuccess) result.onsuccess();
          } catch (error) {
            result.error = error;
            transaction.error = error;
            if (result.onerror) result.onerror();
            if (transaction.onerror) transaction.onerror();
            transaction.abort();
          } finally {
            pending -= 1;
            if (pending === 0) {
              setTimeout(() => {
                if (pending === 0 && !completed && !committing && transaction.oncomplete) {
                  committing = true;
                  if (mode === 'readwrite' && hooks.beforeCommit) hooks.beforeCommit({ transaction, commit });
                  else commit();
                }
              }, 0);
            }
          }
        }));
        return result;
      }
      function objectStore(name, keyField) {
        return {
          getAll() {
            return request(() => [...working[name].values()].map(row => structuredClone(row)), name, 'getAll');
          },
          add(row) {
            const copy = structuredClone(row);
            return request(() => {
              if (working[name].has(copy[keyField])) throw new Error('duplicate key');
              working[name].set(copy[keyField], copy);
              return copy[keyField];
            }, name, 'add');
          },
          get(key) {
            return request(() => {
              return structuredClone(working[name].get(key));
            }, name, 'get');
          },
          put(row) {
            const copy = structuredClone(row);
            return request(() => {
              working[name].set(copy[keyField], copy);
              return copy[keyField];
            }, name, 'put');
          },
        };
      }
      function treeStore(name) {
        return {
          ...objectStore(name, 'id'),
          add(row) {
            const copy = structuredClone(row);
            return request(() => {
              const rows = working[name];
              const id = rows.size ? Math.max(...rows.keys()) + 1 : 1;
              rows.set(id, { ...copy, id });
              return id;
            }, name, 'add');
          },
          delete(key) {
            return request(() => working[name].delete(key), name, 'delete');
          },
          index(indexName) {
            if (indexName !== 'by_session') throw new Error(`unknown index ${indexName}`);
            return {
              getAll(sessionId) {
                return request(() => [...working[name].values()]
                  .filter(row => row.session_id === sessionId)
                  .map(row => structuredClone(row)), name, 'getAll');
              },
              count(sessionId) {
                return request(() => [...working[name].values()]
                  .filter(row => row.session_id === sessionId).length, name, 'count');
              },
            };
          },
        };
      }
      return transaction;
    },
  };
  return db;
}

check(
  Store.nextSeqAfterRows([]) === 1,
  'nextSeqAfterRows starts fresh sessions at one',
);
check(Store.SCHEMA_VERSION === 11, 'schema v11 adds a captured intervention context');
{
  const db = makeStoreDb();
  const target = { id: 27, label: 'Selected intervention', region_id: 1, parcel_id: 2, damaged: true };
  const started = await Store.startSession(db, {
    mode: 'martellate', work_package_id: 'harvest:27', harvest_item: target,
    region_id: 1, compresa: 'Serra', catastrofata: true, data: '2026-12-02', operatore: 'Tester',
  });
  target.parcel_id = 999;
  await Store.saveSessionDraft(db, started.id, { number: '7', manualParcel: '2' });
  const restored = await Store.getSession(db, started.id);
  check(restored.harvest_item.parcel_id === 2 && restored.harvest_item.label === 'Selected intervention',
        'IndexedDB preserves the captured intervention independently of changed reference objects');
  check(restored.work_package_id === 'harvest:27' && restored.catastrofata && restored.recording_draft.number === '7',
        'pause stores the intervention hint, damaged flag and unfinished entry together');
}
check(
  Store.isResumableStatus(Store.STATUS_OPEN) &&
    Store.isResumableStatus(Store.STATUS_PENDING_UPLOAD) &&
    !Store.isResumableStatus(Store.STATUS_EXPORTED),
  'resumable sessions are active recording or pending upload rows',
);
check(
  Store.isTerminalStatus(Store.STATUS_EXPORTED) &&
    Store.isTerminalStatus(Store.STATUS_ABANDONED) &&
    !Store.isTerminalStatus(Store.STATUS_OPEN),
  'terminal sessions are exported or abandoned rows',
);
check(
  Store.isRecoverableStatus(Store.STATUS_OPEN) &&
    Store.isRecoverableStatus(Store.STATUS_PENDING_UPLOAD) &&
    Store.isRecoverableStatus(Store.STATUS_EXPORTED) &&
    Store.isRecoverableStatus(Store.STATUS_ABANDONED),
  'recoverable sessions include active rows and the local archive',
);
check(
  Store.nextSeqAfterRows([{ seq: 1 }, { seq: 3 }]) === 4,
  'nextSeqAfterRows continues from the highest existing sequence',
);
check(
  Store.nextSeqAfterRows([{ seq: 1 }, { seq: 3 }, { seq: 2 }]) === 4,
  'nextSeqAfterRows is independent of row order',
);
check(
  Store.nextSeqAfterRows([{ seq: 1 }, { seq: null }, {}]) === 2,
  'nextSeqAfterRows ignores missing sequence values',
);
check(
  Store.nextSeqForSession({ last_seq: 3 }, [{ seq: 1 }]) === 4,
  'nextSeqForSession does not reuse a deleted maximum sequence',
);
check(
  Store.nextSeqForSession({}, [{ seq: 1 }, { seq: 3 }]) === 4,
  'nextSeqForSession falls back to current rows for legacy sessions',
);

check(
  Store.nextNumberAfterSave(null, 5) === 6,
  'nextNumberAfterSave initializes the operator counter',
);
check(
  Store.nextNumberAfterSave(10, 5) === 10,
  'nextNumberAfterSave never moves the operator counter backwards',
);
check(
  Store.nextNumberAfterSave(10, 12) === 13,
  'nextNumberAfterSave advances beyond a new maximum',
);
check(
  Store.nextNumberAfterSave(10, null) === 10,
  'nextNumberAfterSave ignores blank numbers',
);
check(
  Store.nextNumberAfterDelete(111, [
    { numero: 101 }, { numero: 103 }, { numero: 102 },
  ]) === 111,
  'nextNumberAfterDelete does not roll back a persisted operator counter',
);
check(
  Store.nextNumberAfterDelete(162, [
    { numero: 10 },
  ]) === 162,
  'nextNumberAfterDelete preserves cross-session counter state after deleting a high in-session number',
);
check(
  Store.nextNumberAfterDelete(8, [
    { numero: null }, {}, null, { numero: '9' },
  ]) === 8,
  'nextNumberAfterDelete preserves cross-session state without numbered rows',
);
check(
  Store.nextNumberAfterDelete(null, [
    { numero: 4 }, { numero: null }, { numero: 2 },
  ]) === 5,
  'nextNumberAfterDelete ignores blanks and row order',
);

// Protected reference data is application-cached in the existing meta store;
// writes resolve only after the IndexedDB transaction completes.
{
  const db = makeMetaDb();
  const reference = { reference_version: 'v1', parcels: [{ parcel_id: 7 }] };
  const terreni = [{ type: 'Feature', properties: { parcel_id: 7 } }];
  const mapOverlays = {data: {roads: [], drawings: []}, etag: 'W/"overlays"'};
  await Store.cacheReference(db, reference);
  await Store.cacheTerreni(db, terreni);
  await Store.cacheMapOverlays(db, mapOverlays);
  const cached = await Store.getCachedBootResources(db);
  check(same(cached.reference, reference), 'reference snapshot round-trips through meta');
  check(same(cached.terreni, terreni), 'parcel geometry snapshot round-trips through meta');
  check(same(cached.mapOverlays, mapOverlays), 'overlay geometry and validator round-trip together');

  const replacement = { reference_version: 'v2', parcels: [{ parcel_id: 8 }] };
  await Store.cacheReference(db, replacement);
  const refreshed = await Store.getCachedBootResources(db);
  check(same(refreshed.reference, replacement), 'new reference replaces the last-good snapshot');
  check(same(refreshed.terreni, terreni), 'reference refresh retains last-good geometry');
}

// History detail snapshots are isolated by kind/id and expire at the caller's
// TTL boundary instead of silently becoming a permanent offline data preload.
{
  const db = makeMetaDb();
  const detail = { kind: 'mark', id: 7, trees: [{ species: 'Abete' }] };
  await Store.cacheHistoryDetail(db, 'mark', 7, detail, 1000);
  check(
    same(await Store.getCachedHistoryDetail(db, 'mark', 7, 3600000, 3600999), detail),
    'history detail remains available just inside the one-hour TTL',
  );
  check(
    await Store.getCachedHistoryDetail(db, 'mark', 7, 3600000, 3601000) === null,
    'history detail expires exactly at the one-hour TTL',
  );
  check(
    await Store.getCachedHistoryDetail(db, 'mark', 7, 3600000, 999) === null,
    'future-dated history cache entries are rejected after a clock rollback',
  );
  check(
    await Store.getCachedHistoryDetail(db, 'survey', 7, 3600000, 2000) === null,
    'history cache keys keep marks and surveys separate',
  );
}

// addTree stores free-survey flags in the same durable row as the measured
// tree fields.
{
  const db = makeStoreDb({
    sessions: [{ id: 's1', status: Store.STATUS_OPEN, operatore: 'Mario', mode: 'free_survey', tree_count: 0 }],
  });

  const row = await Store.addTree(db, 's1', {
    specie: 'Abete', d_cm: 42, h_m: 22, h_measured: true,
    hypso_param_set_id: null, lat: 38.5, lon: 16.3, acc_m: 5,
    numero: null, gruppo: '', particella: '1', region_id: 1,
    parcel_id: 100, species_id: 10, preserved: true,
    sample_area_id: null, coppice: false,
  });

  check(row.preserved === true, 'addTree returns the preserved flag');
  check(db.trees.get(row.id).preserved === true,
        'addTree persists the preserved flag in IndexedDB');
  check(row.coppice === false && db.trees.get(row.id).coppice === false,
        'addTree persists the recorded high-forest flag');
  check(db.sessions.get('s1').tree_count === 1,
        'addTree updates the free-survey session tree count');
}

// deleteTree performs the row delete, session count refresh, and monotonic
// operator-counter update in the same durable transaction.
{
  const metaKey = 'next_number:harvest:77:mario';
  const db = makeStoreDb({
    sessions: [{ id: 's1', status: Store.STATUS_OPEN, operatore: 'Mario', mode: 'martellate', work_package_id:'harvest:77', tree_count: 2 }],
    trees: [
      { id: 1, session_id: 's1', seq: 1, numero: 10 },
      { id: 2, session_id: 's1', seq: 2, numero: 161 },
    ],
    meta: [{ key: metaKey, value: 162 }],
  });

  await Store.deleteTree(db, 's1', 2);

  check(!db.trees.has(2), 'deleteTree removes the requested tree row');
  check(db.sessions.get('s1').tree_count === 1,
        'deleteTree refreshes the session tree_count in the transaction');
  check(db.meta.get(metaKey).value === 162,
        'deleteTree does not roll the persisted operator counter backwards');
}

{
  const db = makeStoreDb({
    sessions: [{ id: 's1', status: Store.STATUS_OPEN, operatore: 'Mario', mode: 'martellate', tree_count: 0 }],
    trees: [{ id: 7, session_id: 'other', seq: 1, numero: 4 }],
  });
  let rejected = false;
  try {
    await Store.deleteTree(db, 's1', 7);
  } catch (_) {
    rejected = true;
  }
  check(rejected, 'deleteTree rejects rows belonging to another session');
  check(db.trees.has(7), 'session-mismatch delete leaves the tree row untouched');
}

// Pending-upload sessions retain the exact payload built at session close so
// offline retries do not rebuild against changed reference data.
{
  const payload = { records: [{ client_record_id: '1' }], csv_text: 'csv' };
  const db = makeStoreDb({
    sessions: [{ id: 's1', status: Store.STATUS_OPEN, tree_count: 1 }],
    trees: [{ id: 1, session_id: 's1', seq: 1 }],
  });

  await Store.setSessionPendingUpload(db, 's1', payload, 1);

  const row = db.sessions.get('s1');
  check(row.status === Store.STATUS_PENDING_UPLOAD,
        'setSessionPendingUpload marks the session pending upload');
  check(same(row.upload_payload, payload),
        'setSessionPendingUpload persists the exact upload payload');
  check(row.upload_tree_count === 1,
        'setSessionPendingUpload persists the payload tree count');
}

// The first retry after an upgrade fixes the page boundaries for later retries.
{
  const original = { records: [{ client_record_id: '7' }, { client_record_id: '9' }] };
  const db = makeStoreDb({ sessions: [
    { id: 'legacy', status: Store.STATUS_PENDING_UPLOAD, upload_payload: original },
  ] });
  const first = await Store.freezePendingPayload(db, 'legacy', original, [1, 2]);
  const second = await Store.freezePendingPayload(db, 'legacy', {records: []}, []);
  check(same(first.page_ends, [1, 2]) && same(first, second),
        'retries reuse the first stored page plan and original record identities');
}

// Every append transaction must recheck whether the session is still open.
for (const status of [Store.STATUS_PENDING_UPLOAD, Store.STATUS_EXPORTED, Store.STATUS_ABANDONED]) {
  for (const method of ['addTree', 'addObservation', 'addPosition']) {
    const db = makeStoreDb({ sessions: [{ id: 's1', status, tree_count: 0 }] });
    let rejected = false;
    try { await Store[method](db, 's1', { numero: null }); } catch (_) { rejected = true; }
    check(rejected && db.trees.size === 0, `${method} rejects a ${status} session without appending`);
  }
  const db = makeStoreDb({
    sessions: [{ id: 's1', status }], trees: [{ id: 1, session_id: 's1', seq: 1 }],
  });
  let rejected = false;
  try { await Store.deleteTree(db, 's1', 1); } catch (_) { rejected = true; }
  check(rejected && db.trees.has(1), 'closed session records cannot be removed after freezing');
}

// Validate scoped numbers inside the write transaction, not just in the UI.
for (const mode of ['martellate', 'samples', 'free_survey']) {
  const db = makeStoreDb({
    sessions: [{ id: 's1', status: Store.STATUS_OPEN, mode, tree_count: 1 }],
    trees: [{ id: 1, session_id: 's1', seq: 1, numero: 7, parcel_id: 100, sample_area_id: 10 }],
  });
  let rejected = false;
  try { await Store.addTree(db, 's1', { numero: 7, parcel_id: 100, sample_area_id: 10 }); }
  catch (_) { rejected = true; }
  check(rejected && db.trees.size === 1, `${mode}: duplicate number is rejected atomically`);
  // Persistence keeps raw source values; entry/upload validation requires
  // numbers for surveys. Reading or recovering a source row must not number it.
  await Store.addTree(db, 's1', { numero: null, parcel_id: 100, sample_area_id: 10 });
  check(db.trees.size === 2 && [...db.trees.values()].at(-1).numero === null,
        `${mode}: persistence retains a source blank without assigning a number`);
}

for (const append of [true, false]) {
  const db = makeStoreDb({
    sessions: [{ id: 's1', status: Store.STATUS_OPEN }],
    trees: [...(append ? [{ id: 1, session_id: 's1', seq: 1 }] : []),
            { id: 2, session_id: 's1', seq: 2 }],
  });
  let rejected = false;
  try { await Store.setSessionPendingUpload(db, 's1', { records: [{ client_record_id: '1' }] }, 1); }
  catch (_) { rejected = true; }
  check(rejected && db.sessions.get('s1').status === Store.STATUS_OPEN,
        'freezing a stale record snapshot leaves the session open for a fresh export');
  rejected = false;
  try { await Store.setSessionStatus(db, 's1', Store.STATUS_EXPORTED, [{ id: 1, seq: 1 }]); }
  catch (_) { rejected = true; }
  check(rejected && db.sessions.get('s1').status === Store.STATUS_OPEN,
        'local-only export also rejects a stale record snapshot');
}

{
  const db = makeStoreDb({ sessions: [{ id: 's1', status: Store.STATUS_OPEN }] });
  const result = await Promise.allSettled([
    Store.addTree(db, 's1', { numero: 7, parcel_id: 100 }),
    Store.addTree(db, 's1', { numero: 7, parcel_id: 100 }),
  ]);
  check(result.filter(row => row.status === 'fulfilled').length === 1,
        'concurrent numbered inserts from two tabs commit once');
  check(db.trees.size === 1 && db.sessions.get('s1').tree_count === 1,
        'rejected concurrent insert does not change rows or session count');
}

const numbered = [{ numero: 7, parcel_id: 100, sample_area_id: 10, preserved: true }];
check(!Store.numberExists(numbered, { numero: 7, parcel_id: 101 }, 'martellate'),
      'mark numbers may repeat in different parcels');
check(!Store.numberExists(numbered, { numero: 7, sample_area_id: 11 }, 'samples'),
      'sample numbers may repeat in different sample areas');
check(!Store.numberExists(numbered, { numero: 7, parcel_id: 100, preserved: false }, 'free_survey'),
      'preserved and ordinary numbers use separate free-survey namespaces');
check(Store.numberExists([{ numero: 7, parcel_id: 100 }], { numero: 7, parcel_id: 101 }, 'free_survey'),
      'ordinary free-survey numbers are session-scoped, not parcel-scoped');

// A pause updates only the draft; the rows, sequence and upload state remain
// unchanged. Drafts are consumed atomically with the next durable entry.
for (const method of ['addTree', 'addObservation']) {
  const db = makeStoreDb({ sessions: [{
    id: 'paused', status: Store.STATUS_OPEN, tree_count: 0, last_seq: 0,
  }] });
  const draft = { text: 'in progress', photos: [{ blob: new Blob(['photo']) }] };
  await Store.saveSessionDraft(db, 'paused', draft);
  const paused = await Store.getSession(db, 'paused');
  check(paused.status === Store.STATUS_OPEN && paused.tree_count === 0 && db.trees.size === 0,
        'pause preserves an empty open session without inserting or freezing rows');
  check(paused.recording_draft.text === 'in progress' &&
        await paused.recording_draft.photos[0].blob.text() === 'photo',
        'durable draft retains text and prepared photo blobs');
  await Store[method](db, 'paused', { numero: null });
  check(!db.sessions.get('paused').recording_draft && db.trees.size === 1,
        `${method} consumes the paused draft in its insert transaction`);
}

for (const status of [Store.STATUS_PENDING_UPLOAD, Store.STATUS_EXPORTED, Store.STATUS_ABANDONED]) {
  const db = makeStoreDb({ sessions: [{ id: 'closed', status }] });
  let rejected = false;
  try { await Store.saveSessionDraft(db, 'closed', { text: 'late draft' }); }
  catch (_) { rejected = true; }
  check(rejected && !db.sessions.get('closed').recording_draft,
        `pause rejects a ${status} session without overwriting its state`);
}

// Request success alone is not a durable save. Hold the transaction between
// its last successful request and oncomplete, then test both possible outcomes.
for (const abort of [false, true]) {
  const original = { id: 's1', status: Store.STATUS_OPEN, recording_draft: { text: 'previous pause' } };
  let atCommit, finish;
  const reachedCommit = new Promise(resolve => { atCommit = resolve; });
  const db = makeStoreDb({ sessions: [original] }, {
    beforeCommit(control) { finish = control; atCommit(); },
  });
  let settled = false;
  const saving = Store.saveSessionDraft(db, 's1', { text: 'new pause' });
  const result = saving.then(() => { settled = true; return null; }, error => { settled = true; return error; });
  await reachedCommit;
  await Promise.resolve();
  check(!settled, 'pause waits for transaction completion after its put request succeeds');
  check(same(db.sessions.get('s1'), original), 'uncommitted draft does not replace the previous pause');
  if (abort) finish.transaction.abort();
  else finish.commit();
  const error = await result;
  check(abort ? !!error : !error, 'pause reports the transaction outcome');
  check(db.sessions.get('s1').recording_draft.text === (abort ? 'previous pause' : 'new pause'),
        'only a committed pause replaces the prior draft');
}

{
  const original = { id: 's1', status: Store.STATUS_OPEN, recording_draft: { text: 'previous pause' } };
  const db = makeStoreDb({ sessions: [original] }, {
    beforeRequest(store, method) {
      if (store === 'sessions' && method === 'put') throw new Error('quota exceeded');
    },
  });
  let error;
  try { await Store.saveSessionDraft(db, 's1', { text: 'new pause' }); }
  catch (caught) { error = caught; }
  check(error?.message === 'quota exceeded' && same(db.sessions.get('s1'), original),
        'a failed draft put reports the storage error and preserves the previous pause');
}

// Repeated pauses replace cleared fields too, and affect only the chosen
// session. Neither rows nor numbering/upload metadata belong to the draft.
{
  const original = {
    id: 's1', status: Store.STATUS_OPEN, tree_count: 2, last_seq: 7,
    data: '2026-12-01', operatore: 'Mario', compresa: 'Serra', region_id: 1,
    mode: 'samples', survey_id: 3, survey_name: 'Inventario', work_package_id: 'sampling_survey:3',
    upload_status: null, uploaded_at: null, exported_at: null,
  };
  const other = { ...original, id: 's2', recording_draft: { text: 'other session' } };
  const trees = [{ id: 1, session_id: 's1', seq: 1 }, { id: 7, session_id: 's1', seq: 7 }];
  const meta = [{ key: 'next_number:martellate:mario', value: 42 }];
  const db = makeStoreDb({ sessions: [original, other], trees, meta });
  await Store.saveSessionDraft(db, 's1', { text: 'first', categoryIds: [3], photos: [{ blob: new Blob(['photo']) }] });
  await Store.saveSessionDraft(db, 's1', { text: '', categoryIds: [], photos: [], position: null });
  const { recording_draft: draft, ...unchanged } = await Store.getSession(db, 's1');
  check(same(draft, { text: '', categoryIds: [], photos: [], position: null }),
        'a second pause replaces removed text, categories, photos and position');
  check(same(unchanged, original) && same(db.sessions.get('s2'), other),
        'pause preserves all session metadata and other sessions');
  check(same([...db.trees.values()], trees) && same([...db.meta.values()], meta),
        'pausing a populated survey preserves its recorded rows and numbering counters');
}

// Consuming a draft and inserting its record is atomic, including when a late
// commit failure follows successful row and counter writes.
for (const method of ['addTree', 'addObservation']) {
  const original = {
    id: 's1', status: Store.STATUS_OPEN, mode: 'martellate', operatore: 'Mario',
    work_package_id: 'harvest:77',
    last_seq: 7, tree_count: 1, recording_draft: { text: 'retry me' },
  };
  const trees = [{ id: 7, session_id: 's1', seq: 7, numero: 8 }];
  const meta = [{ key: 'next_number:harvest:77:mario', value: 9 }];
  const db = makeStoreDb({ sessions: [original], trees, meta }, {
    beforeCommit({ transaction }) { transaction.abort(); },
  });
  let error;
  try { await Store[method](db, 's1', { numero: 10 }); }
  catch (caught) { error = caught; }
  check(!!error && same(db.sessions.get('s1'), original) &&
        same([...db.trees.values()], trees) && same([...db.meta.values()], meta),
        `${method}: failed insert preserves the paused draft, records and counters for retry`);
}

// A queued pause must read the latest row, preserving a concurrent append.
{
  const db = makeStoreDb({ sessions: [{
    id: 's1', status: Store.STATUS_OPEN, last_seq: 7, tree_count: 0,
  }] });
  await Promise.all([
    Store.addTree(db, 's1', { numero: null }),
    Store.saveSessionDraft(db, 's1', { diameter: '42' }),
  ]);
  const row = db.sessions.get('s1');
  check(row.last_seq === 8 && row.tree_count === 1 && row.recording_draft.diameter === '42',
        'pause following a concurrent append preserves its sequence/count and the new draft');
}

{
  const payload = { records: [{ client_record_id: '1' }], csv_text: 'frozen export' };
  const db = makeStoreDb({
    sessions: [{ id: 's1', status: Store.STATUS_OPEN, tree_count: 1, recording_draft: { text: 'previous pause' } }],
    trees: [{ id: 1, session_id: 's1', seq: 1 }],
  });
  const outcomes = await Promise.allSettled([
    Store.setSessionPendingUpload(db, 's1', payload, 1),
    Store.saveSessionDraft(db, 's1', { text: 'late pause' }),
  ]);
  const row = db.sessions.get('s1');
  check(outcomes[0].status === 'fulfilled' && outcomes[1].status === 'rejected' &&
        row.status === Store.STATUS_PENDING_UPLOAD && same(row.upload_payload, payload) && !row.recording_draft,
        'pause queued behind export cannot overwrite its frozen upload or restore an editable draft');
}

{
  const db = makeStoreDb();
  let error;
  try { await Store.saveSessionDraft(db, 'missing', {}); }
  catch (caught) { error = caught; }
  check(!!error && db.sessions.size === 0, 'pause rejects a missing session without creating one');
}

// Mark edits retain capture identity/GPS and commit number checks atomically.
{
  const original={id:1,session_id:'edit',seq:9,ts:'captured',numero:7,gruppo:'A',particella:'1',parcel_id:1,region_id:1,species_id:1,specie:'Abete',d_cm:30,h_m:20,h_measured:1,lat:38.6,lon:16.3,acc_m:3};
  const db=makeStoreDb({sessions:[{id:'edit',status:'open',mode:'martellate',operatore:'Mario',work_package_id:'harvest:77',tree_count:2,last_seq:10}],trees:[original,{...original,id:2,seq:10,numero:8}]});
  const edited=await Store.updateTree(db,'edit',1,{...original,numero:12,gruppo:'B',lat:0,lon:0,acc_m:99,seq:99,ts:'changed'});
  check(edited.gruppo==='B' && edited.numero===12,'mark edit saves mutable fields');
  check(edited.seq===9 && edited.ts==='captured' && edited.lat===38.6 && edited.lon===16.3 && edited.acc_m===3,'mark edit preserves capture identity and GPS');
  check(db.sessions.get('edit').tree_count===2 && db.sessions.get('edit').last_seq===10,'mark edit does not append or change counts');
  let rejected=false;
  try {await Store.updateTree(db,'edit',1,{...edited,numero:8});} catch {rejected=true;}
  check(rejected && db.trees.get(1).numero===12,'duplicate edit rolls back');
  rejected=false;
  try {await Store.updateTree(db,'edit',1,{...original,gruppo:'C'});} catch {rejected=true;}
  check(rejected && db.trees.get(1).gruppo==='B','a stale editor cannot overwrite a newer change');
  check(await Store.getNextMarkNumber(db,db.sessions.get('edit'))===13,'edits advance the scoped mark counter');
  db.sessions.get('edit').status='pending_upload';
  rejected=false;
  try {await Store.updateTree(db,'edit',1,{...edited,gruppo:'C'});} catch {rejected=true;}
  check(rejected && db.trees.get(1).gruppo==='B','frozen uploads cannot be edited');
}

{
  const original={id:1,session_id:'edit',seq:1,numero:1,gruppo:'A',specie:'Abete',particella:'1',d_cm:30,h_m:20};
  const db=makeStoreDb({sessions:[{id:'edit',mode:'martellate',status:'open',operatore:'Mario'}],trees:[original]},
    {beforeRequest(store,method){if(store==='trees' && method==='put')throw Error('disk full');}});
  let rejected=false;
  try {await Store.updateTree(db,'edit',1,{...original,gruppo:'B'});} catch {rejected=true;}
  check(rejected && db.trees.get(1).gruppo==='A','failed edit transaction retains original tree');
}

// Mark numbering belongs to the intervention/operator pair, including old local
// sessions with known context. The unscoped legacy counter cannot seed a pair.
{
  const markSession = (id, intervention, operator='Mario') => ({id, mode:'martellate',
    status:'open', operatore:operator, work_package_id:'harvest:'+intervention});
  const a = markSession('a', 77), b = markSession('b', 78), luigi = markSession('l', 77, 'Luigi');
  const db = makeStoreDb({sessions:[a,b,luigi],
    meta:[{key:'next_number:martellate:mario', value:999}]});
  check(await Store.getNextMarkNumber(db,a) === null, 'a new pair starts blank despite the old global counter');
  const rec = {numero:1, specie:'Abete', particella:'1', parcel_id:1, d_cm:30, h_m:20, gruppo:''};
  await Store.addTree(db,'a',rec);
  check(await Store.getNextMarkNumber(db,a) === 2, 'first numbered mark starts the scoped counter');
  check(await Store.getNextMarkNumber(db,{...a,operatore:' MARIO '}) === 2, 'operator normalization shares a pair');
  check(await Store.getNextMarkNumber(db,b) === null, 'another intervention starts blank');
  check(await Store.getNextMarkNumber(db,luigi) === null, 'another operator starts blank');
  await Store.addTree(db,'l',{...rec,numero:200});
  await Store.addTree(db,'b',{...rec,numero:8});
  check(await Store.getNextMarkNumber(db,luigi) === 201, 'operators can choose coordinated starting ranges');
  check(await Store.getNextMarkNumber(db,b) === 9, 'interventions retain independent counters');
  const another = markSession('another',77);
  db.sessions.set(another.id, another);
  check(await Store.getNextMarkNumber(db,another) === 2, 'another session for the same pair continues it');
  await Store.addTree(db,'another',{...rec,numero:null});
  check(await Store.getNextMarkNumber(db,another) === 2, 'unnumbered marks do not advance the counter');
  await Store.addTree(db,'another',{...rec,numero:20,parcel_id:2,particella:'2'});
  check(await Store.getNextMarkNumber(db,a) === 21, 'another parcel continues the same pair');
  const highest = [...db.trees.values()].find(tree => tree.numero===20);
  await Store.deleteTree(db,'another',highest.id);
  check(await Store.getNextMarkNumber(db,a) === 21, 'deleting a numbered mark does not roll back the remembered counter');
  check(db.meta.get('next_number:martellate:mario').value===999, 'old unscoped metadata remains untouched');
}

{
  const prior={id:'prior',status:'exported',operatore:' MARIO ',harvest_item:{id:77}};
  const fresh={id:'fresh',status:'open',mode:'martellate',operatore:'Mario',work_package_id:'harvest:77'};
  const elsewhere={...fresh,id:'elsewhere',work_package_id:'harvest:78'};
  const legacy={...fresh,id:'legacy',work_package_id:''};
  const trees=[{id:1,session_id:'prior',numero:40}, {id:2,session_id:'elsewhere',numero:900},
    {id:3,session_id:'legacy',numero:800}];
  const db=makeStoreDb({sessions:[prior,fresh,elsewhere,legacy],trees,
    meta:[{key:'next_number:martellate:mario',value:1000}]});
  const before=JSON.stringify([...db.trees.values()]);
  const sessionsBefore=JSON.stringify([...db.sessions.values()]);
  check(await Store.getNextMarkNumber(db,fresh)===41, 'known legacy sessions recover only the matching pair maximum');
  check(JSON.stringify([...db.trees.values()])===before, 'recovering a counter never rewrites saved trees');
  check(JSON.stringify([...db.sessions.values()])===sessionsBefore, 'counter recovery leaves session and upload metadata intact');
  check(await Store.getNextMarkNumber(db,legacy)===null, 'a session without intervention cannot borrow a counter');
  check(await Store.getNextMarkNumber(db,{...fresh,harvest_item:{id:78}})===null,
        'conflicting intervention identifiers cannot seed a pair');
  const direct=makeStoreDb({sessions:[prior,fresh],trees:[trees[0]]});
  await Store.addTree(direct,'fresh',{numero:2,specie:'Abete',particella:'1'});
  check(await Store.getNextMarkNumber(direct,fresh)===41, 'saving before a first lookup still recovers older work');
  const row={...trees[0],specie:'Abete',particella:'1',gruppo:'',d_cm:30,h_m:20};
  const editable={...prior,status:'open'};
  const editing=makeStoreDb({sessions:[editable,fresh],trees:[row]});
  await Store.updateTree(editing,'prior',1,{...row,numero:2});
  check(await Store.getNextMarkNumber(editing,fresh)===41, 'editing down before recovery retains the recorded high-water mark');
  const deleting=makeStoreDb({sessions:[editable,fresh],trees:[row]});
  await Store.deleteTree(deleting,'prior',1);
  check(await Store.getNextMarkNumber(deleting,fresh)===41, 'deleting before recovery retains the recorded high-water mark');
  const failing=makeStoreDb({sessions:[fresh]}, {
    beforeRequest(store,method){if(store==='meta' && method==='put')throw Error('counter write failed');},
  });
  let rejected=false;
  try {await Store.addTree(failing,'fresh',{numero:1});} catch {rejected=true;}
  check(rejected && failing.trees.size===0 && failing.meta.size===0,
        'a counter write failure rolls back its tree insert');
}

if (failures.length) {
  console.error(failures.join('\n'));
  process.exit(1);
}
console.log(`${pass} store tests passed`);
