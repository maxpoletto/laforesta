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

function makeStoreDb({ sessions = [], trees = [], meta = [] } = {}) {
  const data = {
    sessions: new Map(sessions.map(row => [row.id, { ...row }])),
    trees: new Map(trees.map(row => [row.id, { ...row }])),
    meta: new Map(meta.map(row => [row.key, { ...row }])),
  };
  // IndexedDB serializes overlapping readwrite transactions. A second tab's
  // session read must not run until the first append transaction completes.
  let turn = Promise.resolve();
  const db = {
    ...data,
    transaction() {
      const ready = turn;
      let release;
      turn = new Promise(resolve => { release = resolve; });
      let pending = 0;
      let completed = false;
      const transaction = {
        error: null,
        objectStore(name) {
          if (name === 'sessions') return objectStore(data.sessions, 'id');
          if (name === 'trees') return treeStore(data.trees);
          if (name === 'meta') return objectStore(data.meta, 'key');
          throw new Error(`unknown store ${name}`);
        },
        abort() {
          if (completed) return;
          completed = true;
          release();
          queueMicrotask(() => transaction.onabort?.());
        },
      };
      function request(action) {
        const result = {};
        pending += 1;
        ready.then(() => queueMicrotask(() => {
          if (completed) return;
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
                if (pending === 0 && !completed && transaction.oncomplete) {
                  completed = true;
                  transaction.oncomplete();
                  release();
                }
              }, 0);
            }
          }
        }));
        return result;
      }
      function objectStore(rows, keyField) {
        return {
          get(key) {
            return request(() => {
              const row = rows.get(key);
              return row ? { ...row } : row;
            });
          },
          put(row) {
            return request(() => {
              rows.set(row[keyField], { ...row });
              return row[keyField];
            });
          },
        };
      }
      function treeStore(rows) {
        return {
          ...objectStore(rows, 'id'),
          add(row) {
            return request(() => {
              const id = rows.size ? Math.max(...rows.keys()) + 1 : 1;
              rows.set(id, { ...row, id });
              return id;
            });
          },
          delete(key) {
            return request(() => rows.delete(key));
          },
          index(name) {
            if (name !== 'by_session') throw new Error(`unknown index ${name}`);
            return {
              getAll(sessionId) {
                return request(() => [...rows.values()]
                  .filter(row => row.session_id === sessionId)
                  .map(row => ({ ...row })));
              },
              count(sessionId) {
                return request(() => [...rows.values()]
                  .filter(row => row.session_id === sessionId).length);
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
check(Store.SCHEMA_VERSION === 9, 'schema v9 includes history detail cache rows');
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
  const metaKey = 'next_number:martellate:mario';
  const db = makeStoreDb({
    sessions: [{ id: 's1', status: Store.STATUS_OPEN, operatore: 'Mario', mode: 'martellate', tree_count: 2 }],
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
  await Store.addTree(db, 's1', { numero: null, parcel_id: 100, sample_area_id: 10 });
  check(db.trees.size === 2, `${mode}: blank numbers remain permitted`);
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

if (failures.length) {
  console.error(failures.join('\n'));
  process.exit(1);
}
console.log(`${pass} store tests passed`);
