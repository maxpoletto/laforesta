import { createRequire } from 'module';
import { webcrypto } from 'node:crypto';
import assert from 'node:assert/strict';

const require = createRequire(import.meta.url);
const upload = require('./upload.js');
const {
  FIELD_CATEGORY_IDS, FIELD_CLIENT_PHOTO_ID, FIELD_CONTENT_TYPE,
  FIELD_HEIGHT_PX, FIELD_LAT, FIELD_LON, FIELD_MAX_BYTES,
  FIELD_ORIGINAL_FILENAME, FIELD_PHOTOS, FIELD_PRESERVED, FIELD_SIZE_BYTES,
  FIELD_TAKEN_AT, FIELD_TEXT, FIELD_WIDTH_PX,
  IPSO_REF_UPLOAD,
} = require('./constants.js');

let pass = 0;
const failures = [];

function check(ok, msg) {
  if (ok) pass += 1;
  else failures.push(msg);
}

function checkThrows(fn, needle, msg) {
  try {
    fn();
    failures.push(msg + ' (no error)');
  } catch (e) {
    if (String(e.message || e).includes(needle)) pass += 1;
    else failures.push(msg + ` (got ${e.message})`);
  }
}

function reference() {
  return {
    reference_version: 'ref-1',
    species: [{ id: 10, common: 'Abete' }],
    parcels: [
      { region_id: 1, parcel_id: 100, compresa: 'Serra', particella: '1' },
      { region_id: 1, parcel_id: 101, compresa: 'Serra', particella: '2' },
    ],
    sampling: {
      surveys: [{
        survey_id: 7,
        sample_grid_id: 70,
        sample_area_max_numbers: { '123': 3 },
      }],
      sample_areas: [
        { sample_area_id: 123, sample_grid_id: 70, parcel_id: 100, compresa: 'Serra', particella: '1', number: 'A1' },
        { sample_area_id: 124, sample_grid_id: 70, parcel_id: 101, compresa: 'Serra', particella: '2', number: 'A2' },
      ],
    },
    pai: {
      preserved_trees: [
        { parcel_id: 100, number: 8 },
        { parcel_id: 101, number: 4 },
      ],
    },
  };
}

function sess(mode) {
  return {
    id: '11111111-1111-4111-8111-111111111111',
    mode,
    region_id: 1,
    survey_id: mode === upload.UPLOAD_MODE_SAMPLES ? 7 : null,
    reference_version: 'ref-1',
    work_package_id: mode === upload.UPLOAD_MODE_SAMPLES ? 'sampling_survey:7' : '',
    operatore: 'Mario Rossi',
    data: '2026-06-17',
    compresa: 'Serra',
    catastrofata: false,
    started_at: '2026-06-17T08:00:00Z',
    exported_at: '2026-06-17T09:00:00Z',
  };
}

function tree(overrides = {}) {
  return Object.assign({
    id: 1,
    seq: 1,
    particella: '1',
    region_id: 1,
    parcel_id: 100,
    species_id: 10,
    sample_area_id: 123,
    coppice: false,
    numero: 4,
    specie: 'Abete',
    d_cm: 42,
    h_m: 22,
    h_measured: false,
    lat: 38.5,
    lon: 16.3,
    acc_m: 5,
  }, overrides);
}

const martellatePayload = upload.buildUploadPayload(
  sess(upload.UPLOAD_MODE_MARTELLATE),
  [tree({ numero: null })],
  reference(),
  'csv',
);

{
  const session = {...sess('points'), point_set_name: 'Traccia', region_id: null};
  assert.throws(() => upload.buildUploadPayload(session, [], reference(), ''), /compresa valida/);
  await assert.rejects(upload.uploadSession({payload: {session, records: []}}), /compresa valida/);
  const payload = upload.buildUploadPayload({...session, region_id: 1}, [], reference(), '');
  assert.equal(payload.session.region_id, 1);
  pass += 3;
}

// Legacy coordinate-based area inference uses WGS84 ellipsoidal distances.
{
  const refs = reference();
  refs.sampling.sample_areas = [{ ...refs.sampling.sample_areas[0], lat: 0, lon: 0, r_m: 12 }];
  const degrees = meters => meters / 6378137 * 180 / Math.PI; // Equator fixture.
  for (const [meters, expected] of [[11.999, 123], [12, 123], [12.001, null]]) {
    const payload = upload.buildUploadPayload(sess(upload.UPLOAD_MODE_SAMPLES),
      [tree({ sample_area_id: null, lat: 0, lon: degrees(meters) })], refs, 'csv');
    check(payload.records[0].sample_area_id === expected, `area boundary ${meters} m is classified correctly`);
  }
  refs.sampling.sample_areas.push({ ...refs.sampling.sample_areas[0], sample_area_id: 124, lon: degrees(8) });
  const nearest = upload.buildUploadPayload(sess(upload.UPLOAD_MODE_SAMPLES),
    [tree({ sample_area_id: null, lat: 0, lon: degrees(7) })], refs, 'csv');
  check(nearest.records[0].sample_area_id === 124, 'overlapping areas choose the nearest center');
  const captured = upload.buildUploadPayload(sess(upload.UPLOAD_MODE_SAMPLES),
    [tree({ sample_area_id: 123, lat: 0, lon: degrees(100) })], refs, 'csv');
  check(captured.records[0].sample_area_id === 123, 'captured area IDs are preserved independently of new inference');
}
check(
  martellatePayload.records[0].number === null,
  'martellate upload keeps blank numbers blank',
);
check(
  martellatePayload.session.completed_at === '2026-06-17T09:00:00Z',
  'upload payload uses exported_at as legacy completed_at fallback',
);

const explicitCompletedPayload = upload.buildUploadPayload(
  {
    ...sess(upload.UPLOAD_MODE_MARTELLATE),
    completed_at: '2026-06-17T08:45:00Z',
  },
  [tree({ numero: null })],
  reference(),
  'csv',
);
check(
  explicitCompletedPayload.session.completed_at === '2026-06-17T08:45:00Z',
  'upload payload preserves explicit completed_at',
);

const liveCompletedPayload = upload.buildUploadPayload(
  {
    ...sess(upload.UPLOAD_MODE_MARTELLATE),
    exported_at: '',
  },
  [tree({ numero: null })],
  reference(),
  'csv',
);
check(
  !Number.isNaN(Date.parse(liveCompletedPayload.session.completed_at)),
  'upload payload fills completed_at for live session completion',
);

check(upload.isSupportedUploadMode(upload.UPLOAD_MODE_FREE_SURVEY),
      'free-survey mode is upload-supported');
check(upload.isSupportedUploadMode(upload.UPLOAD_MODE_OBSERVATIONS),
      'observations mode is upload-supported');
check(!upload.isSupportedUploadMode('pai'),
      'standalone PAI mode is no longer upload-supported');


const observationPayload = upload.buildUploadPayload(
  sess(upload.UPLOAD_MODE_OBSERVATIONS),
  [{
    id: 5,
    seq: 3,
    region_id: 1,
    [FIELD_TEXT]: 'sentiero danneggiato',
    [FIELD_CATEGORY_IDS]: [12],
    lat: 38.5,
    lon: 16.3,
    acc_m: 5,
    [FIELD_PHOTOS]: [{
      [FIELD_CLIENT_PHOTO_ID]: 'photo-1',
      [FIELD_CONTENT_TYPE]: 'image/jpeg',
      [FIELD_SIZE_BYTES]: 3,
      [FIELD_WIDTH_PX]: 20,
      [FIELD_HEIGHT_PX]: 10,
      [FIELD_ORIGINAL_FILENAME]: 'sentiero.jpg',
      [FIELD_LAT]: 38.51,
      [FIELD_LON]: 16.31,
      [FIELD_TAKEN_AT]: '2026-07-30T13:33:37.000Z',
      blob: new Blob(['abc'], { type: 'image/jpeg' }),
    }],
  }],
  reference(),
  'csv',
);
check(
  observationPayload.session.mode === upload.UPLOAD_MODE_OBSERVATIONS &&
    observationPayload.records[0][FIELD_TEXT] === 'sentiero danneggiato',
  'observations upload builds observation records',
);
check(
  upload.uploadPayloadHasFiles(observationPayload),
  'observations upload detects local photo blobs',
);
const strippedObservationPayload = upload.stripUploadPayloadFiles(observationPayload);
check(
  !('blob' in strippedObservationPayload.records[0][FIELD_PHOTOS][0]),
  'observations multipart wire payload strips local blobs',
);
const strippedPhoto = strippedObservationPayload.records[0][FIELD_PHOTOS][0];
check(
  strippedPhoto[FIELD_CLIENT_PHOTO_ID] === 'photo-1' &&
    strippedPhoto[FIELD_WIDTH_PX] === 20 &&
    strippedPhoto[FIELD_HEIGHT_PX] === 10 &&
    strippedPhoto[FIELD_LAT] === 38.51 &&
    strippedPhoto[FIELD_LON] === 16.31 &&
    strippedPhoto[FIELD_TAKEN_AT] === '2026-07-30T13:33:37.000Z',
  'observations multipart wire payload keeps photo metadata',
);

// Validate photo constraints while building the payload, before app.js freezes
// the session. Current server configuration overrides offline fallback bounds.
for (const [name, limits, photos] of [
  ['per-observation count', { max_per_observation: 1 }, [strippedPhoto, strippedPhoto]],
  ['per-file bytes', { max_photo_bytes: 2 }, [{ ...strippedPhoto, size_bytes: 3 }]],
  ['decoded pixels', { max_pixels: 1 }, [strippedPhoto]],
  ['request photo count', { max_files: 1 }, [strippedPhoto, strippedPhoto]],
  ['combined bytes', { max_total_bytes: 2 }, [{ ...strippedPhoto, size_bytes: 3 }]],
]) {
  try {
    upload.buildUploadPayload(sess(upload.UPLOAD_MODE_OBSERVATIONS), [{
      seq: 1, ...observationPayload.records[0], [FIELD_PHOTOS]: photos,
    }], { ...reference(), [IPSO_REF_UPLOAD]: { photo_limits: limits } }, 'csv');
    failures.push(`photo ${name} was not rejected before session freeze`);
  } catch (error) {
    check(Boolean(error.message), `photo ${name} has actionable pre-freeze guidance`);
  }
}
check(
  upload.uploadMaxBytes({ [IPSO_REF_UPLOAD]: { [FIELD_MAX_BYTES]: 12345 } }) === 12345,
  'upload max bytes comes from reference upload limits',
);
check(
  upload.uploadMaxBytes({}) === 30 * 1024 * 1024,
  'upload max bytes falls back to the 30 MiB default',
);
const estimatedObservationBytes = upload.estimatedUploadBytes(observationPayload);
try {
  upload.buildUploadPayload(sess(upload.UPLOAD_MODE_OBSERVATIONS), [{
    seq: 1, ...observationPayload.records[0],
  }], { ...reference(), [IPSO_REF_UPLOAD]: { [FIELD_MAX_BYTES]: 1 } }, 'csv');
  failures.push('whole request size was not rejected before session freeze');
} catch (error) {
  check(Boolean(error.message), 'whole request size is checked during payload construction');
}
check(
  estimatedObservationBytes > 3,
  'observations multipart upload estimates photo bytes plus overhead',
);
try {
  await upload.uploadSession({
    token: 't',
    sessionId: 'session-1',
    payload: observationPayload,
    maxBytes: estimatedObservationBytes - 1,
  });
  failures.push('oversized upload preflight rejects before fetch (no error)');
} catch (e) {
  if (e && e.klass === 'hard:too_large') pass += 1;
  else failures.push(`oversized upload preflight rejects before fetch (got ${e && e.klass})`);
}

const freeSurveyPayload = upload.buildUploadPayload(
  sess(upload.UPLOAD_MODE_FREE_SURVEY),
  [tree({ numero: 1, [FIELD_PRESERVED]: false })],
  reference(),
  'csv',
);
check(
  freeSurveyPayload.records[0].number === 1 &&
    freeSurveyPayload.records[0][FIELD_PRESERVED] === false,
  'free-survey upload preserves supplied ordinary tree numbers',
);

checkThrows(
  () => upload.buildUploadPayload(
    sess(upload.UPLOAD_MODE_FREE_SURVEY),
    [tree({ numero: null, [FIELD_PRESERVED]: false })],
    reference(),
    'csv',
  ),
  'numero obbligatorio',
  'free-survey upload rejects blank ordinary tree numbers',
);

const freePreservedPayload = upload.buildUploadPayload(
  sess(upload.UPLOAD_MODE_FREE_SURVEY),
  [tree({ numero: 9, [FIELD_PRESERVED]: true })],
  reference(),
  'csv',
);
check(
  freePreservedPayload.records[0].number === 9 &&
    freePreservedPayload.records[0][FIELD_PRESERVED] === true,
  'free-survey upload carries preserved-tree numbers',
);

checkThrows(
  () => upload.buildUploadPayload(
    sess(upload.UPLOAD_MODE_FREE_SURVEY),
    [tree({ numero: null, [FIELD_PRESERVED]: true })],
    reference(),
    'csv',
  ),
  'numero obbligatorio',
  'free-survey upload rejects blank preserved-tree numbers',
);

checkThrows(
  () => upload.buildUploadPayload(
    sess(upload.UPLOAD_MODE_SAMPLES), [tree({ numero: null })], reference(), 'csv',
  ),
  'numero obbligatorio',
  'samples upload rejects missing number',
);


checkThrows(
  () => upload.buildUploadPayload(
    sess(upload.UPLOAD_MODE_SAMPLES),
    [tree({ id: 1, seq: 1, numero: 4 }), tree({ id: 2, seq: 2, numero: 4 })],
    reference(),
    'csv',
  ),
  'numero già usato',
  'samples upload rejects duplicate number in the same sample area',
);

const sampleDistinctAreas = upload.buildUploadPayload(
  sess(upload.UPLOAD_MODE_SAMPLES),
  [
    tree({ id: 1, seq: 1, sample_area_id: 123, particella: '1', numero: 4 }),
    tree({ id: 2, seq: 2, sample_area_id: 124, particella: '2', parcel_id: 101, numero: 4 }),
  ],
  reference(),
  'csv',
);
check(
  sampleDistinctAreas.records.length === 2,
  'samples upload allows same number in different sample areas',
);

checkThrows(
  () => upload.buildUploadPayload(
    sess(upload.UPLOAD_MODE_SAMPLES), [tree({ numero: 3 })], reference(), 'csv',
  ),
  'numero già presente',
  'samples upload rejects numbers already covered by reference max',
);


checkThrows(
  () => upload.buildUploadPayload(
    sess(upload.UPLOAD_MODE_FREE_SURVEY),
    [tree({ numero: 8, [FIELD_PRESERVED]: true })],
    reference(),
    'csv',
  ),
  'numero già presente',
  'free-survey upload rejects preserved numbers already present in the same parcel',
);

const freePreservedDistinctParcels = upload.buildUploadPayload(
  sess(upload.UPLOAD_MODE_FREE_SURVEY),
  [tree({ id: 1, seq: 1, particella: '1', numero: 9, [FIELD_PRESERVED]: true }),
   tree({ id: 2, seq: 2, particella: '2', parcel_id: 101, numero: 9, [FIELD_PRESERVED]: true })],
  reference(),
  'csv',
);
check(
  freePreservedDistinctParcels.records.length === 2,
  'free-survey upload allows the same preserved number in different parcels',
);

checkThrows(
  () => upload.buildUploadPayload(
    sess(upload.UPLOAD_MODE_FREE_SURVEY),
    [tree({ id: 1, seq: 1, particella: '1', numero: 5, [FIELD_PRESERVED]: false }),
     tree({ id: 2, seq: 2, particella: '2', parcel_id: 101, numero: 5, [FIELD_PRESERVED]: false })],
    reference(),
    'csv',
  ),
  'numero già usato',
  'free-survey upload rejects duplicate ordinary sample numbers',
);


// New rows use IDs captured at record time even if names are later renamed or
// reused for different entities in the current reference bundle.
{
  const changed = reference();
  changed.species = [{ id: 99, common: 'Abete' }];
  changed.parcels = [
    { region_id: 9, parcel_id: 999, compresa: 'Serra', particella: '1' },
  ];
  changed.sampling.sample_areas = [];
  const payload = upload.buildUploadPayload(
    sess(upload.UPLOAD_MODE_SAMPLES), [tree()], changed, 'csv',
  );
  const record = payload.records[0];
  check(payload.session.region_id === 1, 'upload preserves the recorded region ID');
  check(record.region_id === 1, 'record payload preserves its recorded region ID');
  check(record.parcel_id === 100, 'record payload preserves its recorded parcel ID');
  check(record.species_id === 10, 'record payload preserves its recorded species ID');
  check(record.sample_area_id === 123, 'record payload preserves its recorded sample-area ID');
  check(record.coppice === false, 'record payload preserves the high-forest flag');
}

// Pre-v7 rows remain uploadable through the old name-resolution fallback.
{
  const legacySession = sess(upload.UPLOAD_MODE_MARTELLATE);
  delete legacySession.region_id;
  delete legacySession.survey_id;
  const legacyTree = tree({ numero: null });
  delete legacyTree.region_id;
  delete legacyTree.parcel_id;
  delete legacyTree.species_id;
  const payload = upload.buildUploadPayload(legacySession, [legacyTree], reference(), 'csv');
  check(payload.session.region_id === 1, 'legacy session resolves region by display name');
  check(payload.records[0].parcel_id === 100, 'legacy row resolves parcel by display name');
  check(payload.records[0].species_id === 10, 'legacy row resolves species by display name');
}

check(upload.paiMaxNumberForParcel(reference(), 100) === 8, 'PAI max number helper reads reference');

const backoffCases = [
  [0, 0], [1, 2000], [2, 4000], [3, 8000], [4, 16000], [5, 30000], [99, 30000],
];
for (const [attempt, expected] of backoffCases) {
  check(
    upload.backoffMs(attempt) === expected,
    `backoffMs(${attempt}) returns ${expected}`,
  );
}
check(upload.backoffMs(Number.NaN) === 0, 'backoffMs ignores non-finite attempts');

const httpCases = [
  [200, 'ok'],
  [401, 'hard:auth'],
  [409, 'hard:conflict'],
  [413, 'hard:too_large'],
  [422, 'hard:invalid_csv'],
  [429, 'soft:rate_limited'],
  [500, 'soft:server'],
  [599, 'soft:server'],
  [400, 'hard:invalid_csv'],
  [404, 'hard:invalid_csv'],
  [600, 'hard:invalid_csv'],
];
for (const [status, expected] of httpCases) {
  check(
    upload.classifyHttp(status) === expected,
    `classifyHttp(${status}) returns ${expected}`,
  );
}
check(
  upload.classifyNetwork() === 'soft:network',
  'classifyNetwork keeps network failures retryable',
);

// An older frozen observation payload has no page plan. Simulate a lost
// response after the server accepted page two, then restart from the snapshot.
{
  if (!globalThis.crypto) globalThis.crypto = webcrypto;
  const csvText = '\uFEFFnome;nota\r\n"è;🌲\n"\r\n';
  const photos = observationPayload.records[0].photos;
  const payload = {
    session: observationPayload.session, csv_text: csvText,
    records: Array.from({length: 3}, (_, i) => ({
      ...observationPayload.records[0], client_record_id: String(i + 1),
      photos: [{ ...photos[0], client_photo_id: 'photo-' + i }],
    })),
  };
  const args = {sessionId: payload.session.session_id, token: 'device', payload,
    reference: {upload: {photo_limits: {max_files: 1}}}};
  const pages = new Map();
  const attempts = [];
  const realFetch = globalThis.fetch;
  let nextOffset = 0;
  try {
    globalThis.fetch = async (url, request) => {
      assert.equal(url, '/api/ipso/uploads/pages/');
      const page = JSON.parse(request.body.get('payload'));
      attempts.push(page.offset);
      assert.equal(await request.body.get('photo:photo-' + page.offset).text(), 'abc');
      if (pages.has(page.offset)) assert.deepEqual(page, pages.get(page.offset));
      else {
        assert.equal(page.offset, nextOffset);
        pages.set(page.offset, page);
        nextOffset += page.records.length;
      }
      if (attempts.length === 2) throw new Error('offline');
      return {status: 200, json: async () => ({ next_offset: nextOffset })};
    };
    await assert.rejects(upload.uploadSession(args), error => error.klass === 'soft:network');
    await upload.uploadSession({ ...args, payload: structuredClone(payload) });
    assert.deepEqual(attempts, [0, 1, 0, 2]);
    assert.equal([...pages.values()].map(page => page.csv_text).join(''), csvText);
    assert.equal(new Set([...pages.values()].map(page => page.transfer)).size, 1);
    pass++;
  } finally {
    globalThis.fetch = realFetch;
  }
}

// A repair can discover that an earlier page is missing while the phone is
// already sending a later one. Replay only at a boundary of the frozen plan.
{
  const payload = { session: observationPayload.session, records: [{}, {}, {}, {}], page_ends: [2, 3, 4] };
  const args = { sessionId: payload.session.session_id, payload };
  const realFetch = globalThis.fetch;
  try {
    for (const [replies, expected, success] of [
      [[{next_offset: 2}, {next_offset: 0, recovering: true}, {next_offset: 3}, {next_offset: 4}],
        [0, 2, 0, 3], true],
      [[{next_offset: 2}, {next_offset: 0}], [0, 2], false],
      [[{next_offset: 2}, {next_offset: 1, recovering: true}], [0, 2], false],
      [[{next_offset: 0, recovering: true}], [0], false],
    ]) {
      const offsets = [];
      globalThis.fetch = async (_url, request) => {
        offsets.push(JSON.parse(request.body).offset);
        const reply = replies[offsets.length - 1];
        return {status: 200, json: async () => reply};
      };
      if (success) await upload.uploadSession(args);
      else await assert.rejects(upload.uploadSession(args), error => error.klass === 'hard:conflict');
      assert.deepEqual(offsets, expected);
      pass++;
    }
  } finally {
    globalThis.fetch = realFetch;
  }
}

// Operational groups belong only to marks, including old local sessions.
check(upload.buildUploadPayload(sess('martellate'), [tree({gruppo:'C'})], reference()).records[0].group === 'C', 'mark upload preserves group');
check(!('group' in upload.buildUploadPayload(sess('samples'), [tree({gruppo:'C', sample_area_id:123})], reference()).records[0]), 'survey upload excludes operational group');

if (failures.length) {
  console.error(failures.join('\n'));
  process.exit(1);
}
console.log(`${pass} upload tests passed`);
