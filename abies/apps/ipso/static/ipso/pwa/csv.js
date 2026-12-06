// CSV serialisation for ipso, matching abies' Italian conventions:
// semicolon separator, comma decimal, UTF-8 BOM, CRLF newlines,
// DD/MM/YYYY date format.
//
// Pure functions only — testable from node, no DOM, no Date timezone surprises
// (caller provides a Date for filename and a YYYY-MM-DD string for the row).
'use strict';

if (typeof module !== 'undefined' && typeof require !== 'undefined' &&
    typeof FIELD_SAMPLE_AREA_ID === 'undefined') {
  Object.assign(globalThis, require('./constants.js'));
}

if (typeof module !== 'undefined' && typeof require !== 'undefined' &&
    typeof S === 'undefined') {
  Object.assign(globalThis, require('./strings_it.js'));
}

const CSV_BOM = '﻿';
const CSV_SEP = ';';
const CSV_NL = '\r\n';
const HEADER = S.CSV_HEADER;
const SAMPLE_AREA_HEADER = S.CSV_HEADER_SAMPLE_AREA;
const PRESERVED_HEADER = S.CSV_HEADER_PRESERVED;
const FORMULA_PREFIX_RE = /^[=+\-@\t\r\n]/;
const NUMERIC_LITERAL_RE = /^[+-]?(?:\d+|\d*[.,]\d+)(?:[eE][+-]?\d+)?$/;

// Sentinel used in the filename's particella slot for catastrofate sessions.
const FILENAME_DAMAGED = S.CSV_FILENAME_CATASTROFATE;

function pad2(n) { return n < 10 ? '0' + n : '' + n; }

// Convert YYYY-MM-DD (the form session.data holds) to DD/MM/YYYY.
function formatDate(iso) {
  const m = String(iso).match(/^(\d{4})-(\d{2})-(\d{2})$/);
  if (!m) throw new Error(S.CSV_ERROR_DATE_FORMAT(iso));
  return m[3] + '/' + m[2] + '/' + m[1];
}

// Italian decimal: dot -> comma. Pass-through for integers and empty values.
function fmtFloat(v, decimals) {
  if (v == null || Number.isNaN(v)) return '';
  return v.toFixed(decimals).replace('.', ',');
}

function fmtInt(v) {
  if (v == null || Number.isNaN(v)) return '';
  return '' + Math.round(v);
}

function hardenCSVFormula(value) {
  const str = String(value == null ? '' : value);
  if (FORMULA_PREFIX_RE.test(str) && !NUMERIC_LITERAL_RE.test(str.trim())) {
    return `'${str}`;
  }
  return str;
}

// Defensive escape: neutralize spreadsheet formulas, then wrap a field in
// double quotes if it contains the separator, a double quote, or a newline.
// Double up internal quotes.
function escapeField(s) {
  const str = hardenCSVFormula(s);
  if (/[;"\r\n]/.test(str)) {
    return '"' + str.replace(/"/g, '""') + '"';
  }
  return str;
}

function includeSampleArea(session) {
  return session && session.mode === IPSO_MODE_SAMPLES;
}

function includePreserved(session) {
  return session && session.mode === IPSO_MODE_FREE_SURVEY;
}

function includeObservations(session) {
  return session && session.mode === IPSO_MODE_OBSERVATIONS;
}

function csvHeader(session) {
  if (session?.mode === IPSO_MODE_POINTS) return S.POINT_HEADERS;
  if (includeObservations(session)) return S.CSV_HEADER_OBSERVATIONS;
  const header = includeSampleArea(session)
    ? [...HEADER.slice(0, 3), SAMPLE_AREA_HEADER, ...HEADER.slice(3)]
    : HEADER;
  if (!session?.mode || session.mode === IPSO_MODE_MARTELLATE) {
    return [...header.slice(0, 5), S.DATA_COL_GRUPPO, ...header.slice(5)];
  }
  if (!includePreserved(session)) return header;
  const insertAt = header.length - 4;
  return [
    ...header.slice(0, insertAt),
    PRESERVED_HEADER,
    ...header.slice(insertAt),
  ];
}

function sampleAreaNumber(reference, sampleAreaId) {
  const areas = reference?.[IPSO_REF_SAMPLING]?.[IPSO_REF_SAMPLE_AREAS] || [];
  const area = areas.find((row) =>
    row && row[FIELD_SAMPLE_AREA_ID] === sampleAreaId
  );
  return area ? area.number || '' : '';
}

function formatHeader(session) {
  return csvHeader(session).map(escapeField).join(CSV_SEP);
}

function formatRow(rec, session, reference) {
  if (session?.mode === IPSO_MODE_POINTS) {
    return [session.point_set_name, rec.seq, rec.segment, rec.taken_at,
      rec.lat.toString().replace('.', ','), rec.lon.toString().replace('.', ','),
      rec.acc_m.toString().replace('.', ','), rec.note,
      session.operatore, formatDate(session.data), session.compresa].map(escapeField).join(CSV_SEP);
  }
  if (includeObservations(session)) return formatObservationRow(rec, session);
  const damaged = !!session.catastrofata;
  // Particella is per-tree (auto-detected or manually overridden) so it
  // is carried on `rec`, not the session. Catastrofate sessions are
  // identified by the dedicated column; their Particella column is the
  // actual mark location, not blank.
  const cells = [
    formatDate(session.data),
    session.compresa,
    rec.particella || '',
  ];
  if (includeSampleArea(session)) {
    cells.push(sampleAreaNumber(reference, rec[FIELD_SAMPLE_AREA_ID]));
  }
  cells.push(
    damaged ? '1' : '0',
    fmtInt(rec.numero),
    ...(!session?.mode || session.mode === IPSO_MODE_MARTELLATE ? [rec.gruppo || ''] : []),
    rec.specie,
    fmtInt(rec.d_cm),
    fmtInt(rec.h_m),
    rec.h_measured ? '1' : '0',
  );
  if (includePreserved(session)) cells.push(rec[FIELD_PRESERVED] ? '1' : '0');
  cells.push(
    fmtFloat(rec.lat, 6),
    fmtFloat(rec.lon, 6),
    fmtInt(rec.acc_m),
    session.operatore || '',
  );
  return cells.map(escapeField).join(CSV_SEP);
}

function formatObservationRow(rec, session) {
  const photos = Array.isArray(rec[FIELD_PHOTOS]) ? rec[FIELD_PHOTOS] : [];
  const photoNames = photos
    .map((photo) => photo && photo[FIELD_ORIGINAL_FILENAME] || '')
    .filter((name) => name);
  const categories = Array.isArray(rec[FIELD_CATEGORIES])
    ? rec[FIELD_CATEGORIES].join(', ')
    : '';
  const cells = [
    formatDate(session.data),
    session.compresa,
    rec[FIELD_TEXT] || '',
    categories,
    fmtFloat(rec.lat, 6),
    fmtFloat(rec.lon, 6),
    fmtInt(rec.acc_m),
    session.operatore || '',
    fmtInt(photos.length),
    photoNames.join(', '),
  ];
  return cells.map(escapeField).join(CSV_SEP);
}

// Full CSV file as a string. Caller wraps in a Blob and triggers download.
function formatFile(session, trees, reference) {
  const lines = [formatHeader(session)];
  for (const t of trees) lines.push(formatRow(t, session, reference));
  return CSV_BOM + lines.join(CSV_NL) + CSV_NL;
}

// Filename: ipso_<compresa>[_catastrofate]_<YYYY-MM-DD>_<HHMM>.csv
// Particella is no longer carried on the session (it's per-tree now), so
// it does not appear in the filename. The HHMM stamp keeps multiple
// sessions in the same compresa on the same day distinct.
// `now` is a Date (caller supplies; tests inject a fixed Date).
// `kind` is 'final' (default) or 'backup' (then includes a seq suffix).
function filename(session, now, kind, seq) {
  const regionName = sanitize(session.compresa);
  const date = session.data;  // already YYYY-MM-DD
  const hhmm = pad2(now.getHours()) + pad2(now.getMinutes());
  const parts = ['ipso'];
  if (includeObservations(session)) parts.push(S.CSV_FILENAME_OBSERVATIONS);
  parts.push(session.mode === IPSO_MODE_POINTS ? sanitize(session.point_set_name) : regionName);
  if (session.catastrofata) parts.push(FILENAME_DAMAGED);
  parts.push(date, hhmm);
  let base = parts.join('_');
  if (kind === 'backup') base += '_backup_' + seq;
  return base + '.csv';
}

// Replace anything that's not [A-Za-z0-9._-] with underscore. Keeps the
// filename safe across Android Downloads providers.
function sanitize(s) {
  return String(s).replace(/[^A-Za-z0-9._-]+/g, '_');
}

const csv = {
  CSV_BOM, CSV_SEP, CSV_NL, HEADER, SAMPLE_AREA_HEADER, PRESERVED_HEADER,
  FILENAME_DAMAGED,
  formatDate, fmtFloat, fmtInt, hardenCSVFormula, escapeField, sampleAreaNumber,
  includeSampleArea, includePreserved, includeObservations,
  formatHeader, formatRow, formatFile,
  filename, sanitize,
};
if (typeof module !== 'undefined') module.exports = csv;
