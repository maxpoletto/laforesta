import { createRequire } from 'module';

const require = createRequire(import.meta.url);
const csv = require('./csv.js');

let pass = 0;
const failures = [];

function check(ok, msg) {
  if (ok) pass += 1;
  else failures.push(msg);
}

const session = {
  mode: 'samples',
  data: '2026-06-17',
  compresa: 'Capistrano',
  catastrofata: false,
  operatore: 'Mario Rossi',
};
const tree = {
  particella: '1',
  sample_area_id: 123,
  numero: 4,
  specie: 'Abete',
  d_cm: 42,
  h_m: 22,
  h_measured: false,
  lat: 38.512345,
  lon: 16.123456,
  acc_m: 5,
};

const reference = {
  sampling: {
    sample_areas: [{ sample_area_id: 123, number: '3 bis' }],
  },
};

const lines = csv.formatFile(session, [tree], reference).slice(csv.CSV_BOM.length).trimEnd().split(csv.CSV_NL);
const header = lines[0].split(csv.CSV_SEP);
const row = lines[1].split(csv.CSV_SEP);
check(header[3] === csv.SAMPLE_AREA_HEADER, 'sample CSV header includes sample area after Particella');
check(row[3] === '3 bis', 'sample CSV row includes human-readable sample area number');
check(row[4] === '0', 'Catastrofata column stays after sample area');

const missingArea = csv.formatRow({ ...tree, sample_area_id: null }, session, reference).split(csv.CSV_SEP);
check(missingArea[3] === '', 'missing sample area is exported blank');

const unknownArea = csv.formatRow({ ...tree, sample_area_id: 999 }, session, reference).split(csv.CSV_SEP);
check(unknownArea[3] === '', 'unknown sample area is exported blank rather than leaking an internal id');

const markLines = csv.formatFile({ ...session, mode: 'martellate' }, [tree], reference).slice(csv.CSV_BOM.length).trimEnd().split(csv.CSV_NL);
const markHeader = markLines[0].split(csv.CSV_SEP);
const markRow = markLines[1].split(csv.CSV_SEP);
check(markHeader[3] === 'Catastrofata', 'martellate CSV header stays unchanged');
check(markHeader[markHeader.indexOf('Genere')] === 'Genere', 'martellate CSV uses the manual importer species header');
check(markRow[3] === '0', 'martellate CSV row does not include sample area');

check(markHeader.indexOf('Gruppo') === markHeader.indexOf('Numero') + 1, 'mark CSV group follows number');
check(csv.formatRow({...tree, gruppo:'C'}, {...session,mode:'martellate'}, reference).split(csv.CSV_SEP)[markHeader.indexOf('Gruppo')] === 'C', 'mark CSV preserves group');
check(!header.includes('Gruppo'), 'survey CSV excludes operational groups');

const freeLines = csv.formatFile(
  { ...session, mode: 'free_survey' },
  [{ ...tree, preserved: true }],
  reference,
).slice(csv.CSV_BOM.length).trimEnd().split(csv.CSV_NL);
const freeHeader = freeLines[0].split(csv.CSV_SEP);
const freeRow = freeLines[1].split(csv.CSV_SEP);
check(freeHeader[9] === csv.PRESERVED_HEADER,
      'free-survey CSV header includes the preserved-tree flag');
check(freeRow[8] === '0', 'free-survey CSV preserves h_measured false');
check(freeRow[9] === '1', 'free-survey CSV exports preserved-tree true');
check(freeRow[10] === '38,512345', 'free-survey GPS columns stay after PAI');


const observationLines = csv.formatFile(
  { ...session, mode: 'observations' },
  [{
    text: 'sentiero; danneggiato',
    categories: ['viabilità', 'rifiuti'],
    photos: [{ original_filename: 'sentiero.jpg' }],
    lat: 38.512345,
    lon: 16.123456,
    acc_m: 5,
  }],
  reference,
).slice(csv.CSV_BOM.length).trimEnd().split(csv.CSV_NL);
const observationHeader = observationLines[0].split(csv.CSV_SEP);
check(observationHeader[2] === 'Testo', 'observations CSV has text column');
check(observationLines[1].includes('"sentiero; danneggiato"'),
      'observations CSV escapes text');
check(observationLines[1].includes('viabilità, rifiuti'),
      'observations CSV exports category names');
check(observationLines[1].includes('sentiero.jpg'),
      'observations CSV exports photo filenames');
check(csv.filename({ ...session, mode: 'observations' }, new Date('2026-06-17T09:05:00'), 'final')
      .startsWith('ipso_osservazioni_Capistrano_'),
      'observations CSV filename carries observation kind');

check(csv.hardenCSVFormula('=cmd') === "'=cmd", 'formula-looking equals text is hardened');
check(csv.hardenCSVFormula('+cmd') === "'+cmd", 'formula-looking plus text is hardened');
check(csv.hardenCSVFormula('-cmd') === "'-cmd", 'formula-looking minus text is hardened');
check(csv.hardenCSVFormula('@cmd') === "'@cmd", 'formula-looking at text is hardened');
check(csv.hardenCSVFormula('\tcmd') === "'\tcmd", 'formula-looking tab text is hardened');
check(csv.hardenCSVFormula('-4') === '-4', 'negative numeric literal is not hardened');
check(csv.hardenCSVFormula('+3,14') === '+3,14', 'signed comma-decimal numeric literal is not hardened');

const formulaRow = csv.formatRow(
  { ...tree, specie: '=cmd' },
  { ...session, operatore: '@cmd' },
  reference,
).split(csv.CSV_SEP);
check(formulaRow[6] === "'=cmd", 'species cell is formula-hardened in row output');
check(formulaRow[13] === "'@cmd", 'operator cell is formula-hardened in row output');

if (failures.length) {
  console.error(failures.join('\n'));
  process.exit(1);
}
console.log(`${pass} csv tests passed`);
