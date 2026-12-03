import { MAP_TYPE_TOKENS, mapTypeName } from '../../base/js/map-common.js';
export { MAP_TYPE_BY_NAME, MAP_TYPE_TOKENS, mapTypeName, mapTypeToken } from '../../base/js/map-common.js';
import {
  DEFAULT_EVOLUTION_METRIC, characteristicSatelliteLayer, evolutionMetricId, normalizeDateParam,
} from './bosco-satellite.js';
import { CHARACTERISTIC_METRIC_IDS, E_HARVEST, isHarvestMetric } from './bosco-metrics.js';
import { harvestYear } from './bosco-production.js';

export const MODE_CHARACTERISTICS = '1';
export const MODE_EVOLUTION = '2';
export const MODE_PAI = '3';
export const MODE_OBSERVATIONS = '4';
export const BOSCO_MODES = [
  MODE_CHARACTERISTICS, MODE_EVOLUTION, MODE_PAI, MODE_OBSERVATIONS,
];

const DEFAULT_MODE = MODE_CHARACTERISTICS;
const DEFAULT_MAP_TYPE_TOKEN = 's';
const DEFAULT_CHARACTERISTIC = '1';
const DEFAULT_DETAIL_SECTIONS = ['m', 'd', 'p'];
const VALID_DETAIL_SECTIONS = new Set(['m', 'd', 'p']);
const VALID_CHARACTERISTICS = new Set(CHARACTERISTIC_METRIC_IDS);

function paramValue(params, key) {
  return params instanceof URLSearchParams ? params.get(key) : params[key];
}

function hasParam(params, key) {
  return params instanceof URLSearchParams ? params.has(key) : Object.hasOwn(params, key);
}

function intParam(params, key) {
  const raw = paramValue(params, key);
  if (raw == null || raw === '') return null;
  const n = parseInt(raw, 10);
  return Number.isFinite(n) ? n : null;
}

function yearParam(params, key) {
  const n = intParam(params, key);
  return Number.isInteger(n) && n >= 1900 && n <= 2100 ? n : null;
}

export function parseCenter(raw) {
  if (!raw) return null;
  const parts = String(raw).split(',');
  if (parts.length !== 2) return null;
  const lat = Number(parts[0]);
  const lng = Number(parts[1]);
  if (!Number.isFinite(lat) || !Number.isFinite(lng)) return null;
  return [lat, lng];
}

export function formatCenter(center) {
  return `${center[0].toFixed(6)},${center[1].toFixed(6)}`;
}

export function readBoscoParams(params, regionIds = []) {
  const validRegions = new Set(regionIds);
  const requestedRegion = intParam(params, 'c');
  const fallbackRegion = regionIds.length ? regionIds[0] : null;
  const regionId = validRegions.has(requestedRegion) ? requestedRegion : fallbackRegion;

  const modeRaw = String(paramValue(params, 'm') || DEFAULT_MODE);
  const mode = BOSCO_MODES.includes(modeRaw) ? modeRaw : DEFAULT_MODE;

  const mtRaw = String(paramValue(params, 'mt') || DEFAULT_MAP_TYPE_TOKEN);
  const mt = MAP_TYPE_TOKENS[mtRaw] || /^h[0-9]+m$/.test(mtRaw) ? mtRaw : DEFAULT_MAP_TYPE_TOKEN;

  const zoom = intParam(params, 'mz');
  const center = parseCenter(paramValue(params, 'mc'));

  const qRaw = String(paramValue(params, 'q') || DEFAULT_CHARACTERISTIC);
  const characteristic = VALID_CHARACTERISTICS.has(qRaw) ? qRaw : DEFAULT_CHARACTERISTIC;
  const evolutionMetric = evolutionMetricId(qRaw || DEFAULT_EVOLUTION_METRIC);
  const q = mode === MODE_EVOLUTION ? evolutionMetric : characteristic;

  const detailRaw = String(paramValue(params, 'v') || '');
  const detailMode = ['1', '2'].includes(detailRaw) ? detailRaw : null;
  const governance = paramValue(params, 'hg');

  return {
    regionId,
    planId: intParam(params, 'hp'),
    mode,
    mt,
    basemap: mapTypeName(mt),
    center: center && zoom !== null ? center : null,
    zoom: center && zoom !== null ? zoom : null,
    q,
    evolutionMetric,
    evolutionDate1: normalizeEvolutionDateParam(paramValue(params, 'd1'), mode, evolutionMetric) || null,
    evolutionDate2: normalizeEvolutionDateParam(paramValue(params, 'd2'), mode, evolutionMetric) || null,
    parcelAverage: parcelAverageAllowed(mode, characteristic, evolutionMetric) && paramValue(params, 'fa') === '1',
    useCadastralArea: paramValue(params, 'fc') === '1',
    harvestPerHa: harvestPerHaAllowed(mode, characteristic, evolutionMetric) && paramValue(params, 'fh') === '1',
    detailMode,
    parcelId: intParam(params, 'pa'),
    openSections: parseSectionTokens(paramValue(params, 'vo')),
    detailSpeciesIds: parseOptionalIdList(paramValue(params, 'ds')),
    productionReport: {
      governance: ['coppice', 'highforest'].includes(governance) ? governance : '',
      from: intParam(params, 'hy1'),
      to: intParam(params, 'hy2'),
    },
    paiParcelIds: parseOptionalIdList(paramValue(params, 'pp')),
    paiSpeciesIds: parseOptionalIdList(paramValue(params, 'ps')),
    hiddenRoadTypes: parseIdList(paramValue(params, 'ns')),
    observationCategoryIds: parseOptionalIdList(paramValue(params, 'oc')),
    observationYearFrom: yearParam(params, 'oy1'),
    observationYearTo: yearParam(params, 'oy2'),
    hasRegionParam: hasParam(params, 'c'),
  };
}


export function harvestPerHaAllowed(mode, characteristic, evolutionMetric) {
  return (mode === MODE_CHARACTERISTICS && isHarvestMetric(characteristic))
    || (mode === MODE_EVOLUTION && evolutionMetric === E_HARVEST);
}

export function parcelAverageAllowed(mode, characteristic, evolutionMetric) {
  return (mode === MODE_CHARACTERISTICS && Boolean(characteristicSatelliteLayer(characteristic)))
    || (mode === MODE_EVOLUTION && evolutionMetric !== E_HARVEST);
}

function normalizeEvolutionDateParam(raw, mode, evolutionMetric) {
  if (mode === MODE_EVOLUTION && evolutionMetric === E_HARVEST) {
    return harvestYear(raw);
  }
  return normalizeDateParam(raw);
}

export function parseSectionTokens(raw) {
  if (raw == null) return [...DEFAULT_DETAIL_SECTIONS];
  const out = [];
  for (const token of String(raw)) {
    if (VALID_DETAIL_SECTIONS.has(token) && !out.includes(token)) out.push(token);
  }
  return out;
}

export function parseIdList(raw) {
  if (!raw) return [];
  const out = [];
  const seen = new Set();
  for (const part of String(raw).split(',')) {
    const n = Number(part);
    if (!Number.isInteger(n) || n <= 0 || seen.has(n)) continue;
    seen.add(n);
    out.push(n);
  }
  return out;
}

export function parseOptionalIdList(raw) {
  if (raw == null) return null;
  if (raw === '') return [];
  return parseIdList(raw);
}

export function writeOptionalIdList(params, key, selected, allIds = null) {
  if (selected == null) {
    params.delete(key);
    return;
  }
  const allSelected = Array.isArray(allIds)
    && selected.length === allIds.length
    && selected.every(id => allIds.includes(id));
  if (allSelected) params.delete(key);
  else params.set(key, selected.join(','));
}

export function writeSectionTokens(params, sections) {
  const clean = (sections || []).filter(s => VALID_DETAIL_SECTIONS.has(s));
  if (clean.length === DEFAULT_DETAIL_SECTIONS.length
      && clean.every((s, i) => s === DEFAULT_DETAIL_SECTIONS[i])) {
    params.delete('vo');
  } else {
    params.set('vo', clean.join(''));
  }
}

export function clearDetailParams(params) {
  params.delete('v');
  params.delete('pa');
  params.delete('vo');
  params.delete('ds');
  writeProductionReportParams(params);
}

export function writeProductionReportParams(params, { governance, from, to } = {}) {
  for (const [key, value] of [['hg', governance], ['hy1', from], ['hy2', to]]) {
    if (value) params.set(key, String(value));
    else params.delete(key);
  }
}

export function writeMapView(params, center, zoom) {
  if (!center || zoom == null) return;
  params.set('mc', formatCenter(center));
  params.set('mz', String(zoom));
}

export function clearMapView(params) {
  params.delete('mc');
  params.delete('mz');
}
