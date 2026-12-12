/**
 * TreePointsMap — parcel map + reusable tree point overlay.
 *
 * This is intentionally thin: ParcelMap owns basemap controls, parcel borders,
 * parcel hover labels, measure/location tools, teardown, and marker layer
 * lifetime. Callers can opt into species or mark-group colors, which stay
 * unchanged across basemaps; otherwise points use the semantic marker style.
 * The viewport frames listed trees when their geographic extent changes.
 */

import { ParcelMap, POINT_FIT_OPTIONS } from './parcel-map.js';
import { treeMarkerStyle } from './map-palette.js';
import { groupColor, speciesColorer } from './tree-colors.js';
import { attachTreeMapColors } from './tree-map-colors.js';
import { ROW_ID, VERSION } from './constants.js';
import { fmtDecimal2, fmtInt } from './format.js';
import * as S from './strings.js';

const DEFAULT_COLUMN_NAMES = {
  id: ROW_ID,
  number: S.COL_NUMBER,
  species: S.COL_SPECIES,
  group: S.COL_GROUP,
  diameter: S.COL_D_CM,
  height: S.COL_H_M,
  lat: S.COL_LAT,
  lon: S.COL_LON,
};

export class TreePointsMap extends ParcelMap {
  /**
   * @param {object} opts
   * @param {HTMLElement} opts.container
   * @param {object} opts.geojson — terreni.geojson, sorted-by-area
   * @param {string} [opts.className]
   * @param {string} [opts.basemap]
   * @param {{measure?:boolean, location?:boolean}} [opts.tools]
   * @param {string[]} [opts.speciesNames] — full catalog enables species colors.
   * @param {boolean} [opts.groupColors] — enable mark-group colors and tooltips.
   * @param {boolean} [opts.colorControls] — add caption and optional group toggle.
   * @param {'species'|'group'} [opts.colorMode]
   * @param {function(string): void} [opts.onColorModeChange]
   * @param {function(object): void} [opts.onTreeClick] — clicked tree row.
   */
  constructor(opts) {
    super({
      container: opts.container,
      className: opts.className || 'tree-points-map',
      geojson: opts.geojson,
      basemap: opts.basemap,
      tools: opts.tools || { measure: true, location: true },
    });
    this.onTreeClick = opts.onTreeClick || null;
    this.groupColors = opts.groupColors === true;
    this.categoricalColors = Array.isArray(opts.speciesNames) || this.groupColors;
    this.colorMode = this.groupColors && opts.colorMode === 'group' ? 'group' : 'species';
    this.speciesColor = speciesColorer(opts.speciesNames || []);
    this.onColorModeChange = opts.onColorModeChange;
    this.treeMarkers = [];
    this.selectedTreeIds = new Set();
    if (opts.colorControls === true) {
      this.colorControls = attachTreeMapColors(this.leaflet, {
        groups: this.groupColors, mode: this.colorMode,
        onToggle: () => this.setColorMode(this.colorMode === 'group' ? 'species' : 'group'),
      });
      this._toolHandles.push(this.colorControls);
    }
  }

  /**
   * Render one dot for every tree with finite Lat/Lon.
   * @param {Array<{id, row, number, species, group, diameter, height, lat, lon}>} trees
   */
  setTrees(trees) {
    this._clearMarkers();
    this.treeMarkers = [];
    for (const tree of trees || []) {
      const lat = numericValue(tree.lat);
      const lon = numericValue(tree.lon);
      if (!Number.isFinite(lat) || !Number.isFinite(lon)) continue;
      const marker = L.circleMarker([lat, lon], this._treeStyle(tree));
      marker.bindTooltip(() => treeTooltipContent(tree, {groups: this.groupColors}), { sticky: true, direction: 'top' });
      if (this.onTreeClick) {
        marker.on('click', (e) => {
          if (this.capturesClicks()) return;
          L.DomEvent.stopPropagation(e);
          this.onTreeClick(tree);
        });
      }
      marker.addTo(this.markerLayer);
      this.treeMarkers.push({tree, marker});
    }
    const bounds = this._treeBounds();
    if (bounds.isValid() && !bounds.equals(this.treeBounds)) this.fitContent();
    this.treeBounds = bounds;
    this.setSelectedTreeIds(this.selectedTreeIds);
  }

  setSelectedTreeIds(ids) {
    this.selectedTreeIds = new Set(ids);
    this.setMarkerSelection(this.treeMarkers.filter(({tree}) => ids.has(tree.id)).map(({marker}) => marker));
  }

  fitContent() {
    const bounds = this._treeBounds();
    if (bounds.isValid()) {
      this.leaflet.fitBounds(bounds, POINT_FIT_OPTIONS);
    } else {
      super.fitContent();
    }
  }

  _treeBounds() {
    return L.latLngBounds((this.treeMarkers || []).map(({marker}) => marker.getLatLng()));
  }

  setColorMode(mode) {
    this.colorMode = this.groupColors && mode === 'group' ? 'group' : 'species';
    for (const {tree, marker} of this.treeMarkers) marker.setStyle(this._treeStyle(tree));
    this.colorControls?.setMode(this.colorMode);
    this.onColorModeChange?.(this.colorMode);
  }

  _treeStyle(tree) {
    const style = treeMarkerStyle(this.wrapper.getBasemap());
    if (!this.categoricalColors) return style;
    return {...style,
      fillColor: this.colorMode === 'group' ? groupColor(tree.group) : this.speciesColor(tree.species),
      abiesMarkerTone: null, abiesStandardFillColor: null};
  }
}

export function treePointsFromDigest(rows, columns, names = DEFAULT_COLUMN_NAMES, tooltipColumns = []) {
  names = { ...DEFAULT_COLUMN_NAMES, ...names };
  const index = (name) => columns.indexOf(name);
  const iId = index(names.id);
  const iNumber = index(names.number);
  const iSpecies = index(names.species);
  const iGroup = index(names.group);
  const iDiameter = index(names.diameter);
  const iHeight = index(names.height);
  const iLat = index(names.lat);
  const iLon = index(names.lon);
  return (rows || []).map(row => ({
    id: valueAt(row, iId),
    row,
    number: valueAt(row, iNumber),
    species: valueAt(row, iSpecies),
    group: valueAt(row, iGroup),
    diameter: valueAt(row, iDiameter),
    height: valueAt(row, iHeight),
    lat: valueAt(row, iLat),
    lon: valueAt(row, iLon),
    details: tooltipColumns.filter(col => !col.hidden && ![ROW_ID, VERSION, '_actions'].includes(col.key))
      .map(col => {
        const value = row[columns.indexOf(col.key)];
        return [col.label, value == null || value === '' ? '—'
          : typeof value === 'boolean' ? (value ? S.TABLE_LABELS.boolYes : S.TABLE_LABELS.boolNo)
          : col.formatter ? col.formatter(value) : String(value)];
      }),
  }));
}

export function treeTooltipContent(tree, {groups = false} = {}) {
  const el = document.createElement('div');
  el.className = 'tree-tooltip';
  if (tree.details?.length) {
    for (const [label, value] of tree.details) appendTooltipLine(el, label, value);
    return el;
  }
  appendTooltipLine(el, S.COL_NUMBER, fmtIntOrDash(tree.number));
  appendTooltipLine(el, S.COL_SPECIES, textOrDash(tree.species));
  if (groups) appendTooltipLine(el, S.COL_GROUP, tree.group || S.TREE_GROUP_UNASSIGNED);
  appendTooltipLine(el, S.LABEL_D_CM, fmtIntOrDash(tree.diameter));
  appendTooltipLine(el, S.LABEL_H_M, fmtDecimal2OrDash(tree.height));
  return el;
}

function appendTooltipLine(root, label, value) {
  const line = document.createElement('div');
  line.className = 'tree-tooltip-line';
  const labelEl = document.createElement('strong');
  labelEl.className = 'tree-tooltip-label';
  labelEl.textContent = `${label}: `;
  line.append(labelEl, document.createTextNode(value));
  root.appendChild(line);
}

function valueAt(row, index) {
  return index >= 0 ? row[index] : null;
}

function numericValue(value) {
  if (value == null || value === '') return NaN;
  return typeof value === 'number' ? value : Number(value);
}

function textOrDash(value) {
  return value == null || value === '' ? '—' : String(value);
}

function fmtIntOrDash(value) {
  return value == null || value === '' ? '—' : fmtInt(value);
}

function fmtDecimal2OrDash(value) {
  return value == null || value === '' ? '—' : fmtDecimal2(value);
}
