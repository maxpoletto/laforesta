/**
 * Section 2 (Rilevamenti) map — parcel borders + sample-area markers for the
 * active survey, colored visited / unvisited from samples.json.
 *
 * A thin specialization of ParcelMap: it supplies the visited/unvisited marker
 * styling and clears the active area on a click off any marker.  All the map
 * scaffolding lives in ParcelMap.
 */
import { ParcelMap, POINT_FIT_OPTIONS } from '../../base/js/parcel-map.js';
import * as S from '../../base/js/strings.js';

export class RilevamentiMap extends ParcelMap {
  /**
   * @param {object} opts
   * @param {HTMLElement} opts.container
   * @param {object} opts.geojson — terreni.geojson (sorted-by-area)
   * @param {string} [opts.basemap]
   * @param {function(number|null): void} opts.onAreaSelect — sample_area_id, or
   *   null when the user clicks off every marker.
   * @param {{center:[number,number], zoom:number}} [opts.initialView]
   * @param {function([number,number], number): void} [opts.onViewChange]
   */
  constructor(opts) {
    super({
      container: opts.container,
      className: 'rilevamenti-map',
      geojson: opts.geojson,
      basemap: opts.basemap,
      tools: { measure: true, location: true },
      initialView: opts.initialView,
      onViewChange: opts.onViewChange,
      // A click off any marker (empty space or a parcel) clears the selection.
      onMapClick: () => {
        if (this.activeAreaId !== null) {
          this.setActiveAreaId(null);
          this.onAreaSelect(null);
        }
      },
    });
    this.onAreaSelect = opts.onAreaSelect;
    this.activeAreaColor = 'plot-filter';
    this.selectedAreaIds = new Set();
    this.preserveInitialView = !!opts.initialView;
  }

  /**
   * Render markers for the survey's sample areas.
   * @param {Array<{id, lat, lon, regionName, parcelName, number}>} areas
   * @param {Map<number, {treeCount:number}>} visitedById — missing = unvisited.
   */
  setAreas(areas, visitedById) {
    this._clearMarkers();
    for (const area of areas) {
      const visited = visitedById.get(area.id);
      const isVisited = !!visited;
      const tooltip = isVisited
        ? this._areaTooltip(
            S.TOOLTIP_SAMPLE_AREA_VISITED,
            area,
            S.SAMPLES_TREE_COUNT(visited.treeCount),
          )
        : this._areaTooltip(S.TOOLTIP_SAMPLE_AREA, area);
      this._addAreaMarker(area, {
        fillTone: isVisited ? 'dark' : 'light',
        tooltip,
        onClick: (a) => this.onAreaSelect(a.id),
      });
    }
    this._refreshHighlight();
    this.setSelectedAreas(this.selectedAreaIds);
    if (!this.preserveInitialView && !this.listedBounds) this.fitContent();
  }

  setSelectedAreas(ids) {
    this.selectedAreaIds = new Set(ids);
    this.setMarkerSelection([...ids].map(id => this.markers.get(id)).filter(Boolean));
  }

  /** Frame the areas represented by the table without hiding other markers. */
  setListedAreas(ids) {
    const bounds = L.latLngBounds([...ids].map(id => this.markers.get(id)?.getLatLng()).filter(Boolean));
    if (!this.preserveInitialView && bounds.isValid() && !bounds.equals(this.listedBounds)) {
      this.leaflet.fitBounds(bounds, POINT_FIT_OPTIONS);
    }
    this.listedBounds = bounds;
    this.preserveInitialView = false;
  }

  fitContent() {
    const bounds = this.listedBounds?.isValid() ? this.listedBounds
      : L.latLngBounds([...this.markers.values()].map(marker => marker.getLatLng()));
    if (bounds.isValid()) this.leaflet.fitBounds(bounds, POINT_FIT_OPTIONS);
    else super.fitContent();
  }
}
