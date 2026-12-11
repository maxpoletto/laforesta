// Thin Leaflet shim for abies maps.
//
// Provides map creation with the standard chrome every abies map shares — the
// basemap layer + switcher, zoom and metric scale, and an optional coordinate
// readout — plus basemap get/set/sync. User choices fire `basemapchange` for
// cross-map sync; `basemapstylechange` fires for both direct and synchronized
// changes so vector layers can adapt their contrast. The heavier opt-in tools
// (measure, location, sidebar toggle) live in map-tools.js; the parcel/marker
// abstraction in parcel-map.js.

import * as S from './strings.js';
import { fmtCoord } from './format.js';

const $ = id => document.getElementById(id);
const PANES = {editing: 450, measure: 690};
const renderers = new WeakMap();
const hitTolerancePrototypes = new WeakSet();

/** Shared geographic ordering; Leaflet's marker/tooltip panes are 600/650. */
export function mapPane(map, kind) {
    const name = 'abies-' + kind;
    const pane = map.getPane(name) || map.createPane(name);
    pane.style.zIndex = String(PANES[kind]);
    if (kind === 'measure') pane.style.pointerEvents = 'none';
    return name;
}

/** Reuse Canvas per map and semantic pane; only roads need wider picking. */
export function vectorOptions(map, kind) {
    // Leaflet's stock tolerance is Canvas-wide. Keep published geometry on
    // one canvas so empty pixels do not intercept a lower renderer's hits,
    // and extend the vendored Polyline hook only for paths that opt in.
    const prototype = L.Polyline.prototype;
    if (!hitTolerancePrototypes.has(prototype)) {
        const tolerance = prototype._clickTolerance;
        prototype._clickTolerance = function() {
            return tolerance.call(this) + (this.options.abiesHitTolerance || 0);
        };
        hitTolerancePrototypes.add(prototype);
    }
    const role = kind === 'editing' ? kind : 'geography';
    let entries = renderers.get(map);
    if (!entries) renderers.set(map, entries = new Map());
    if (!entries.has(role)) {
        const pane = role === 'geography' ? 'overlayPane' : mapPane(map, role);
        const options = map.options ||= {};
        const renderer = role === 'geography' ? options.renderer || map._renderer || L.canvas({pane}) : L.canvas({pane});
        if (role === 'geography') options.renderer = renderer;
        entries.set(role, {pane, renderer});
    }
    return {...entries.get(role), abiesHitTolerance: kind === 'roads' ? 6 : 0};
}
const attributionText = value => String(value || '').replace(/[&<>"']/g,
    character => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[character]));

const MapCommon = (function() {
    'use strict';

    const BASEMAP_ICON_BASE = '/static/base/img/';
    const BASEMAPS = {
        osm: {
            url: 'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
            attribution: '© OpenStreetMap',
            maxZoom: 20,
            maxNativeZoom: 19,
            label: S.BASEMAP_OSM,
            icon: BASEMAP_ICON_BASE + 'basemap-osm.png',
        },
        satellite: {
            url: 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
            attribution: '© Esri',
            maxZoom: 20,
            // World Imagery has level 20 in some places, with gaps in rural coverage.
            maxNativeZoom: 19,
            label: S.BASEMAP_SAT,
            icon: BASEMAP_ICON_BASE + 'basemap-sat.png',
        },
        topo: {
            url: 'https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png',
            attribution: '© OpenTopoMap',
            maxZoom: 17,
            label: S.BASEMAP_TOPO,
            icon: BASEMAP_ICON_BASE + 'basemap-topo.png',
        },
    };
    // Display order in the BasemapControl row.
    const BASEMAP_ORDER = ['osm', 'topo', 'satellite'];
    const SATELLITE_CLASS = 'mc-basemap-satellite';

    // Create a map wrapper that abstracts the underlying map library.
    function create(elementId, options = {}) {
        let basemaps = {...BASEMAPS};
        let terrainLayers = [];
        let terrainGeneration = 0;
        let terrainRegion = null;
        let activeRelief = null;
        const config = {
            basemap: options.basemap || 'satellite',
            coordsElement: options.coordsElement || 'coords',
            leafletOptions: options.leafletOptions || { preferCanvas: true, zoomControl: false },
        };
        let pendingHillshade = config.basemap.startsWith('hillshade-');

        const leafletMap = L.map(elementId, config.leafletOptions);

        // Track current basemap layer + key.
        let activeBasemapName = BASEMAPS[config.basemap] ? config.basemap
            : config.basemap.startsWith('hillshade-') ? 'topo' : 'satellite';
        let currentBasemap = createBasemapLayer(activeBasemapName);
        currentBasemap.addTo(leafletMap);
        let basemapControlInstance = null;

        function applyBasemapAppearance(name, notify = true) {
            const container = leafletMap.getContainer();
            container?.classList?.toggle(SATELLITE_CLASS, name === 'satellite');
            container?.classList?.toggle('mc-basemap-hillshade', name.startsWith('hillshade-'));
            if (notify) leafletMap.fire('basemapstylechange', { name });
        }
        applyBasemapAppearance(activeBasemapName, false);

        // --- Basemap functions ---
        function createBasemapLayer(name) {
            const meta = basemaps[name] || BASEMAPS.satellite;
            if (meta.terrain) {
                const background = L.tileLayer(BASEMAPS.topo.url, {
                    attribution: BASEMAPS.topo.attribution, maxNativeZoom: 17, maxZoom: 20,
                });
                const layer = meta.terrain;
                const [west, south, east, north] = layer.bounds;
                const relief = L.tileLayer(layer.url, {
                    attribution: attributionText(layer.attribution), maxNativeZoom: layer.nativeZoom, maxZoom: 20,
                    bounds: [[south, west], [north, east]],
                });
                activeRelief = relief;
                relief.on?.('tileerror', () => {
                    if (terrainRegion && activeRelief === relief && activeBasemapName === name)
                        loadTerrain(terrainRegion, activeBasemapName, {retry: true});
                });
                return L.layerGroup([background, relief]);
            }
            const {url, attribution, maxZoom, maxNativeZoom} = meta;
            // Preserve a restored close view until the optional catalog tells
            // us whether its requested hillshade exists.
            const waiting = pendingHillshade && name === 'topo';
            return L.tileLayer(url, {attribution, maxZoom: waiting ? 20 : maxZoom,
                                    maxNativeZoom: waiting ? 17 : maxNativeZoom});
        }

        function setBasemap(name) {
            if (!basemaps[name] || name === activeBasemapName) return;
            activeBasemapName = name;
            leafletMap.removeLayer(currentBasemap);
            currentBasemap = createBasemapLayer(name);
            currentBasemap.addTo(leafletMap);
            applyBasemapAppearance(name);
        }

        // Keep the basemap layer and the control's visual state in lockstep,
        // *without* firing a `basemapchange` event.  Called by page code to
        // mirror a basemap change from one map onto its siblings (or from a
        // URL/back-button sync) — firing here would loop.
        function syncBasemap(name) {
            if (!basemaps[name] || name === activeBasemapName) return;
            setBasemap(name);
            basemapControlInstance?.setActive(name);
        }

        // --- Coordinate readout (no-op if the page has no coords element) ---
        function setupCoords() {
            const coordsEl = $(config.coordsElement);
            if (!coordsEl) return;
            leafletMap.on('mousemove', e => {
                coordsEl.textContent = `(${fmtCoord(e.latlng.lat)}, ${fmtCoord(e.latlng.lng)})`;
            });
        }

        // --- Zoom control with localized labels ---
        function setupZoom() {
            L.control.zoom({
                position: 'topleft',
                zoomInTitle: S.MAP_ZOOM_IN,
                zoomOutTitle: S.MAP_ZOOM_OUT,
            }).addTo(leafletMap);
        }

        // --- Basemap switcher control ---
        // Collapses to the active thumbnail at rest; expands horizontally on
        // hover (mouse) or on a tap of the active thumbnail (touch).  First
        // click on a collapsed control expands without selecting — this is
        // what makes it work on phones without a hover fallback.
        function setupBasemapControl() {
            const Control = L.Control.extend({
                options: { position: 'topright' },
                initialize: function () {
                    this._items = [];
                    this._expanded = false;
                },
                onAdd: function () {
                    const c = L.DomUtil.create('div', 'mc-basemap-switcher');
                    L.DomEvent.disableClickPropagation(c);
                    L.DomEvent.on(c, 'mouseenter', () => this._setExpanded(true));
                    L.DomEvent.on(c, 'mouseleave', () => this._setExpanded(false));
                    for (const key of [...BASEMAP_ORDER, ...terrainLayers.map(layer => 'hillshade-' + layer.key)]) {
                        const meta = basemaps[key];
                        const el = L.DomUtil.create('button', 'mc-basemap-item', c);
                        el.type = 'button';
                        el.title = meta.label;
                        el.setAttribute('aria-label', meta.label);
                        el.style.backgroundImage = `url(${meta.icon})`;
                        const lbl = L.DomUtil.create('span', 'mc-basemap-label', el);
                        lbl.textContent = meta.badge || meta.label;
                        L.DomEvent.on(el, 'click', (e) => {
                            L.DomEvent.stop(e);
                            if (!this._expanded) { this._setExpanded(true); return; }
                            this._setExpanded(false);
                            if (key !== activeBasemapName) {
                                setBasemap(key);
                                this._render();
                                leafletMap.fire('basemapchange', { name: key });
                            }
                        });
                        this._items.push({ key, el });
                    }
                    this._render();
                    return c;
                },
                // External hook used by `syncBasemap` to refresh visuals
                // after the page has already swapped the layer.
                setActive: function () { this._render(); },
                _setExpanded: function (v) { this._expanded = v; this._render(); },
                _render: function () {
                    for (const it of this._items) {
                        it.el.classList.toggle('mc-active', it.key === activeBasemapName);
                        it.el.classList.toggle(
                            'mc-collapsed',
                            !this._expanded && it.key !== activeBasemapName);
                    }
                },
            });
            basemapControlInstance = new Control();
            leafletMap.addControl(basemapControlInstance);
        }

        setupCoords();
        setupZoom();
        L.control.scale({ position: 'bottomleft', metric: true, imperial: false }).addTo(leafletMap);
        setupBasemapControl();

        function setTerrainLayers(layers, desired = activeBasemapName) {
            const wasPending = pendingHillshade;
            pendingHillshade = false;
            const before = terrainLayers;
            if (!wasPending && desired === activeBasemapName && JSON.stringify(before) === JSON.stringify(layers)) return;
            terrainLayers = layers;
            basemaps = {...BASEMAPS};
            for (const layer of layers) {
                basemaps['hillshade-' + layer.key] = {
                    terrain: layer, icon: layer.thumbnail,
                    label: S.BASEMAP_HILLSHADE(layer.key, layer.source),
                    badge: S.BASEMAP_RESOLUTION(layer.key),
                };
            }
            const name = basemaps[desired] ? desired : 'topo';
            const selected = collection => collection.find(layer => 'hillshade-' + layer.key === name);
            const identity = layer => JSON.stringify(layer && [layer.id, layer.url, layer.bounds, layer.nativeZoom]);
            if (wasPending || name !== activeBasemapName || (name.startsWith('hillshade-')
                    && identity(selected(before)) !== identity(selected(layers)))) {
                activeBasemapName = name;
                leafletMap.removeLayer(currentBasemap);
                currentBasemap = createBasemapLayer(name);
                currentBasemap.addTo(leafletMap);
                applyBasemapAppearance(name);
            } else if (name.startsWith('hillshade-') && activeRelief) {
                const credit = attributionText(selected(layers)?.attribution);
                if (activeRelief.options.attribution !== credit) {
                    leafletMap.attributionControl?.removeAttribution(activeRelief.options.attribution);
                    leafletMap.attributionControl?.addAttribution(credit);
                    activeRelief.options.attribution = credit;
                }
            }
            leafletMap.removeControl(basemapControlInstance);
            setupBasemapControl();
        }

        let terrainPending = null, unloaded = false;
        const terrainRetries = new Map();
        async function loadTerrain(regionId, desired = activeBasemapName, {retry = false} = {}) {
            if (unloaded) return;
            const oldSelected = terrainLayers.find(layer => 'hillshade-' + layer.key === activeBasemapName);
            if (terrainPending?.regionId === regionId) {
                const pending = terrainPending.promise;
                if (!retry) return pending;
                return pending.then(() => {
                    const current = terrainLayers.find(layer => 'hillshade-' + layer.key === activeBasemapName);
                    if (activeBasemapName === desired && current?.url === oldSelected?.url)
                        return loadTerrain(regionId, desired, {retry: true});
                });
            }
            if (retry && Date.now() < (terrainRetries.get(oldSelected?.url) || 0)) return;
            if (retry) terrainRetries.set(oldSelected?.url, Date.now() + 30000);
            terrainRegion = regionId;
            const generation = ++terrainGeneration;
            const initialBasemap = activeBasemapName;
            const promise = (async () => {
              try {
                // Ipso uses this shim offline without authenticated terrain.
                // Load Abies's shared cache only when a catalog is requested.
                const {loadTerrainCatalog} = await import('./terrain-catalog.js');
                const data = await loadTerrainCatalog(regionId);
                if (!unloaded && generation === terrainGeneration) {
                    setTerrainLayers(data.layers, initialBasemap === activeBasemapName ? desired : activeBasemapName);
                    const updated = data.layers.find(layer => layer.key === oldSelected?.key);
                    if (retry && activeBasemapName === initialBasemap && updated?.url === oldSelected?.url) {
                        // A missing tile with an unchanged catalog is damaged
                        // output, not a reason for an endless request loop.
                        setBasemap('topo');
                        leafletMap.fire('terrainunavailable', {message: S.TERRAIN_LAYER_UNAVAILABLE});
                        const notice = L.DomUtil.create('p', '');
                        notice.textContent = S.TERRAIN_LAYER_UNAVAILABLE;
                        L.popup().setLatLng(leafletMap.getCenter()).setContent(notice).openOn(leafletMap);
                    }
                }
                return data;
              } catch {
                // Tile sources are optional; the ordinary basemaps remain usable.
                if (!unloaded && generation === terrainGeneration && pendingHillshade) {
                    setTerrainLayers([], initialBasemap === activeBasemapName ? desired : activeBasemapName);
                }
              } finally {
                if (generation === terrainGeneration) terrainPending = null;
              }
            })();
            terrainPending = {regionId, promise};
            return promise;
        }
        const resume = () => {
            if (terrainRegion && document.visibilityState !== 'hidden') loadTerrain(terrainRegion);
        };
        document.addEventListener?.('visibilitychange', resume);
        globalThis.addEventListener?.('pageshow', resume);
        leafletMap.on('unload', () => {
            unloaded = true;
            ++terrainGeneration;
            document.removeEventListener?.('visibilitychange', resume);
            globalThis.removeEventListener?.('pageshow', resume);
        });

        return {
            getLeafletMap() { return leafletMap; },
            vectorOptions(kind) { return vectorOptions(leafletMap, kind); },
            getBasemap() { return activeBasemapName; },
            setBasemap,
            syncBasemap,
            setTerrainLayers,
            loadTerrain,
        };
    }

    // Public API
    return {
        create,
        BASEMAPS,
    };
})();

if (typeof module !== 'undefined') module.exports = MapCommon;

export default MapCommon;

export const MAP_TYPE_TOKENS = { o: 'osm', t: 'topo', s: 'satellite' };
export const MAP_TYPE_BY_NAME = { osm: 'o', topo: 't', satellite: 's' };

export function mapTypeName(token) {
  if (/^h[0-9]+m$/.test(token || '')) return 'hillshade-' + token.slice(1);
  return MAP_TYPE_TOKENS[token] || MAP_TYPE_TOKENS.s;
}

export function mapTypeToken(name) {
  if (/^hillshade-[0-9]+m$/.test(name || '')) return 'h' + name.slice('hillshade-'.length);
  return MAP_TYPE_BY_NAME[name] || 's';
}
