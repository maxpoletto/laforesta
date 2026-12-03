/**
 * Shared geographic feature styles. Canvas needs resolved colors, so read
 * the shared CSS variables once instead of passing it var() expressions.
 *
 * Green is legible on OSM/topo but disappears into satellite forest imagery.
 * Semantic dark/light-green points therefore become dark/pale yellow on the
 * satellite basemap. Categorical colors (species, parcel types, etc.) do not
 * use this helper: their color carries data and must remain stable.
 */

export const MARKER_TONE_DARK = 'dark';
export const MARKER_TONE_LIGHT = 'light';

const colors = new Map();

export function mapColor(name) {
  if (!colors.has(name)) {
    const value = getComputedStyle(document.documentElement).getPropertyValue(`--map-${name}`).trim();
    colors.set(name, value);
  }
  return colors.get(name);
}

function parcelOutline(basemap) {
  return mapColor(`parcel-${basemap.startsWith('hillshade-') ? 'hillshade' : basemap}`);
}

export function parcelStyle(basemap) {
  return {
    color: parcelOutline(basemap), weight: 2, opacity: 1,
    fillColor: mapColor('marker-background'), fillOpacity: 0.04,
    abiesParcelBoundary: true,
  };
}

/** Transparent parcel interiors retain hover and click targets. */
export function parcelBoundaryStyle(basemap) {
  return { ...parcelStyle(basemap), fillOpacity: 0 };
}

export function refreshParcelBoundaries(layer, basemap) {
  if (layer.options?.abiesParcelBoundary) layer.setStyle({ color: parcelOutline(basemap) });
  else layer.eachLayer?.(child => refreshParcelBoundaries(child, basemap));
}

export function roadStyle() {
  return { color: mapColor('road'), weight: 4 };
}

export function drawingStyle() {
  return { color: mapColor('drawing'), weight: 4, fillOpacity: 0.2 };
}

function normalizedTone(tone) {
  return tone === MARKER_TONE_LIGHT ? MARKER_TONE_LIGHT : MARKER_TONE_DARK;
}

export function markerFillColor(basemap, tone, standardFillColor = null) {
  const normalized = normalizedTone(tone);
  if (basemap === 'satellite') return mapColor(`marker-satellite-${normalized}`);
  return standardFillColor || mapColor(`marker-${normalized}`);
}

/**
 * Add palette metadata to a Leaflet vector style and select its current fill.
 * Keeping the original fill in the marker options preserves each map's exact
 * existing green when switching back from satellite.
 */
export function semanticMarkerStyle(basemap, tone, style = {}) {
  const normalized = normalizedTone(tone);
  const standardFillColor = style.fillColor || mapColor(`marker-${normalized}`);
  return {
    ...style,
    fillColor: markerFillColor(basemap, normalized, standardFillColor),
    abiesMarkerTone: normalized,
    abiesStandardFillColor: standardFillColor,
  };
}

export function treeMarkerStyle(basemap) {
  return semanticMarkerStyle(basemap, MARKER_TONE_DARK, {
    radius: 5, color: mapColor('marker-outline'), weight: 1, opacity: 0.8, fillOpacity: 0.85,
  });
}

export function observationMarkerStyle(basemap) {
  return semanticMarkerStyle(basemap, MARKER_TONE_DARK, {
    radius: 6, color: mapColor('observation-outline'), weight: 1, opacity: 0.95,
    fillColor: mapColor('observation'), fillOpacity: 0.9, bubblingMouseEvents: false,
  });
}

export function sampleAreaMarkerStyle(basemap, tone) {
  return semanticMarkerStyle(basemap, tone, {
    radius: 7, color: mapColor('marker-outline'), weight: 1, opacity: 0.8,
    fillOpacity: tone === MARKER_TONE_LIGHT ? 0.5 : 0.85,
  });
}

export function preservedTreeStyle(speciesColor) {
  return {
    radius: 6, color: mapColor('preserved-tree-outline'), weight: 1, opacity: 0.9,
    fillColor: speciesColor || mapColor('no-data'), fillOpacity: 0.88, bubblingMouseEvents: false,
  };
}

export function locationMarkerStyle(basemap) {
  return semanticMarkerStyle(basemap, MARKER_TONE_DARK, {
    radius: 8, fillColor: mapColor('location'), color: mapColor('marker-background'), weight: 2,
    opacity: 1, fillOpacity: 1,
  });
}

export function locationAccuracyStyle(basemap, radius) {
  return semanticMarkerStyle(basemap, MARKER_TONE_DARK, {
    radius, color: mapColor('location'), fillColor: mapColor('location'), weight: 2, fillOpacity: 0.15,
  });
}

/**
 * Recolor semantic vectors in a layer tree after a basemap change. Leaflet's
 * Canvas renderer coalesces the resulting setStyle calls into one redraw.
 */
export function refreshSemanticMarkers(layer, basemap) {
  if (!layer) return;
  const tone = layer.options?.abiesMarkerTone;
  if (tone && typeof layer.setStyle === 'function') {
    layer.setStyle({
      fillColor: markerFillColor(
        basemap, tone, layer.options.abiesStandardFillColor,
      ),
    });
  }
  if (typeof layer.eachLayer === 'function') {
    layer.eachLayer(child => refreshSemanticMarkers(child, basemap));
  }
}
