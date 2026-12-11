// ipso orientation map - shared Abies map wrapper plus Ipso layers.
//
// Basemap creation and the chooser control come from base/js/map-common.js.
// This file owns Ipso's cartography, GPS, and local-record overlays.
'use strict';

if (typeof module !== 'undefined' && typeof require !== 'undefined' &&
    typeof S === 'undefined') {
  Object.assign(globalThis, require('./strings_it.js'));
}

function recordLatLng(record) {
  if (!record || record.lat == null || record.lon == null) return null;
  const latType = typeof record.lat;
  const lonType = typeof record.lon;
  if ((latType !== 'number' && latType !== 'string') ||
      (lonType !== 'number' && lonType !== 'string') ||
      (latType === 'string' && !record.lat.trim()) ||
      (lonType === 'string' && !record.lon.trim())) return null;
  const lat = Number(record.lat);
  const lon = Number(record.lon);
  if (!Number.isFinite(lat) || lat < -90 || lat > 90 ||
      !Number.isFinite(lon) || lon < -180 || lon > 180) return null;
  return [lat, lon];
}

function recordLatLngs(records) {
  if (!Array.isArray(records)) return [];
  return records.map(recordLatLng).filter((point) => point !== null);
}

function fitRecordPoints(leaflet, points, leafletApi) {
  if (!leaflet || !points.length) return false;
  if (points.length === 1) {
    leaflet.setView(points[0], 18);
    return true;
  }
  const bounds = leafletApi.latLngBounds(points);
  if (!bounds.isValid()) return false;
  leaflet.fitBounds(bounds, { padding: [24, 24], maxZoom: 18 });
  return true;
}

function recordMarkerStyle(style, color) {
  if (!color) return style;
  return {...style, fillColor:color, abiesMarkerTone:null, abiesStandardFillColor:null};
}

function shortPointNote(note) {
  const characters = Array.from(String(note || '').trim());
  return characters.slice(0, 16).join('') + (characters.length > 16 ? '…' : '');
}

function pointSurveyFeatures(records) {
  const features = [];
  let trace = null;
  for (const record of records) {
    if (!recordLatLng(record)) { trace = null; continue; }
    if (record.segment && trace?.segment === record.segment) trace.records.push(record);
    else {
      const feature = {segment: record.segment || null, records: [record]};
      features.push(feature);
      trace = record.segment ? feature : null;
    }
  }
  return features;
}

function pointTraceSummary(records, distance = globalThis.AbiesGeodesy.distanceMeters) {
  let length = 0;
  for (let i = 1; i < records.length; i++) {
    length += distance(records[i - 1].lat, records[i - 1].lon, records[i].lat, records[i].lon);
  }
  const errors = records.map(record => record.acc_m)
    .filter(value => Number.isFinite(value) && value >= 0).sort((a, b) => a - b);
  const middle = Math.floor(errors.length / 2);
  const accuracy = !errors.length ? null : errors.length % 2
    ? errors[middle] : (errors[middle - 1] + errors[middle]) / 2;
  return {count: records.length, length, accuracy};
}

function createOrientationMap(opts) {
  const elementId = opts.elementId;
  const formatFeatureLabel = opts.formatFeatureLabel;
  const featureName = opts.featureName;
  const getActiveName = opts.getActiveName;
  const getManualName = opts.getManualName;
  const formatRecordLabel = opts.formatRecordLabel;
  const formatPaiLabel = opts.formatPaiLabel;
  const formatSampleAreaLabel = opts.formatSampleAreaLabel;
  const sampleAreaDefaultRadius = opts.sampleAreaDefaultRadius;
  const paiControlTitle = opts.paiControlTitle || S.MODE_PAI;
  const onFeatureClick = opts.onFeatureClick;

  let initPromise = null;
  let mapPalette = null;
  let wrapper = null;
  let leaflet = null;
  let parcelsLayer = null;
  let roadsLayer = null;
  let drawingsLayer = null;
  let recordsLayer = null;
  let recordMarkers = [];
  let pointTrace = null;
  let sampleAreasLayer = null;
  let paiLayer = null;
  let positionLayer = null;
  let paiControlEl = null;
  let paiEnabled = false;
  let paiVisible = true;
  let currentFix = null;
  let currentHeading = null;

  async function ensure() {
    if (leaflet) return;
    if (!initPromise) initPromise = init();
    await initPromise;
  }

  async function init() {
    if (typeof L === 'undefined') throw new Error(S.MAP_ERROR_LEAFLET_MISSING);
    try {
      const [mapModule, paletteModule, {attachTopLeftControl}] = await Promise.all([
        import('/static/base/js/map-common.js'),
        import('/static/base/js/map-palette.js'),
        import('/static/base/js/map-tools.js'),
      ]);
      const MapCommon = mapModule.default || mapModule.MapCommon || mapModule;
      mapPalette = paletteModule;
      wrapper = MapCommon.create(elementId, {
        basemap: readBasemap(),
        leafletOptions: { preferCanvas: true, zoomControl: false },
      });
      leaflet = wrapper.getLeafletMap();
      const element = leaflet.getContainer();
      let width = 0, height = 0;
      const resize = new ResizeObserver(() => {
        if (!element.clientWidth || !element.clientHeight ||
            (width === element.clientWidth && height === element.clientHeight)) return;
        width = element.clientWidth;
        height = element.clientHeight;
        leaflet.invalidateSize({pan: false});
      });
      resize.observe(element);
      leaflet.on('unload', () => resize.disconnect());
      leaflet.setView([38.6, 16.3], 10);
      leaflet.on('basemapchange', (e) => writeBasemap(e.name));
      leaflet.on('basemapstylechange', (e) => {
        mapPalette.refreshParcelBoundaries(parcelsLayer, e.name);
        for (const layer of [recordsLayer, positionLayer, sampleAreasLayer]) {
          mapPalette.refreshSemanticMarkers(layer, e.name);
        }
      });
      setupColorCaption(leaflet.getContainer().querySelector('.leaflet-control-scale'));
      parcelsLayer = L.geoJSON(null, {
        style: featureStyle,
        onEachFeature: bindFeature,
      }).addTo(leaflet);
      roadsLayer = createOverlay('roads', mapPalette.roadStyle());
      drawingsLayer = createOverlay('drawings', mapPalette.drawingStyle());
      recordsLayer = L.layerGroup().addTo(leaflet);
      sampleAreasLayer = L.layerGroup().addTo(leaflet);
      paiLayer = L.layerGroup().addTo(leaflet);
      positionLayer = L.layerGroup().addTo(leaflet);
      if (opts.locationTools) {
        attachTopLeftControl(leaflet, opts.locationTools);
        opts.locationTools.hidden = false;
      }
      setupPaiControl();
      updatePaiLayerVisibility();
    } catch (e) {
      initPromise = null;
      throw e;
    }
  }

  function readBasemap() {
    try { return localStorage.getItem(IPSO_BASEMAP_STORAGE_KEY) || 'satellite'; }
    catch (_) { return 'satellite'; }
  }

  function writeBasemap(name) {
    try { localStorage.setItem(IPSO_BASEMAP_STORAGE_KEY, name); } catch (_) {}
  }

  function ready() { return !!leaflet; }

  function setupColorCaption(scale) {
    const caption = opts.colorCaption;
    if (!caption) return;
    const container = document.getElementById(elementId);
    const attribution = leaflet.attributionControl.getContainer();
    const observer = new ResizeObserver(() => {
      if (caption.hidden || !container.clientWidth) return;
      const mapRect = container.getBoundingClientRect();
      const scaleRect = scale.getBoundingClientRect();
      const creditRect = attribution.getBoundingClientRect();
      const fits = creditRect.left - scaleRect.right >= caption.offsetWidth + 12;
      const left = fits ? (scaleRect.right + creditRect.left) / 2 - mapRect.left
        : container.clientWidth / 2;
      const bottom = fits ? 0 : mapRect.bottom - Math.min(scaleRect.top, creditRect.top) + 4;
      caption.style.setProperty('--ipso-caption-left', left + 'px');
      caption.style.setProperty('--ipso-caption-bottom', bottom + 'px');
    });
    for (const element of [container, scale, attribution, caption]) observer.observe(element);
  }

  function renderParcels(features) {
    if (!parcelsLayer) return;
    parcelsLayer.clearLayers();
    if (!features || !features.length) return;
    parcelsLayer.addData({ type: 'FeatureCollection', features });
    raisePai();
  }

  function setParcelsVisible(show) {
    if (show && !leaflet.hasLayer(parcelsLayer)) parcelsLayer.addTo(leaflet);
    if (!show && leaflet.hasLayer(parcelsLayer)) parcelsLayer.remove();
  }

  function createOverlay(kind, style) {
    const options = wrapper.vectorOptions(kind);
    return L.geoJSON(null, {
      ...options, style: {...style, ...options},
      pointToLayer: (_feature, point) => L.circleMarker(point, {...options, radius: 5, ...style}),
      onEachFeature(feature, layer) {
        if (!feature.properties.name) return;
        const label = document.createElement('span');
        label.textContent = feature.properties.name;
        layer.bindTooltip(label, {sticky: true});
      },
    }).addTo(leaflet);
  }

  function renderOverlays({roads, drawings}) {
    roadsLayer.clearLayers().addData(roads);
    drawingsLayer.clearLayers().addData(drawings);
    raisePai();
  }

  function featureStyle(feature) {
    const name = featureName(feature);
    const activeName = getActiveName();
    const manualName = getManualName();
    const style = mapPalette.parcelBoundaryStyle(wrapper.getBasemap());
    if (!name) return style;
    if (name === activeName) {
      return {...style, weight: 3, fillColor: mapPalette.mapColor('active-parcel-fill'), fillOpacity: 0.45};
    }
    if (name === manualName) {
      return {
        ...style, color: mapPalette.mapColor('manual-parcel'), weight: 3, dashArray: '5 4',
        fillColor: mapPalette.mapColor('manual-parcel-fill'), fillOpacity: 0.45,
        abiesParcelBoundary: false,
      };
    }
    return style;
  }

  function bindFeature(feature, layer) {
    const label = formatFeatureLabel(feature);
    if (label) layer.bindTooltip(label, { sticky: true });
    layer.on('click', () => {
      if (label && layer.openTooltip) layer.openTooltip();
      if (label && onFeatureClick) onFeatureClick(label, feature);
    });
  }

  function renderRecords(records, {kind = 'tree', popup = false, colorForRecord = null} = {}) {
    if (!recordsLayer) return;
    recordsLayer.clearLayers();
    recordMarkers = [];
    pointTrace = null;
    if (!records || !records.length) return;
    if (kind === 'point') {
      for (const feature of pointSurveyFeatures(records)) renderPointFeature(feature);
      // A corrupt trailing fix must not connect the next live fix across a gap.
      if (!recordLatLng(records.at(-1)) || !records.at(-1).segment) pointTrace = null;
      raisePai();
      return;
    }
    const basemap = wrapper.getBasemap();
    const style = kind === 'observation' ? mapPalette.observationMarkerStyle(basemap)
      : mapPalette.treeMarkerStyle(basemap);
    for (const rec of records) {
      const point = recordLatLng(rec);
      if (!point) continue;
      const marker = L.circleMarker(point, recordMarkerStyle(style, colorForRecord?.(rec))).addTo(recordsLayer);
      recordMarkers.push({record:rec, marker});
      const label = formatRecordLabel ? formatRecordLabel(rec) : '';
      if (label && popup) {
        const content = document.createElement('div');
        content.textContent = label;
        marker.bindPopup(content);
      } else if (label) {
        marker.bindTooltip(label, { sticky: true });
      }
    }
    raisePai();
  }

  function pointPopup(record) {
    const content = document.createElement('div');
    if (record.note) {
      const note = document.createElement('div');
      note.className = 'ipso-point-popup-note';
      note.textContent = record.note;
      content.appendChild(note);
    }
    popupFields(content, [
      [S.POINT_LATITUDE, IpsoFormat.fmtCoord(Number(record.lat))],
      [S.POINT_LONGITUDE, IpsoFormat.fmtCoord(Number(record.lon))],
      [S.POINT_GPS_ERROR, formatPointError(record.acc_m)],
    ]);
    return content;
  }

  function tracePopup(records) {
    const summary = pointTraceSummary(records);
    const content = document.createElement('div');
    const title = document.createElement('strong');
    title.textContent = S.TRACE;
    content.appendChild(title);
    popupFields(content, [
      [S.TRACE_POINT_COUNT, IpsoFormat.fmtInt(summary.count)],
      [S.TRACE_LENGTH, summary.length < 1000
        ? S.POINT_METRES(IpsoFormat.fmtDecimal(summary.length, 1))
        : S.POINT_KILOMETRES(IpsoFormat.fmtDecimal2(summary.length / 1000))],
      [S.TRACE_MEDIAN_ERROR, formatPointError(summary.accuracy)],
    ]);
    return content;
  }

  function formatPointError(value) {
    return Number.isFinite(value) && value >= 0
      ? S.POINT_ERROR_VALUE(IpsoFormat.fmtInt(value)) : S.DATA_MISSING;
  }

  function popupFields(content, fields) {
    const list = document.createElement('dl');
    list.className = 'ipso-point-popup-fields';
    for (const [label, value] of fields) {
      const key = document.createElement('dt'), detail = document.createElement('dd');
      key.textContent = label;
      detail.textContent = value;
      list.append(key, detail);
    }
    content.appendChild(list);
  }

  function renderPointFeature(feature) {
    const points = feature.records.map(recordLatLng);
    if (feature.segment) {
      feature.layer = points.length > 1 ? L.polyline(points, {
        ...wrapper.vectorOptions('drawings'), ...mapPalette.drawingStyle(),
        weight: 3, abiesHitTolerance: 8, className: 'ipso-point-trace',
      }) : L.circleMarker(points[0], {...mapPalette.drawingStyle(), radius: 5});
      feature.layer.bindPopup(() => tracePopup(feature.records)).addTo(recordsLayer);
      pointTrace = feature;
    } else {
      const record = feature.records[0];
      // A generous invisible target keeps small GPS points usable by touch.
      L.circleMarker(points[0], {radius: 18, stroke: false, fillOpacity: 0,
        className: 'ipso-point-hit'}).bindPopup(() => pointPopup(record)).addTo(recordsLayer);
      const marker = L.circleMarker(points[0], {...mapPalette.drawingStyle(),
        radius: 6, fillOpacity: .9, interactive: false}).addTo(recordsLayer);
      const label = shortPointNote(record.note);
      if (label) {
        const text = document.createElement('span');
        text.textContent = label;
        marker.bindTooltip(text, {permanent: true, direction: 'right',
          offset: [9, 0], className: 'ipso-point-label'});
      }
      pointTrace = null;
    }
  }

  /** Append a committed fix without rereading or rebuilding the saved survey. */
  function appendPointRecord(record) {
    if (!recordsLayer) return;
    const point = recordLatLng(record);
    if (!point) { pointTrace = null; return; }
    if (record.segment && pointTrace?.segment === record.segment) {
      pointTrace.records.push(record);
      if (pointTrace.records.length === 2) {
        const open = pointTrace.layer.isPopupOpen();
        recordsLayer.removeLayer(pointTrace.layer);
        renderPointFeature(pointTrace);
        if (open) pointTrace.layer.openPopup();
      } else pointTrace.layer.addLatLng(point);
      if (pointTrace.layer.isPopupOpen()) pointTrace.layer.setPopupContent(tracePopup(pointTrace.records));
    } else renderPointFeature({segment: record.segment || null, records: [record]});
    raisePai();
  }

  function setRecordColors(colorForRecord) {
    const style = mapPalette.treeMarkerStyle(wrapper.getBasemap());
    for (const {record, marker} of recordMarkers) {
      marker.setStyle(recordMarkerStyle(style, colorForRecord(record)));
    }
  }

  function renderSampleAreas(areas, enabled) {
    if (!sampleAreasLayer) return;
    sampleAreasLayer.clearLayers();
    if (!enabled || !areas || !areas.length) return;
    for (const area of areas) addSampleArea(area);
    raisePai();
  }

  function addSampleArea(area) {
    const lat = Number(area && area.lat);
    const lon = Number(area && area.lon);
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) return;
    const radius = Number.isFinite(area.r_m) ? area.r_m : sampleAreaDefaultRadius;
    const style = mapPalette.sampleAreaMarkerStyle(wrapper.getBasemap(), 'dark');
    const circle = L.circle([lat, lon], {...style, radius, fillOpacity: 0.18}).addTo(sampleAreasLayer);
    const marker = L.circleMarker([lat, lon], style).addTo(sampleAreasLayer);
    const label = formatSampleAreaLabel ? formatSampleAreaLabel(area) : '';
    if (label) {
      circle.bindTooltip(label, { sticky: true });
      marker.bindTooltip(label, { sticky: true });
    }
  }

  function renderPai(records, enabled, speciesColors) {
    paiEnabled = !!enabled;
    if (!paiLayer) return;
    paiLayer.clearLayers();
    if (paiEnabled && records && records.length) {
      for (const rec of records) addPaiMarker(rec, speciesColors);
    }
    updatePaiLayerVisibility();
  }

  function addPaiMarker(rec, speciesColors) {
    const lat = Number(rec && rec.lat);
    const lon = Number(rec && rec.lon);
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) return;
    const marker = L.circleMarker([lat, lon], {
      ...mapPalette.preservedTreeStyle(speciesColors?.get(rec?.[FIELD_SPECIES_ID])),
      ...wrapper.vectorOptions('geography'),
    }).addTo(paiLayer);
    const label = formatPaiLabel ? formatPaiLabel(rec) : '';
    if (label) marker.bindTooltip(label, { sticky: true });
  }

  function setupPaiControl() {
    const Control = L.Control.extend({
      options: { position: 'topleft' },
      onAdd: function() {
        const c = L.DomUtil.create('div', 'leaflet-bar ipso-pai-control');
        const btn = L.DomUtil.create('button', 'ipso-pai-toggle', c);
        btn.type = 'button';
        btn.title = paiControlTitle;
        btn.setAttribute('aria-label', paiControlTitle);
        btn.innerHTML = '&#128065;';
        L.DomEvent.disableClickPropagation(c);
        L.DomEvent.on(btn, 'click', (e) => {
          L.DomEvent.stop(e);
          paiVisible = !paiVisible;
          updatePaiLayerVisibility();
        });
        paiControlEl = c;
        return c;
      },
    });
    leaflet.addControl(new Control());
  }

  function updatePaiLayerVisibility() {
    if (!leaflet || !paiLayer) return;
    const showControl = !!paiEnabled;
    if (paiControlEl) paiControlEl.style.display = showControl ? '' : 'none';
    if (showControl && paiVisible) {
      if (!leaflet.hasLayer(paiLayer)) paiLayer.addTo(leaflet);
      raisePai();
    } else if (leaflet.hasLayer(paiLayer)) {
      leaflet.removeLayer(paiLayer);
    }
    if (paiControlEl) {
      paiControlEl.classList.toggle('off', !paiVisible || !showControl);
    }
  }

  function raisePai() {
    paiLayer?.eachLayer(marker => marker.bringToFront());
  }

  function updatePosition(fix) {
    currentFix = fix || null;
    renderPosition();
  }

  function updateHeading(heading) {
    currentHeading = Number.isFinite(heading) ? heading : null;
    renderPosition();
  }

  function renderPosition() {
    if (!positionLayer) return;
    positionLayer.clearLayers();
    if (!currentFix) return;
    const latlng = [currentFix.lat, currentFix.lon];
    const radius = Math.max(3, Math.round(currentFix.acc || 0));
    const basemap = wrapper.getBasemap();
    L.circle(latlng, mapPalette.locationAccuracyStyle(basemap, radius)).addTo(positionLayer);
    L.circleMarker(latlng, mapPalette.locationMarkerStyle(basemap)).addTo(positionLayer);
    const heading = Number.isFinite(currentHeading)
      ? currentHeading
      : currentFix && Number.isFinite(currentFix.heading)
        ? currentFix.heading : null;
    if (Number.isFinite(heading)) addHeadingMarker(latlng, heading);
  }

  function addHeadingMarker(latlng, heading) {
    const marker = L.marker(latlng, {
      interactive: false,
      icon: L.divIcon({
        className: 'ipso-position-heading-icon',
        html: '<span></span>',
        iconSize: [32, 32],
        iconAnchor: [16, 16],
      }),
      zIndexOffset: 1000,
    }).addTo(positionLayer);
    const el = marker.getElement && marker.getElement();
    if (el) el.style.setProperty('--ipso-heading', heading + 'deg');
  }

  function center(context) {
    if (!leaflet) return false;
    const fix = context && context.fix;
    if (fix) {
      leaflet.setView([fix.lat, fix.lon], Math.max(leaflet.getZoom(), 17));
      return true;
    }
    const sampleArea = context && context.sampleArea;
    if (sampleArea && Number.isFinite(sampleArea.lat) && Number.isFinite(sampleArea.lon)) {
      leaflet.setView([sampleArea.lat, sampleArea.lon], Math.max(leaflet.getZoom(), 17));
      return true;
    }
    const committedFeature = context && context.committedFeature;
    if (committedFeature) return fitFeature(committedFeature);
    if (parcelsLayer && parcelsLayer.getLayers().length > 0) {
      const bounds = parcelsLayer.getBounds();
      if (bounds.isValid()) {
        leaflet.fitBounds(bounds, { padding: [20, 20], maxZoom: 16 });
        return true;
      }
    }
    return false;
  }

  function fitFeature(feature) {
    if (!leaflet || !feature) return false;
    const bounds = L.geoJSON(feature).getBounds();
    if (!bounds.isValid()) return false;
    leaflet.fitBounds(bounds, { padding: [20, 20], maxZoom: 18 });
    return true;
  }

  function fitFeatures(features) {
    return features.length > 0 && fitFeature({type: 'FeatureCollection', features});
  }

  function fitRecords(records) {
    return fitRecordPoints(leaflet, recordLatLngs(records), L);
  }

  function invalidate() {
    if (leaflet) leaflet.invalidateSize({ pan: false });
  }

  return {
    ensure, ready, renderParcels, setParcelsVisible, renderOverlays,
    renderRecords, appendPointRecord, setRecordColors, renderSampleAreas, renderPai,
    updatePosition, updateHeading, center, fitRecords, fitFeatures, invalidate,
  };
}

if (typeof module !== 'undefined') {
  module.exports = {
    createOrientationMap, recordLatLng, recordLatLngs, fitRecordPoints, recordMarkerStyle,
    pointSurveyFeatures, pointTraceSummary, shortPointNote,
  };
}
