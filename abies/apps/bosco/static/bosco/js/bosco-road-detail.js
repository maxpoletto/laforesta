import * as S from '../../base/js/strings.js';
import * as cache from '../../base/js/cache.js';
import { renderChart } from '../../base/js/charts.js';
import { fmtDecimal1, fmtRoundedInt } from '../../base/js/format.js';
import { cloneTemplate } from '../../base/js/templates.js';
import { show, dismiss, onDismiss } from '../../base/js/modals.js';
import { wireCancelButtons } from '../../base/js/ui-widgets.js';

export function gradientBand(gradient) {
  return Number.isFinite(gradient) ? Math.min(5, Math.floor(Math.abs(gradient) / 3)) : null;
}

export function profileSegment(profile, distance) {
  return profile.segments.find(segment => distance < segment.end_m) || profile.segments.at(-1);
}

export function profileDistanceScale(length) {
  const step = length >= 1000 ? 1000 : 100;
  return {
    type: 'linear', min: 0, max: Math.max(step, Math.ceil(length / step) * step),
    title: {display: true, text: S.BOSCO_ROAD_DISTANCE},
    ticks: {stepSize: step, autoSkip: false, callback: value => fmtRoundedInt(value)},
  };
}

export function profileChartData(profile, colors, unknown) {
  return {legend: false, datasets: [{
    data: profile.points.map(([x, y]) => ({x, y})),
    pointRadius: 0, pointHoverRadius: 3, borderWidth: 3, spanGaps: false,
    segment: {borderColor: context => {
      const distance = (context.p0.parsed.x + context.p1.parsed.x) / 2;
      const band = gradientBand(profileSegment(profile, distance)?.gradient_pct);
      return band == null ? unknown : colors[band];
    }},
  }]};
}

/** A read-only modal; returning a disposer also covers page/map teardown. */
export function showRoadDetail(feature) {
  const dataId = `road_detail_${feature.id}`;
  cache.register(dataId, `/api/bosco/roads/${feature.id}/detail/`);
  const root = cloneTemplate('tmpl-bosco-road-detail').querySelector('.bosco-road-detail');
  const field = name => root.querySelector(`[data-field="${name}"]`);
  const source = field('source');
  const sourceHost = root.querySelector('[data-target="altitude-source"]');
  const altitudeHost = root.querySelector('[data-target="altitude"]');
  const profileHost = root.querySelector('[data-target="profile"]');
  field('name').textContent = feature.properties.name;
  field('type').textContent = feature.properties.road_type;
  field('status').textContent = S.LOADING;
  let chart = null, closed = false;
  const zeroAxis = root.querySelector('[data-role="profile-zero-axis"]');
  zeroAxis.addEventListener('change', () => {
    if (!chart) return;
    chart.options.scales.y.beginAtZero = zeroAxis.checked;
    chart.update('none');
  });
  const cleanup = () => {
    if (closed) return;
    closed = true;
    chart?.destroy();
    chart = null;
  };
  const close = () => { if (root.isConnected) dismiss(); cleanup(); };
  wireCancelButtons(root, close);
  show(root);
  onDismiss(cleanup);
  const cached = cache.get(dataId);
  renderDetails(cached);
  cache.load(dataId).then(data => {
    if (data !== cached) renderDetails(data);
  }).catch(error => {
    if (closed || !root.isConnected) return;
    if (error.status === 404) {
      cache.applyResponseChanges({invalidates: {data_ids: [dataId]}});
      chart?.destroy();
      chart = null;
      altitudeHost.hidden = profileHost.hidden = true;
      field('length').textContent = S.BOSCO_NO_DATA;
    }
    field('status').classList.add('form-error');
    field('status').textContent = S.BOSCO_ROAD_LOAD_ERROR;
  });
  return close;

  function renderDetails(data) {
    if (!data || closed || !root.isConnected) return;
    chart?.destroy();
    chart = null;
    field('name').textContent = data.name;
    field('type').textContent = data.road_type;
    field('length').textContent = `${fmtRoundedInt(data.length_m)} m`;
    field('status').classList.remove('form-error');
    field('status').textContent = data.altitude ? '' : S.BOSCO_ROAD_NO_TERRAIN;
    altitudeHost.hidden = !data.altitude;
    profileHost.hidden = !data.profile;
    sourceHost.append(source);
    sourceHost.hidden = false;
    if (data.altitude) {
      field('min').textContent = `${fmtRoundedInt(data.altitude.min_m)} m`;
      field('max').textContent = `${fmtRoundedInt(data.altitude.max_m)} m`;
      source.textContent = S.BOSCO_ROAD_TERRAIN_SOURCE(data.altitude.resolution_m) + ' ';
      field('partial').hidden = data.altitude.complete;
    }
    if (!data.profile) return;
    root.querySelector('[data-target="profile-note"]').prepend(source);
    sourceHost.hidden = true;
    const css = getComputedStyle(root);
    const colors = Array.from({length: 6}, (_, i) => css.getPropertyValue(`--road-grade-${i}`).trim());
    const profile = data.profile;
    chart = renderChart(root.querySelector('canvas'),
      profileChartData(profile, colors, css.getPropertyValue('--road-grade-unknown').trim()), null, {
        type: 'line', labels: false,
        scales: () => ({
          x: profileDistanceScale(data.length_m),
          y: {beginAtZero: zeroAxis.checked, title: {display: true, text: S.BOSCO_ROAD_ELEVATION},
            ticks: {callback: value => fmtDecimal1(value)}},
        }),
        tooltipCallbacks: {
          title: items => `${fmtRoundedInt(items[0].parsed.x)} m`,
          label: context => {
            const segment = profileSegment(profile, context.parsed.x);
            const lines = [`${fmtDecimal1(context.parsed.y)} m`];
            if (segment?.gradient_pct != null) lines.push(S.BOSCO_ROAD_GRADIENT(
              fmtRoundedInt(segment.start_m), fmtRoundedInt(segment.end_m),
              (segment.gradient_pct > 0 ? '+' : '') + fmtDecimal1(segment.gradient_pct)));
            return lines;
          },
        },
      });
  }
}
