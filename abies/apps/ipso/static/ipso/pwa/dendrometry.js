// Local session summaries use Abies' volume, aggregation and chart renderers.
'use strict';

if (typeof module !== 'undefined') Object.assign(globalThis, require('./constants.js'));

function sessionDendrometryValues(trees, reference, evaluateVolume) {
  const species = reference.species || [];
  return trees.map(tree => {
    const identity = Number.isInteger(tree.species_id)
      ? species.find(row => row.id === tree.species_id)
      : species.find(row => row.common === tree.specie);
    const rawVolume = evaluateVolume(tree.d_cm, tree.h_m, identity?.[FIELD_VOLUME_COEFFICIENTS]);
    return {
      species: identity?.common || tree.specie || '',
      diameter: tree.d_cm,
      volume: Number.isFinite(rawVolume) ? rawVolume : null,
    };
  });
}

function createSessionDendrometry(root, loadModules = () => Promise.all([
  import('/static/base/js/dendrometry.js'), import('/static/base/js/volume.js'),
  import('/static/base/js/strings.js'),
])) {
  let modules = null;
  let charts = {};
  let generation = 0;
  const element = id => root.querySelector('#' + id);
  const canvases = {
    treeCount: element('data-tree-count-chart'), volume: element('data-volume-chart'),
    basalArea: element('data-basal-area-chart'),
  };
  const info = {
    treeCount: element('data-tree-count-info'), volume: element('data-volume-info'),
    basalArea: element('data-basal-area-info'),
  };
  function destroyCharts() {
    for (const chart of Object.values(charts)) chart?.destroy();
    charts = {};
  }
  return {
    async render(trees, reference) {
      const current = ++generation;
      const status = element('data-summary-status');
      status.textContent = S.DATA_SUMMARY_LOADING;
      status.hidden = false;
      modules ||= loadModules();
      try {
        const [shared, volume, labels] = await modules;
        if (current !== generation) return;
        const values = sessionDendrometryValues(trees, reference, volume.storedVolumeFromCoefficientsM3);
        const rows = shared.aggregateTreeDendrometry(
          values.map(tree => [tree.species, tree.diameter, tree.volume]),
          [labels.COL_SPECIES, labels.COL_D_CM, labels.COL_V_M3],
          { allSpeciesNames: reference[IPSO_REF_SPECIES_NAMES] || reference.species.map(row => row.common),
            diameterClassMode: reference[FIELD_DIAMETER_CLASS_MODE] },
        );
        element('data-tree-count-title').textContent = labels.BOSCO_TREE_COUNT;
        element('data-volume-title').textContent = labels.DENDROMETRY_VOLUME;
        element('data-basal-area-title').textContent = labels.DENDROMETRY_BASAL_AREA;
        element('data-species-label').textContent = labels.COL_SPECIES + ':';
        element('data-summary-charts').hidden = !rows.length;
        element('data-summary-legend-row').hidden = !rows.length;
        const missing = values.filter(tree => tree.diameter > 0 && tree.volume == null).length;
        element('data-volume-warning').textContent = missing ? S.DATA_VOLUME_MISSING(missing) : '';
        element('data-volume-warning').hidden = !missing;
        status.textContent = rows.length ? '' : S.DATA_EMPTY;
        status.hidden = !!rows.length;
        if (!rows.length) {
          destroyCharts();
          shared.clearDendrometrySummaryInfo(info);
          return;
        }
        shared.renderDendrometryLegend(element('data-summary-legend'), rows);
        charts = shared.renderDendrometryBarCharts({rows, canvases, existing: charts, yTitles: {
          treeCount: labels.BOSCO_TREE_COUNT, volume: labels.COL_VOLUME_M3,
          basalArea: labels.COL_BASAL_AREA_M2,
        }});
        shared.renderDendrometrySummaryInfo(info, rows);
      } catch (error) {
        if (current !== generation) return;
        modules = null;
        destroyCharts();
        element('data-summary-charts').hidden = true;
        element('data-summary-legend-row').hidden = true;
        status.textContent = S.DATA_SUMMARY_ERROR;
        status.hidden = false;
      }
    },
    destroy() { generation += 1; destroyCharts(); },
  };
}

if (typeof module !== 'undefined') module.exports = {sessionDendrometryValues, createSessionDendrometry};
