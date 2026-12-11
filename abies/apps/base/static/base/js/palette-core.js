/* Pure categorical palette shared with the offline classic-script shell. */
(function (root) {
  'use strict';
  const CATEGORICAL_COLORS = Object.freeze([
    '#2e7d32', '#11bb1d', '#144b99', '#f899cd', '#d55e00', '#d508f0',
    '#6f8acf', '#e69f00', '#17becf', '#dddd1c', '#fd0303', '#7f7f7f',
    '#f28e2b', '#9467bd', '#8c564b', '#008080', '#4e79a7', '#b33c86',
    '#7a8b2e', '#e15759', '#76b7b2', '#393b4a', '#6b4c9a', '#ad7a28',
    '#edc949', '#af7aa1', '#577590', '#c49c71', '#8aa13c', '#a44a3f',
    '#6c757d', '#8ab6d6',
  ]);
  const CHART_SERIES_COLOR_VARS = Object.freeze(CATEGORICAL_COLORS.map((_, i) => `--chart-series-${i + 1}`));
  const GROUP_COLOR_ORDER = [0, 2, 4, 5, 8, 7, 10, 13, 15, 17, 20, 6, 14,
    19, 22, 11, 12, 16, 18, 23, 25, 26, 27, 28, 29, 31];
  function unassignedColor() {
    const element = root.document?.documentElement;
    return (element && root.getComputedStyle?.(element)
      .getPropertyValue('--map-marker-satellite-dark').trim()) || '#d6a800';
  }
  function groupColor(group) {
    return typeof group === 'string' && /^[A-Z]$/.test(group)
      ? chartSeriesColor(GROUP_COLOR_ORDER[group.charCodeAt(0) - 65]) : unassignedColor();
  }
  function chartSeriesColor(index) {
    const i = ((index % CATEGORICAL_COLORS.length) + CATEGORICAL_COLORS.length) % CATEGORICAL_COLORS.length;
    const element = root.document?.documentElement;
    const css = element && typeof root.getComputedStyle === 'function'
      ? root.getComputedStyle(element).getPropertyValue(CHART_SERIES_COLOR_VARS[i]).trim() : '';
    return css || CATEGORICAL_COLORS[i];
  }
  function alphaUnique(names, locale) {
    return [...new Set((names || []).map(name => String(name || '').trim()).filter(Boolean))]
      .sort((a, b) => a.localeCompare(b, locale));
  }
  function speciesColorMap(names, allNames = names, locale = 'it') {
    const requested = alphaUnique(names, locale);
    const universe = alphaUnique(allNames, locale);
    const known = new Set(universe);
    const ordered = [...universe, ...requested.filter(name => !known.has(name))];
    const colors = new Map(ordered.map((name, i) => [name, chartSeriesColor(i)]));
    return new Map(requested.map(name => [name, colors.get(name)]));
  }
  root.AbiesPalette = Object.freeze({ CATEGORICAL_COLORS, CHART_SERIES_COLOR_VARS,
    chartSeriesColor, speciesColorMap, alphaUnique, groupColor, unassignedColor });
  if (typeof module !== 'undefined') module.exports = root.AbiesPalette;
})(globalThis);
