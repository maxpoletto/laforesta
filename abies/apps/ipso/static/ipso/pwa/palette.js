// Offline Ipso palette helpers.
//
// Uses the shared categorical palette for series and species.
'use strict';

if (typeof module !== 'undefined' && typeof require !== 'undefined') {
  require('../../../../base/static/base/js/palette-core.js');
}

const IpsoPalette = (function() {
  // Separate similar neighbors in the species palette for the common A/B/C groups.
  const groupColorOrder = [0, 2, 4, 5, 8, 7, 10, 13, 15, 17, 20, 6, 14,
    19, 22, 11, 12, 16, 18, 23, 25, 26, 27, 28, 29, 31];
  const chartSeriesColor = index => globalThis.AbiesPalette.chartSeriesColor(index);
  function speciesColorMap(names, allNames) {
    return globalThis.AbiesPalette.speciesColorMap(names, allNames, locale());
  }

  function unassignedColor() {
    const root = globalThis.document?.documentElement;
    return (root && globalThis.getComputedStyle?.(root)
      .getPropertyValue('--map-marker-satellite-dark').trim()) || '#d6a800';
  }

  function groupColor(group) {
    return typeof group === 'string' && /^[A-Z]$/.test(group)
      ? chartSeriesColor(groupColorOrder[group.charCodeAt(0) - 65]) : unassignedColor();
  }

  function markColorer(trees, reference, mode) {
    if (mode === 'group') return tree => groupColor(tree.group ?? tree.gruppo);
    const speciesById = new Map((reference?.species || []).map(row => [row.id, row.common]));
    const name = tree => tree.species ?? speciesById.get(tree.species_id) ?? tree.specie ?? '';
    const names = trees.map(name);
    const colors = speciesColorMap(names,
      reference?.species_names || reference?.species?.map(row => row.common) || names);
    return tree => colors.get(name(tree)) || unassignedColor();
  }

  function speciesColorById(speciesRows) {
    const items = (speciesRows || [])
      .map(row => ({ id: row && row.id, name: row && row.common }))
      .filter(item => item.id !== undefined && String(item.name || '').trim());
    const colorByName = speciesColorMap(
      items.map(item => item.name),
      items.map(item => item.name)
    );
    return new Map(items.map((item, idx) => [
      item.id,
      colorByName.get(String(item.name || '').trim()) || chartSeriesColor(idx),
    ]));
  }

  function locale() {
    return (globalThis.document && globalThis.document.documentElement.lang) || 'it';
  }

  return { chartSeriesColor, speciesColorMap, speciesColorById,
    groupColor, unassignedColor, markColorer };
})();

if (typeof module !== 'undefined') module.exports = { IpsoPalette };
