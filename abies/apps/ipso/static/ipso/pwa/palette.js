// Offline Ipso palette helpers.
//
// Uses the shared categorical palette for series and species.
'use strict';

if (typeof module !== 'undefined' && typeof require !== 'undefined') {
  require('../../../../base/static/base/js/palette-core.js');
}

const IpsoPalette = (function() {
  const chartSeriesColor = index => globalThis.AbiesPalette.chartSeriesColor(index);
  function speciesColorMap(names, allNames) {
    return globalThis.AbiesPalette.speciesColorMap(names, allNames, locale());
  }

  const unassignedColor = () => globalThis.AbiesPalette.unassignedColor();
  const groupColor = group => globalThis.AbiesPalette.groupColor(group);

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
