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

  return { chartSeriesColor, speciesColorMap, speciesColorById };
})();

if (typeof module !== 'undefined') module.exports = { IpsoPalette };
