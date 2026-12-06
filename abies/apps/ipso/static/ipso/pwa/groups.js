// Shared mark-group totals for local fieldwork and downloaded history.
'use strict';
function summarizeMarkGroups(trees, values) {
  const groups = new Map();
  const total = {group: null, count: 0, volume: 0, missing: 0};
  trees.forEach((tree, index) => {
    const group = tree.group ?? tree.gruppo ?? '';
    if (!groups.has(group)) groups.set(group, {group, count: 0, volume: 0, missing: 0});
    const volume = values[index]?.volume;
    for (const row of [groups.get(group), total]) {
      row.count++;
      if (Number.isFinite(volume) && volume >= 0) row.volume += volume;
      else row.missing++;
    }
  });
  return {groups: [...groups.values()].sort((a,b) =>
    !a.group ? 1 : !b.group ? -1 : a.group.localeCompare(b.group)), total};
}
if (typeof module !== 'undefined') module.exports = {summarizeMarkGroups};
