import './palette-core.js';
import * as S from './strings.js';

const speciesColorMap = (names, allNames = names) => globalThis.AbiesPalette.speciesColorMap(names, allNames, S.LOCALE);

export const groupColor = group => globalThis.AbiesPalette.groupColor(group);
export const unassignedColor = () => globalThis.AbiesPalette.unassignedColor();

export function speciesColorer(speciesNames) {
  const colors = speciesColorMap(speciesNames);
  return name => {
    const key = String(name || '').trim();
    if (!key) return unassignedColor();
    if (!colors.has(key)) colors.set(key, speciesColorMap([key], speciesNames).get(key));
    return colors.get(key);
  };
}

/** Decorative swatches leave the digest, sort/search and CSV values intact. */
export function renderTreeColorLabel(cell, label, color, title = '') {
  const content = document.createElement('span');
  content.className = 'tree-color-label';
  const dot = document.createElement('span');
  dot.className = 'tree-color-dot';
  dot.setAttribute('aria-hidden', 'true');
  dot.style.setProperty('--tree-color', color);
  const text = document.createElement('span');
  text.className = 'tree-color-text';
  text.textContent = label == null ? '' : String(label);
  if (title) content.title = title;
  content.append(dot, text);
  cell.appendChild(content);
}

export function withTreeColorColumns(defs, columns, speciesNames, {groups = false} = {}) {
  const result = {...defs};
  const speciesIndex = columns.indexOf(S.COL_SPECIES);
  const color = speciesColorer(speciesNames);
  if (speciesIndex >= 0) result[S.COL_SPECIES] = {...defs[S.COL_SPECIES],
    renderCell(cell, value) {
      renderTreeColorLabel(cell, value, color(value));
    },
  };
  const groupIndex = columns.indexOf(S.COL_GROUP);
  if (groups && groupIndex >= 0) result[S.COL_GROUP] = {...defs[S.COL_GROUP],
    renderCell(cell, group) {
      renderTreeColorLabel(cell, group || '-', groupColor(group), group || S.TREE_GROUP_UNASSIGNED);
    },
  };
  return result;
}
