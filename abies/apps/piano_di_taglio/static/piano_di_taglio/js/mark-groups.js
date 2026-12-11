import {TableWrapper} from '../../base/js/table.js';
import {ROW_ID} from '../../base/js/constants.js';
import {toNumber} from '../../base/js/digests.js';
import {fmtDecimal2, fmtInt} from '../../base/js/format.js';
import {groupColor, renderTreeColorLabel} from '../../base/js/tree-colors.js';
import * as S from '../../base/js/strings.js';

export function summarizeMarkGroups(rows, columns) {
  const groupIndex = columns.indexOf(S.COL_GROUP);
  const volumeIndex = columns.indexOf(S.COL_V_M3);
  const groups = new Map();
  for (const row of rows) {
    const group = row[groupIndex] || '';
    if (!groups.has(group)) groups.set(group, {group, count: 0, volume: null});
    const entry = groups.get(group);
    entry.count++;
    const volume = toNumber(row[volumeIndex]);
    if (volume != null) entry.volume = (entry.volume ?? 0) + volume;
  }
  return [...groups.values()].sort((a, b) =>
    !a.group ? 1 : !b.group ? -1 : a.group.localeCompare(b.group, S.LOCALE));
}

const formatVolume = value => value == null ? '-' : fmtDecimal2(value);

export class MarkGroupSummary {
  constructor({container}) {
    this.root = document.createElement('section');
    this.root.className = 'pdt-mark-groups';
    this.root.setAttribute('aria-label', S.MARK_GROUPS);
    this.root.hidden = true;
    const title = document.createElement('h3');
    title.textContent = S.MARK_GROUPS;
    this.host = document.createElement('div');
    this.root.append(title, this.host);
    container.appendChild(this.root);
    this.table = null;
  }

  setData(digest, rows = digest.rows) {
    const groupIndex = digest.columns.indexOf(S.COL_GROUP);
    this.root.hidden = new Set(digest.rows.map(row => row[groupIndex] || '')).size < 2;
    if (this.root.hidden) return;
    const groups = summarizeMarkGroups(rows, digest.columns);
    const data = {
      columns: [ROW_ID, S.COL_GROUP, S.COL_N_TREES, S.COL_VOLUME_M3],
      rows: groups.map(group => [group.group, group.group, group.count, group.volume]),
    };
    if (this.table) this.table.setData(data);
    else this.table = new TableWrapper({
      container: this.host, digest: data, inlineToolbar: false, showPagination: false,
      rowsPerPage: 27, labels: S.TABLE_LABELS,
      columnDefs: {
        [S.COL_GROUP]: {width: '130px', renderCell(cell, group) {
          renderTreeColorLabel(cell, group || S.TREE_GROUP_UNASSIGNED, groupColor(group));
        }},
        [S.COL_N_TREES]: {type: 'number', width: '85px', formatter: fmtInt},
        [S.COL_VOLUME_M3]: {type: 'number', width: '105px', formatter: formatVolume},
      },
      renderSummaryRow(row, values) {
        const count = values.reduce((sum, group) => sum + group[2], 0);
        const volumes = values.map(group => group[3]).filter(volume => volume != null);
        const volume = !count || volumes.length ? volumes.reduce((sum, value) => sum + value, 0) : null;
        row.classList.add('table-totals-row');
        [S.CHART_TOTAL, fmtInt(count), formatVolume(volume)].forEach((value, i) => {
          row.children[i].textContent = value;
        });
      },
    });
  }

  destroy() {
    this.table?.destroy();
    this.root.remove();
  }
}
