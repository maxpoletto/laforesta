import { injectNonce, interceptSubmit, showFormError } from './forms.js';
import { show, dismiss, onDismiss } from './modals.js';
import { cloneTemplate } from './templates.js';
import { wireCancelButtons } from './ui-widgets.js';
import { fmtInt } from './format.js';
import {
  ROW_ID, VERSION, FIELD_RECALCULATE_HEIGHTS,
  FIELD_RECALCULATE_VOLUMES, FIELD_RECALCULATE_MASS,
} from './constants.js';
import * as S from './strings.js';

export function editSelectedTrees({rows, columns, onWrite, scope, url, templateId, title}) {
  if (!rows.length) return Promise.resolve(false);
  const selection = rows.map(row => ({row_id: row[columns.indexOf(ROW_ID)], version: row[columns.indexOf(VERSION)]}));
  const fragment = cloneTemplate(templateId);
  const form = fragment.querySelector('form');
  fragment.querySelector('h2').textContent = title(fmtInt(rows.length));
  const measured = rows.filter(row => row[columns.indexOf(S.COL_H_MEASURED)] === true).length;
  form.querySelector('[data-role="measured-height-count"]').textContent = S.TREE_BULK_MEASURED_HEIGHTS(fmtInt(measured));
  const group = form.elements.group;
  if (group) for (const value of 'ABCDEFGHIJKLMNOPQRSTUVWXYZ') {
    const option = document.createElement('option');
    option.value = option.textContent = value;
    group.appendChild(option);
  }
  for (const [key, column] of [['group', S.COL_GROUP], ['operator', S.COL_OPERATOR]]) {
    if (!form.elements[`change_${key}`]) continue;
    const values = new Set(rows.map(row => row[columns.indexOf(column)] ?? ''));
    form.elements[key].value = values.size === 1 ? [...values][0] : '';
    const toggle = form.elements[`change_${key}`];
    toggle.onchange = () => {
      form.elements[key].disabled = !toggle.checked;
      if (key === 'operator') form.elements[key].required = toggle.checked;
    };
    toggle.onchange();
  }
  injectNonce(form);
  wireCancelButtons(fragment, dismiss);
  return new Promise(resolve => {
    let saved = false, stale = false;
    onDismiss(() => resolve(saved));
    interceptSubmit(form, url, {
      validate(body) {
        if (stale) return S.TREE_BULK_RESELECT;
        const changes = {};
        for (const key of ['group', 'operator']) {
          if (form.elements[`change_${key}`]?.checked) changes[key] = form.elements[key].value.trim();
          delete body[key];
          delete body[`change_${key}`];
        }
        for (const key of [FIELD_RECALCULATE_HEIGHTS, FIELD_RECALCULATE_VOLUMES, FIELD_RECALCULATE_MASS]) {
          if (form.elements[key].checked) changes[key] = true;
          delete body[key];
        }
        if (!Object.keys(changes).length) return group ? S.MARK_BULK_FIELDS : S.TREE_RECALCULATION_FIELDS;
        Object.assign(body, {...scope, rows: selection, changes});
        return null;
      },
      onSuccess(data) {
        onWrite(data);
        if (form.isConnected) { saved = true; dismiss(); }
      },
      onConflict(data) {
        onWrite(data);
        stale = true;
        if (form.isConnected) showFormError(form, S.TREE_BULK_RESELECT);
      },
    });
    show(fragment);
  });
}
