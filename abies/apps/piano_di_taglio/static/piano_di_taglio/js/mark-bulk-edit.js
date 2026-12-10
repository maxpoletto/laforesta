import { injectNonce, interceptSubmit, showFormError } from '../../base/js/forms.js';
import { show, dismiss, onDismiss } from '../../base/js/modals.js';
import { cloneTemplate } from '../../base/js/templates.js';
import { wireCancelButtons } from '../../base/js/ui-widgets.js';
import { fmtInt } from '../../base/js/format.js';
import {
  ROW_ID, VERSION, FIELD_HARVEST_PLAN_ITEM_ID, FIELD_RECALCULATE_HEIGHTS,
  FIELD_RECALCULATE_VOLUMES, FIELD_RECALCULATE_MASS,
} from '../../base/js/constants.js';
import * as S from '../../base/js/strings.js';

export function editSelectedMarks({itemId, rows, columns, onWrite}) {
  if (!rows.length) return Promise.resolve(false);
  const selection = rows.map(row => ({row_id: row[columns.indexOf(ROW_ID)], version: row[columns.indexOf(VERSION)]}));
  const fragment = cloneTemplate('tmpl-pdt-mark-bulk-edit');
  const form = fragment.querySelector('form');
  fragment.querySelector('h2').textContent = S.MARK_BULK_TITLE(fmtInt(rows.length));
  const measured = rows.filter(row => row[columns.indexOf(S.COL_H_MEASURED)] === true).length;
  form.querySelector('[data-role="measured-height-count"]').textContent = S.MARK_BULK_MEASURED_HEIGHTS(fmtInt(measured));
  const group = form.elements.group;
  for (const value of 'ABCDEFGHIJKLMNOPQRSTUVWXYZ') {
    const option = document.createElement('option');
    option.value = option.textContent = value;
    group.appendChild(option);
  }
  for (const [key, column] of [['group', S.COL_GROUP], ['operator', S.COL_OPERATOR]]) {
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
    interceptSubmit(form, '/api/piano-di-taglio/mark/bulk-edit/', {
      validate(body) {
        if (stale) return S.MARK_BULK_RESELECT;
        const changes = {};
        for (const key of ['group', 'operator']) {
          if (form.elements[`change_${key}`].checked) changes[key] = form.elements[key].value.trim();
          delete body[key];
          delete body[`change_${key}`];
        }
        for (const key of [FIELD_RECALCULATE_HEIGHTS, FIELD_RECALCULATE_VOLUMES, FIELD_RECALCULATE_MASS]) {
          if (form.elements[key].checked) changes[key] = true;
          delete body[key];
        }
        if (!Object.keys(changes).length) return S.MARK_BULK_FIELDS;
        Object.assign(body, {[FIELD_HARVEST_PLAN_ITEM_ID]: itemId, rows: selection, changes});
        return null;
      },
      onSuccess(data) {
        onWrite(data);
        if (form.isConnected) { saved = true; dismiss(); }
      },
      onConflict(data) {
        onWrite(data);
        stale = true;
        if (form.isConnected) showFormError(form, S.MARK_BULK_RESELECT);
      },
    });
    show(fragment);
  });
}
