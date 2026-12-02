import { COLUMNS, ROWS, FIELD_CALENDAR, FIELD_DEFAULT_PLAN_ID,
  FIELD_ID, FIELD_NAME, FIELD_PLANS, FIELD_SELECTED_PLAN,
  FIELD_YEAR_START, FIELD_YEAR_END } from '../../base/js/constants.js';
import * as S from '../../base/js/strings.js';

/** Select a single-plan dataset for map and print consumers. */
export function futureDataForPlan(data, planId) {
  if (!data) return null;
  const plans = data[FIELD_PLANS];
  const source = plans.find(plan => plan[FIELD_SELECTED_PLAN][FIELD_ID] === planId)
    || plans.find(plan => plan[FIELD_SELECTED_PLAN][FIELD_ID] === data[FIELD_DEFAULT_PLAN_ID]);
  return {
    [COLUMNS]: data[COLUMNS], [ROWS]: [], [FIELD_SELECTED_PLAN]: null, [FIELD_CALENDAR]: [],
    ...source,
  };
}

export function wirePlanSource(host, { onSelect }) {
  const select = host.querySelector('select');
  const message = host.querySelector('[data-role="plan-source-message"]');
  const change = () => { if (select.value) onSelect(Number(select.value)); };
  select.addEventListener('change', change);
  return {
    update(data, planId) {
      select.replaceChildren();
      const selected = futureDataForPlan(data, planId)?.[FIELD_SELECTED_PLAN];
      for (const source of data?.[FIELD_PLANS] || []) {
        const plan = source[FIELD_SELECTED_PLAN];
        const option = document.createElement('option');
        option.value = String(plan[FIELD_ID]);
        option.textContent = `${plan[FIELD_NAME]} (${plan[FIELD_YEAR_START]}–${plan[FIELD_YEAR_END]})`;
        select.appendChild(option);
      }
      select.value = String(selected?.[FIELD_ID] ?? '');
      select.disabled = !select.options.length;
      message.textContent = select.options.length ? '' : S.BOSCO_NO_HARVEST_PLANS;
    },
    destroy() { select.removeEventListener('change', change); },
  };
}
