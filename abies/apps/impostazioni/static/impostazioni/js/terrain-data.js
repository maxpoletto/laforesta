import { fetchJSON } from '../../base/js/api.js';
import { downloadFromURL } from '../../base/js/csv-export.js';
import { fmtCoord } from '../../base/js/format.js';
import * as modals from '../../base/js/modals.js';
import { cloneTemplate } from '../../base/js/templates.js';
import { wireCancelButtons, wireTabbedModal } from '../../base/js/ui-widgets.js';
import { wireTerrainImport } from './terrain-import.js';
import * as S from '../../base/js/strings.js';

const API = '/api/impostazioni/terrain/areas/';

export function showTerrainData(regionId) {
  const content = cloneTemplate('tmpl-terrain-data');
  const root = content.querySelector('.terrain-data');
  const margin = root.querySelector('[name=margin]');
  const areas = root.querySelector('[data-role=areas]');
  const status = root.querySelector('[data-path=export] [role=status]');
  const buttons = [...root.querySelectorAll('[data-format]')];
  const selected = new Set([Number(regionId)]);
  let generation = 0;
  const sync = () => buttons.forEach(button => {
    button.disabled = !margin.checkValidity() || !areas.querySelector('input:checked:not(:disabled)');
  });
  async function load() {
    const request = ++generation;
    buttons.forEach(button => { button.disabled = true; });
    if (!margin.reportValidity()) return;
    status.textContent = S.LOADING;
    try {
      const {data} = await fetchJSON(`${API}?${new URLSearchParams({margin: margin.value})}`);
      if (!root.isConnected || request !== generation) return;
      areas.replaceChildren();
      for (const row of data.regions) {
        const fragment = cloneTemplate('tmpl-terrain-area');
        const checkbox = fragment.querySelector('input');
        checkbox.value = row.id;
        checkbox.checked = selected.has(row.id) && !!row.bounds;
        checkbox.disabled = !row.bounds;
        fragment.querySelector('[data-field=name]').textContent = row.name;
        fragment.querySelector('[data-field=bounds]').textContent = row.bounds
          ? S.TERRAIN_AREA_CORNERS(...row.bounds.map(fmtCoord)) : S.TERRAIN_AREA_EMPTY;
        checkbox.onchange = () => {
          if (checkbox.checked) selected.add(row.id); else selected.delete(row.id);
          sync();
        };
        areas.appendChild(fragment);
      }
      status.textContent = '';
      sync();
    } catch {
      if (root.isConnected && request === generation) status.textContent = S.ERROR_NETWORK;
    }
  }
  margin.oninput = () => { ++generation; buttons.forEach(button => { button.disabled = true; }); };
  margin.onchange = load;
  for (const button of buttons) button.onclick = () => {
    const ids = [...areas.querySelectorAll('input:checked:not(:disabled)')].map(input => input.value);
    downloadFromURL(`${API}?${new URLSearchParams({margin: margin.value, regions: ids.join(','), format: button.dataset.format})}`);
  };
  wireCancelButtons(content, modals.dismiss);
  const importer = wireTerrainImport(root.querySelector('form[data-path=import]'));
  const tabs = wireTabbedModal(root, {initialTab: 'export', onSwitch: tab => {
    if (tab === 'import') importer.open();
  }});
  modals.show(content);
  tabs.lockHeight();
  load();
}
