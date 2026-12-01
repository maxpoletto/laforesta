import { wireCancelButtons, wireTabbedModal } from '../../base/js/ui-widgets.js';
import { cloneTemplate } from '../../base/js/templates.js';
import * as modals from '../../base/js/modals.js';
import * as S from '../../base/js/strings.js';

function showImportResult(entries, error) {
  const content = cloneTemplate('tmpl-cartography-import-result');
  const close = content.querySelector('[data-action="cancel"]');
  content.querySelector('[data-field="summary"]').textContent =
    S.CARTOGRAPHY_IMPORT_FILE_PROGRESS(entries.filter(entry => entry.drawingId).length, entries.length);
  const files = content.querySelector('[data-field="files"]');
  for (const entry of entries) {
    const row = cloneTemplate('tmpl-cartography-import-file-result');
    row.querySelector('[data-field="name"]').textContent = entry.blob.name;
    const status = row.querySelector('[data-field="status"]');
    status.textContent = entry.drawingId
      ? (entry.warnings?.length ? S.CARTOGRAPHY_IMPORT_FILE_WARNED : S.CARTOGRAPHY_IMPORT_FILE_OK)
      : (entry.error || S.CARTOGRAPHY_IMPORT_FILE_NOT_ATTEMPTED);
    status.classList.toggle('form-error', !entry.drawingId);
    const warnings = row.querySelector('[data-field="warnings"]');
    warnings.hidden = !entry.warnings?.length;
    for (const message of entry.warnings || []) {
      const item = document.createElement('li');
      item.textContent = message;
      warnings.appendChild(item);
    }
    files.appendChild(row);
  }
  const failure = content.querySelector('[data-field="error"]');
  failure.textContent = error || '';
  failure.hidden = !error;
  wireCancelButtons(content, modals.dismiss);
  modals.show(content);
  close.focus({preventScroll: true});
}

function wireFileImport(form, current, saveFiles) {
  const {file, name, epsg} = form.elements;
  const nameRow = form.querySelector('[data-role=file-name]');
  const crs = form.querySelector('[data-role=dxf-crs]');
  const submit = form.querySelector('[type=submit]');
  const status = form.querySelector('[role=status]');
  let entries = [];
  function sync(busy = false) {
    nameRow.hidden = entries.length !== 1;
    crs.hidden = !entries.some(entry => entry.format === 'dxf');
    file.disabled = busy;
    name.required = !nameRow.hidden;
    name.disabled = busy || nameRow.hidden;
    epsg.required = !crs.hidden;
    epsg.disabled = busy || crs.hidden;
    submit.disabled = busy || !entries.length;
  }
  file.onchange = () => {
    entries = [...file.files].map(blob => {
      const extension = blob.name.split('.').at(-1).toLowerCase();
      return {blob, format: extension === 'json' ? 'geojson' : extension, nonce: crypto.randomUUID()};
    });
    name.value = entries.length === 1 ? entries[0].blob.name.slice(0, name.maxLength) : '';
    status.textContent = '';
    sync();
  };
  form.onsubmit = async event => {
    event.preventDefault();
    if (submit.disabled || !current()) return;
    for (const entry of entries) {
      entry.name = entries.length === 1 ? name.value : entry.blob.name;
      entry.epsg = entry.format === 'dxf' ? epsg.value : '';
    }
    const report = () => {
      if (current()) status.textContent = S.CARTOGRAPHY_IMPORT_FILE_PROGRESS(
        entries.filter(entry => entry.drawingId).length, entries.length);
    };
    sync(true);
    report();
    let error;
    try {
      await saveFiles(entries, current, report);
    } catch {
      error = entries.every(entry => entry.drawingId) ? S.CSV_IMPORT_REFRESH_FAILED : S.ERROR_NETWORK;
    }
    if (current()) showImportResult(entries, error);
  };
}

function wireSurveyImport(form, current, save, load) {
  const select = form.elements.survey_id;
  const status = form.querySelector('[role=status]');
  const submit = form.querySelector('[type=submit]');
  let loading = false, loaded = false;
  form.onsubmit = async event => {
    event.preventDefault();
    if (submit.disabled || !select.value || !current()) return;
    submit.disabled = true;
    try {
      await save('import-survey', {survey_id: Number(select.value)}, form);
    } finally {
      submit.disabled = false;
    }
  };
  return async () => {
    if (loading || loaded) return;
    loading = true;
    status.textContent = S.LOADING;
    try {
      const rows = await load();
      if (!current()) return;
      select.replaceChildren(...rows.map(row => new Option(S.CARTOGRAPHY_IMPORT_SURVEY_OPTION(row), row.id)));
      submit.disabled = !rows.length;
      status.textContent = rows.length ? '' : S.CARTOGRAPHY_IMPORT_NO_SURVEYS;
      loaded = true;
    } catch {
      if (current()) status.textContent = S.ERROR_NETWORK;
    } finally {
      loading = false;
    }
  };
}

export function wireDrawingImportTabs(modal, {current, save, saveFiles, loadSurveys}) {
  wireFileImport(modal.querySelector('form[data-path=file]'), current, saveFiles);
  const showSurveys = wireSurveyImport(modal.querySelector('form[data-path=survey]'), current, save, loadSurveys);
  wireTabbedModal(modal, {initialTab: 'ipso', onSwitch: tab => {
    for (const button of modal.querySelectorAll('.modal-tab')) {
      button.setAttribute('aria-pressed', String(button.dataset.path === tab));
    }
    if (tab === 'survey') showSurveys();
  }});
}
