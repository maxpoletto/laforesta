import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { Element, installDOM } from '../../../../../test/js-dom.mjs';
import { TableWrapper } from './table.js';
import { TABLE_LABELS } from './strings.js';

installDOM();
const require = createRequire(import.meta.url);
globalThis.window = { SortableTable: require('../../vendor/sortable-table/sortable-table.js') };

// Tree workspaces select records before choosing an action, for readers too.
for (const canModify of [true, false]) {
  const host = new Element();
  const changes = [], edits = [], deletes = [];
  const data = {columns:['row_id', 'version', 'Number'],
    rows:Array.from({length:25}, (_, i) => [i + 1, 1, i + 1])};
  const treeTable = new TableWrapper({container:host, digest:data, canModify,
    selectable:true, rowsPerPage:20, labels:TABLE_LABELS,
    columnDefs:{version:{hidden:true}, Number:{type:'number'}},
    sort:{column:'Number', ascending:true},
    onSelectionChange:rows => changes.push(rows.map(row => row[0])),
    actions:canModify ? {onEdit:id => { edits.push(id); },
      onEditSelected:async rows => { edits.push(rows.map(row => row[0])); return false; },
      onDeleteSelected:async rows => { deletes.push(rows.map(row => row[0])); return false; }} : {},
  });
  const rowChecks = () => host.querySelectorAll('.table-delete-checkbox');
  const selected = () => treeTable.getSelectedRows().map(row => row[0]);
  assert.equal(rowChecks().length, 20, 'Tree checkboxes are always present');
  assert.equal(host.querySelectorAll('.action-edit,.action-delete').length, 0);
  assert.equal(host.querySelector('.table-selection-count').hidden, true);
  await host.querySelectorAll('.sortable-table-row')[0].dispatch();
  treeTable.toggleSelection(25); // Map clicks can select an off-page record.
  assert.deepEqual(selected(), [1,25]);
  assert.deepEqual(changes.at(-1), [1,25]);
  assert.equal(treeTable._table.currentPage, 1, 'Map selection does not change pages');
  assert.equal(treeTable.getFilteredRows().length, 25);
  assert.equal(host.querySelector('.table-selected-first').textContent, 'Raggruppa');
  assert.equal(host.querySelector('.table-selected-first').title, 'Mostra prima gli elementi selezionati');
  assert.equal(host.querySelector('.table-selection-clear').textContent, 'Annulla');
  await host.querySelector('.table-selected-first').dispatch();
  assert.deepEqual(treeTable.getFilteredRows().slice(0,2).map(row => row[0]), [1,25]);
  assert.deepEqual(treeTable.getSort(), {column:'Number', ascending:true});
  document.activeElement = rowChecks()[1];
  treeTable.toggleSelection(25);
  assert.equal(host.querySelector('.table-select-all-checkbox').focused, true,
    'If reordering moves the focused checkbox off-page, keyboard focus returns to select-all');
  document.activeElement = null;
  treeTable.toggleSelection(25);
  if (canModify) {
    await host.querySelector('.table-selection-edit').dispatch();
    assert.deepEqual(edits, [[1,25]], 'Several checked rows use the bulk form');
    treeTable.toggleSelection(25);
    await host.querySelector('.table-selection-edit').dispatch();
    assert.deepEqual(edits, [[1,25],1], 'One checked row uses the existing single form');
    await host.querySelector('.table-selection-delete').dispatch();
    assert.deepEqual(deletes, [[1]], 'Deletion always uses the confirmation callback');
  } else {
    assert.equal(host.querySelector('.table-selection-edit'), null);
    assert.equal(host.querySelector('.table-selection-delete'), null);
  }
  treeTable.setSearchText('number:>20');
  assert.deepEqual(selected(), [], 'Any filter change clears selection');
  assert.deepEqual(changes.at(-1), [], 'Map highlights clear with table selection');
  assert.equal(host.querySelector('.table-delete-notice'), null,
    'Filter changes clear tree selection without an explanatory notice');
  assert.equal(host.querySelector('.table-delete-bar').hidden, true);
  treeTable.toggleSelection(1);
  assert.deepEqual(selected(), [], 'Map selection cannot check a filtered-out record');
  treeTable.toggleSelection(24);
  treeTable.setData({...data, rows:data.rows.map(row => row[0] === 24 ? [24,2,24] : row)});
  assert.deepEqual(selected(), [], 'A changed version invalidates the selection');
  assert.equal(rowChecks().length, 5, 'Selection controls survive a refresh');
  assert.equal(host.querySelector('.table-delete-notice'), null,
    'Changed records clear tree selection without an explanatory notice');
  treeTable.destroy();
}

const digest = { columns: ['row_id', 'Name', 'version'],
  rows: Array.from({ length: 32 }, (_, i) => [i + 1, `Tree ${i + 1}`, 1]) };
let edited = [], deleted = [], batches = [], outcome = false;
const container = new Element();
const wrapper = new TableWrapper({
  container, digest, canModify: true,
  columnDefs: { Name: { label: 'Name' }, version: { hidden: true } },
  labels: TABLE_LABELS,
  actions: { onEdit: id => edited.push(id), onDelete: id => deleted.push(id),
    onDeleteSelected: async rows => { batches.push(rows.map(row => row[0])); return outcome; } },
});
const rows = () => container.querySelectorAll('.sortable-table-row');
const toggle = () => container.querySelector('.table-delete-toggle');
const checkboxes = () => container.querySelectorAll('.table-delete-checkbox');
const selectAll = () => container.querySelector('.table-select-all-checkbox');
const submit = () => container.querySelector('.table-delete-selected');

assert.ok(toggle(), 'Header provides the selection control');
assert.equal(toggle().getAttribute('aria-label'), TABLE_LABELS.selectForDelete);
assert.equal(toggle().textContent, '');
assert.equal(checkboxes().length, 0, 'Normal mode has no selection boxes');
await rows()[0].dispatch();
assert.deepEqual(edited, [1], 'Normal row click still edits');
await toggle().dispatch();
assert.equal(toggle().textContent, '×');
assert.equal(checkboxes().length, 25);
assert.ok(selectAll(), 'Selection mode has a header select-all checkbox');
assert.equal(selectAll().checked, false);
assert.equal(selectAll().indeterminate, false);
assert.equal(container.querySelector('.table-delete-count'), null, 'The action button alone shows the count');
assert.equal(container.querySelectorAll('.action-edit').length, 0);
assert.equal(container.querySelectorAll('.action-delete').length, 0);
assert.equal(submit().disabled, true, 'An empty selection cannot be submitted');
await rows()[0].dispatch();
assert.equal(checkboxes()[0].checked, true, 'Row click selects instead of editing');
assert.equal(selectAll().indeterminate, true, 'A partial selection has a mixed header state');
assert.deepEqual(edited, [1]);
await checkboxes()[1].dispatch();
assert.equal(checkboxes()[1].checked, true, 'Checkbox click toggles exactly once');
assert.equal(submit().textContent, 'Elimina selezionati (2)');
wrapper.setSort({ column: 'Name', ascending: false });
await container.querySelector('[data-action="next"]').dispatch();
assert.equal(checkboxes().length, 7);
await rows()[0].dispatch();
await submit().dispatch();
assert.equal(batches.length, 1);
assert.equal(batches[0].length, 3, 'Selection spans pages and follows IDs through sorting');
assert.ok(batches[0].includes(1) && batches[0].includes(2));
assert.equal(wrapper.deleteSelectionActive, true, 'Rejected/canceled deletion retains selection');
wrapper.setSearchText('Tree 1');
assert.equal(submit().disabled, true, 'Filtering clears the complete selection');
assert.equal(selectAll().checked, false, 'Filter changes clear the header checkbox without an explanatory notice');
assert.equal(container.querySelector('.table-delete-notice'), null);
assert.equal(wrapper.deleteSelectionActive, true);
wrapper.setSearchText('');
await rows()[0].dispatch();
const updated = { ...digest, rows: digest.rows.map(row => [...row]) };
wrapper.setData(updated);
assert.equal(submit().disabled, false, 'Unchanged refresh preserves selection');
const selectedId = rows()[0] && wrapper.rowForElement(rows()[0])[0];
updated.rows.find(row => row[0] === selectedId)[2] += 1;
wrapper.setData(updated);
assert.equal(submit().disabled, true, 'Changed versions cannot silently remain selected');
await rows()[0].dispatch();
wrapper.setExternalFilter(row => row[0] > 5);
assert.equal(submit().disabled, true, 'External context filters also clear selection');
await toggle().dispatch();
assert.equal(wrapper.deleteSelectionActive, false, 'Header cancel exits mode');
assert.equal(checkboxes().length, 0);
assert.ok(container.querySelector('.action-edit'));
await toggle().dispatch();
await rows()[0].dispatch();
outcome = true;
await submit().dispatch();
assert.equal(wrapper.deleteSelectionActive, false, 'Successful deletion exits selection mode');
assert.deepEqual(deleted, [], 'The selection control never triggers a single-row delete');
wrapper.destroy();
assert.equal(container.children.length, 0);

const readOnly = new Element();
new TableWrapper({ container: readOnly, digest, canModify: false,
  actions: { onDeleteSelected() {}, onEditSelected() {} } });
assert.equal(readOnly.querySelector('.table-delete-toggle'), null);
assert.equal(readOnly.querySelector('.table-edit-toggle'), null);
const ordinary = new Element();
new TableWrapper({ container: ordinary, digest, canModify: true,
  actions: { onDelete() {} } });
assert.equal(ordinary.querySelector('.table-delete-toggle'), null, 'Batch deletion is opt-in');
// Pending confirmation/submission freezes the controls and cannot double-submit.
const pendingHost = new Element();
let completeDelete, pendingCalls = 0;
const pendingTable = new TableWrapper({
  container: pendingHost, digest, canModify: true,
  actions: { onDelete() {}, onEdit() {}, onDeleteSelected: () => {
    pendingCalls++;
    return new Promise(resolve => { completeDelete = resolve; });
  } },
});
const pendingToggle = () => pendingHost.querySelector('.table-delete-toggle');
const pendingSubmit = () => pendingHost.querySelector('.table-delete-selected');
const pendingRows = () => pendingHost.querySelectorAll('.sortable-table-row');
await pendingToggle().dispatch();
pendingTable.setExternalFilter(() => true, 'all');
await pendingRows()[0].dispatch();
pendingTable.setExternalFilter(() => true, 'all');
assert.equal(pendingSubmit().disabled, false, 'Reapplying the same filter configuration preserves selection');
const submitted = pendingSubmit().dispatch();
assert.equal(pendingSubmit().disabled, true);
assert.equal(pendingToggle().disabled, true);
assert.ok(pendingHost.querySelectorAll('input[type="checkbox"]').every(input => input.disabled));
await pendingSubmit().dispatch();
await pendingRows()[1].dispatch();
await pendingHost.querySelector('.table-select-all-checkbox').dispatch();
await pendingToggle().dispatch();
assert.equal(pendingCalls, 1);
completeDelete(false);
await submitted;
assert.equal(pendingSubmit().disabled, false);
assert.equal(pendingHost.querySelectorAll('.table-delete-checkbox').filter(input => input.checked).length, 1);
pendingTable.setExternalFilter(() => true, 'other');
assert.equal(pendingSubmit().disabled, true, 'An actual filter configuration change clears selection');
await pendingRows()[0].dispatch();
const searchInput = new Element('input');
pendingTable.wireSearchInput(searchInput);
searchInput.value = 'Tree';
await searchInput.dispatch('input');
assert.equal(pendingSubmit().disabled, true, 'Typing clears selection before the search debounce fires');
await pendingRows()[0].dispatch();
pendingTable.setData({ columns: ['row_id', 'version', 'Name'],
  rows: digest.rows.map(row => [row[0], row[2], row[1]]) });
assert.equal(pendingSubmit().disabled, true, 'A schema change cannot reinterpret selected row snapshots');
await pendingRows()[0].dispatch();
const outstanding = pendingSubmit().dispatch();
pendingTable.destroy();
completeDelete(true);
await outstanding;
assert.equal(pendingHost.children.length, 0, 'A late response never rebuilds a destroyed table');

const protectedHost = new Element();
const protectedTable = new TableWrapper({
  container: protectedHost, digest: { ...digest, rows: digest.rows.slice(0, 2) }, canModify: true,
  actions: { onDelete() {}, onDeleteSelected() {}, deleteVisible: row => row[0] !== 2 },
});
await protectedHost.querySelector('.table-delete-toggle').dispatch();
assert.equal(protectedHost.querySelectorAll('.table-delete-checkbox').length, 1);
await protectedHost.querySelectorAll('.sortable-table-row')[1].dispatch();
assert.equal(protectedHost.querySelector('.table-delete-selected').disabled, true,
  'Rows excluded from deletion cannot be selected through row clicks');
protectedTable.destroy();
// External search/export controls still use the table's existing action row.
const externalHost = new Element();
const externalTable = new TableWrapper({
  container: externalHost, digest, inlineToolbar: false, canModify: true,
  actions: { onDelete() {}, onAdd() {}, onDeleteSelected: async () => false },
});
const selectionControls = externalHost.querySelector('.table-delete-bar');
assert.ok(selectionControls.closest('.sortable-table-controls'),
  'External filters do not create a separate selection row above the table');
assert.ok(externalHost.querySelector('.sortable-table-controls-start'),
  'A balanced empty start slot keeps pagination centered');
assert.equal(externalHost.querySelector('.table-search'), null,
  'External search is not duplicated inside the table');
assert.equal(externalHost.querySelector('.btn-export'), null,
  'External export is not duplicated inside the table');
externalTable.destroy();
console.log('Table selection integration tests passed');

const editHost = new Element();
let editedBatch = null;
const editTable = new TableWrapper({
  container: editHost, digest, canModify: true, labels: TABLE_LABELS,
  actions: {onEdit() {}, onDelete() {}, onDeleteSelected: async () => true,
    onEditSelected: async rows => { editedBatch = rows; return true; }},
});
const editToggle = editHost.querySelector('.table-edit-toggle');
assert.ok(editToggle, 'Bulk editing has its own pencil in the action header');
await editToggle.dispatch();
assert.equal(editHost.querySelectorAll('.table-delete-checkbox').length, 25);
await editHost.querySelectorAll('.sortable-table-row')[0].dispatch();
await editHost.querySelector('[data-action="next"]').dispatch();
await editHost.querySelectorAll('.sortable-table-row')[0].dispatch();
const editSubmit = editHost.querySelector('.table-delete-selected');
assert.ok(editSubmit.classList.contains('btn-save'), 'The selected edit action is affirmative');
assert.equal(editSubmit.textContent, 'Modifica selezionati (2)');
await editSubmit.dispatch();
assert.deepEqual(editedBatch.map(row => row[0]), [1, 26]);
assert.equal(editTable.deleteSelectionActive, false);
await editHost.querySelector('.table-delete-toggle').dispatch();
assert.ok(editHost.querySelector('.table-delete-selected').classList.contains('btn-delete'));
editTable.destroy();

// All/range selection uses the complete sorted, filtered dataset, not just a page.
const numbered = { columns: ['row_id', 'Number', 'version'],
  rows: Array.from({ length: 60 }, (_, i) => [i + 1, i + 1, 1]) };
function selectionTable(kind = 'delete') {
  const host = new Element();
  let batch = [];
  const wrapper = new TableWrapper({ container: host, digest: numbered, canModify: true,
    rowsPerPage: 20, columnDefs: { Number: { type: 'number' }, version: { hidden: true } },
    sort: { column: 'Number', ascending: true }, labels: TABLE_LABELS,
    actions: { [kind === 'edit' ? 'onEditSelected' : 'onDeleteSelected']: async rows => {
      batch = rows; return false;
    }, [kind === 'edit' ? 'editVisible' : 'deleteVisible']: row => row[0] !== 4 },
  });
  return { host, wrapper,
    enter: () => host.querySelector(`.table-${kind}-toggle`).dispatch(),
    all: () => host.querySelector('.table-select-all-checkbox'),
    cancel: () => host.querySelector('.table-selection-cancel'),
    row: id => host.querySelectorAll('.sortable-table-row').find(el => wrapper.rowForElement(el)[0] === id),
    page: page => wrapper._restorePage(page),
    async selected() {
      await host.querySelector('.table-delete-selected').dispatch();
      return batch.map(row => row[0]).sort((a, b) => a - b);
    },
  };
}
for (const kind of ['edit', 'delete']) {
  const t = selectionTable(kind);
  await t.enter();
  await t.all().dispatch();
  assert.equal(t.all().checked, true);
  assert.equal(t.all().indeterminate, false);
  assert.equal(t.all().getAttribute('aria-label'), TABLE_LABELS.deselectAll);
  assert.deepEqual(await t.selected(), numbered.rows.map(row => row[0]).filter(id => id !== 4),
    `${kind}: select-all spans every page and skips ineligible rows`);
  t.page(3);
  assert.ok(t.host.querySelectorAll('.table-delete-checkbox').every(input => input.checked));
  await t.row(60).dispatch();
  assert.equal(t.all().checked, false);
  assert.equal(t.all().indeterminate, true);
  await t.all().dispatch();
  assert.equal(t.all().checked, true, 'Clicking a mixed checkbox selects all');
  await t.all().dispatch();
  assert.equal(t.wrapper.deleteSelectionActive, true, 'Deselect-all keeps selection mode open');
  assert.equal(t.all().checked, false);
  assert.equal(t.all().indeterminate, false);

  t.wrapper.setExternalFilter(row => row[0] <= 12);
  t.wrapper.setSearchText('1');
  await t.all().dispatch();
  assert.deepEqual(await t.selected(), [1, 10, 11, 12], 'All respects search and external filters');
  t.wrapper.setSearchText('no matching rows');
  assert.equal(t.all().disabled, true, 'No eligible rows disables select-all');
  assert.equal(t.cancel().disabled, false, 'An empty selection can still be canceled');
  await t.cancel().dispatch();
  assert.equal(t.all(), null);
  t.wrapper.destroy();
}

const range = selectionTable();
await range.enter();
await range.row(2).dispatch();
await range.row(6).dispatch('click', { shiftKey: true });
assert.deepEqual(await range.selected(), [2, 3, 5, 6], 'Ranges include both ends and skip protected rows');
range.page(3);
await range.row(43).dispatch('click', { shiftKey: true });
assert.deepEqual(await range.selected(), Array.from({ length: 42 }, (_, i) => i + 2).filter(id => id !== 4),
  'A range includes intermediate pages');
await range.row(41).dispatch('click', { shiftKey: true });
assert.deepEqual(await range.selected(), Array.from({ length: 39 }, (_, i) => i + 2).filter(id => id !== 4),
  'Shift-clicking a selected row deselects the inclusive reverse range');
range.wrapper.setSort({ column: 'Number', ascending: false });
range.page(1);
await range.row(60).dispatch('click', { shiftKey: true });
assert.equal((await range.selected()).length, 39, 'Changing sort resets the range anchor');
await range.row(55).dispatch('click', { shiftKey: true });
assert.deepEqual((await range.selected()).slice(-6), [55, 56, 57, 58, 59, 60],
  'Ranges follow the displayed descending numeric order, preserving outside selection');
await range.all().dispatch();
await range.all().dispatch();
await range.row(51).dispatch('click', { shiftKey: true });
assert.deepEqual(await range.selected(), [51], 'Select-all/none resets the range anchor');
await range.cancel().dispatch();
await range.enter();
await range.row(60).dispatch('click', { shiftKey: true });
assert.deepEqual(await range.selected(), [60], 'Cancel resets the range anchor');
range.wrapper.setExternalFilter(row => row[0] >= 50);
await range.row(51).dispatch('click', { shiftKey: true });
assert.deepEqual(await range.selected(), [51], 'Changing filters resets the range anchor');
range.wrapper.destroy();

const refreshed = selectionTable();
await refreshed.enter();
await refreshed.all().dispatch();
const added = { ...numbered, rows: [...numbered.rows, [61, 61, 1]] };
refreshed.wrapper.setData(added);
assert.equal(refreshed.all().indeterminate, true, 'New rows are not silently included in an existing all-selection');
assert.equal((await refreshed.selected()).length, 59);
await refreshed.all().dispatch();
refreshed.wrapper.setData(numbered);
assert.equal(refreshed.host.querySelector('.table-delete-selected').disabled, true,
  'Removal of a selected row clears the entire selection');
refreshed.wrapper.setExternalFilter(row => row[1] <= 10);
await refreshed.all().dispatch();
refreshed.wrapper.setData({ ...numbered, rows: numbered.rows.map(row => row[0] === 1 ? [1, 100, 1] : row) });
assert.equal(refreshed.host.querySelector('.table-delete-selected').disabled, true,
  'Refreshes that move selected rows outside the filter clear selection, even with unchanged versions');
refreshed.wrapper.destroy();
console.log('Table select-all and range integration tests passed');
