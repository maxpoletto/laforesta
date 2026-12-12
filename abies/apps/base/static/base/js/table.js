/**
 * Table wrapper: search, CSV export, and action icons around SortableTable.
 *
 * Consumes digest format: { columns: string[], rows: any[][] }.
 * row_id is always the first column (hidden).
 *
 * Locale-agnostic: all user-facing strings and CSV formatting defaults to
 * English.  Callers inject a `labels` and/or `csvFormat` option to localize.
 */

import { ROW_ID, VERSION } from './constants.js';
import { csvEscape } from './csv-export.js';
import { compareNaturalLabels } from './natural-sort.js';

const DEBOUNCE_MS = 500;
const ROW_ID_COL = 0;
const DEFAULT_ROWS_PER_PAGE = 25;
const DEFAULT_COL_WIDTH = '100';  // px fallback for columns without explicit width
const ACTION_COLUMN_SINGLE_WIDTH_PX = 44;
const ACTION_COLUMN_ICON_SLOT_WIDTH_PX = 36;
const ACTION_COLUMN_HORIZONTAL_PADDING_PX = 16;
const ROW_CLICK_IGNORE_SELECTOR = [
  '.action-icon',
  'a',
  'button',
  'input',
  'label',
  'select',
  'textarea',
  '[contenteditable="true"]',
  '[role="button"]',
].join(',');

function sameColumns(a = [], b = []) {
  if (a.length !== b.length) return false;
  return a.every((value, index) => value === b[index]);
}

/** Find the cell for a digest column in a TableWrapper row. */
export function tableCellForColumn(row, column) {
  return [...(row?.children || [])]
    .find(cell => cell.dataset.column === column) || null;
}

/** English defaults for all user-facing strings. */
const DEFAULT_LABELS = {
  search: 'Filter',
  searchPlaceholder: 'Search...',
  exportCSV: 'Export',
  add: 'Add',
  empty: 'No results.',
  actionEdit: 'Edit',
  actionEditIcon: '',
  actionDelete: 'Delete',
  selectForDelete: 'Select items to delete',
  selectForEdit: 'Select items to edit',
  cancelSelection: 'Cancel selection',
  clearSelection: 'Cancel',
  selectAll: 'Select all filtered rows, across all pages',
  deselectAll: 'Deselect all rows',
  selectRow: 'Select row {id}',
  selectedCount: '{count} selected',
  deleteSelected: 'Delete selected ({count})',
  editSelected: 'Edit selected ({count})',
  selectedFirst: 'Group',
  selectedFirstTitle: 'Show selected rows first',
  boolYes: 'Yes',
  boolNo: 'No',
  // Pagination template forwarded to SortableTable, which fills the
  // {current}/{total} placeholders with the page-number controls.
  pageInfo: 'Page {current} of {total}',
};

/**
 * CSV output format.  Defaults produce a locale-neutral CSV:
 *   - comma separator, period decimal
 *   - ISO-8601 dates (YYYY-MM-DD)
 * `dateFormat` is a template whose YYYY/MM/DD tokens are substituted from
 * incoming ISO date strings.
 */
const DEFAULT_CSV_FORMAT = {
  separator: ',',
  decimal: '.',
  dateFormat: 'YYYY-MM-DD',
};

/**
 * Wraps SortableTable with:
 *   - Built-in toolbar (search + CSV export + optional actions), or external wiring for
 *     page-level filter bars via wireSearchInput() / exportCSV()
 *   - Edit/delete action icons per row (writers/admins)
 *   - Add button in the toolbar next to CSV export (writers/admins)
 */
export class TableWrapper {
  /**
   * @param {object} opts
   * @param {HTMLElement} opts.container — element to render into
   * @param {{columns: string[], rows: any[][]}} [opts.digest]
   * @param {Object<string, {label: string, type?: string, formatter?: Function,
   *         width?: string, className?: string, cellClassName?: string,
   *         searchMatch?: 'exact'}>} opts.columnDefs
   *   Column metadata keyed by digest column name.
   * @param {boolean} [opts.canModify]
   * @param {{onEdit?: function(number), onDelete?: function(number),
   *         onDeleteSelected?: function(Array<Array>): Promise<boolean>,
   *         onEditSelected?: function(Array<Array>): Promise<boolean>,
   *         onAdd?: function, extra?: Array<{key: string, title: string,
   *         icon: string, onClick: function(number, Array), visible?: function(Array): boolean}>,
   *         editVisible?: function(Array): boolean,
   *         deleteVisible?: function(Array): boolean}} [opts.actions]
   * @param {{column: string, ascending: boolean}} [opts.sort]
   * @param {string} [opts.searchText]
   * @param {number} [opts.rowsPerPage=25] — positive page size for this table.
   * @param {boolean} [opts.showPagination=true] — render pagination controls.
   * @param {string} [opts.csvFilename]
   * @param {boolean} [opts.inlineToolbar=true] — when false, the built-in
   *   toolbar is omitted.  The caller is responsible for providing controls
   *   and wiring them via wireSearchInput() and exportCSV().
   * @param {{search?: boolean, export?: null|function|{label?: string,
   *         className?: string, onClick?: function}, actions?: Array<{label: string,
   *         className?: string, onClick: function, visible?: boolean|function}>}}
   *   [opts.toolbar] — optional built-in toolbar customization.  `export:
   *   undefined` keeps the default CSV export button; `export: null` suppresses
   *   it; a function/object installs a custom export-like action.
   * @param {Partial<typeof DEFAULT_LABELS>} [opts.labels] — overrides for the
   *   English defaults (see DEFAULT_LABELS).  Any keys omitted fall back to
   *   the English defaults.
   * @param {Partial<typeof DEFAULT_CSV_FORMAT>} [opts.csvFormat] — overrides
   *   for the default CSV format (see DEFAULT_CSV_FORMAT).
   * @param {function(string, boolean): void} [opts.onSort]
   * @param {function(string): void} [opts.onSearch]
   * @param {boolean} [opts.selectable=false] — persistent row selection, including readers.
   * @param {function(Array<Array>): void} [opts.onSelectionChange]
   * @param {function(HTMLElement, any[][], string[]): void} [opts.renderSummaryRow]
   *   Renders a footer row from all rows retained by the table filters.
   */
  constructor(opts) {
    this.container = opts.container;
    this.columnDefs = opts.columnDefs || {};
    this.canModify = opts.canModify || false;
    this.rowsPerPage = opts.rowsPerPage ?? DEFAULT_ROWS_PER_PAGE;
    this.showPagination = opts.showPagination !== false;
    this.actions = opts.actions || {};
    this.csvFilename = opts.csvFilename || 'export.csv';
    this.inlineToolbar = opts.inlineToolbar !== false;
    this.toolbar = opts.toolbar || {};
    this.labels = { ...DEFAULT_LABELS, ...(opts.labels || {}) };
    this.csvFormat = { ...DEFAULT_CSV_FORMAT, ...(opts.csvFormat || {}) };
    this.onSort = opts.onSort || null;
    this.onSearch = opts.onSearch || null;
    this.selectable = opts.selectable === true;
    this.onSelectionChange = opts.onSelectionChange || null;
    this._selectedFirst = false;
    this.renderSummaryRow = opts.renderSummaryRow || null;
    this._searchText = opts.searchText || '';
    this._externalFilter = null;
    this._externalFilterKey = undefined;
    this._debounceTimer = null;
    this._searchInputEl = null;
    this._toolbarStartEl = null;
    this._toolbarEndEl = null;
    this._stColumns = [];
    this._digestColumns = [];
    this._table = null;
    this._el = null;
    this._tableEl = null;
    this._summaryEl = null;
    this._selectedRowId = null;
    this._deleteMode = this.selectable;
    this._selectionAction = 'delete';
    this._deleteBusy = false;
    this._deleteSelection = new Map();
    this._selectionAnchorId = null;
    this._deleteBar = null;
    this._disposed = false;
    this._tableClickHandler = (e) => this._handleTableClick(e);
    this._tableClickWired = false;

    this._build(opts.digest, opts.sort);
  }

  // -- Public API ----------------------------------------------------------

  /** Replace digest data (e.g., after cache refresh). */
  setData(digest, columnDefs = null) {
    if (!this._table) return;
    this._reconcileDeleteSelection(digest);
    if (columnDefs) this.columnDefs = columnDefs;
    const previousPage = this._table.currentPage || 1;
    if (!sameColumns(digest.columns, this._digestColumns)) {
      this._selectionAnchorId = null;
      const previousSort = this.getSort();
      this._table.destroy();
      this._tableEl.replaceChildren();
      this._table = null;
      this._initTable(digest, previousSort);
      this._applyFilters();
      this._restorePage(previousPage);
      return;
    }
    this._table.setData(digest.rows);
    this._applyFilters();
    this._restorePage(previousPage);
  }

  /** Set an additional filter; an optional key identifies its full configuration. */
  setExternalFilter(fn, key = fn) {
    if (Object.is(key, this._externalFilterKey)) return;
    this._clearDeleteSelection();
    this._externalFilterKey = key;
    this._externalFilter = fn;
    this._applyFilters();
  }

  /** Current sort state. */
  getSort() {
    if (!this._table?.currentSort) return null;
    return {
      column: this._table.currentSort.column,
      ascending: this._table.currentSort.ascending,
    };
  }

  /** Programmatically set sort without firing the onSort callback. */
  setSort(sort) {
    if (!this._table || !sort?.column) return;
    const current = this.getSort();
    if (current?.column === sort.column && current.ascending === sort.ascending) return;
    const col = this._stColumns.find(c => c.key === sort.column);
    if (!col) return;
    this._selectionAnchorId = null;
    const onSort = this._table.onSort;
    this._table.onSort = null;
    this._table.sort(sort.column, col.type || 'string', sort.ascending);
    this._table.onSort = onSort;
    this._applySelectedRow();
    this._renderSummaryRow();
  }

  /** Current search text. */
  getSearchText() { return this._searchText; }

  /** Rows currently retained by search and any external page filter. */
  getFilteredRows() { return this._table ? [...this._table.data] : []; }

  /** Column defs (with formatters) for building the search haystack. */
  get searchColumns() { return this._stColumns; }

  /** Programmatically set search text (e.g., for reset). */
  setSearchText(text) {
    if (text !== this._searchText) this._clearDeleteSelection();
    this._searchText = text;
    if (this._searchInputEl) this._searchInputEl.value = text;
    this._applyFilters();
  }

  /** Data row backing a rendered SortableTable row element. */
  rowForElement(rowEl) {
    if (!this._table || !rowEl?.dataset) return null;
    const index = parseInt(rowEl.dataset.index, 10);
    return Number.isInteger(index) ? this._table.data[index] || null : null;
  }

  /** Highlight the rendered row with this row_id, if it is currently visible. */
  setSelectedRow(rowId) {
    this._selectedRowId = rowId == null ? null : rowId;
    this._applySelectedRow();
  }

  /** Whether row clicks currently select records for a batch action. */
  get deleteSelectionActive() { return this._deleteMode; }

  /** Selected row snapshots, independent of pagination and display ordering. */
  getSelectedRows() { return [...this._deleteSelection.values()]; }

  /** Map and row clicks use the same selection and eligibility rules. */
  toggleSelection(rowId) {
    if (!this.selectable || this._deleteBusy) return;
    const row = this._selectableRows().find(row => row[ROW_ID_COL] === rowId);
    if (!row) return;
    this._selectRow(row, !this._deleteSelection.has(rowId));
    this._selectionAnchorId = rowId;
    this._selectionChanged();
  }

  /** Tear down DOM and timers. */
  destroy() {
    this._disposed = true;
    this._deleteMode = false;
    this._deleteSelection.clear();
    this._selectionAnchorId = null;
    if (this._debounceTimer) clearTimeout(this._debounceTimer);
    if (this._table) this._table.destroy();
    if (this._tableClickWired) {
      this._tableEl?.removeEventListener('click', this._tableClickHandler);
      this._tableClickWired = false;
    }
    this._el?.remove();
    this._table = null;
    this._summaryEl = null;
  }

  // -- Build ---------------------------------------------------------------

  _build(digest, sort) {
    this._el = document.createElement('div');
    this._el.className = 'table-page';

    if (this.inlineToolbar) this._buildToolbar();
    if (this.selectable || this.canModify && (this.actions.onDeleteSelected || this.actions.onEditSelected)) this._buildDeleteControls();

    this._tableEl = document.createElement('div');
    this._tableEl.className = 'table-scroll';
    if (this.canModify && this.actions.onEdit) {
      this._tableEl.classList.add('table-scroll-editable-rows');
    }
    this._el.appendChild(this._tableEl);

    this.container.appendChild(this._el);
    if (digest) this._initTable(digest, sort);
  }

  _buildToolbar() {
    if (this.toolbar.search !== false) {
      const searchGroup = document.createElement('div');
      searchGroup.className = 'table-toolbar-search';

      const label = document.createElement('label');
      label.className = 'table-search-label';
      label.textContent = this.labels.search;
      searchGroup.appendChild(label);

      const search = document.createElement('input');
      search.type = 'text';
      search.className = 'table-search';
      search.placeholder = this.labels.searchPlaceholder;
      this.wireSearchInput(search);
      label.htmlFor = search.id = 'table-search-' + (++TableWrapper._idSeq);
      searchGroup.appendChild(search);

      this._toolbarStartEl = searchGroup;
    }

    const actions = document.createElement('div');
    actions.className = 'table-toolbar-actions';
    const exportButton = this._buildExportButton();
    if (exportButton) actions.appendChild(exportButton);
    for (const action of toolbarActions(this.toolbar)) {
      if (!toolbarActionVisible(action)) continue;
      actions.appendChild(this._buildToolbarActionButton(action));
    }
    if (this.canModify && this.actions.onAdd) {
      actions.appendChild(this._buildAddButton());
    }
    if (actions.children.length) this._toolbarEndEl = actions;
  }

  _buildExportButton() {
    if (this.toolbar.export === null) return null;
    const config = this.toolbar.export;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = typeof config === 'object' && config.className
      ? config.className
      : 'btn btn-export';
    btn.textContent = typeof config === 'object' && config.label
      ? config.label
      : this.labels.exportCSV;
    const handler = typeof config === 'function' ? config : config?.onClick;
    btn.addEventListener('click', () => {
      if (handler) handler();
      else this.exportCSV();
    });
    return btn;
  }

  _buildAddButton() {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'btn btn-create btn-add';
    btn.textContent = '+ ' + this.labels.add;
    btn.addEventListener('click', () => this.actions.onAdd());
    return btn;
  }

  _buildToolbarActionButton(action) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = action.className || 'btn';
    btn.textContent = action.label;
    btn.addEventListener('click', () => action.onClick?.());
    return btn;
  }

  /**
   * Attach debounced search handling to an external input element.
   * Use this when the search box lives outside the table's own toolbar
   * (e.g., a page-level filter bar).  The input's value is initialized
   * from the current search text, and setSearchText() will keep it in sync.
   */
  wireSearchInput(inputEl) {
    this._searchInputEl = inputEl;
    inputEl.value = this._searchText;
    inputEl.addEventListener('input', () => {
      this._clearDeleteSelection();
      clearTimeout(this._debounceTimer);
      this._debounceTimer = setTimeout(() => {
        this._searchText = inputEl.value;
        this._applyFilters();
        this.onSearch?.(this._searchText);
      }, DEBOUNCE_MS);
    });
  }

  _initTable(digest, sort) {
    this._digestColumns = [...(digest.columns || [])];
    this._stColumns = buildSTColumns(digest.columns, this.columnDefs, this.actions, this.labels,
      (cell, row) => this._renderActions(cell, row), this.selectable);
    const initialSort = sort && this._stColumns.some(c => c.key === sort.column)
      ? sort
      : undefined;

    const tableOptions = {
      container: this._tableEl,
      data: digest.rows,
      columns: this._stColumns,
      rowsPerPage: this.rowsPerPage,
      showPagination: this.showPagination,
      sort: initialSort,
      emptyMessage: this.labels.empty,
      pageInfo: this.labels.pageInfo,
      onSort: (col, asc) => {
        this._selectionAnchorId = null;
        this._applySelectedRow();
        this._renderSummaryRow();
        this.onSort?.(col, asc);
      },
      onPageChange: () => this._applySelectedRow(),
    };
    if (this._toolbarStartEl || this._toolbarEndEl) {
      // The shared toolbar centers pagination between two equal-width slots.
      tableOptions.controlsStart = this._toolbarStartEl ?? document.createElement('div');
      tableOptions.controlsEnd = this._toolbarEndEl ?? document.createElement('div');
    }

    const SortableTable = withNaturalSort(window.SortableTable,
      () => this._selectedFirst ? this._deleteSelection : null);
    this._table = new SortableTable(tableOptions);
    this._buildSummaryRow();
    this._buildDeleteHeader();

    // Set min-width so columns keep their specified widths and the wrapper
    // scrolls horizontally when the total exceeds the viewport.
    const totalWidth = this._stColumns.reduce((sum, col) => {
      if (col.hidden) return sum;
      return sum + parseInt(col.width || DEFAULT_COL_WIDTH, 10);
    }, 0);
    this._tableEl.style.setProperty('--st-table-min-width', totalWidth + 'px');

    // Row-action delegation on the stable container element, avoiding
    // SortableTable's onRowClick which stacks listeners on re-render.
    if ((this.selectable || this.canModify && hasRowActions(this.actions)) && !this._tableClickWired) {
      this._tableEl.addEventListener('click', this._tableClickHandler);
      this._tableClickWired = true;
    }

    if (this._searchText) this._applyFilters();
    else {
      this._applySelectedRow();
      this._renderSummaryRow();
    }
  }

  _handleTableClick(e) {
    const icon = e.target.closest('.action-icon');
    const rowTarget = icon || e.target;
    const tr = rowTarget.closest('.sortable-table-row');
    if (!tr) return;
    const rowData = this.rowForElement(tr);
    if (!rowData) return;
    const rowId = rowData[ROW_ID_COL];

    if (this._deleteMode) {
      if (this.selectable && e.target.closest(ROW_CLICK_IGNORE_SELECTOR)
          && !e.target.closest('.table-delete-checkbox')) return;
      // Stop page-level cell navigation as well as row editing while selecting.
      e.stopPropagation();
      if (e.target.closest('a')) e.preventDefault();
      if (!this._deleteBusy && this._selectionVisible(rowData)) {
        const selecting = !this._deleteSelection.has(rowId);
        const eligible = this._selectableRows();
        const anchor = e.shiftKey ? eligible.findIndex(row => row[ROW_ID_COL] === this._selectionAnchorId) : -1;
        const end = eligible.findIndex(row => row[ROW_ID_COL] === rowId);
        const range = anchor < 0 ? [rowData]
          : eligible.slice(Math.min(anchor, end), Math.max(anchor, end) + 1);
        for (const row of range) this._selectRow(row, selecting);
        this._selectionAnchorId = rowId;
        this._selectionChanged();
      }
      return;
    }

    if (icon) {
      if (icon.classList.contains('action-edit')) this.actions.onEdit?.(rowId, rowData);
      else if (icon.classList.contains('action-delete')) this.actions.onDelete?.(rowId, rowData);
      else if (icon.classList.contains('action-extra')) {
        const action = extraActions(this.actions)
          .find(a => a.key === icon.dataset.actionKey);
        action?.onClick?.(rowId, rowData);
      }
      return;
    }

    if (this.actions.onEdit && !e.target.closest(ROW_CLICK_IGNORE_SELECTOR)) {
      this.actions.onEdit(rowId, rowData);
    }
  }

  // -- Filtering -----------------------------------------------------------

  _applyFilters() {
    if (!this._table) return;
    const terms = searchTerms(this._searchText);

    if (!terms.length && !this._externalFilter) {
      this._table.clearFilter();
    } else {
      this._table.filter(row => {
        if (this._externalFilter && !this._externalFilter(row)) return false;
        return terms.length === 0 || matchesSearch(row, terms, this._stColumns);
      });
    }
    if (this._deleteSelection?.size) {
      const eligibleIds = new Set(this._selectableRows().map(row => row[ROW_ID_COL]));
      if ([...this._deleteSelection.keys()].some(id => !eligibleIds.has(id))) {
        this._clearDeleteSelection();
      }
    }
    this._applySelectedRow();
    this._renderSummaryRow();
  }

  _renderSummaryRow() {
    if (!this._summaryEl || !this.renderSummaryRow) return;
    this.renderSummaryRow(
      this._summaryEl, this.getFilteredRows(), [...this._digestColumns],
    );
  }

  _buildSummaryRow() {
    this._summaryEl = null;
    if (!this.renderSummaryRow) return;
    const table = this._tableEl.querySelector('.sortable-table');
    if (!table) return;

    const foot = document.createElement('tfoot');
    foot.className = 'table-summary';
    const row = document.createElement('tr');
    row.className = 'sortable-table-summary-row';
    for (const col of this._stColumns.filter(column => !column.hidden)) {
      const cell = document.createElement('td');
      cell.className = [
        'sortable-table-cell',
        (col.type === 'number' || col.type === 'date') ? 'numeric' : '',
        col.cellClassName || '',
      ].filter(Boolean).join(' ');
      cell.dataset.column = String(col.key ?? '');
      row.appendChild(cell);
    }
    foot.appendChild(row);
    table.appendChild(foot);
    this._summaryEl = row;
  }

  _applySelectedRow() {
    if (!this._tableEl || !this._table) return;
    for (const rowEl of this._tableEl.querySelectorAll('.sortable-table-row')) {
      const row = this.rowForElement(rowEl);
      const selected = this._selectedRowId != null && row?.[ROW_ID_COL] === this._selectedRowId;
      rowEl.classList.toggle('is-selected', selected);
      if (selected) rowEl.setAttribute('aria-selected', 'true');
      else rowEl.removeAttribute('aria-selected');
      const deleting = this._deleteMode && this._deleteSelection.has(row?.[ROW_ID_COL]);
      rowEl.classList.toggle('is-delete-selected', deleting);
      if (this.selectable) rowEl.setAttribute('aria-selected', String(deleting));
      const checkbox = rowEl.querySelector('.table-delete-checkbox');
      if (checkbox) {
        checkbox.checked = deleting;
        checkbox.disabled = this._deleteBusy;
      }
    }
    this._syncDeleteControls();
  }

  _restorePage(page) {
    if (!this._table || !Number.isFinite(page)) return;
    const totalPages = Math.max(1, this._table.totalPages || 1);
    const nextPage = Math.min(Math.max(1, page), totalPages);
    if (this._table.currentPage === nextPage) return;
    this._table.currentPage = nextPage;
    this._table.updateTable?.();
    this._applySelectedRow();
  }

  // -- Selected-row deletion -----------------------------------------------

  _buildDeleteControls() {
    const bar = document.createElement('div');
    bar.className = 'table-delete-bar';
    bar.hidden = true;
    if (this.selectable) {
      const count = document.createElement('span');
      count.className = 'table-selection-count';
      count.setAttribute('role', 'status');
      bar.appendChild(count);
      for (const [kind, label, intent, handler] of [
        ['first', this.labels.selectedFirst, '', () => {
          this._selectedFirst = !this._selectedFirst;
          this._table.currentPage = 1;
          this._refreshSelectionOrder();
          this._applySelectedRow();
        }],
        ['edit', this.labels.actionEdit, 'btn-save', () => this._deleteSelectedRows('edit')],
        ['delete', this.labels.actionDelete, 'btn-delete', () => this._deleteSelectedRows('delete')],
        ['clear', this.labels.clearSelection, '', () => this._clearDeleteSelection()],
      ]) {
        if (kind === 'edit' && !(this.canModify && (this.actions.onEdit || this.actions.onEditSelected))) continue;
        if (kind === 'delete' && !(this.canModify && this.actions.onDeleteSelected)) continue;
        const button = document.createElement('button');
        button.type = 'button';
        button.className = `btn ${intent} ${kind === 'first' ? 'table-selected-first' : `table-selection-${kind}`}`;
        button.textContent = label;
        if (kind === 'first') button.title = this.labels.selectedFirstTitle;
        if (kind === 'clear') button.title = this.labels.cancelSelection;
        button.addEventListener('click', handler);
        bar.appendChild(button);
      }
    } else {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'btn btn-delete table-delete-selected';
      button.addEventListener('click', () => this._deleteSelectedRows());
      bar.appendChild(button);
    }
    this._deleteBar = bar;
    if (!this._toolbarStartEl) {
      this._toolbarStartEl = document.createElement('div');
      this._toolbarStartEl.className = 'table-toolbar-spacer';
      this._toolbarStartEl.setAttribute('aria-hidden', 'true');
    }
    if (!this._toolbarEndEl) {
      this._toolbarEndEl = document.createElement('div');
      this._toolbarEndEl.className = 'table-toolbar-actions';
    }
    this._toolbarEndEl.classList.add('table-toolbar-selection-actions');
    this._toolbarEndEl.appendChild(bar);
  }

  _buildDeleteHeader() {
    if (!this._deleteBar) return;
    const header = [...this._tableEl.querySelectorAll('.sortable-table-header')]
      .find(cell => cell.dataset.column === '_actions');
    if (!header) return;
    header.replaceChildren();
    if (this._deleteMode) {
      const slot = document.createElement('span');
      slot.className = 'table-delete-choice';
      const checkbox = document.createElement('input');
      checkbox.type = 'checkbox';
      checkbox.className = 'table-select-all-checkbox';
      checkbox.addEventListener('click', event => {
        event.stopPropagation();
        if (this._deleteBusy) return;
        const rows = this._selectableRows();
        const selecting = !rows.every(row => this._deleteSelection.has(row[ROW_ID_COL]));
        for (const row of rows) this._selectRow(row, selecting);
        this._selectionAnchorId = null;
        this._selectionChanged();
      });
      slot.appendChild(checkbox);
      header.appendChild(slot);
      if (this.selectable) {
        this._syncDeleteControls();
        return;
      }
      const cancel = document.createElement('button');
      cancel.type = 'button';
      cancel.className = `action-icon table-selection-cancel table-${this._selectionAction}-toggle`;
      cancel.textContent = '\u00D7';
      cancel.title = this.labels.cancelSelection;
      cancel.setAttribute('aria-label', this.labels.cancelSelection);
      cancel.addEventListener('click', event => {
        event.stopPropagation();
        if (!this._deleteBusy) this._setSelectionMode(null);
      });
      header.appendChild(cancel);
      this._syncDeleteControls();
      return;
    }
    for (const kind of ['edit', 'delete']) {
      if (!(kind === 'edit' ? this.actions.onEditSelected : this.actions.onDeleteSelected)) continue;
      const button = document.createElement('button');
      button.type = 'button';
      button.className = `action-icon table-${kind}-toggle`;
      button.dataset.selectionAction = kind;
      button.addEventListener('click', event => {
        event.stopPropagation();
        if (this._deleteBusy) return;
        this._setSelectionMode(kind);
      });
      header.appendChild(button);
    }
    this._syncDeleteControls();
  }

  _setSelectionMode(kind) {
    this._deleteMode = kind !== null;
    if (kind !== null) this._selectionAction = kind;
    this._deleteSelection.clear();
    this._selectionAnchorId = null;
    this._buildDeleteHeader();
    this._table.updateTable();
    this._applySelectedRow();
    const checkbox = this._tableEl.querySelector('.table-select-all-checkbox');
    const focus = kind !== null
      ? checkbox.disabled ? this._tableEl.querySelector('.table-selection-cancel') : checkbox
      : this._tableEl.querySelector(`[data-selection-action="${this._selectionAction}"]`);
    focus?.focus({ preventScroll: true });
  }

  _selectableRows() {
    return this.getFilteredRows().filter(row => this._selectionVisible(row));
  }

  _selectRow(row, selected) {
    const id = row[ROW_ID_COL];
    if (!selected) this._deleteSelection.delete(id);
    else if (!this._deleteSelection.has(id)) this._deleteSelection.set(id, [...row]);
  }

  _selectionVisible(row) {
    if (this.selectable) return true;
    return actionVisible(this._selectionAction === 'edit' ? this.actions.editVisible : this.actions.deleteVisible, row);
  }

  _renderActions(cell, row) {
    if (!this._deleteMode) return renderRowActions(cell, this.actions, this.labels, row);
    if (!this._selectionVisible(row)) return;
    const slot = document.createElement('span');
    slot.className = 'table-delete-choice';
    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.className = 'table-delete-checkbox';
    checkbox.checked = this._deleteSelection.has(row[ROW_ID_COL]);
    checkbox.disabled = this._deleteBusy;
    checkbox.setAttribute('aria-label', this.labels.selectRow.replace('{id}', row[ROW_ID_COL]));
    slot.appendChild(checkbox);
    cell.appendChild(slot);
  }

  _syncDeleteControls() {
    if (!this._deleteBar) return;
    this._deleteBar.hidden = this.selectable
      ? !this._deleteSelection.size : !this._deleteMode;
    this._tableEl?.classList.toggle('table-scroll-delete-selection', this._deleteMode);
    this._tableEl?.classList.toggle('table-scroll-selectable', this.selectable);
    for (const button of this._tableEl?.querySelectorAll('[data-selection-action]') || []) {
      const kind = button.dataset.selectionAction;
      const label = kind === 'edit' ? this.labels.selectForEdit : this.labels.selectForDelete;
      button.title = label;
      button.setAttribute('aria-label', label);
      button.disabled = this._deleteBusy;
    }
    const count = this._deleteSelection.size;
    const checkbox = this._tableEl?.querySelector('.table-select-all-checkbox');
    if (checkbox) {
      const rows = this._selectableRows();
      const all = rows.length > 0 && rows.every(row => this._deleteSelection.has(row[ROW_ID_COL]));
      checkbox.checked = all;
      checkbox.indeterminate = count > 0 && !all;
      checkbox.disabled = this._deleteBusy || rows.length === 0;
      checkbox.title = all ? this.labels.deselectAll : this.labels.selectAll;
      checkbox.setAttribute('aria-label', checkbox.title);
      checkbox.setAttribute('aria-description', this.labels.selectedCount.replace('{count}', count));
    }
    const cancel = this._tableEl?.querySelector('.table-selection-cancel');
    if (cancel) cancel.disabled = this._deleteBusy;
    if (this.selectable) {
      const countLabel = this._deleteBar.querySelector('.table-selection-count');
      countLabel.textContent = this.labels.selectedCount.replace('{count}', count);
      countLabel.hidden = count === 0;
      for (const button of this._deleteBar.querySelectorAll('button')) {
        button.hidden = count === 0;
        button.disabled = this._deleteBusy;
      }
      const edit = this._deleteBar.querySelector('.table-selection-edit');
      if (edit) edit.hidden = !count || (count > 1 && !this.actions.onEditSelected);
      this._deleteBar.querySelector('.table-selected-first')?.setAttribute('aria-pressed', String(this._selectedFirst));
      return;
    }
    const submit = this._deleteBar.querySelector('.table-delete-selected');
    const editing = this._selectionAction === 'edit';
    submit.classList.toggle('btn-save', editing);
    submit.classList.toggle('btn-delete', !editing);
    submit.textContent = (editing ? this.labels.editSelected : this.labels.deleteSelected).replace('{count}', count);
    submit.disabled = this._deleteBusy || count === 0;
  }

  _clearDeleteSelection() {
    this._selectionAnchorId = null;
    if (!this._deleteSelection?.size) return;
    this._deleteSelection.clear();
    this._selectedFirst = false;
    this._syncDeleteControls();
    this._refreshSelectionOrder();
    this._applySelectedRow();
    this.onSelectionChange?.(this.getSelectedRows());
  }

  _refreshSelectionOrder() {
    if (!this.selectable || !this._table) return;
    const active = document.activeElement?.closest('.table-delete-checkbox');
    const focused = active && this._tableEl.contains(active) ? active : null;
    const focusedId = focused ? this.rowForElement(focused.closest('.sortable-table-row'))?.[ROW_ID_COL] : null;
    this._table._rebuildData();
    this._table.updateTable();
    if (focusedId != null) {
      const row = [...this._tableEl.querySelectorAll('.sortable-table-row')]
        .find(element => this.rowForElement(element)?.[ROW_ID_COL] === focusedId);
      (row?.querySelector('.table-delete-checkbox') || this._tableEl.querySelector('.table-select-all-checkbox'))
        ?.focus({preventScroll: true});
    }
  }

  _selectionChanged() {
    const wasPrioritized = this._selectedFirst;
    if (!this._deleteSelection.size) this._selectedFirst = false;
    if (wasPrioritized) this._refreshSelectionOrder();
    this._applySelectedRow();
    this.onSelectionChange?.(this.getSelectedRows());
  }

  _reconcileDeleteSelection(digest) {
    if (!this._deleteSelection?.size) return;
    if (!sameColumns(digest.columns, this._digestColumns)) {
      this._clearDeleteSelection();
      return;
    }
    const versionColumn = this._digestColumns.indexOf(VERSION);
    const nextVersionColumn = digest.columns.indexOf(VERSION);
    const rows = new Map(digest.rows.map(row => [row[ROW_ID_COL], row]));
    for (const [id, selected] of this._deleteSelection) {
      const current = rows.get(id);
      if (!current || !this._selectionVisible(current) || current[nextVersionColumn] !== selected[versionColumn]) {
        this._clearDeleteSelection();
        return;
      }
    }
  }

  async _deleteSelectedRows(kind = this._selectionAction) {
    if (this._deleteBusy || !this._deleteSelection.size) return;
    this._deleteBusy = true;
    this._syncDeleteControls();
    this._applySelectedRow();
    try {
      if (this.selectable && kind === 'edit' && this._deleteSelection.size === 1) {
        this.actions.onEdit?.([...this._deleteSelection.keys()][0]);
        return;
      }
      const action = kind === 'edit' ? this.actions.onEditSelected : this.actions.onDeleteSelected;
      const removed = await action([...this._deleteSelection.values()]);
      if (this._disposed) return;
      if (removed) {
        this._deleteMode = this.selectable;
        this._clearDeleteSelection();
        this._buildDeleteHeader();
      }
    } finally {
      if (!this._disposed) {
        this._deleteBusy = false;
        this._syncDeleteControls();
        this._table.updateTable();
        this._applySelectedRow();
      }
    }
  }

  // -- CSV export ----------------------------------------------------------

  /**
   * Build the current rows as a CSV string using the configured csvFormat.
   * Includes a UTF-8 BOM for Excel compatibility.  Returns '' if the table
   * has no data yet.
   */
  getCSV() {
    if (!this._table) return '';

    const fmt = this.csvFormat;
    const sep = fmt.separator;

    const exportCols = this._stColumns
      .map((col, i) => ({ col, i }))
      .filter(({ col }) => !col.hidden && col.key !== '_actions');

    const header = exportCols.map(({ col }) => csvEscape(col.label, sep)).join(sep);
    const body = this._table.data.map(row =>
      exportCols.map(({ col, i }) => csvEscape(formatCSV(row[i], col.type, fmt, this.labels), sep)).join(sep),
    ).join('\n');

    return '\ufeff' + header + '\n' + body;
  }

  /** Export currently-loaded rows as a CSV file. */
  exportCSV() {
    const text = this.getCSV();
    if (text) downloadText(text, this.csvFilename);
  }
}

TableWrapper._idSeq = 0;

// The pinned vendor exposes sorting through this hook. Keeping the extension
// here applies it to initial sorts, header clicks, filtering and data refreshes.
function withNaturalSort(Base, selectedRows) {
  return class extends Base {
    _rebuildData() {
      super._rebuildData();
      const selected = selectedRows?.();
      if (selected) this.data.sort((a, b) => Number(selected.has(b[ROW_ID_COL])) - Number(selected.has(a[ROW_ID_COL])));
    }
    _sortData(columnIndex, columnType, ascending) {
      if (columnType !== 'natural') return super._sortData(columnIndex, columnType, ascending);
      const direction = ascending ? 1 : -1;
      this.originalData.sort((a, b) => direction * compareNaturalLabels(
        String(a[columnIndex] ?? ''), String(b[columnIndex] ?? ''),
      ));
    }
  };
}

// ---------------------------------------------------------------------------
// Column builder (module-private)
// ---------------------------------------------------------------------------

function hasRowActions(actions) {
  return !!(actions.onEdit || actions.onDelete || actions.onDeleteSelected || actions.onEditSelected || extraActions(actions).length);
}

function extraActions(actions) {
  return Array.isArray(actions.extra) ? actions.extra : [];
}

function toolbarActions(toolbar) {
  return Array.isArray(toolbar.actions) ? toolbar.actions : [];
}

function toolbarActionVisible(action) {
  if (!action) return false;
  if (typeof action.visible === 'function') return action.visible() !== false;
  return action.visible !== false;
}

function actionCount(actions) {
  const count = (actions.onEdit || actions.onEditSelected ? 1 : 0) + extraActions(actions).length
    + (actions.onDelete || actions.onDeleteSelected ? 1 : 0);
  // Selection mode always needs room for the header checkbox and cancel button.
  return actions.onEditSelected || actions.onDeleteSelected ? Math.max(2, count) : count;
}

function actionColumnWidth(count) {
  const width = count <= 1
    ? ACTION_COLUMN_SINGLE_WIDTH_PX
    : ACTION_COLUMN_HORIZONTAL_PADDING_PX + ACTION_COLUMN_ICON_SLOT_WIDTH_PX * count;
  return `${width}px`;
}

function appendActionIcon(cell, className, title, icon = '', actionKey = null) {
  const element = document.createElement('span');
  element.className = `action-icon ${className}`;
  element.title = String(title);
  element.textContent = String(icon);
  if (actionKey != null) element.dataset.actionKey = String(actionKey);
  cell.appendChild(element);
}

function renderRowActions(cell, actions, labels, row) {
  if (actions.onEdit && actionVisible(actions.editVisible, row)) {
    appendActionIcon(
      cell, 'action-edit', labels.actionEdit, labels.actionEditIcon,
    );
  }
  for (const action of extraActions(actions)) {
    if (!actionVisible(action.visible, row)) continue;
    appendActionIcon(
      cell, action.iconClass ? `action-extra ${action.iconClass}` : 'action-extra',
      action.title, action.icon, action.key,
    );
  }
  if (actions.onDelete && actionVisible(actions.deleteVisible, row)) {
    appendActionIcon(
      cell, 'action-delete', labels.actionDelete,
    );
  }
}

function actionVisible(fn, row) {
  return !fn || fn(row) !== false;
}

function buildSTColumns(digestColumns, columnDefs, actions, labels, renderActions, selectable = false) {
  const cols = digestColumns.map(name => {
    if (name === ROW_ID) {
      return { key: ROW_ID, label: 'ID', type: 'number', hidden: true };
    }
    const def = columnDefs[name] || {};
    return {
      key: name,
      label: def.label ?? name,
      type: def.type ?? 'string',
      hidden: def.hidden || false,
      formatter: def.formatter || (def.type === 'boolean' ? (v) => formatBool(v, labels) : undefined),
      renderCell: def.renderCell,
      searchFormatter: def.searchFormatter,
      searchMatch: def.searchMatch,
      width: def.width,
      className: def.className,
      cellClassName: def.cellClassName,
    };
  });

  if (selectable || hasRowActions(actions)) {
    const count = selectable ? 1 : actionCount(actions);
    cols.push({
      key: '_actions', label: '', sortable: false,
      width: actionColumnWidth(count),
      className: 'col-actions',
      cellClassName: 'col-actions',
      renderCell: (cell, _value, row) => {
        renderActions(cell, row);
      },
    });
  }

  return cols;
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

/** Build a visible column filter, quoting names and values with spaces. */
export function columnSearchTerm(column, value) {
  const clean = String(value ?? '').trim().replaceAll('"', '');
  if (!clean) return '';
  const quote = text => /\s/.test(text) ? `"${text}"` : text;
  return `${quote(column.toLowerCase())}:${quote(clean)}`;
}

/**
 * Search over a row's *displayed* text: every plain term must appear
 * somewhere, independent of order.  With `columns` (the column defs), each
 * cell is rendered through its formatter so the haystack matches what the user
 * sees — the it-locale "3,14", not the raw "3.14" — and hidden columns
 * are excluded.  Columns may add row-specific search text via
 * `searchFormatter(value, row, col, index)`.
 *
 * Terms of the form `column:criterion` search a single visible column.
 * An exact displayed label wins; otherwise `column` must uniquely match
 * the start of a displayed label, case-insensitively. Quote selectors with spaces,
 * e.g. `"Anno previsto":2027`.  Literal criteria search that column's
 * displayed/search text. Columns with `searchMatch: 'exact'` compare whole raw
 * identifier values (case-insensitive); plain text search remains unchanged.
 * Numeric columns also support `>N` and `<N`.  Ambiguous/missing columns,
 * malformed comparisons, and comparisons against non-numeric columns do not
 * match.
 *
 * Without `columns`, plain terms fall back to raw stringified row values, and
 * column terms cannot match.
 */
export function searchTerms(text, { keepDisplay = false } = {}) {
  const terms = [];
  let current = '';
  let inQuote = false;
  for (const char of String(text ?? '')) {
    if (char === '"') {
      inQuote = !inQuote;
      if (keepDisplay) current += char;
    } else if (/\s/.test(char) && !inQuote) {
      if (current) {
        terms.push(keepDisplay ? current : current.toLowerCase());
        current = '';
      }
    } else {
      current += char;
    }
  }
  if (current) terms.push(keepDisplay ? current : current.toLowerCase());
  return terms;
}

export function matchesSearch(row, terms, columns = null) {
  let text;
  for (const raw of Array.isArray(terms) ? terms : searchTerms(terms)) {
    const term = String(raw ?? '').trim().toLowerCase();
    if (!term) continue;
    const clause = resolveColumnSearchTerm(term, columns);
    if (clause) {
      if (!matchesColumnSearch(row, clause)) return false;
    } else {
      text ??= rowSearchText(row, columns);
      if (!text.includes(term)) return false;
    }
  }
  return true;
}

/** Resolve a token from searchTerms to the column a visible filter selects. */
export function resolveColumnSearchTerm(term, columns) {
  const i = term.indexOf(':');
  if (i <= 0 || i === term.length - 1) return null;
  return { match: findColumnMatch(columns ?? [], term.slice(0, i)), criterion: term.slice(i + 1) };
}

function rowSearchText(row, columns) {
  return row.map((v, i) => cellSearchText(v, row, columns?.[i], i)).join(' ').toLowerCase();
}

function cellSearchText(value, row, col, index) {
  if (col?.hidden || col?.key === '_actions') return '';
  const display = col?.formatter ? String(col.formatter(value, row, col, index) ?? '') : String(value ?? '');
  const extra = col?.searchFormatter ? String(col.searchFormatter(value, row, col, index) ?? '') : '';
  return extra ? `${display} ${extra}` : display;
}

function matchesColumnSearch(row, { match, criterion }) {
  if (!match) return false;
  const { col, index } = match;
  const comparison = criterion.match(/^([<>])(.+)$/);
  if (comparison) {
    if (col.type !== 'number') return false;
    const value = parseSearchNumber(row[index]);
    const threshold = parseSearchNumber(comparison[2]);
    if (!Number.isFinite(value) || !Number.isFinite(threshold)) return false;
    return comparison[1] === '>' ? value > threshold : value < threshold;
  }
  if (criterion.includes('>') || criterion.includes('<')) return false;
  if (col.searchMatch === 'exact') {
    return String(row[index] ?? '').trim().toLowerCase() === criterion;
  }
  return cellSearchText(row[index], row, col, index).toLowerCase().includes(criterion);
}

function findColumnMatch(columns, selector) {
  const exact = [];
  const partial = [];
  for (const [index, col] of columns.entries()) {
    if (!col || col.hidden || col.key === '_actions') continue;
    const label = String(col.label ?? '').trim().toLowerCase();
    const match = { col, index };
    if (label === selector) {
      exact.push(match);
    } else if (label.startsWith(selector)) {
      partial.push(match);
    }
  }
  if (exact.length === 1) return exact[0];
  if (exact.length > 1) return null;
  return partial.length === 1 ? partial[0] : null;
}

function parseSearchNumber(value) {
  if (typeof value === 'number') return value;
  const text = String(value ?? '').trim();
  if (!text) return NaN;
  const normalized = text.includes(',') && !text.includes('.')
    ? text.replace(',', '.')
    : text;
  return Number(normalized);
}

// ---------------------------------------------------------------------------
// CSV helpers
// ---------------------------------------------------------------------------

/** Format a boolean for display using the configured yes/no labels. */
function formatBool(value, labels) {
  return value ? labels.boolYes : labels.boolNo;
}

/** Format a value for CSV using the configured decimal and date formats. */
function formatCSV(value, type, csvFormat, labels) {
  if (value == null || value === '') return '';
  if (type === 'boolean') return formatBool(value, labels);
  if (type === 'number' && typeof value === 'number') {
    return csvFormat.decimal === '.' ? String(value) : String(value).replace('.', csvFormat.decimal);
  }
  if (type === 'date' && typeof value === 'string' && /^\d{4}-\d{2}-\d{2}/.test(value)) {
    const [YYYY, MM, DD] = value.split('-');
    const tokens = { YYYY, MM, DD };
    return csvFormat.dateFormat.replace(/YYYY|MM|DD/g, t => tokens[t]);
  }
  return String(value);
}

/** Trigger browser download of a text file. */
function downloadText(text, filename) {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/csv;charset=utf-8' }));
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
