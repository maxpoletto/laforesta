# UI design patterns

## Objectives

Readable, predictable, discoverable, restful. Low cognitive load,
good use of screen real estate on both desktop and mobile.

## Fonts and colors

Roboto is used throughout.

The UI is strictly two-dimensional: there are no drop-shadows, text inputs are
flat, scroll bars are flat.

Page margins are moderate (40 px) on desktop and small on mobile.

Text inputs have very slightly rounded corners (2-4 px radius).

Buttons have rounded corners (4-8px radius) and lighten on hover. Color
encodes intent, not decoration — see "Buttons" below.

Horizontal rules outline the page header as well as collapsible elements (each
page's collapsibles are documented in its `docs/page-*.md`). They are thin
(4px), dark green, and rectangular.

## Buttons

A button's color is set by what it does, via an intent class on the base
`.btn`. All colors live in `common.css`; never choose one at the call site.
Button labels use a uniform 14px font (`--button-font-size`), including table
actions and compact form buttons. Intent and create modifiers retain that size.

- **Green — affirmative:** `.btn-create` (`+ Nuovo X`, `+ Aggiungi`),
  `.btn-save` (Salva / Crea / Conferma — any form commit), `.btn-import`
  (Importa CSV).
- **Gray — neutral:** the bare `.btn` (Annulla, dismiss, and auxiliary actions
  such as "Usa GPS" or "Pianifica") and the named `.btn-export` (Esporta) —
  same gray, but named so it can never drift to a commit color.
- **Red — destructive:** `.btn-delete` (deletes a record or cascades).

Place workspace actions at the far right. When the workspace supports all
three operations, use `[Esporta]` (gray), `[Importa CSV]` (green), then
`[+ Nuovo X]` (green), with a specific noun such as *intervento*, *albero*, or
*prelievo*. The pencil edits the selected object's metadata; importing content
is a separate, visible action. Readers retain exports but have no import or
create controls. Keep actions available on an empty table too.

For tables, `TableWrapper` places these actions on the search/pagination row:
export first, custom actions such as import next, and the built-in add action
last. `labels.add` supplies the domain noun; the wrapper adds `+`. A page with
external filters, such as Prelievi, can suppress the table's search input while
retaining this action row. Pagination stays centered when either side of the
toolbar is empty. Non-table workspaces use the same order, such as a
grid's summary row. Container creation (`+ Nuova griglia`, `+ Nuovo rilevamento`,
`+ Nuovo piano`) stays beside the container selector, separate from actions on
its content. Table controls have no left/right padding, aligning their outer
actions with the workspace controls above. Their vertical padding follows the
responsive table styles.

## Tabular data

When a nullable numeric value means unavailable or not measured, while zero
has a real numeric meaning, HTML tables render it as `-`. JSON digests retain
`null`, and CSV exports use an empty field rather than the display
placeholder. Page-specific documentation identifies the nullable columns.

All tabular data uses sortable-table. All fields are sortable.

Align numbers and dates to the right and other values to the left.
Each column's header follows the alignment of its data cells. Action-column
headers and controls remain right-aligned. Apply these rules across all
domains, including wrapped headers in harvest-plan calendars and harvest
tables.

Parcel columns declare `type: 'natural'` and `searchMatch: 'exact'` in the shared
TableWrapper metadata. Natural ordering keeps numeric chunks and letter suffixes
in sequence (`1`, `1b`, `2`, `2a`, `10`, `11`) through header sorts, URL state,
filters and data refresh. Qualified column filters such as `part:1` match the
whole parcel value, case-insensitively; `1` does not match `1b`, `10` or `01`.
Ordinary unqualified text search and text criteria retain substring behavior.
A qualified filter selects an exact visible column label or an unambiguous
prefix of that label, case-insensitively. Hidden columns are excluded. Quote
labels containing spaces. Generated filters use the target table's display
labels. The wrapper supplies these policies centrally.

Interactive data cells use a column's `renderCell` callback to create DOM
controls rather than embedding markup in formatters. `TableWrapper` forwards
the callback to sortable-table while retaining a plain value/formatter for
sorting, search, and CSV export (for example the Species classification dropdown).

Search input sits above the table (left). Debounced (500ms), filters
rows by matching all whitespace-separated terms against the
concatenation of all fields. Sort order is preserved.

The shared `TableWrapper` defaults to 25 rows per page. A workspace can pass
`rowsPerPage` (a positive integer) to choose another size; marked-tree and
survey tree tables use 20.
Sorting, filtering, summary calculations and exports operate on all retained
rows, independently of the current page. The configured size survives data
updates and table-schema rebuilds.

Compact summary tables can set `inlineToolbar: false` and
`showPagination: false`, with a page size covering every summary category.
They inherit their source table's filters and retain sortable columns.

Tables fill the viewport height with their own scrollbar. 1px
medium-gray borders; light gray column headers.

Additionally, for users with role "writer" or "admin", tables may (depending on
their semantics — see the relevant page doc (`docs/page-*.md`)) allow
modification:

- Tables that allow row addition have a `+ Nuovo X` action at the right of
  their search/pagination controls, after export and import.
- Tables that allow row editing have a "pencil" icon on the right of each row,
  except tree tables, which use persistent selection as described below.
- Tables that allow row deletion also have a "garbage can" icon on the right,
  with the same tree-table exception.

### Updating displayed tables

Keep a table instance mounted while its data context remains the same. Use
`TableWrapper.setData()` to refresh rows while retaining sort, search and a
still-valid pagination page. Recreate the view when navigating to another
context or changing its structure, rather than after ordinary row edits.

`page-sync.js` provides `bindTableData({dataId, table, onUpdate})` for dynamic
contexts such as a marking or survey. It updates the existing table from cache
notifications, then passes the full digest and filtered rows to dependent-view
updates. Its returned disposer belongs to the table/page lifecycle. A digest
invalidation waits for the controller's reload; it is not displayed as an empty
table. Successful writes, conflicts and background reads use this same path.

### Multi-row deletion

Harvest records and harvest-plan interventions enter selection mode before
deletion. Tree tables use the persistent selection described below. A neutral trash-can **button in the
header**, aligned with the row trash icons, enters selection mode. Its tooltip
and accessible name are `Seleziona elementi da eliminare`; entering this mode
does not delete anything.

In selection mode the row action icons are replaced by individual checkboxes.
Header buttons, row action icons and checkboxes share fixed control geometry
and equal action-cell horizontal padding at desktop and mobile widths.
Switching between trash, cancel and checkbox controls preserves header and row
heights. Page-specific header wrapping applies only to data columns;
the shared table styles own action-column alignment.
Clicking a row toggles its checkbox rather than opening its edit/detail view or
following a parcel link. The header contains a tri-state checkbox aligned with
the row checkboxes and a cancel icon named `Annulla selezione`. The checkbox is
unchecked when none are selected, mixed when some are selected, and checked
when all selectable rows matching the current filters are selected, across
every page. Clicking an unchecked or mixed checkbox selects all those rows;
clicking a checked checkbox clears selection. With no selectable rows it is
disabled; cancel remains available. The table controls show a red
`Elimina selezionati (N)` button, disabled until at least one row is selected,
with no separate selected-count label.
When there is room on one line, these controls align with Esporta/Aggiungi
without changing the toolbar height. The wrapper always places them in its
existing pagination/action row, including when search/export live in an
external page filter bar. Balanced start/end slots keep pagination centered
when space permits; the action slot reserves a normal button's height even
before selection mode starts. At narrow widths the shared row can wrap.

Selection follows record IDs through sorting and pagination. Shift-clicking a
row or its checkbox selects the inclusive range from the last clicked row in
the current sorted, filtered order, including intermediate pages. Shift-clicking
an already selected row deselects that range. Other selections are retained,
and rows unavailable for the action are skipped. Sorting, filter changes,
select-all/none and cancel reset the range anchor; pagination preserves it.

Typing into search, changing an external filter, or refreshing a selected
record whose version changed, which was removed, or which no longer matches
the filter/action clears the selection. An unchanged refresh preserves
selection; newly arriving rows are not silently
selected. Selection is local to the table instance and is discarded when that
table is destroyed.

The delete button opens one confirmation listing the selected records, their
identifying fields and IDs. The reviewed versions are captured before the
confirmation opens. Canceling keeps the selection; successful deletion exits
selection mode. Row checkboxes, the header checkbox/cancel and the delete
button are unavailable while confirmation/submission is pending. A server rejection keeps
all rows and permits adjusting the selection. When the table receives an
updated record whose version changed, it clears the stale selection.

Callers that reapply external filters during URL synchronization pass a stable
configuration key to `setExternalFilter(predicate, key)`. Reapplying the same
configuration preserves selection, including when only sorting changes.
Changing a digest's column schema also clears selection.

`TableWrapper.actions.onDeleteSelected(rows)` opts a table into this behavior.
It returns a promise resolving to true only after successful deletion.
`table-delete.js` provides the localized confirmation and uses the shared
versioned-delete request handling in `forms.js`. Plan/survey deletion retains
its separate export safeguards.

### Tree-table selection

Marked-tree and sampled-tree tables use persistent checkboxes instead of row
pencil/trash icons. Readers can select rows for inspection too. Clicking a row
or its checkbox toggles selection; links and other interactive cells retain
their own behavior. Selected rows highlight corresponding trees or sample
areas with orange halos. Selection changes neither filtering nor map framing.

With checked rows, the toolbar shows the selected count, **Raggruppa**,
**Annulla**, and the permitted **Modifica** and **Elimina** actions.
One selected row opens its ordinary edit form; several rows open the bulk
form. Every deletion opens the shared confirmation. Canceling a form keeps
selection; successful writes clear it. The existing version checks and busy
control locking also apply to this workflow.

The selection-action buttons share the same minimum width. **Raggruppa** has
the tooltip **Mostra prima gli elementi selezionati**. It groups checked rows
first and opens page 1, preserving the column sort within each group. It does
not change totals, charts, exports
or map contents. Header select-all and Shift-click cover the complete filtered
dataset across pages. Typing or changing an external filter immediately clears
selection without an explanatory notice; sorting, pagination and unchanged
data refreshes preserve it.

`TableWrapper` opts into this mode with `selectable: true`. Its
`onSelectionChange(rows)`, `getSelectedRows()` and `toggleSelection(rowId)`
connect the same selection state to maps. Map clicks cannot select rows outside
the current filter. Both tree domains use `tree-bulk-edit.js` and the shared
recalculation form fields.

### Browser layout verification

The self-checking fixture in [`test/js/table-layout.html`](../test/js/table-layout.html)
loads the real SortableTable library, Roboto fonts, common styles and the chosen
page's stylesheet. It builds representative marking, harvest-plan, sampled-tree
and harvest table contexts from local example data. It makes no API calls or
application writes and requires no database or production dependencies.

Serve the Abies directory with a plain local HTTP server:

```sh
python3 -m http.server 8765 --bind 127.0.0.1
```

Open `http://127.0.0.1:8765/test/js/table-layout.html`. The links choose the page
context (`view=marks`, `plan`, `samples` or `harvests`). Use
`view=harvests&embedded=1` for the intervention's embedded harvest table.
Add `role=reader` for a
read-only table or `empty=1` for an empty writer table. Run each context at a
1600 CSS-pixel desktop width and a 390 CSS-pixel phone width, using the browser's
responsive viewport controls when needed.

After fonts load and the browser paints, the fixture toggles selection and
checks action-column alignment, equal trash/cancel dimensions, stable header
and data-row heights, accumulated row positions, table width, uniform 14px
button text, and zero horizontal control padding. At wide
widths (1400 CSS pixels or more), it also checks the table's top position,
action-button alignment, matching action edges above/below the workspace,
nonoverlapping controls, and the export/import/new button order. Phone layouts
may wrap toolbar controls; their row-height checks compare positions within
the table so legitimate toolbar wrapping is separate
from unintended data-row growth. Header and row checkboxes must align; cancel
keeps the trash slot. The fixture also checks native checkbox Shift-click,
tri-state behavior, selection across pages, and the absence of a duplicate count
label. Cancel must restore the original position.

The page reports PASS or the measured failures, with a tolerance of 0.25 CSS
pixels. `window.layoutFixtureResult` exposes the same structured result for
browser automation without prescribing a browser driver. `check=geometry`
limits the fixture to action/header/row geometry while investigating toolbar
layout separately. Node tests cover state and update behavior; their DOM mocks
do not calculate these CSS measurements.

## Graphs and charts

All graphs and charts are implemented in Chart.js.

Charts have y-axes that begin at 0. Road elevation profiles also offer an
**Asse verticale da zero** checkbox to fit the vertical range to the terrain
when unchecked.

Dendrometric summaries share `base/js/dendrometry.js` and
`base/css/dendrometry.css` between Abies and Ipso. `common.css` imports the
chart styles for Abies; Ipso loads them directly and uses one vertical column.

Species charts and map markers share the 32 categorical colors in
`base/css/map-basemaps.css`, with matching offline fallbacks in
`base/js/palette-core.js`. Colors follow the alphabetical full species list,
including retired species, so filtering a view does not change its colors.
The initial catalog gives Abete dark green (`#2e7d32`), Faggio orange
(`#f28e2b`) and Castagno cyan (`#17becf`). This is an automatic assignment,
not a per-species setting; changing the species catalog can shift colors.

Tree tables use circular species swatches matching their map points and charts.
Marked-tree tables also show fixed A–Z group swatches; unassigned groups use
Abies yellow. The shared `palette-core.js` supplies this mapping to Abies and
Ipso. Mark maps have a palette button and **Colori per specie/gruppo** footer;
switching colors retains the viewport. Categorical colors do not change with
the basemap.

Continuous value scales range from yellow-green (for low values) to dark green
(for high values).
Road elevation profiles use green through yellow and orange to red for
increasing steepness, with gray for an unavailable gradient. Their six
steepness colors are named CSS variables in the Bosco stylesheet.

Graphs occupy the full screen width and legends appear below the graph (on both
desktop and mobile).

## Maps

Maps have the following visual structure:

- Optional sidebar on the right (Bosco has one; Campionamenti does not).
  Top of sidebar: status panel + region ("compresa") pulldown (selects and
  zooms to fit). Below: app-specific controls in collapsible sections.
- Upper left (top to bottom): hamburger (sidebar pages only, to show/hide
  sidebar), location pin, zoom +/−, ruler.
- Upper right: basemap selector.
- Bottom left: metric scale ruler, flush with the corner. Use a thin border,
  square corners and no box or text shadow, including on Ipso maps.

For the **code** architecture behind these maps — the `map-common.js` Leaflet
shim, the `ParcelMap` abstraction, the opt-in `map-tools.js`, and the parcel
data / hover-tooltip / view-persistence mechanisms — see
[`ui-maps.md`](ui-maps.md). This section covers only the visual rules.

**Basemap selector.** A 64×64 thumbnail of the active basemap (OSM / Topo /
Satellite, default Satellite). Hover/tap expands to show all three; click
selects. Present on every map; the choice persists in the `mt=` URL param.

OSM and Satellite allow zoom 20 and enlarge level-19 tiles at that scale.
Topo stops at zoom 17. Switching to Topo from a closer view zooms out to 17.

**Map colors.** Abies and Ipso share named color variables in
`base/css/map-basemaps.css`. Ordinary parcel outlines use dark green on OSM,
red on Topo, and bright yellow on Satellite. Roads are blue and drawings are
orange. Use the shared styles from `map-palette.js` for geographic features.

**Point-marker palette.** Semantic dark/light-green points (trees,
observations, and visited/unvisited sample areas) remain green on OSM and Topo,
but switch to dark yellow / pale straw on Satellite so they remain visible over
forest imagery. Categorical colors such as species and parcel types do not
switch. The shared marker helpers select the appropriate color.
[`ui-maps.md`](ui-maps.md)

## Modals

All forms display as 640px-wide overlay modals (`#modal-container`).
They never replace `#content` — the page shell stays intact behind
the darkened overlay, so cancel/dismiss is instant (no rebuild).

Style: slightly rounded corners, thin dark green border, white
background, page darkened ~50%. Also used for error messages (red
text) and help information.

Infrastructure:

- **`modals.js`**: `show(content)` / `dismiss()` / `showError(msg)` /
  `onDismiss(cb)`. `onDismiss` registers a one-shot callback that
  fires on dismiss (by Escape or by `dismiss()`); use it to reset
  page state like `inForm = false`.
- **`forms.js`**: `fetchModalForm(url)` fetches a server-rendered
  form fragment and shows it in the overlay modal.
  `renderModalForm(html)` re-renders inside the open modal (for
  validation errors / conflicts).
- **`ui-widgets.js`**: shared UI widgets and wiring helpers, none of
  them form-specific. Collapsibles:
  `wireCollapsibleToggle(header, body, onToggle?)`. Page section maps can use
  `wirePageSections(root, sections, keys, openKeys, onToggle)`: it restores
  open state and binds headers; the caller owns URL sync and lazy rendering.
  Tabbed modals:
  `wireTabbedModal(root, { initialTab, onSwitch })`. Page loading:
  `showLoadingIn(el)`. Delegated click dispatch: `wireActions(root,
  handlers)`. Per-button cancel wiring:
  `wireCancelButtons(container, callback)` (per-button rather than
  delegated, so it survives a fragment being moved into the modal
  container). Template-backed modals (clone from `<template>` elements
  in `_shell_templates_it.html`): `showConfirmModal(message, onConfirm,
  { confirmLabel })`, `showCascadeDeleteModal({ title, warning,
  exportRequired, onExport, onDelete })`. Form-submit lifecycle
  including CSV import (`submitCsvImport`, `showCsvImportModal`) lives in
  `forms.js`. All
  pages import from here; never duplicate these locally.
- **`csv-export.js`**: `csvField(v, fmt)`, `downloadCSV(lines,
  filename)`, `exportDigest(digest, exportCols, srcCols, filename,
  opts)`. Shared CSV export primitives; `TableWrapper.exportCSV()`
  is a separate mechanism.
- **`table.js`**: `TableWrapper` owns filtering, sorting, pagination, and
  table-level controls. Consumers that need aggregate information may pass
  `renderSummaryRow(row, filteredRows, columns)`. The summary is a
  column-aligned table footer built from the complete filtered row set, so it follows search and
  external filters but is never sorted, paginated, or included in CSV data.

The grid, survey and harvest-plan pencil dialogs contain metadata fields
only. Their workspace import buttons use `showCsvImportModal({title, context,
help, showDate, onSubmit, onSuccess})`, which owns the shared file/date form,
status/errors and submit lifecycle. Domain callbacks retain their request
format, warning handling and cache refresh. Validation failures preserve the
file and target context for retry. A refresh failure after an accepted import
reports that the import succeeded and asks the user to reload.

Tabbed modals (for example the empty/generated grid creation choices)
use `.modal-tabs` / `.modal-tab` / `.modal-tab-body` /
`.modal-tab-bodies` CSS classes (defined in `common.css`).
`wireTabbedModal` measures all tab bodies after `showModal()` and
sets `min-height` on the container to the tallest tab, so switching
tabs never reflows the modal.

### Form card

Every input/edit form renders inside a `<div class="form-card">`
wrapper. The shared rule in `apps/base/static/base/css/common.css`
sets `max-width: 720px; margin: 0 auto;`, giving the form a centered
column with ample side margins on wide screens. Use this wrapper
for any new form template. Do not introduce alternative widths.

The wrapper's `h2` title gets a `12px` bottom margin via
`.form-card h2` so the first row doesn't collapse against the
heading.

### Bottom-of-form button layout

Every form (modal or in-page) ends with a single `.form-actions` flex
row containing the action buttons. Convention, applied without
exception:

1. **Cancel first (left).** `<button class="btn">{{ S.CANCEL }}</button>`
. — always the leftmost child, label "Annulla".
2. **Primary action (right).** An intent class on `.btn` — `.btn-save` for a
. state-committing verb ("Salva", "Crea", "Conferma"), `.btn-import` for
. "Importa", `.btn-delete` for destructive flows ("Elimina"). See "Buttons"
. for the full taxonomy.
3. **Optional secondary primary (further right).** Typical sets are `[Annulla]
. [Conferma]` and `[Annulla] [Salva] [Salva e continua]`. (Salva e continua
. opens the same modal again after save, for faster batch input.)

Auxiliary buttons that are *not* commits — e.g. the grid planner's
"Pianifica" (recompute the preview lattice) — live separately, near
the controls they relate to, never in the `.form-actions` row. The
row is reserved for commit / cancel only.

The shared CSS rule is `.form-actions` in
`apps/base/static/base/css/common.css`; nothing else should style the
buttons or their layout.

**Disabled-action affordance.** When an action is impossible in the
current state (e.g., "Elimina" on an area that already has Samples),
disable the button with `[disabled]` and set a `title` attribute that
explains why — never gate the action via a follow-up confirm modal
that simply refuses. `.btn:disabled` in common.css grays the button
and disables hover-darkening.

### Form row layout

Forms use `.form-row` containing `.form-group` children.
`.form-row` currently uses `display: flex` with `gap: 1rem`; children
get `flex: 1`. The `narrow` modifier constrains children to `120px`
(`flex: 0 0 120px`). A future migration to CSS grid is planned.

### Short-entry field width

Short-entry fields — numeric inputs (D, h, L10, quota), lat/lng,
small pull-downs (species, area number), `<input type="date">`,
the "Usa GPS" button — are 120px wide. Two flavours:

- **Row-level:** `<div class="form-row narrow">` constrains every
  child cell. Use when ALL cells in the row are short.
- **Per-cell:** `<div class="form-group narrow">` inside a plain
  `<div class="form-row">` constrains just that one cell; siblings
  fill the remaining space.

Wide fields (full-name inputs, description textareas) live in plain
`.form-row` cells without the `narrow` modifier.

### Read-only fields in edit forms

When a form has fields the user cannot change in the current mode
(e.g. N. albero / Specie / Ceduo on the Edit-tree form), render them
as static text using `.readonly-field` (`common.css`) — never as
`disabled` inputs. Disabled inputs aren't submitted, so they break
the wire format and look interactive-but-broken. Pair the visible
`<span class="readonly-field">…</span>` with a sibling
`<input type="hidden" name="…" value="…">` so the form still
carries the field on submit.

For read-only header strips (Compresa / Particella / Area di saggio
at the top of tree and mark forms), use `.form-readonly-flat` — an
inline row of `<label>: value` pairs without a card background.
`.form-readonly-block` (grid layout, gray card) is used only by the
area popover on the campionamenti map.

### Deletion-after-export

When attempting to delete certain objects (e.g., a survey), UI presents a user
with a modal warning about the danger of the operation and forces the user to
export data as CSV first. At bottom are three buttons:
[Annulla] [Esporta] [Elimina]
Elimina is disabled until after CSV export.

`wireExportBeforeConfirm()` owns this gate: export disables both controls while
it is running, success enables confirmation, and failure keeps it disabled and
reports the error. `showCascadeDeleteModal()` uses it for deletion.

The Importazione row-review modal uses the same gate with a green **Importa
righe valide (N)** button and **Esporta righe escluse**. Its instruction explains
that the excluded rows must be exported first. The imported-row button remains
disabled when N is zero, even after export. **Errori:** heads the red error
panel, with one source row per line; **Avvertenze:** heads the nonblocking
warnings. Empty sections, including their headings, are hidden. Both message
lists scroll when long. Three counts follow the messages: total rows, rows
excluded because of errors, and importable rows. The export-first instruction
and actions sit below those counts. A changed server review replaces the modal
and starts a fresh export gate. See [Importazione](page-importazione.md) for
the full recovery workflow.

### Error reporting

Input-related errors are reported directly in the input modals, not in a
separate modal. Errors include validation errors, conflicts, and other
conditions such as network errors.

Cartography file imports are an exception: each batch finishes in a separate
**Esito importazione** dialog, including batches with errors. It lists the
outcomes by filename and has a single centered **Chiudi** action. Corrections
start from a new file selection.

## `<template>` components

Page scaffolds and client-built modals use HTML `<template>` elements
rendered by Django inside the shell page. JS clones them via
`cloneTemplate(id)` (`base/js/templates.js`), fills dynamic content,
and wires event handlers. `<template>` content is inert until cloned.

### File layout

Each app has a `_shell_templates_it.html` included by the shell:

.  base/templates/base/_shell_templates_it.htm. .   — shared (confirm, cascade-delete)
.  campionamenti/templates/campionamenti/_shell_templates_it.html
.  piano_di_taglio/templates/piano_di_taglio/_shell_templates_it.html
.  prelievi/templates/prelievi/_shell_templates_it.html

### Conventions

- **`data-section="x"`** on collapsible header/body pairs — JS queries
  by section key to wire toggles and stash refs.
- **`data-action="name"`** on buttons — JS wires a single delegated
  click handler with `wireActions(root, handlers)` (from
  `ui-widgets.js`) that dispatches by `btn.dataset.action`. The
  handler receives the clicked element as its first argument (useful
  for `closest('[data-section]')` lookups). `wireActions` returns a
  disposer; callers attaching to a long-lived element (e.g. `#content`,
  the persistent SPA shell) MUST hold the disposer and call it before
  re-wiring on every rebuild, otherwise listeners accumulate. For
  ephemeral elements that get removed by `replaceChildren()` the
  disposer can be ignored.
- **`data-field="name"`** on elements whose text is set dynamically
  by JS after cloning (titles, labels, help text).
- **`data-target="name"`** on container elements that JS populates
  with dynamic content (summaries, map hosts, table hosts).
- **`data-role="name"`** on functional elements (forms, sliders)
  that JS needs to query for wiring.
- **`{% if user.can_modify %}`** gates writer-only elements
  (edit/delete icons, add buttons) server-side. Property on `User`,
  parallel to the JS `canModify()` helper in `apps/base/static/base/js/roles.js`.
  JS-side gating is no longer needed for elements in templates.

### Where localized (Italian) text lives

The locale is indexed by filename (`*_it.html`), so per-page templates *should*
contain literal Italian text — that filename IS the locale boundary, exactly
like `config/strings_it.py` literally contains the strings. Wrapping a one-off
label in `{{ S.X }}` adds ceremony with no consistency benefit.

Use `{{ S.X }}` (via the `apps.base.context_processors.strings` context
processor) **only when the same logical label appears in multiple
places**, so that a single edit propagates:

- **Inside shared `_partials/`** (cancel/submit pair, CSV-import tail,
  collapsible header, edit/delete icons) — these are rendered into many call
  sites and any literal would have to be edited in each one if the wording
  changes. Use `{{ S.X }}` here.
- **Cross-page recurring strings** — that occur in 3+ sites, e.g. `Cerca…`,
  `Esporta`, `Filtra`, `Modifica`, `Elimina`, `File CSV`, `Importa`,
  `Dettagli`, `Annulla`, `Salva`, `Conferma`, `Chiudi`. Use `{{ S.X }}`.
- **One-off page titles / labels / help text / empty-state messages**
  — section headings like *Griglie di campionamento*, modal titles
  like *Nuovo piano*, button labels like *+ Aggiungi area*, help
  blurbs. Leave as literal Italian text in the `_it.html` template.

Dynamic text set by JS (modal headings filled in `wireEditModal`, etc.)
continues to use the JS-side `S.*` from `apps/base/static/base/js/strings.js`.

### What stays in JS

Data-driven content (table rows, chart datasets, map markers),
slider logic, and any structure that depends on runtime state.
Only static scaffolding moves to templates.

### Function naming

UI helpers use a prefix that signals what the function does, so a
reader can tell from the name whether it builds DOM, attaches
behavior, or opens a modal:

- **`show*`** — opens a modal (typically: clone a `<template>`, fill
  fields, wire handlers, call `showModal`). Examples:
  `showConfirmModal`, `showCascadeDeleteModal`, `showEditModal`,
  `showAreaPopover`, `showTransitionForm`, `showImportMarksForm`,
  `showNewSurveyForm`, `showError`.
- **`wire*`** — takes an already-rendered DOM and only attaches
  event handlers. Examples: `wireGridEmptyForm`,
  `wireCancelButtons`, `wireForm`.
- **`build*`** — constructs DOM but does not show it (e.g.,
  `buildPage` clones a page template into `#content`).

## Accessibility

No special accessibility features in v1 (high contrast, etc.).
