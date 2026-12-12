# Piani di taglio page

## Overview

This page serves display and management of multi-year harvest plans: the
calendar of parcels scheduled for cutting in each year, the marks
("martellate") performed in advance of a cut, and the individual trees
marked. Normally only high-forest parcels undergo marking; region-wide
damaged/sick interventions may include marks in parcels that are technically
coppice, while coppice-only plan items are handled separately.

A harvest plan typically spans 15 years and can be imported from an external
planning tool.

## Layout and interactions

### Plan selection section

At the top of the page is a section (not collapsible) with no title and a
pulldown:

  Piano di taglio [ pull-down to select available plans ] [pencil] [trash]

  On the far right: "Esporta" and "+ Nuovo piano".

  "Esporta" produces a zip of two CSVs (`fustaia.csv`,
  `ceduo.csv`). Column sets match the
  per-section exports so rows paste cleanly between them. The per-section
  exports use this round-trip CSV shape, including the leading `ID` column,
  even though the sortable tables hide row IDs on screen. Italian
  locale (`;` separator, `,` decimal). Round-trip-compatible: the
  importer accepts both display names and legacy column names, and
  parses either `,` or `.` decimals.

  **Whole-region items** (`parcel_id IS NULL`) appear with
  `Particella = "X"` (`S.PARCEL_WHOLE_REGION_MARK`). On import, the
  `Note` column is scanned for `Catastrofato`/`Fitosanitario`/`PSR`
  to set boolean flags. This flag scan applies to all fustaia rows
  (region-wide and parcel-scoped), so re-importing re-asserts flags.

  Below is the plan description.

The layout is very similar to that of "Griglie di campionamento", but without
the map. The default selected plan is the one with the most recent (latest)
year_start.

Clicking on pencil leads to the "Modifica piano" modal (below).

Click on trash leads to the same flow as deleting grids and samples in the
samples page (henceforth, "dangerous delete flow"). If any plan item still has
martellate or prelievi, deletion is not allowed and the user is prompted to
delete those records first. This live server check happens before the delete
modal is shown, so a blocked plan never offers the calendar-only export as if
it were a complete backup. Item state alone is not a blocker, and implicit
cantiere-transition history is deleted automatically with its item. Once the
user-managed dependencies are gone, allow deletion but force the plan CSV
download first. (Implementation note: the warning modals in the dangerous
delete flow should share a template, parameterized with the type of object.)

Clicking [+ Nuovo piano] leads to the "Nuovo piano" modal (below).

Below this section are two foldable sections, the high forest calendar section ("Calendario
fustaia") and the coppice forest calendar section ("Calendario ceduo"). By
default, the former is open, the latter closed.

#### Nuovo piano modal

A small modal with two inputs: `Nome` (required, unique across plans) and
`Descrizione` (optional, longer text). On submit it creates an empty plan
with `year_start = year_end = current civil year`; the year range expands
implicitly as CSV imports land or can be edited via the pencil modal.

This deliberately does *not* import any CSVs: identity (the plan exists with
a name) is decoupled from content (calendar entries). Imports happen later via
the Importa CSV button in either calendar section.

#### Modifica piano modal (pencil)

A single metadata form for the selected plan: name, description, and year
range. Below the description, **Piano attualmente attivo** selects the
operational plan offered to Ipso. Its tooltip says **Solo un piano può essere
attivo in qualsiasi momento**. Saving a checked plan deactivates any previous
active plan in the same transaction, with version checks and audit history.
Unchecking it is allowed: new Ipso martellate then require an active plan to
be selected first. Browsing plans in Abies does not change this flag.
The form has no import tab.

Calendar content is imported through the **Importa CSV** button in the relevant
calendar section. Its dialog names both the target plan and the calendar type;
the button's section determines high forest or coppice, so there is no Ceduo
checkbox. Import behavior is unchanged: rows match existing items by explicit
CSV ID where supplied, or by the importer's parcel/year identity rules; new
rows are appended and year ranges widen to cover new years. See "Fustaia plan
CSV" and "Ceduo plan CSV" below for matching and update details.

### High forest calendar section

Title: Interventi fustaia

This section contains a flat sortable-table of calendar entries for high forest
parcels.

The sortable table has the following columns: `Anno previsto`, `Anno effettivo`,
  `Compresa`, `Particella`, `Superficie totale (ha)`, `Stato`, `Note`,
  `Volume previsto (m³)`, `Volume martellato (m³)`, `Volume effettivo (m³)`,
  `Altre note`. On the far right is an action
  column (no title) with looking-glass and garbage icons.
- `Anno previsto` comes from the `Anno` field of the CSV (i.e.,
  `harvest_plan_item.year_planned`).
- `Anno effettivo` is the year part of `harvest_plan_item.date_actual`,
  blank while state is still `planned`.
- `Superficie totale (ha)` is the cadastral `Parcel.area_ha`; for
  whole-region items it is the sum of cadastral parcel areas in the region.
- `Stato` reflects `harvest_plan_item.state` (see `database.md` and
  the "View/edit-harvest-plan-item" modal below for the values).
- `Note` is a comma-joined string assembled from the boolean flags
  `damaged`, `unhealthy`, `psr` — rendered as `"Catastrofato"`,
  `"Fitosanitario"`, `"PSR"` respectively. At most two of the three
  co-occur in practice. Empty when no flag is set.
- `Volume previsto (m³)` is `harvest_plan_item.volume_planned_m3`. Empty for
  coppice items.
- `Volume martellato (m³)` is the materialized `volume_marked_m3`, or empty.
- `Volume effettivo (m³)` is the materialized `volume_actual_m3`, or 0.

Parcel columns in the calendar, marking and embedded harvest tables sort in
natural order (`1`, `1b`, `2`, `2a`, …, `10`, `11`). Qualified parcel searches such
as `part:1` match the complete identifier, case-insensitively, excluding `1b`,
`10` and `10b`. Plain text and other text-column searches retain substring
semantics. Marking summaries/maps and exports follow the resulting table filter.

A `Totali` footer row in the high-forest table sums `Volume previsto`, `Volume
martellato`, and `Volume effettivo` across the complete current search result,
not just the visible pagination page. Each value is aligned under its source
column; an empty search result shows zero for all three totals. The coppice
table has no totals row.

The table controls carry `[Esporta] [Importa CSV] [+ Nuovo intervento]`,
right-aligned in that order. Import and create are available to writers only.
Export and import use this section's calendar type; the new-item form also
starts with this type selected. An empty section keeps the same table controls,
so its first intervention can be imported or entered manually without finding
a separate empty-state action.

Clicking on a row (or its pencil icon) navigates to the full-page
"view/edit harvest plan item" view (which surfaces marks/prelievi
and the state-transition buttons).

The per-row trash icon is available in every lifecycle state. Clicking it
runs a live server dependency check before any confirmation is shown. The
server blocks deletion while `tree_mark` or `harvest` rows remain; their
protected foreign keys ensure that user-entered records cannot be lost
accidentally.
The user must delete those dependencies first, individually or through the
mark/harvest table selection controls, exporting them if they want a record.
`harvest_transition` rows are implicit lifecycle history, have no separate user-facing delete action, and cascade automatically
with the item. Item state alone does not block deletion because it remains
advanced after its substantive dependencies have been removed.

Once the marks and harvests are gone there is no substantive child row to back
up, so the per-item confirmation does **not** include the forced-CSV-download
step that the plan-level delete has. The modal just shows the warning and
`[Annulla] [Elimina]`. Per-row Esporta remains available from the view/edit
header while dependent records still exist.

The fustaia and coppice action-column headers also offer multi-row deletion.
The header trash icon enters checkbox selection mode without deleting anything.
The header then shows a tri-state checkbox and `×`: the checkbox selects or
deselects all eligible interventions matching the current filters across every
page within this section/plan, and `×` exits selection mode. Shift-click selects
a range in the current sorted order. `Elimina selezionati (N)` shows the count
and opens one confirmation listing the selected interventions. Changing the
plan or search clears selection. A single protected or stale intervention
blocks the entire batch; no selected intervention is removed. A protected-dependency error lists the
interventions that still have marks or harvests, including their IDs. Lifecycle
transitions cascade with each accepted deletion. The plan itself keeps its separate export/delete flow.
See [Multi-row deletion](ui-design-patterns.md#multi-row-deletion).

#### "Add-harvest-plan-item" modal

Title: Nuovo intervento

The name of the plan being viewed is displayed read-only at the top of
the modal (the modal always creates items under that plan).

Fields:
- Anno previsto (year, required; defaults to current year) →
  `harvest_plan_item.year_planned`.
- Compresa (required).
- Particella (optional — leave blank for region-wide items).
- Damaged? checkbox ("Catastrofato") → `damaged`.
- Unhealthy? checkbox ("Fitosanitario") → `unhealthy`.
- Volume previsto (m³) (optional) → `volume_planned_m3`.
- Note (optional, multiline resizable text area; 255 characters maximum) →
  `note`.
- State starts at `planned` (not user-editable on create).

**Validation.** Compresa is always required. Particella is optional, and
the vast majority of items specify both Compresa and Particella (the
typical parcel-scoped intervento). The only constraint on a blank
Particella: at least one of `damaged` or `unhealthy` must be checked
(region-wide items exist for catastrofato / fitosanitario events). At
the storage layer the row is either `region`-only (`parcel_id = NULL`)
or `parcel`-only (`region_id = NULL`); the `region XOR parcel` SQLite
trigger enforces this storage invariant. The server normalises the form
submission accordingly: when `parcel_id` is provided, the row is stored
as a parcel-level item and any submitted `region_id` is ignored
(redundant — derivable via `parcel.region`).

(By design, the `PSR` flag is skipped on the manual create form; it is
populated only via CSV import.)

Bottom row has "Annulla" "Salva" buttons.

#### "View/edit-harvest-plan-item" modal

Title: Intervento del <harvest plan name>, anno <year_planned>,
<region>/<parcel> (or just <region> for region-wide items).

Full-page modal. Unlike others, this one is bookmarkable (for sharing) —
see `i=N` in URL parameters.

The modal header carries an "Esporta" button on the right (analogous
to the plan-level one), followed by previous/next arrows and the close
button. The arrows move through the selected plan's interventions in
chronological order (`year_planned`, then ID): left goes to the preceding
intervention and right to the following one. The corresponding arrow is
disabled at either end. The Left and Right arrow keys provide the same
navigation unless a form field or another modal has focus.

"Esporta" produces a zip of the item's per-row data:
`martellate_<id>.csv` (one row per `tree_mark`) and
`prelievi_<id>.csv` (one row per linked `harvest`, including its species
and tractor breakdowns). The zip omits the item's own metadata, which is
already captured in the plan-level export. This is the same mechanism
used as the forced-download step before per-item deletion (see
`database.md` plan-item deletion note).

The modal displays:

1. **Harvest plan item metadata.** Read-only summary of plan name, region,
   parcel, `year_planned`, `date_actual`, current `state`, planned amount,
   `damaged`/`unhealthy`/`psr` flags rendered as the same comma-joined
   string used in the calendar's `Note` column, and the `Altre note`
   free-text value on a new line under the same `Note` heading. Pencil
   icon opens a modal edit form for the editable fields (region, parcel,
   year_planned, flags, volume_planned_m3, note); `state`, `date_actual`,
   and the materialized volumes are not user-editable.

   Changing the region/parcel must keep every existing marked tree inside
   the intervention's target. Widening a parcel to its containing region is
   allowed; narrowing a region to one parcel is allowed only when every mark
   belongs to that parcel. Edits never move or relabel the marks themselves.
   Linked Prelievi impose the stricter existing rule: the target and copied
   damaged/unhealthy/PSR flags cannot change once harvests reference the item.
   These checks also apply to calendar CSV updates (including exported IDs).
   An invalid target rejects the entire save/import without partial changes;
   CSV errors identify the offending row.

   The same edit form also exposes the date and note of each recorded
   **Apertura cantiere**, including reopening events and openings of closed
   items. Corrections update the existing event and preserve the current
   lifecycle state. The item's version guards the entire save, so stale
   forms cannot overwrite newer corrections. If the original opening supplied
   `date_actual` and there are no marks, correcting its date also updates that
   derived date. A date supplied by marks is preserved. Controllo records the
   correcting user and the full before/after event, and Prelievi uses the
   corrected approval date in its Cantiere labels.

   State labels: planned → "pianificato", marked → "martellato",
   open → "cantiere aperto", harvesting → "in prelievo",
   closed → "cantiere chiuso". Transitions normally move forward; admins
   can use the explicit reopen exception described below. See `database.md`
   for the full state machine.

   Action buttons:
   - **[Apri cantiere]** (state ∈ {planned, marked}): modal with date
     (default today) + note (typically a permit number). Creates a
     `harvest_transition` row, advances state to `open`. Makes the
     item available in the Prelievi "Cantiere" pulldown.
   - **[Chiudi cantiere]** (state ∈ {open, harvesting}): same modal;
     advances state to `closed`, removes from Cantiere pulldown.
   - **[Riapri cantiere]** (state = closed, admins only): same modal;
     returns the item to `open`, making it available in the Prelievi
     Cantiere pulldown so omitted harvests can be recorded. Writers do not
     see this action and receive HTTP 403 if they call it directly. The
     original opening and closing events remain in the transition history;
     later closure creates another closing event.

2. **A foldable section "Martellate" (fustaia only).** The top shows
   **Numero alberi**, **Volume**, **Massa**, and **Area basimetrica**.
   The table controls carry `[Esporta]
   [Importa CSV] [+ Nuovo albero]`, right-aligned in that order. The new-tree
   action opens the manual "Nuovo albero martellato" modal (see below).

   The table's Esporta downloads a canonical, importable marked-tree CSV for
   the rows retained by Filtra. It uses the same renderer as the intervention
   ZIP's marked-tree member, retaining hidden fields and raw coordinates,
   optional numbers and measured-height flags. It is available to readers and
   for closed worksites. The endpoint
   `/api/piano-di-taglio/mark/export-csv/<item-id>/` accepts GET for all marks
   or POST with `row_ids` for a selection, always restricted to this item.
   This data export is separate from the dendrometric report ZIP below.

   The table lists `tree_mark` rows under this item, with 20 rows per page.
   Columns:

       Data / Particella / Numero / Gruppo / Specie / Diam (cm) / Alt (m) / Misura alt /
       Vol (m3) / Massa (q) / Lat / Lon / Acc (m) / Operatore

   Shared columns have the same minimum widths as in Rilevamenti. They grow
   proportionally to fill wide screens. Headers stay on one line, and the table
   scrolls horizontally when the minimum widths exceed the space available.

   GPS accuracy is stored as integer meters. In the HTML table, an unavailable
   height, volume, mass, or GPS accuracy is shown as `-`; zero retains its
   numeric meaning and is never used as a missing-value sentinel. CSV exports
   leave nullable
   numeric fields empty.

   `Particella` is shown only for region-wide items, where it identifies the
   parcel stored on each individual mark. It is hidden for parcel-scoped items
   because every row necessarily has the item's parcel.

   `Gruppo` has the same column width as `Numero` and is editable in the
   marked-tree form. Changing only metadata preserves stored volume and mass.
   Species and group labels have circular color swatches. Species use the
   full shared Bosco species palette; groups use the same fixed A–Z palette
   as Ipso, with yellow for unassigned trees. Filtering and sorting retain
   each category's color.

   `Numero` is stored on `tree_mark.number`. Optional operational groups
   (`tree_mark.group`, blank or A–Z) survive CSV and Ipso import/export. Old
   files without `Gruppo` remain accepted; populated groups participate in
   import fingerprints, while blank groups retain legacy deduplication.

   The standard **Filtra** input is the scope control for the whole marks
   display, as on Prelievi: after its 500 ms debounce, the same displayed-cell
   search semantics (including column selectors and numeric comparisons)
   restrict the table rows, totals above the table, group summary, map points,
   dendrometric charts, species legend, and dendrometric export. The totals cover all rows
   retained by **Filtra**, across table pages. The summary starts with
   **Valori totali** when the filter is empty and **Valori filtrati** when a
   search is active.

   When the complete martellata contains at least two group categories,
   including unassigned trees, a compact **Gruppi** table appears below the
   tree table and before the map. Its columns are **Gruppo**, **N. alberi** and
   **Volume (m³)**, followed by a total row. It uses the same group colors,
   labels unassigned trees **Nessun gruppo**, and shows `-` when all volumes
   in a group are unknown. The table is left-aligned, at most 450 px wide,
   and fills the available width on phones. It has sortable columns but no
   separate search or pagination. Values follow **Filtra** across all tree
   pages; filtering to one or zero categories keeps the summary visible.
   Edits and deletions update both its values and visibility.

   The marked-tree map follows the tables. It is 840 px tall and retains the
   shared `TreePointsMap` basemaps, tools,
   tooltips, and synchronized table/map selection. Trees without valid coordinates remain in
   the table and dendrometric calculations but do not produce map points.
   Its viewport frames the geolocated trees retained by **Filtra**, across
   all table pages, with a 20 px margin and a maximum automatic zoom of 20.
   A changed geographic extent reframes the map; an empty filter result keeps
   the existing view. Pagination and color changes do not move it.
   Trees start colored by species. The palette button switches between species
   and group colors without changing the viewport; the footer displays
   **Colori per specie** or **Colori per gruppo**. The selected mode survives
   filtering and mark edits. Categorical colors stay unchanged across basemaps.

   Below the map, **Riassunto dendrometrico** contains three stacked bar charts
   by five-centimeter diameter class, stacked by species: Numero alberi,
   Volume, and Area basimetrica. The charts reuse Bosco's shared Chart.js data
   builder, responsive side-by-side panel layout, and full-species color
   universe, so a
   species keeps the same color across Bosco, Prelievi, and marks. Mark
   diameters use the same site-wide **Classi diametriche** setting as Bosco and
   Rilevamenti. A tree with unknown height remains in the tree-count and basal-
   area distributions because both use its diameter; its NULL volume
   contributes nothing to the volume chart or total. Basal area is summed from
   each tree's actual diameter, `π × (D/200)²`.

   **Selecting parcels for the summary.** When the intervention has marked
   trees in more than one parcel, the summary shows a **Particelle:** pulldown.
   It defaults to **Tutte**, followed by the parcels in natural order (for
   example `2`, `2a`, `10`). Choosing a parcel restricts the three charts,
   species legend and chart totals to that parcel. The table, its totals, and
   the map continue to show the trees that match **Filtra** across all parcels.

   The pulldown lists every parcel with marks in this intervention, even if
   the current table filter hides all of a parcel's trees. For example, if
   there are marks in parcels `2` and `10`, filtering the table to Faggio
   leaves both parcel choices available. Selecting `2` then summarizes only
   Faggio trees in parcel `2`; selecting **Tutte** summarizes Faggio across
   both parcels. If the chosen parcel has no trees matching Filtra, the
   summary shows its empty state.

   Adding, editing or deleting marks updates this parcel list. The user's
   chosen parcel stays selected as long as it still has marks and there are
   at least two parcels to choose from. If its last mark is removed, the
   selection returns to **Tutte**. With fewer than two marked parcels, the
   pulldown is hidden and the summary uses all trees matching Filtra.

   As in Bosco detail, one species color legend is displayed above the charts.
   It is informational rather than a second set of checkbox filters: the marks
   table's **Filtra** input and the selected parcel determine the visible trees.
   Beneath the charts, the shared Bosco summaries show Alberi totali, Volume
   totale, and the two stacked basal-area lines (Area totale and Diametro
   medio with σ); these totals follow the active filter too.

   The title row carries a standard gray **Esporta** button at the far right. It downloads
   `riassunto_dendrometrico_<item-id>.zip`, containing:

   - `numero_alberi.csv`
   - `volume_m3.csv`
   - `area_basimetrica_m2.csv`

   For N distinct marked parcels with N > 1, the ZIP also contains these same
   three files in each `particella_<name>/` folder, ordered naturally. Thus it
   contains N+1 sets of three tables: the combined set at the top level and
   one set per marked parcel. Folder names are sanitized and disambiguated if
   necessary. Export includes every parcel set regardless of the parcel
   selected for viewing. A single marked parcel retains the original three-
   file archive.

   Each CSV is a matrix with species on rows and a continuous sequence of
   five-centimeter diameter classes on columns; missing combinations are zero.
   Species whose entire row is zero for that metric are omitted. It uses the
   active locale's CSV delimiter and decimal separator. The endpoint reads the
   current diameter-class setting directly, so exported matrix columns use the
   same boundaries as the visible charts. With an active filter,
   the client POSTs the mark row IDs retained by Filtra, so the combined and
   per-parcel tables use the same filtered trees. The sets for all marked
   parcels remain present, including header-only tables for parcels with no
   retained rows. Without a filter it leaves row IDs unspecified and the
   server exports all marks; the endpoint also accepts GET for integrations.

   **Editing and deleting marks.** Each row has a persistent checkbox.
   Clicking a row or its map tree toggles the same selection, displayed with
   an orange map halo. Tree tooltips show the table fields using the shared
   labels and numeric formatting. Selection changes neither the filter nor
   the map view. Readers and closed worksites retain selection for inspection
   without edit/delete actions.

   The header's tri-state checkbox selects all filtered trees across every
   page or clears selection. Shift-click selects a range. With checked rows,
   the toolbar shows their count, **Raggruppa**, **Modifica**,
   **Elimina**, and **Annulla**. Selected-first ordering preserves
   the column sort within each group. Filter changes clear selection; sorting,
   pagination and unchanged refreshes preserve it. **Elimina** always opens
   one confirmation listing all selected marks.

   The server verifies that every selected mark belongs to this intervention
   and that none has changed since it was selected. It refuses deletion in a
   closed worksite. If any check fails, none of the selected marks is deleted.
   Removing a mark does not delete the underlying physical tree when another
   mark or sample measurement still refers to it. Deletion also leaves the
   intervention's lifecycle state unchanged: deleting the last mark does not
   move a `marked` intervention back to `planned`.

   **Modifica** opens the ordinary form for one selected tree and the bulk
   form for several trees. Checkboxes choose whether **Gruppo** or **Operatore** are changed;
   unchecked fields retain their individual values. **Nessun gruppo** explicitly
   clears grouping. Three further options start unchecked:

   - **Ricalcola altezze** uses the active height equation for each tree's actual
     parcel compresa and species. Measured heights (`h_measured=true`) are
     protected; the label shows their count in parentheses. A changed height
     also recalculates volume and mass when a volume equation is available.
   - **Ricalcola volumi** uses the current species equation and stored height.
     If height is missing, it first estimates height using the active regional
     equation. It also updates mass using the current species density.
   - **Ricalcola masse** uses the stored volume and current species density,
     leaving height and volume unchanged. Missing volume remains unavailable.

   Missing equations or unavailable height estimates preserve existing values,
   including nulls; they never introduce a zero height or an artificial zero
   volume. Valid volume equations may return zero. Volume proxies share only
   volume coefficients, never another species' height equation or density.
   Combining these options with metadata edits updates each changed row once.
   Cancel preserves the selection.

   The server accepts only these fields and recalculation options and verifies
   the complete selection and its row versions under the intervention's write lock. A
   closed worksite, missing row or stale version rejects the whole operation.
   Changed rows advance their versions once; unchanged rows remain untouched.
   Recalculation reads one consistent configuration under the equation-edit
   lock. Diameter, measured-height flags, GPS, identity and import fingerprints
   are preserved. Metadata-only edits preserve all stored measurements. When
   volume changes, the intervention total is refreshed once, including
   unselected trees, without changing its state, actual date or edit version.
   Successful batches create one audit event containing each changed tree's ID,
   number and before/after values, together with the resulting parent total.
   A batch that changes no values creates no audit event or version changes.
   On a conflict, the form must be closed and the trees selected again.

   **Updating the display after changes.** Adding or editing a mark, deleting
   one or several marks, and receiving refreshed data update the existing
   table, map and dendrometric summary. This also applies to edits and deletions
   from a tree's map popup. These changes do not rebuild the entire modal.
   The table keeps its sort order, search text and current page, provided that
   page still exists after the change. Sections stay open or closed as the
   user left them. The map keeps its position and zoom when the listed trees'
   geographic bounds stay unchanged.

   The metadata pane and the totals above the table are updated too. The pane
   reports the intervention's marked volume, and the totals above the table
   follow **Filtra**. The charts and their totals follow both **Filtra** and
   **Particelle**. After a deletion, the server response contains both the removed
   mark IDs and the updated intervention record, so the browser can update the
   display without another request for either dataset.

   While the modal is open, the page's regular background refresh also checks
   this intervention's marked-tree dataset, `mark_trees_<id>`. The view listens
   for changes to the browser's cached copy and applies them to the existing
   table, map and summary. Closing the modal or opening another intervention
   removes that listener, so later updates cannot affect a view the user has
   left. If an edit or deletion fails because another user changed the
   record, the server response supplies its current values. The browser puts
   those values in both its cache and the visible table, so the user can
   review them before trying again.

   CSV imports return instructions to reload the affected datasets rather
   than all changed rows. The browser therefore fetches the updated marked-tree
   and intervention datasets, then updates the same table, map and summary.
   Opening a different intervention, editing the intervention itself, or
   opening, closing or reopening its worksite rebuilds the entire modal.

   Deleting the intervention's last mark removes the map and shows the empty
   dendrometric summary. Adding a first mark creates the map again without
   replacing the table. Filtering out all marks also shows an empty summary,
   but keeps the map so the user can restore its points by clearing Filtra.

   Clicking **Importa CSV** opens the shared file-import dialog, identifying
   this intervention as its destination. The CSV is in the shape produced by
   the Ipso mobile PWA:

       Data;Compresa;Particella;Catastrofata;Numero;Genere;D_cm;H_m;H_measured;Lat;Lon;Acc_m;Operatore

   Each row becomes one `tree_mark` row under this `harvest_plan_item`.
   `Compresa`/`Particella` from the CSV must match the item's
   region/parcel (or fall inside its region for region-wide items).
   `H_m` must contain a positive height, including when `H_measured` is false
   because the height was calculated rather than measured. Volume and mass
   are computed server-side via the species-ID-based helper
   (`apps/base/equations.py`) from `(D_cm, H_m, species_id)` plus species
   density. It uses the configured volume coefficients and Tabacchi numeric
   core. If a stored mark has an unknown height, export leaves that field
   blank; it must be filled before importing the CSV.
   `Catastrofata` is ignored at row level (the item's `damaged` flag
   governs).

   **Idempotency:** re-uploading the same CSV is a no-op. The importer
   computes a content fingerprint per row over the parsed field tuple
   (excluding row order) and stores it on `tree_mark.import_fingerprint`;
   a row whose fingerprint already exists under this `harvest_plan_item`
   is skipped. Two slightly different GPS readings of the same tree
   produce two different fingerprints → two rows (intentional).

   If `state = closed`, the `Importa CSV` and `+ Nuovo albero`
   buttons are hidden; an inline banner above the table reads
   "Il cantiere è chiuso, non si possono aggiungere martellate".

3. **A foldable section "Prelievi"** (visible only when `state >= open`).
   The top of the section shows total `volume_actual_m3` so far. Below
   is a sortable-table identical to Prelievi > Interventi but filtered
   client-side to `harvest.harvest_plan_item_id = this`. There is no
   affordance to add harvests here — that is done from the Prelievi
   page (the Cantiere pulldown carries this item once `state = open`).

### Coppice calendar section

Title: Interventi ceduo

This section contains a flat sortable-table of calendar entries for coppice
parcels. It has the same shape and the same affordances as the fustaia
section (`Esporta`, `Importa CSV`, `+ Nuovo intervento`, and edit/trash
icons per row), reusing the same "Add-harvest-plan-item" and "View/edit-harvest-plan-
item" modals.

The sortable table has the following columns: `Anno previsto`, `Anno
effettivo`, `Compresa`, `Particella`, `Superficie totale (ha)`, `Stato`,
`Note`, `Volume effettivo (m³)`, `Superficie intervento (ha)`, `Turno (a)`,
`Altre note`.
- `Superficie totale (ha)` is the cadastral `Parcel.area_ha` and exists for
  visual cross-check against `Superficie intervento (ha)`.
- `Turno (a)` is read from the linked `harvest_detail.interval` via
  `parcel_plan_detail`.
- The Martellate section does not appear in the View/Edit modal for
  coppice-only items; state transitions follow the coppice-only graph
  (planned → open → harvesting → closed), with the same admin-only
  `closed → open` reopen exception. Region-wide damaged/sick items can
  still receive marks from coppice parcels via Ipso import.

### New marked tree modal

Title: Nuovo albero martellato. Similar to "nuovo albero campione"
(see `page-campionamenti.md`) but without L10, ceduo, or PAI fields.

Compresa / Particella prepopulated from the plan item. Fields:
date, numero (defaults to the intervention's max+1 across all operators),
operator, specie (pulldown),
Diam (cm), Alt (m), lat/lng.

This is the Abies manual-entry default. Ipso's field defaults and counter scopes
are defined in its [tree-number contract](ipso-abies.md#tree-number-contract).

New species choices include `Altra conifera` and `Altra latifoglia`, not legacy
`Altro`. A mark already using Altro retains that choice when edited; neither
the UI nor a direct POST can assign Altro to a new tree or change another
species to Altro. Historical CSV/Ipso imports remain compatible. The new
catch-alls initially reference Abete bianco (`Abete`) for `Altra conifera` and
Faggio for `Altra latifoglia`. These are estimates from existing equations,
not new species-specific fits. Coefficients and explicit proxies are editable
in the unified Species popup in Settings. Mass uses the selected species'
current density. Python and the live JS preview resolve the same configured
equation by species ID, so renames never break the association. Historical
`Altro` initially has no equation; missing volume equations show an explicit
unavailable-volume message rather than a zero estimate.

**h auto-population:** `h = a × ln(D) + b` from the single active hypsometric
parameter set, keyed by (region ID, species ID) — served by the `hypso_params`
digest, not a per-plan table (see [`hypsometry.md`](hypsometry.md)). Field
stays editable; operator overrides set `h_measured = true`. If the active set
has no entry for the (region, species) pair — or no set is active — the
operator must enter a positive height manually before saving. The server also
requires height for manual, CSV and Ipso mark imports.
Opening an existing mark preserves its captured height, including an estimated
height; initial autofill only fills a blank field. Editing D recalculates an
unmeasured height using the current equation, while a measured height is retained.
Changing to a species without a height equation clears an obsolete automatic
height and displays a hint. Diameter edits retain a manually measured height.
The hint uses the full form width below the measurement row, wrapping only
when the available screen width requires it.
The Tabacchi proxy does not substitute another species' hypsometric parameters.

Live V/m preview, same pattern as campionamenti: Tabacchi in JS (`volume.js`),
mass derived from the stored 4-dp volume. The server does not trust the preview:
it recomputes volume and mass through the same Python helper used by CSV
imports.

Equation edits/imports leave existing marks and intervention totals unchanged.

Recording a mark always creates a new `tree` row alongside `tree_mark`.

The first mark on a planned intervention writes its automatic state/date
advancement and marked total together: one parent version increment, timestamp
and history event. Imports use the same operation. The parent is locked before
the child write and total calculation; an intervening target/closure change is
rechecked at that boundary.

Later marked-total changes update the parent's `modified_at` without changing
its edit version. A metadata form remains valid and cannot overwrite the live
total. An unchanged total creates no timestamp/history event. No known marked
volumes yields NULL, preserving the distinction from a measured zero.

Submit: "Salva" / "Salva e continua" (batch entry).

## CSV files

CSV validation names the incorrect field and explains its required value.
Messages count the header as row 1, combine scalar problems per row and abort
an invalid file without partial writes. See [CSV imports](csv-imports.md) for
shared diagnostics and the full list of import paths.

### Fustaia plan CSV (e.g., `fustaia.csv`)

Accepts both legacy planning output (`Compresa, Particella, Anno, Prelievo (m³)`)
and Abies export format (display column names). Stored columns:

- `ID` — optional Abies row identity, used when re-importing exported CSVs.
- `Compresa` → region, `Particella` → parcel (`X` = region-wide).
- `Anno` / `Anno previsto` → `year_planned`.
- `Superficie totale (ha)` is exported as a cross-check only; import ignores
  it and keeps `Parcel.area_ha` as the source of truth.
- `Prelievo (m³)` / `Volume previsto (m³)` / legacy `Volume previsto` →
  `volume_planned_m3` (may be empty for region-wide catastrofato). Generic
  `Volume (m³)` is not accepted here because it denotes total stand volume,
  not the harvestable amount.
- `Note` → scanned for `Catastrofato`/`Fitosanitario`/`PSR` to set boolean
  flags. Required for region-wide rows.
- `Altre note` → `harvest_plan_item.note` in Abies exports.

Delimiter: `;` or `,` (auto-detected). Decimal: `,` or `.`. UTF-8 ± BOM.

### Ceduo plan CSV (e.g., `ceduo.csv`)

Accepts both legacy planning output and Abies export format. Stored columns:

- `ID` — optional Abies row identity, used when re-importing exported CSVs.
- `Anno` / `Anno previsto` → `year_planned`.
- `Compresa`, `Particella` — as fustaia.
- `Superficie intervento (ha)` → `intervention_area_ha`.
  After cutting, the actual area can be saved in the same intervention field.
  Bosco uses that area for the historical yield of linked coppice cuts.
- `Turno (a)` → `harvest_detail.interval` (warns on inconsistent
  values across rows for the same parcel).
- `Altre note` / `Note` → `harvest_plan_item.note`. **Disambiguation:**
  if headers include `Altre note` (Abies export), that is the free-text
  note and `Note` is the flag string; if only `Note` is present,
  it is treated as free-text with no flag inference.

`Superficie totale (ha)` is cross-check only (not stored).
`volume_planned_m3` stays NULL for coppice items.

Same delimiter / decimal / encoding rules as fustaia.

### Import flow

1. Resolve every (Compresa, Particella) and (compresa, genere)
   lookup. Any unresolved lookup aborts the file import.
2. Widen the plan's `year_start`/`year_end` to cover any new years
   in the imported CSV.
3. For each coppice parcel that appears in `ceduo.csv`, create one
   `harvest_detail` (interval = `Turno`) and one `parcel_plan_detail`
   linking the parcel to it. Within a plan, deduplicate
   `harvest_detail` rows on `(description, interval)` — coppice
   parcels with the same rotation share a single `harvest_detail_id`.
   Fustaia parcels do not get a `harvest_detail`/`parcel_plan_detail`
   row in v1 (no instructions or interval to record).
4. For each row in either schedule, create or update a
   `harvest_plan_item`. If an Abies-exported `ID` belongs to the target plan,
   that exact row is updated; if the `ID` is absent, imports keep the legacy
   upsert key (`plan`, parcel or region, planned year). Exported rows copied
   into a different plan are matched on the full imported row content, so
   repeated imports remain idempotent without collapsing distinct rows that
   share the same year and parcel/region. Fustaia rows set
   `volume_planned_m3`; coppice rows set `intervention_area_ha` and `note`
   and leave `volume_*` NULL.

## URL parameters

- Path: `/piano-di-taglio`
- Query parameters:
  - `p=N` — id of the plan being viewed. Absent → the plan with the most
    recent `year_start` (latest-defined plan).
  - `o=...` — which calendar sections are open. Token string (order
    irrelevant): `f` = Calendario fustaia, `c` = Calendario ceduo.
    Absent → default (`f`). Explicit empty (`?o=`) → both closed.
  - `i=N` — id of the harvest_plan_item whose view/edit modal is
    open. When set, the modal opens on page load and takes precedence
    over `o=` for scroll restoration. Closing the modal removes
    the parameter (via `pushState`).
  - Per-section sortable-table state, prefixed by section letter
    (`f` = fustaia, `c` = ceduo):
    - `ff=` / `cf=` — URL-encoded search-box filter.
    - `fsc=N` / `csc=N` — sort column index.
    - `fso=0|1` / `cso=0|1` — sort order (0 = ascending, 1 = descending).
    Default sort for both sections: `Anno previsto` ascending, then
    `Compresa` + `Particella` in natural order.

## Data tables

Page-level digests (loaded eagerly on first navigation; client-side
filtering after that):

- `harvest_plans.json`
- `harvest_plan_items.json`
- `hypso_params.json` (reused from `page-impostazioni.md`; the "Nuovo albero
  martellato" form auto-populates h from it — see `hypsometry.md`)
- `species.json` (reused from `campionamenti.md`)
- `prelievi.json` (reused from `prelievi.md`; the View/Edit modal's
  Prelievi sub-section filters it client-side by
  `harvest_plan_item_id`)

Per-item digest (lazy-loaded when the View/Edit modal opens for a
given `harvest_plan_item_id`):

- `mark_trees_<harvest_plan_item_id>.json`

### Cache invalidation

| Write | Digests marked stale | Optimistic client patch |
|---|---|---|
| Plan save (create/update) | `harvest_plans`, `audit`, `future_production` | `harvest_plans` via `patches` |
| Plan delete | `harvest_plans`, `harvest_plan_items`, `audit`, `future_production` | `harvest_plans` (row removed); items force-refreshed via `cache.load` |
| Plan CSV import | `harvest_plans`, `harvest_plan_items`, `audit`, `future_production` | Both force-refreshed via `cache.load` (bulk path) |
| Item save (create/update, opening corrections) | `harvest_plan_items`, `audit`, `future_production` | `harvest_plan_items` via `patches` |
| Item delete | `harvest_plan_items`, `audit`, `future_production` | `harvest_plan_items` (row removed) |
| Transition save (Apri/Chiudi/Riapri) | `harvest_plan_items`, `audit`, `future_production` | `harvest_plan_items` via `patches` |
| Harvest save (from Prelievi page) | `prelievi`, `harvest_plan_items`, `audit` | `harvest_plan_items` via `patches` (cross-domain) |
| Mark save/delete | `mark_trees_<item-id>`, `harvest_plan_items`, `future_production`, `audit` | Mark row via `patches`/`deletes`; materialized item via `patches` |
| Mark bulk edit / recalculation | `mark_trees_<item-id>`, `audit`; also `harvest_plan_items`, `future_production` when volume changes | Changed marks and any updated parent total via `patches`; other dependencies invalidated |
| Mark CSV import | same as mark save/delete | Affected mark/item caches force-refreshed (bulk path) |
| Species save (Impostazioni) | all existing `mark_trees_*` plus shared species/Bosco/Prelievi digests and `audit` | Full `mark_trees_*` cache family evicted |
| Parcel metadata save (Bosco) | `parcels`, `harvest_plan_items`, `future_production`, `audit` | `parcels` patched; plan-item and future caches evicted |
| Diameter-class setting save (Impostazioni) | all existing `mark_trees_*`, `parcel_dendrometry`, all existing `sampled_trees_*`, `audit` | Full affected chart-cache families evicted; lazy regeneration on next open |

`harvest_plan_item.volume_actual_m3` and `volume_marked_m3` are
materialized aggregates updated in the write path (not computed at
digest-generation time). See `database.md` "Harvest plan item
materialization" for the full chain.

### `harvest_plans.json`

Populates the Piano pulldown. Invalidated on `harvest_plan` writes.

Columns: `row_id`, `version`, `Nome`, `Descrizione`, `Anno inizio`,
`Anno fine`. Sorted by `Anno inizio` descending.

### `harvest_plan_items.json`

Both calendar tables. Invalidated on `harvest_plan_item`, `tree_mark`,
`harvest`, `harvest_species`, and `harvest_transition` writes (see the
materialization chain in `database.md`).

Columns: `row_id`, `version`, `Piano`, `Anno previsto`, `Anno effettivo`,
`Compresa`, `Particella`, `Superficie totale (ha)`, `Tipo`, `Coppice`,
`Stato`, `Note`, `Volume previsto (m³)`, `Volume martellato (m³)`,
`Volume effettivo (m³)`, `Superficie intervento (ha)`, `Turno (a)`,
`Altre note`.
Sorted by `Anno previsto`, then natural-order on `Compresa` +
`Particella`.

`Piano` carries `harvest_plan.id` for client-side filtering. `Coppice` is
the stable boolean derived from `parcel.eclass.coppice`; `Tipo` is the
localized display label derived from the same value. Region-wide items
(`parcel_id IS NULL`) get `Tipo = ""`, `Coppice = null`, and land in the
fustaia section. `Stato` is the human label of `harvest_plan_item.state`
(see "View/edit-harvest-plan-item modal" above for the values).

The materialized `Volume martellato (m³)` / `Volume effettivo (m³)` columns
remove the need to compute the calendar's totals client-side from
`tree_mark` or `harvest`. `Note` is the comma-joined boolean-flag
string described in the calendar table above.

### `hypso_params.json` (reused)

The single active hypsometric parameter set, served by Impostazioni and
documented in [`hypsometry.md`](hypsometry.md). The "Nuovo albero martellato"
form builds a lookup keyed by hidden `(region_id, species_id)` to auto-populate `h_m` from
`D`. Tiny by construction (≤ regions × species rows), so eager loading is
cheap.

### `mark_trees_<harvest_plan_item_id>.json` (per-item, lazy)

`tree_mark` rows for one harvest_plan_item. Pattern mirrors campionamenti's
`sampled_trees_<survey_id>` digest. Invalidated on `tree_mark` writes
that touch this item, species-name changes, and diameter-class setting changes.
The digest carries top-level `diameter_class_mode` metadata so its lazy-loaded
chart uses the same convention that produced server exports. Setting/species
responses evict existing `mark_trees_*` client entries, and the next modal open
regenerates them on demand.

Columns: `row_id`, `version`, `Data`, `Particella`, `Numero`, `Specie`, `D (cm)`,
`h (m)`, `h misurata`, `V (m³)`, `m (q)`, `Lat`, `Lon`, `Acc. (m)`,
`Operatore`. Height and accuracy are nullable and are displayed as `-` when
missing from the HTML table. Their CSV fields are empty rather than containing
that display placeholder.

`Particella` carries `tree_mark.parcel.name`. The client displays it in the
table and map tooltip only for region-wide plan items and hides the redundant
field for parcel-scoped items.

The browser aggregates the filtered rows in this digest for the map and
`Riassunto dendrometrico`; no second dendrometry digest is generated. The ZIP
endpoint (`/api/piano-di-taglio/mark/dendrometry/export/<item-id>/`) queries the
same `tree_mark` records, optionally restricted by POSTed `row_ids`, and uses
the shared server-side diameter-class and basal-area functions. Multi-parcel
exports discover the complete marking's parcels before applying row-ID filters
and group the retained trees by parcel. All sets in one ZIP use a single
snapshot of the current diameter-class setting.
Sorted by `Numero` ascending.

Martellate and free surveys both mount the shared `TreeDetail` controller,
which composes `TreePointsMap` with the reusable dendrometry renderers. Bosco
detail pages consume those same graph renderers directly, preserving their
chart layout, colors, legend, and summary calculations across all three uses.
The Intervento view enables TreeDetail's optional parcel summary selector;
free-survey consumers retain the combined summary.

`Numero` is stored on `tree_mark.number`. `h misurata`
carries the boolean `h_measured`, rendered in the table as a small
filled / outlined dot.

Preserved trees (trees with current non-null `tree_sample.preserved_number`)
cannot become tree_marks (a mark form rejects them); no client-side filtering
is needed.
