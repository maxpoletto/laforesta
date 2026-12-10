# Cartography implementation plan

This temporary plan consolidates the agreed map improvements and the review of
shared map infrastructure. It remains available for editing and review. It
describes intended work; the permanent documentation continues to describe the
implemented system. Each implementation commit updates the relevant permanent
references. This plan remains available for review after implementation.

## Scope and decisions

The work covers Bosco, Settings > Cartografia and the shared map stack used by
Abies and Ipso. The principal goals are predictable geometry editing, usable
lists with many drawings, consistent rendering and safe concurrent work.

The original requests are accounted for as follows:

| Request | Agreed result |
| --- | --- |
| 1. Bosco ruler drawing order | Measurement lines, points and labels appear above all geographic features. |
| 2. Selection and list scrolling | Selecting a feature on the map reveals its row in the corresponding list. |
| 3. Sidebar name filters | Each parcel, road and drawing list has its own name filter. |
| 4. Parcel line tool | Confini supports adding lines as well as polygons. |
| 5. Road line tool | Punti supports adding lines to the road being edited. |
| 6. Road split tool | A road can be split temporarily so an unwanted part can be removed. |
| 7. Thinning | Roads and drawings support thinning; parcel thinning is deferred. |
| 8. Split behavior | Splitting removes the chosen vertex and retains both disconnected results visibly. |
| 9. Editing selection | All edited parts stay yellow; part and vertex selection control the handles. |
| 10. Road click targets | Roads have a wider clickable area without a wider visible stroke. |
| Concurrent editing | A renewable per-compresa lease protects edits; entering an edit fetches current data. |
| Working subsets | Row checkboxes choose a subset; Visibili hides and restores it. A tri-state checkbox changes matching rows. |
| Implementation consistency | Geographic paths use Canvas, with a thorough review of duplication and divergent behavior across the map stack. |
| Terrain dependencies and retention | Reuse valid elevation products independently of feature edits, refresh map-derived data separately and shorten superseded-product retention. |

There is no change to the parcel-based geographic model or the explicit Save
step. A compresa has no separate boundary polygon. A saved road remains one
LineString. Parcel topology and shared-boundary validation remain authoritative
on the server. Full browser-crash draft recovery and automatic geometry merging
are outside this work.

## Rendering and map interaction

### Canvas and layer order

Geographic vector paths use Leaflet Canvas in Bosco, Cartografia, Ipso and the
other Abies maps. This includes editing previews. Draggable vertex handles
remain Leaflet markers. Raster tiles, print graphics and SVG control icons
retain the rendering appropriate to their purpose.

The shared infrastructure defines the ordering of geographic layers, editing
previews, editing handles and measurements. Measurements are above all of
these geographic elements, including selected roads and vertex handles. Map
controls and application modals remain above the map content.

The ruler uses an explicit high pane for its lines, points and distance labels.
Its geometry and labels do not capture pointer events. Bringing a selected
feature to the front, toggling a layer or changing the basemap cannot obscure
the measurement. This applies to every map that enables the shared ruler.

Roads use a shared Canvas renderer configuration with extra hit tolerance.
The visible stroke keeps its current width. Renderers are reused within a map
and pane, rather than created per feature. The tolerance is expressed in CSS
pixels and checked on desktop and touch screens. Enlarging road hit targets
does not enlarge parcel hit targets.

There is one click-ownership rule: while the ruler is active, feature and
editing-handle clicks add a measurement point instead of selecting or editing
geometry. Each physical click reaches the ruler once. When the ruler is off,
road selection and the existing Bosco road-details modal work normally.

### Editing selection

All components of the feature being edited use the shared yellow editing
style, including inactive components. Selecting a component changes its
handles, not whether its geometry is visible. Automatically affected neighboring
parcel boundaries retain their shared-boundary highlighting.

When no sketching or endpoint-joining tool owns the click:

- Clicking the background clears the active component and vertex. The edited
  geometry remains visible in yellow.
- Clicking a component shows all its vertex handles, with no vertex selected.
- Clicking a vertex shows that component's handles and selects the vertex.
- Clicking another published feature does not silently replace the current
  unsaved edit.

While Linea or Poligono is active, background clicks continue to place vertices.
Endpoint joining, Segui confine and ruler mode retain their explicit click
workflows. Switching the active component never discards another component.

## Sidebar lists and working subsets

### Filtering and revealing a selection

Particelle, Strade and Disegni each have a compact Filtra input above the list.
Matching is case-insensitive and searches the displayed name. A filter affects
only the list; it does not hide geometry or change the working subset. An
empty result has a localized message distinct from an empty source list.

Selecting a feature on the map clears its list's filter if necessary, expands
Disegni if it is collapsed and scrolls that list just enough to reveal the row.
The page and map viewport do not jump. Other lists keep their filters and scroll
positions. Rows continue to use natural parcel ordering and the existing
six-row maximum, typography and shared map-list sizing.

List and visibility state are keyed by stable feature IDs. Renaming an item
does not lose its selection or visibility choices. Selecting a hidden row in
the list does not silently turn its visibility on.

### Group visibility and individual choices

Each list has two independent kinds of state:

- The labelled Visibili switch enables or temporarily hides the whole group.
- Each row's checkbox determines whether that item belongs to the visible subset.

An item is displayed when both its group and its individual checkbox are enabled.
The Visibili switch never rewrites individual choices. While a group is hidden,
the individual controls retain their state and are greyed out.

A tri-state checkbox above each list includes or excludes matching rows. Its
label is Tutti with no filter, or Tutti i risultati while filtering. The count
always reports the chosen subset across the whole list. The filters use shared
form input styling. The drawings menu offers Elimina tutti i disegni…, whose
confirmation counts all drawings, including hidden and filtered-out items.

For example, with fifty drawings, the operator clears the header checkbox,
enables four row checkboxes, then uses Visibili to hide and restore those four.
Parcels and roads behave identically. No visibility action deletes or modifies
map data.

All groups and individual checkboxes start enabled, preserving the editor's
initial display. Filters, group state, individual choices and scroll positions
survive workspace refreshes and in-app navigation in the same tab, per compresa. A full
page reload may reset this transient state. A new item starts individually
enabled and respects its group's current visibility. Deleted IDs are removed
from the saved choices.

Filters and reference-layer visibility remain usable during geometry editing.
The active editing preview remains visible independently of these reference
layers. Selecting a different feature for editing still requires saving or
canceling the current edit. This allows the operator to compare a working set
without destroying the draft.

## Geometry tools and validation

### Tool availability

| Tool | Parcel boundaries | Road points | Drawing |
| --- | --- | --- | --- |
| Linea | Yes | Yes | Yes |
| Poligono | Yes | No | Yes |
| Riduci vertici | No | Selected line | Selected line or polygon |
| Unisci estremi | Points and line endpoints | Points and line endpoints; no polygon closure | Points and line endpoints |
| Interrompi al vertice | Polygon vertex or interior line vertex | Interior line vertex | Polygon vertex or interior line vertex |
| Trash with a selected vertex | Existing shared-boundary and vertex rules | Remove vertex | Remove vertex |
| Trash with only a component selected | Remove the selected polygon, line or point | Remove the selected line or point | Remove the selected component |
| Undo | Last ten actions | Last ten actions | Last ten actions |

The toolbar keeps the agreed order: line, polygon, thinning, join, split,
delete, undo, a small gap, cancel and submit. Inapplicable tools are hidden or
disabled using the existing conventions and explanatory tooltips.

New lines are added to the current edit. Finishing a line does not create an
unrelated drawing or open the Nuovo disegno naming modal. In Confini, lines
can be joined to other lines or closed into a parcel polygon. Existing shared
vertices, snapping, Segui confine and topology protections remain available
where applicable. Parcel thinning is deliberately unavailable.

### Splitting and removing components

Splitting an interior line vertex removes that vertex. The vertices before it
form one component and those after it form another, in their original order.
A component with one remaining vertex becomes a Point. Thus splitting the
middle vertex of a three-vertex line produces two distinct points. A line
endpoint cannot be split.

Both results stay visible in yellow. One result is selected deterministically
and shows its handles; clicking the other selects it. Splitting a polygon
continues to remove the chosen vertex and leave an open contour. The normal
shared-boundary protections still apply to parcel edits.

In road editing, selecting a component without selecting a vertex enables
trash for that component. This makes cut-and-discard possible without removing
every vertex individually. With a vertex selected, trash acts on that vertex.
Line endpoints remain removable, a segment can become a point, and a point can
be removed. Parcel polygons, including their holes, use the same trash tool
when selected as a whole. Saving a parcel in use still requires a polygon.

Splitting, removing a component, joining, moving, inserting and thinning each
use the same ten-action undo history. Coordinates and associated GPS accuracy
and notes stay aligned. Undo restores the geometry, component selection and
metadata; it also restores all affected parcel boundaries for a shared edit.

### Thinning and saving

Road thinning reuses the drawing algorithm. Each press increases the minimum
spacing by 5 m and recomputes from the original vertices of that reduction
sequence. Line endpoints are retained. A geometry change or a different
component starts a new sequence, and undo restores the preceding result.
Distances continue to use WGS84 geodesic measurements.

Temporary road edits may contain several lines and points. Saving a nonempty
road requires exactly one valid LineString. Extra components cause an
actionable validation error, for example: "La strada deve essere composta da
una sola linea. Unisci o elimina le parti separate." The draft stays open;
Abies never silently selects one component or discards the others. Client and
server enforce the same rule. The UI permits the save attempt to explain the
problem rather than leaving an unexplained unavailable button.

Parcel saving retains the confirmation "Solo i poligoni verranno salvati.
Continuare?" for open components. A parcel with dependent records must retain
at least one valid polygon. Empty-feature deletion keeps the existing
confirmation and dependency protections. Invalid saves preserve the current
published geometry and the local draft.

## Concurrent editing and freshness

### Per-compresa lease

One active editing session holds a renewable lease for a compresa. Other users
can browse its map and lists, but cannot begin a conflicting cartographic edit.
Different comprese can be edited concurrently. Separate tabs of the same user
are separate editing sessions and cannot accidentally share ownership.

The lease lives in SQLite and works across Gunicorn processes. A small lease
record stores the compresa, owner, an unpredictable session token and expiry.
There is at most one record per compresa. Acquire, renewal, release and saves
use short database write transactions. No SQLite transaction or database lock
remains open while the operator edits.

The initial renewal interval is 30 seconds and expiry is five minutes, using
server time. Renewal requires the current, unexpired token and owner. An
expired lease can be replaced atomically without a cleanup job. A late renewal
or release from an old session cannot affect a replacement lease. Lease
bookkeeping is transient operational state and does not create audit-history
entries every 30 seconds; accepted domain edits keep their existing audits.

### Entering an edit always reads current data

Simply opening Cartografia or selecting a feature acquires no lease. Entering
Confini, Punti, Modifica or Proprietà acquires the lease and returns current
data before the client constructs the edit. New drawings and parcel/road
promotion are protected too.

The server acquires ownership and reads the relevant workspace in the same
short transaction. The response includes current geometry, properties, stable
IDs and the existing edit/review versions. The browser never starts an edit
from its old cache and waits until Save to discover that it was stale.

For example: u1 and u2 have Cartografia open. U2 edits road A and saves. U1
then selects the previously loaded road A and clicks Punti. U1 receives the
saved geometry before the edit opens. The refreshed workspace also updates
the map and lists while preserving the viewport and local list state. A
renamed target is resolved by ID; a deleted target produces an explanation
and refreshed list. A brief status can explain that newer data was loaded,
without an extra confirmation modal.

If another session owns the lease, the response identifies its owner and
explains that this compresa is being edited. It does not open a stale editor.
A later attempt checks again and obtains fresh data. Browsing tabs do not
need to poll the entire workspace continuously to provide this guarantee.

### Saves, other entry points and lifecycle

Every protected mutation verifies ownership and expiry under the same short
write lock as its version checks and domain changes. Existing road/drawing
versions and parcel boundary review tokens remain required. A lease does not
replace optimistic locking or authoritative geometry validation.

The guard covers parcel, road and drawing creation, properties, geometry,
promotion, imports, deletion and bulk drawing cleanup, as well as compresa
changes that would invalidate the edit. Parcel-property forms in Bosco use
the same lease service and fresh-form workflow. A direct API call cannot
bypass the guard. One-shot mutations use the same atomic check and briefly
acquire ownership when no long-lived edit exists.

Field recording, staging Ipso uploads, reading source walks or surveys, map
viewing and derived terrain/satellite processing remain available. Turning a
source walk or survey into a drawing is a cartographic mutation and is guarded.
Staging or inspecting files need not hold the compresa lease. Final validation
still checks dependencies created while an operator was editing.

A successful final save releases the lease in the same transaction. Cancel
releases it after the existing discard confirmation. A failed save keeps the
draft and permits renewal. Finishing an added line or canceling only a sketch
does not end the enclosing edit or release its lease.

An in-memory draft and its lease remain associated while navigating within
the app. Heartbeat ownership belongs to that editing session, not a particular
map component. Full tab closure or a crash stops renewal; a best-effort release
on exit is only an optimization. Expiry provides recovery if no release arrives.

After a network interruption or suspended tab, the client rechecks ownership
before permitting a save. Failure to confirm the lease produces a prominent
status and preserves local work. An expired lease can be reacquired for the
existing draft only if its relevant baseline versions are unchanged. If newer
edits exist, the client keeps the draft and explains the conflict; it never
silently replaces local work or applies a new version token to old geometry.
Restarting from current data requires an explicit discard decision. Automatic
merging and durable local draft storage are separate follow-up work.

The endpoints use existing authentication, writer permissions, CSRF protection
and request conventions. Tokens are bound to both owner and compresa. Retries
are idempotent, but a replayed acquisition or renewal response cannot be taken
as proof of current ownership after expiry. Lease checks remain authoritative
on every save. Lease failures use a recognizable conflict response and the
standard inline form/editor error presentation.

## Terrain dependencies, reuse and retention

This extension separates the expensive elevation products from the editable
map. Hillshade and print context have independent revisions. The proposed
short retention period below is an in-flight-request buffer, not map history.

### Current coupling to remove

`terrain_products.inputs()` includes map-feature versions and requested bounds
in the terrain fingerprint. `terrain_builder.build()` rebuilds the regional
tile pyramid and contours when that fingerprint changes. Its print-context
file also carries parcel-dependent metadata. Road elevations require that same
fingerprint to match, so an ordinary geometry edit can temporarily make valid
elevation data unavailable.

Cartography writes queue refreshes immediately; the worker checks queued jobs
every two seconds while idle. This responsiveness is useful. The problem is
the amount of work attributed to an edit, rather than the polling interval.
The queue can still coalesce edits and promptly update derived map data without
regenerating unchanged hillshade or contours.

### Separate dependencies

| Product | Relevant inputs | Effect of a feature edit inside prepared coverage |
| --- | --- | --- |
| Hillshade tiles and thumbnails | Numerical elevation sources and their interpretation/priority, processing grid, prepared extent, hillshade settings and pipeline version | Reuse unchanged products. |
| Contours | Numerical elevation inputs, prepared extent, contour interval/simplification and pipeline version | Reuse unchanged contours. |
| External road/water context | Prepared vector extent, provider snapshot and vector-processing settings | Reuse coverage that still contains the request. |
| Print-map metadata | Current parcel geometry, names, framing and selected terrain/vector products | Refresh the small metadata snapshot; reuse the underlying vectors. |
| Parcel masks and satellite statistics | Current parcel identities/geometries, imagery grid and acquisition data | Update affected masks/statistics without rebuilding LiDAR products or redownloading covered imagery. |
| Road length and elevation profile | Current road geometry and the published numerical elevation inputs | Recompute for a changed road or changed elevation inputs, using available published terrain. |

Feature row versions remain important for edit concurrency, but are not inputs
to hillshade or contour generation. An ordinary rename, road-type change,
parcel reshape or deletion cannot invalidate elevation pixels by itself.

Terrain fingerprints use source checksums, CRS and georeferencing overrides,
NoData interpretation, source ordering/overlap choices and the numerical
settings relevant to the product. A dataset revision UUID or attribution-only
edit does not by itself require numerical processing. Changes outside a
product's prepared extent do not invalidate it. Source interpretation and
source priority changes inside that extent do.

### Requested extent and prepared coverage

The requested extent continues to include published parcels and roads with
the existing 500 m terrain margin. Drawings do not enlarge it. The prepared
extent records the area for which the published products have been built.
These rectangles are related but need not be equal.

When the requested rectangle is contained in the prepared extent and the
relevant elevation inputs/settings are unchanged, reuse the existing hillshade
and contour products. This includes a smaller request after moving or deleting
an outer feature. Do not trim the products automatically. Later growth within
the retained extent can reuse them again.

Expansion beyond prepared coverage builds a new extent containing both the
old prepared area and the new request, aligned to the processing grid. Reuse
accepted sources and prepared numerical caches. Existing satellite missing-
rectangle acquisition remains selective; this change does not justify
redownloading existing imagery. An elevation-source or numerical-processing
change rebuilds its affected products even if the rectangle is unchanged.

Containment uses the actual processing-grid bounds and resolution-aware
rounding. It is distinct from valid-data coverage: a 1 m source can have holes
inside its prepared rectangle. Known NoData gaps remain transparent over Topo;
they do not cause an endless rebuild loop or become filled by the 10 m layer.
Accepting a source that fills such gaps changes the elevation inputs and does
cause processing. Sources are compared over the retained prepared extent,
not just a newly shrunken request.

An empty request causes no terrain build. A missing or corrupt required
product is rebuilt even when its input fingerprint is unchanged. A manual
Aggiorna strati request checks freshness, missing files and scheduled source
work; it does not force regeneration of otherwise valid terrain tiles.

### Storage, publication and derived map data

Use independent immutable identities and storage for hillshade products and
print context. A compresa's catalog references the current products; its own
ETag is not a shared revision ID for all of them. Each hillshade resolution
has its own product ID and tile URL prefix, so changing 1 m data need not
replace the 10 m layer. Geometry-only edits within coverage retain all
hillshade product IDs and tile URLs: no new gigabyte directory, tile copying
or relinking is needed. Source rasters and prepared numerical caches keep
their current checksum-based reuse.

Product directories are keyed by product identity, independently of catalog
changes. Print descriptors reference existing contour/vector resources and
do not contain copies of hillshade directories. Active references are explicit
so cleanup can distinguish an old product still in use from an orphan.

The print-context revision identifies its geometry-dependent metadata and
references reusable contour and external-vector resources. A lightweight
descriptor identifies current parcel/road geometry, names, framing and those
resources. The existing shared cache loads them independently. Map edits
update the print descriptor and relevant geometry without rewriting the tile
tree or tracing contours again. A label/attribution-only change likewise
refreshes display metadata rather than elevation samples.

Each expensive product records its own dependencies. A contour-setting change
produces new contours and a new print-context reference, while retaining the
existing hillshade products. A road edit inside prepared coverage changes
the relevant map/print geometry state, while retaining hillshade and contours.
This separation does not require a generic content store or a separate worker
for every artifact: the existing coordinator can publish independent products
and update their references.

New products are staged, validated and made durable before their active
database pointers change. Publication rechecks the numerical dependencies and
whether the candidate extent still covers the current request. A feature edit
inside that coverage does not reject a perfectly usable terrain build; a newer
source choice or a request outside the candidate extent does. Geometry-derived
metadata is published only for its matching geometry snapshot. A further edit
keeps that lightweight work pending without discarding reusable terrain.

Atomicity applies to each complete product and to the references returned in
one catalog snapshot. It does not mean rebuilding or advancing every product
together. A print descriptor references a complete, compatible contour product;
independently visible hillshade need not wait for unrelated print work. Reader
APIs never expose half-written products.

Print generation pins the geometry snapshot and the chosen print/context
resources together. A reused larger terrain extent must not leave an old
parcel bbox, name or geometry hash in the print descriptor. An intervening map
edit causes a controlled refresh/retry, rather than mixed old/new print inputs.
Printing uses its own catalog reference rather than the hillshade revision
currently displayed on the map.

Road profiles use the numerical source selection belonging to published
elevation products. They must not sample an unpublished source selection.
Editing another feature does not remove otherwise valid road elevations.
Published elevation changes invalidate the profile data, as already required;
cached responses continue to use the shared conditional-fetch protocol.

Refresh scheduling and completion use these separate dependency checks.
Updating geometry-dependent data can still be queued promptly after Save,
but must not create repeated terrain jobs because a blanket map-version hash
differs. The existing hourly consistency check repairs missed work. The UI
reports pending derived work accurately while retaining usable hillshade.

### Conditional catalog checks and selective refresh

The small per-compresa catalog supports ETag/If-None-Match through the existing
shared cache conventions. It advertises independent identities for each
hillshade layer and for print context, including the geometry identity needed
for print consistency. The response describes one coherent set of references
to complete resources. The current catalog always returns 200; adding an ETag
is part of this work.

On 304, preserve all loaded resources. On 200, compare the product identities
with the preceding catalog and update only the changed resources. A 200 is
also normal on first load and is not an instruction to flush every cache.
For example:

| Catalog difference | Client action |
| --- | --- |
| Print/map geometry changed; hillshade IDs unchanged | Refresh affected print/geometry data and preserve both LiDAR tile layers. |
| Only the 1 m hillshade product changed | Replace that layer with its new URL prefix; preserve 10 m tiles. |
| Contours changed; hillshade IDs unchanged | Refresh print context/contours; preserve hillshade tiles. |
| Only credits or display metadata changed | Update labels/credits without discarding unchanged image tiles. |
| No resource identities changed | Keep loaded resources, even if the catalog was returned as 200. |

Check the catalog on map entry and resume, before starting an edit or print,
and when requests indicate an expired product. The edit-entry request may
return the same current references rather than require a duplicate fetch.
Coalesce concurrent checks. No catalog request is needed before each tile.
If proactive refresh while an unchanged map remains open is desired, it can
use a shared, throttled catalog check; correctness does not depend on a timer.

Replacing a Leaflet layer discards its old in-memory tiles. Its new product ID
changes the tile URLs, so old browser HTTP-cache entries cannot substitute
old imagery for the new product. JavaScript need not clear the browser's
whole cache. Print-context invalidation similarly targets the changed cached
resource, without flushing unrelated map data or unsaved geometry. HTTP/network
errors are not treated as changed catalogs.

### Retention and expired-product recovery

Superseded products need no multi-hour retention for correctness. The proposed
grace is ten minutes, enough to let ordinary in-flight map and print requests
finish. A small cleanup check runs every five minutes within the existing
worker loop/progress checks, independently of the hourly full consistency
scan. Physical removal normally occurs ten to fifteen minutes after a product
is superseded and its last active reference is released. A stopped or blocked
worker can delay it. The grace is not a strict disk quota.

Active products are retained regardless of age. Cleanup removes only
unreferenced superseded products and abandoned completed candidates. It never
removes accepted sources, an active build or products referenced by an active
print descriptor. An old contour product still used by current print context
remains live even after a newer hillshade product has been published. Candidate
cleanup uses the short grace after establishing that the candidate is not in use.

Do not add a count limit that can unexpectedly defeat the grace period. First
remove rebuild churn and measure active, superseded and orphaned product sizes.
If a storage budget is needed later, its policy must distinguish derived data
from accepted source rasters and specify how clients recover from early
eviction. Satellite revision retention remains independent; this change does
not silently shorten its current lifetime.

Do not force a browser-page reload to reclaim products. It would risk the
long-running drafts that the edit lease protects. MapCommon already reloads
the terrain catalog after tile errors; extend and test that common recovery
path alongside the proactive lifecycle checks above.

When an old revision is unavailable, refresh the small catalog and replace the
affected layer with the current product of the same resolution. Preserve
center, zoom, basemap choice, list state, selection and unsaved geometry. Only
the geographic layer is replaced. Expired print context is refreshed before
generation; do not silently switch sources halfway through a print snapshot.

Tile errors can also mean network trouble or corruption. Coalesce retries,
avoid loops when the catalog still advertises the same broken revision, and
fall back visibly to Topo when no usable terrain is available. Keep the 1 m
and 10 m choices separate. A long-suspended tab must recover after the grace
period, without requiring old revisions to live as long as every open tab.

### Transition from existing products

Existing source rasters, prepared caches and complete terrain directories are
reusable inputs. Do not force every compresa through a new full build merely
to remove geometry from its fingerprint. Where stored manifests and accepted
dataset records establish the numerical source selection, build the separated
descriptors around the existing immutable products and validate them. Missing
or insufficient dependency metadata requires rebuilding only the affected
product set. Apply the shorter cleanup policy after the active references and
expiry recovery path are in place.

## Review of the entire map stack

### Inventory and scope

The review traces complete paths from stored data through serving, caching,
map rendering and interaction. It includes these areas:

| Area | Principal implementations |
| --- | --- |
| Shared browser maps | `map-common.js`, `parcel-map.js`, `map-tools.js`, `map-palette.js`, map CSS, `geo.js`, `geodesy.js`, `tree-points-map.js` |
| Bosco | `bosco.js`, `bosco-roads.js`, satellite overlays, road details, parcel metadata, observation/photo maps and print modules |
| Cartografia | `cartography.js`, `cartography-map.js`, `drawing-parts.js`, `draft-edits.js`, boundary helpers, import and terrain preview maps |
| Campionamenti | `griglie-map.js`, `rilevamenti-map.js`, `grid-planner.js` and shared tree-detail maps |
| Other Abies consumers | Maps embedded in marking, planning and detail workflows through shared components |
| Ipso | PWA `map.js`, `map-layers.js`, shared geometry/palette dependencies, map settings and offline bundle declarations |
| Server geometry and serving | `map_data.py`, parcel metadata/geometry services, cartography/import/boundary endpoints and digest invalidation |
| Geographic products | Terrain catalogs/tiles, road elevation data, satellite layers and printable map context at their integration boundaries |

The audit covers the entire stack. Terrain invalidation and print dependency
separation are explicitly in scope as described above; working raster and
import algorithms are reused. Any larger unrelated redesign is recorded
separately with its consequences rather than silently added to these changes.

### Questions to answer

- Are pane ordering, renderer choice, road hit tolerance, selection styles and
  click ownership defined once and used by every relevant consumer?
- Are ordinary and basemap-dependent colors resolved through the named shared
  palette? Are visual differences deliberate, such as Bosco metric fills?
- Are tooltip construction, road labels, stable identities, framing and view
  restoration duplicated or using incompatible rules?
- Do maps apply the same coordinate order, CRS conversions, geodesic distance
  and area helpers, number formatting and localized strings?
- Are list filtering, visibility choices and refresh reconciliation repeated
  unnecessarily between groups or between Cartografia and Ipso?
- Do geometry tools share one implementation of point/line transitions,
  splitting, joining, thinning and undo, with explicit differences only for
  valid parcel, road and drawing operations?
- Do updates invalidate every affected geometry/road/terrain/print consumer,
  and can old asynchronous responses restore stale map state?
- Do those invalidations distinguish editable geometry from reusable terrain
  coverage and numerical inputs, and do all terrain readers use that same rule?
- Do all lease-sensitive write paths use the same server guard, including
  Bosco properties and imports? Are fresh workspaces assembled consistently
  with existing parcel-boundary review logic?
- Are event handlers, renderers, panes, observers, controls and timers cleaned
  up on teardown? Does repeated navigation add listeners or reset the view?
- Do the Abies and Ipso bundles actually load the shared implementation,
  including offline precache entries, rather than keeping divergent copies?
- Which differences are intentional because one view is offline, read-only,
  a preview or printable? Are those differences explicit and tested?

### Starting observations and refactoring standard

Inspection already confirms that MapCommon defaults to Canvas, while Bosco
roads and Cartografia's editing previews explicitly choose SVG. Ipso defines
its own overlay panes, and the shared ruler currently relies on default panes.
These are concrete places to reconcile renderer and ordering decisions.
Cartografia's current header eye overwrites individual visibility choices;
its visibility code also needs to preserve state across workspace replacement.

The review will record each additional finding here with its callers, proposed
resolution, tests and any intentional exception. Reuse the current MapCommon,
ParcelMap, map-tools, palette and pure geometry helpers. Extract small shared
behavior only when it removes real duplication or establishes a required
cross-map invariant. Avoid a new generic map/editor framework or a configurable
hierarchy that is harder to follow than its callers. Refactoring-only changes
should shrink the duplicated implementation; necessary new functionality is
measured separately from that cleanup.

## Implementation sequence and commit boundaries

The following are intended mid-size commits in dependency order. A boundary
can be split if its implementation grows too large for a readable review.
Each commit includes its tests, beginning with failing cases where practical,
and has a standalone subject with a three- or four-line explanatory body.
Every subject and body line is at most 80 characters.

1. **Review the shared map stack.** Complete the inventory above, record
   concrete duplication and behavioral differences in this plan, and add
   targeted characterization tests where the planned consolidation needs them.
   Separate intended domain differences from accidental divergence.
2. **Unify Canvas rendering, road picking and ruler ordering.** Add the small
   shared pane/renderer and event-routing pieces justified by the audit. Move
   Bosco roads and editing paths onto Canvas, widen road hit targets and put
   measurements above geographic layers. Include Abies and Ipso consumers.
3. **Reveal selected rows and filter sidebar lists.** Add the three filters,
   selection scrolling, collapsed-list reveal and stable-ID reconciliation.
   Keep map visibility independent and preserve view/list state on refresh.
4. **Preserve visible working subsets.** Separate group visibility from row
   choices, use a tri-state checkbox for matching rows, and keep the controls useful during editing.
   Reuse simple list-state behavior across the three sections.
5. **Make component selection and line splitting consistent.** Keep every
   edited component yellow, unify background/part/vertex selection, delete the
   split vertex, retain singleton results and preserve metadata and undo.
6. **Extend parcel and road tools.** Enable lines in Confini and Punti, road
   splitting, road component removal and road thinning through the existing
   geometry helpers. Add clear single-line road-save validation. Keep parcel
   thinning unavailable and shared-boundary protections intact.
7. **Implement the lease service.** Add the minimal model/migration and
   transaction-safe acquire, renew, release and ownership checks. Verify
   expiry, races, permissions and retry semantics independently of the UI.
8. **Guard all cartographic writes.** Apply the service to every mutation
   entry point, including Bosco properties and imports. Keep existing nonce,
   version, audit and cache-invalidation contracts. Enforce the guard on the
   server before exposing the editing flow to users.
9. **Acquire fresh workspaces and manage client leases.** Integrate edit entry,
   fresh forms/geometry, heartbeat, save/cancel release, draft navigation and
   interrupted-session handling. The lease backend and guarded clients are
   completed together before deployment; intermediate commits are not release
   checkpoints with incompatible write contracts.
10. **Separate terrain products from editable map dependencies.** Introduce
    product-specific fingerprints and prepared-extent reuse, preserve existing
    valid products where their dependencies can be established, and decouple
    print-context revisions from hillshade product revisions. Update queue,
    completion, printing and road-profile checks together so no reader retains
    the blanket geometry dependency. Split into numerical reuse and
    print/derived-data integration commits if needed.
11. **Revalidate catalogs selectively and recover expired products.** Add
    conditional catalog reads, independent resource comparisons and shared
    layer/print recovery without resetting drafts or the page. Once recovery
    is verified, reduce product/candidate retention to the short grace and
    run lightweight cleanup independently of hourly consistency scans. Test
    removal of unreferenced directories while shared resources survive.
    Satellite retention remains unchanged.
12. **Complete consolidation and end-to-end verification.** Address remaining
    in-scope audit findings in focused commits, run the browser matrix and full
    test target, and check permanent documentation against the implemented
    state. Record results and any remaining findings in this plan.

No new runtime library, database backend, background process or scheduler is
needed. The existing SQLite, Django, Leaflet and vanilla JS infrastructure
supports this design.

## Validation plan

### Geometry and editor state

Pure JS tests cover removal of the split vertex for three-, four- and longer
point lines; first/last interior cuts; singleton results; polygon opening;
component ordering; GPS accuracy/note alignment; and input immutability where
the helper promises it. Test selecting either result, clearing selection,
deleting one component, joining back, thinning and undoing mixed actions up to
and beyond the ten-action limit.

Exercise roads with multiple lines, a line plus a stray point, a lone point,
empty geometry and a valid single line. Rejected saves leave the database,
audit and local draft unchanged. Test a parcel line closed into a polygon,
confirmation for discarded open parts, protected parcel deletion and shared
boundaries meeting three or more parcels. Road thinning retains endpoints and
uses actual geodesic spacing, including a Scottish fixture at higher latitude.

### Lists and visibility

Use at least fifty drawings and enough roads/parcels to require scrolling.
Test case-insensitive filters, empty results, natural parcel order and a map
selection beyond the sixth row. Verify that only the relevant list scrolls,
an excluding filter clears and collapsed Disegni opens.

Test clearing all followed by four individual checkboxes, repeated Visibili
hide/restore, mixed-state selection with a filter active, empty matches,
keyboard operation, the delete-all count, refresh after rename/deletion/creation,
switching comprese, and restoring the original compresa's choices. Test hidden
rows selected from the list and reference visibility during a live edit.

### Lease and freshness adversarial tests

Server tests use controllable time and separate clients/connections, including
real SQLite transaction races where relevant:

- Two simultaneous acquisitions in one compresa yield one owner. Different
  comprese succeed independently, and two tabs of one user remain distinct.
- A wrong user, compresa or token cannot renew, release or save. Reader and
  unauthenticated requests remain rejected.
- Renewal, save and takeover races respect expiry. Old releases and heartbeats
  cannot alter a new owner's lease. No request revives an expired token.
- Failed saves roll back domain data and do not accidentally release valid
  ownership. Successful retries create no duplicate edits or audit history.
- A replayed receipt or delayed HTTP response cannot resurrect an expired
  lease or construct an editor from obsolete workspace data.
- Direct writes through every protected route are blocked while another
  session owns the compresa, including Bosco properties, imports, bulk cleanup
  and destructive compresa operations. No-op/view/staging/derived work remains
  available as specified.
- U2 saves a road after u1 loaded the page; u1's edit entry obtains that new
  geometry. Repeat for a renamed/deleted target and changed parcel neighbors.
- Existing version/review checks reject stale data even with a valid lease.
  New dependent field records still prevent an otherwise invalid deletion.
- An expired or suspended draft resumes only with an unchanged baseline.
  Network/authentication failures and conflicts retain the local draft.

### Terrain dependency and retention tests

Build a small real tile pyramid once, then exercise parcel and road creation,
reshape, deletion, rename and classification changes inside prepared coverage.
Assert that tile and contour builders are not called, the hillshade product
IDs and URLs stay the same, and no second tile directory appears. Also
verify refreshed masks, statistics, road profiles and print metadata where
their own inputs changed. An unchanged bbox alone is insufficient: geometry
changes inside it must still update masks and statistics.

Cover a shrinking request, growth back into retained coverage, actual expansion
beyond it, grid-edge rounding, partial 1 m coverage and known NoData holes.
Expansion must preserve the old covered area; holes must not produce repeated
jobs. Importing a source that fills a hole, changing source priority or CRS,
changing relevant processing settings, and corrupt/missing tiles must trigger
the appropriate work. An attribution-only edit and an unrelated dataset change
outside prepared coverage must not rebuild elevation products.

Test a contour-only settings change without hillshade rendering, and a 1 m
source change without rerendering unchanged 10 m products. Verify that print
context can advance independently of both hillshade IDs, and that a current
print descriptor retains an older contour product it still references.

Interleave a terrain build with a geometry edit inside its candidate extent,
an edit outside it, and elevation-source replacement. The first can publish its
terrain products, while the others require the appropriate fresh work. Print
metadata must correspond to the accepted geometry snapshot in every case.
Road profiles stay available after unrelated edits and sample the published
source selection while a newer dataset is still being processed.

Advance time through the retention boundary and test active, superseded,
unreferenced candidate and actively building directories. Active or referenced
products survive, expired unreferenced outputs disappear, and accepted sources
and satellite revisions remain untouched. A geometry-only edit must not reset
the age of old revisions or start a new supersession chain. Test migration of
existing provably reusable products and the safe rebuild fallback when their
dependencies cannot be established.

Exercise catalog 304, initial 200, and changed 200 responses. Test a print-only
change, a 1 m-only change, a contour-only change and metadata-only changes.
Unchanged Leaflet layers must retain their loaded tiles, and unchanged cached
resources must remain usable. Errors and stale out-of-order responses cannot
flush current resources or restore superseded references. Verify that a print
loads its own revision even when a different hillshade product is displayed.

In Chromium, open an old terrain layer, publish new elevation data, expire the
old output and request tiles not already loaded. Verify an in-place switch to
the same resolution with the viewport and an unsaved draft intact. Exercise
concurrent tile failures, an unchanged broken catalog, network failure, an
expired print request and a tab resumed after suspension. These cases must not
cause reload loops or produce a print assembled from different snapshots.

### Real-browser and performance checks

Extend the existing opt-in Chromium tests at desktop and portrait-phone
widths. Use independent browser contexts for two users and separate tabs for
the same-user case. Exercise the real Canvas renderer rather than relying on
DOM mocks to prove hit testing or layer ordering.

Verify wider road picking beside, but not far from, the visible stroke; roads
overlapping parcels; both split components; control-handle precedence; ruler
points on each feature type; exactly one measurement per click; basemap
switches; road details; and teardown/re-entry without duplicate callbacks.
Check screenshots or sampled rendered pixels for yellow inactive components
and measurement visibility above roads, polygons and handles.

Cover Cartografia, Bosco, Ipso, structured/free survey maps, grid planning,
tree-detail maps and terrain/observation previews as applicable. Recheck shared
map colors, tool sizes, six-row list geometry and portrait layout. Confirm
that the Ipso offline bundle includes every shared module it needs.

Reuse the large-compresa benchmark with many drawings to compare renderer
counts, map responsiveness, workspace transfer and undo memory. Check that
typing a filter changes list rows without rebuilding map geometry, and that
heartbeat requests are small and produce neither digest rebuilds nor audit
noise. No whole-workspace polling is added for passive viewers. Record terrain
build counts and incremental disk usage across repeated geometry edits: the
unchanged hillshade/contour product set must occupy storage only once.

Run targeted JS/Python tests with their implementation commits, then the full
`make test` target and relevant opt-in Chromium suites before completion.
Confirm every new non-browser JS test is included in `test-js`. Report the
actual commands, results, skipped browser checks and any unresolved findings.

## Permanent documentation at completion

Update `cartography.md`, `ui-maps.md`, `page-impostazioni.md` and the relevant
Bosco/Ipso references to describe the final tools, visibility and rendering.
Document lease fields/invariants in `database.md` and mutation, freshness and
permission contracts in `data-architecture.md` and `security.md`. Adjust map
help and UI design references where behavior changes. These permanent docs
describe the resulting state without proposal wording or obsolete workflows.

Update `terrain-models.md` and the print/terrain sections of `ui-maps.md` for
prepared-extent reuse, numerical dependency fingerprints, independent print
metadata, publication and the shorter terrain retention/recovery contract.

Record the audit findings, consolidation decisions and verification evidence
below during implementation. Keep this plan available for the user's review.

## Implementation review record

### Map-stack inspection, 2026-12-10

- Bosco roads force SVG while Cartografia's normal paths, ParcelMap and Ipso
  default to Canvas. Editing previews also force SVG. Consolidate geographic
  ordering and Canvas hit tolerance in MapCommon, keeping controls as SVG icons.
- Ipso creates its own road/drawing panes below parcel paths. Use the same
  shared geographic renderer in Ipso and Abies. PAI markers retain their own
  logical group and draw priority while sharing the Canvas.
- Ruler lines, points and labels use different default Leaflet panes. Put all
  three in one noninteractive pane above geographic paths and markers.
- Bosco and Cartografia intentionally differ in click bubbling, but both must
  forward captured clicks once. Real-browser coverage verifies these paths;
  existing SVG-path assertions must become Canvas geometry/pointer assertions.
- Shared colors, geodesic measurement, basemap creation, parcel tooltips and
  tree-detail composition already have common implementations. Keep these;
  Bosco's metric fills and Ipso's offline data ownership are intentional.
- Cartografia stores parcel selection/visibility by name despite stable DB IDs,
  and reconstructs lists on reload. Move interaction identity to stable IDs
  while retaining names only at display and existing boundary-workspace edges.
- Its header eye destructively overwrites row choices, and list locking also
  disables reference-layer visibility during edits. Separate group/row state
  and mutation locking from reference controls with one helper for all groups.
- Splitting, thinning and history already have pure shared helpers. Extend
  these instead of adding road-specific geometry algorithms; keep parcel
  topology validation in its existing client/server boundary helpers.
- Both the immediate queue and hourly scheduler rely on blanket map-version
  terrain fingerprints. The builder, publication check, finish check, road
  profiles and print-context validation must change together. Editing only
  the builder would leave regeneration loops and stale-data suppression.
- Terrain catalogs currently return 200 without ETags. Print loading pins the
  displayed hillshade revision. Independent product identities and shared-cache
  revalidation remove this coupling without adding a generic artifact service.

Findings involving implementation and verification will be updated as each
commit lands. No changes are made to supplied DXF/SHP data in `dxf/`.

### Completed implementation and consolidation

| Area | Implementation and review result |
| --- | --- |
| Live renderers | Published parcels, roads, drawings and Ipso PAI markers share one Canvas. Editing previews have a higher Canvas; measurements use a noninteractive pane above paths, handles and tooltips. No domain-specific geographic renderer/pane definitions remain. |
| Road picking | The shared Leaflet shim adds six pixels of hit tolerance only to road paths. Separate transparent canvases were rejected after browser checks showed that their empty pixels intercept lower features. The small `_clickTolerance` compatibility hook is covered by unit and pointer tests against the pinned Leaflet. |
| Lists | One small list-state helper manages all three groups. Parcel selection, visibility and refresh reconciliation use stable IDs. Name filters and scroll reveal affect the list; labelled group switches preserve individual working subsets. Reference visibility remains usable during edits. |
| Geometry | Existing pure splitting, joining, thinning and history helpers implement the new tools. Split removes the vertex and preserves singleton points. All edited components remain yellow, while selection controls handles. Road save requires one line; parcels retain topology checks and have no thinning tool. |
| Edit ownership | One server lease service guards Cartografia, region actions and Bosco properties. A shared browser session manages fresh entry, renewal, expiry and lost-response replay. Lease requests have their own bounded quota and do not consume ordinary-save capacity. |
| Numerical terrain | Per-resolution products depend on source checksums, interpretation, priority, coverage and processing settings. Geometry/name edits retain their tile IDs. Shrink and regrowth reuse prepared coverage; source checks include the retained area outside the smaller request. |
| Print resources | Lightweight print revisions reference independent contours and OSM vectors. Their settings/versions are separate from hillshade. Deterministic compressed products, integrity checks and independent repair avoid repeated rebuilds or copies. Road profiles sample the published numerical source snapshot. |
| Publication and expiry | Files become durable before references advance. SQLite publications acquire the writer before reading accepted state and abandon work for deleted comprese. Ten-minute terrain retention and five-minute cleanup preserve active/referenced products; satellite retention remains 24 hours. |
| Client recovery | Conditional catalogs preserve unchanged products. Printing checks source validators and retries a mismatched or expired snapshot once. Missing tiles refresh in place without losing a draft or view. A tile error during an existing catalog request queues its recovery after that request. |
| Existing installations | Proven existing tiles are hard-linked into separate resolution directories; matching contours and external vectors are extracted without recomputation. Tests compare inodes and verify that the older combined directory can expire independently. |
| Transfer costs | Workspace and acquisition payloads use gzip after their transaction. Renewals carry no geometry. The server/undo benchmark includes fresh edit entry, and the browser fixture now contains fifty drawings with 98,001 coordinates. |

Prepared coverage records the WGS84 rectangle actually clipped into published
tiles. The metric mosaic retains its aligned grid and slope halo internally;
containment does not claim that the unpublished halo is visible coverage.
This conservative boundary avoids reusing unrendered strips. Expansion retains
the old rectangle and uses the existing aligned numerical mosaic pipeline.

### Intentional differences retained after the map-stack review

- Bosco metric fills, Cartografia selection/edit styling and Ipso categorical
  record colors serve different purposes. Their base colors, boundary contrast,
  marker styles and measurement calculations still come from the shared palette
  and geodesy modules. The printable SVG/PDF paths are output formats rather
  than alternate live-map renderers.
- Ipso owns offline reference bundles and persistent layer preferences.
  Cartografia owns transient per-compresa filters and working subsets. These
  persistence contracts remain separate; introducing a configurable common
  settings model would add complexity without shrinking their implementations.
- ParcelMap, TreeDetail and the existing sample/tree map adapters remain the
  common base for Campionamenti, planning and observation/detail maps. Local
  callback wiring retains domain click behavior. Labels differ where their
  underlying data differ; a broad tooltip abstraction was not introduced.
- The authenticated terrain cache is loaded lazily by the shared map shim.
  Ipso's offline map does not acquire a new dependency on authenticated catalog
  modules. The browser suite verifies provisioning and GPS-driven selectors
  alongside the shared renderer.
- Whole-drawing saves and ten complete undo snapshots remain deliberate costs.
  The reproducible 25,000-fix benchmark measures a 777,835-byte save request
  and 44.6 MiB of additional undo heap. Gzip reduces workspace reloads but does
  not change that write protocol. More elaborate geometry patches are outside
  this plan.

Permanent documentation also removes descriptions of an automated management-
parcel split/history reassignment and a separate viabilità print, neither of
which is supplied by this editor. Stable-ID renaming preserves related records.
Printable parcel maps use their documented OSM road/water context. These larger
workflows remain outside the editing, ownership and terrain work above.

### Verification record

Targeted cases were run before and alongside their implementation commits.
The retained tests cover lease expiry and same-user/different-tab ownership,
real competing SQLite WAL writers, malformed/replayed requests, permissions,
late releases, interrupted saves, fresh geometry, and dialog/draft lifecycle.
Geometry checks include the three-point-to-two-points split, shared junctions,
open parcel contours, road fragment validation and ten-step undo.

Terrain checks verify unchanged product counts after repeated edits,
shrink/regrowth, source changes outside a shrunken request, source priority and
interpretation, independent 1 m/10 m identities, separate contour/vector settings,
known empty coverage, damaged products, stale publication, deletion during a
build, hard-link adoption and reference-aware cleanup. A simulated worker clock
verifies five-minute cleanup independently of hourly consistency scans.

Final validation on 2026-12-10:

| Command/check | Result |
| --- | --- |
| `make test` | All JS suites passed; 2,676 Python tests passed, 22 opt-in browser cases skipped; 94% Python coverage. |
| `pytest -q test/test_cartography_browser.py test/test_road_browser.py test/test_ipso_browser.py test/test_terrain_browser.py` with Playwright enabled | All 20 relevant browser cases passed at 1,280 px and 390 px. The two unrelated marking bulk-edit browser cases remain opt-in and were not rerun. |
| `pytest -qs test/bench_cartography.py` | Passed: 144 parcels, 25,000 fixes, fresh entry, shared-boundary save, drawing save and ten undo snapshots. |
| `pytest -sq test/test_cartography_browser.py -k large_sidebar` with Playwright enabled | Passed at both widths with 98,001 coordinates. Final load/filter/restore timings are in `cartography-performance.md`. |
| `make check-vendor` | Passed after installing the existing locked sources with lifecycle scripts disabled. Vendored browser assets were not changed. |
| `makemigrations --check --dry-run` with an isolated in-memory SQLite configuration | No changes detected. |
| JS test inventory | All 84 `*.test.mjs` files appear in `test-js`. |
| Git checks | No whitespace errors; commit subjects/body lines remain within 80 columns. |

The browser matrix includes the iPhone provisioning handoff and GPS-driven
parcel picker regressions; viewports do not claim testing on physical iPhones.
All database work used isolated test databases. Existing local forestry data
and supplied DXF/SHP files were left untouched. The plan is retained for the
user's review.
