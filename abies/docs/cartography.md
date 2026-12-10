# Cartography in Abies

A new Abies instance can start with an empty map. Operators can create the
first compresa and parcel through the UI, edit parcel boundaries, and
maintain maps of forest roads and trails.

Parcel outlines already live in SQLite. Bosco, Ipso and map builders read them
as GeoJSON. Road types and economic classes are configurable in **Impostazioni →
Dati di base**. The map editor is under **Impostazioni → Cartografia**.
The [installation guide](../INSTALL.md) covers initial imports.

## General layout and concepts

The cartography editor has a layout similar to the Bosco page, with a map on the
left and a sidebar on the right. On a phone, the sidebar can open as a panel and
keep the current selection when the operator returns to the map.

Users can edit existing parcels (particelle) and roads (strade). They can also
draw lines and polygons by hand or import points, lines and polygons. These
drawings (disegni) can be edited and promoted to roads or parcels that then
become visible throughout Abies.

Parcels and roads belong to regions (comprese). The only required feature of
region is its name. A region's parcels may be non-contiguous. A region does not
have a boundary distinct from the boundaries of its parcels. Opening a region
fits all its parcels, roads, and/or drawings on the map.

An operator can create and save an empty compresa. Its ID and name are included
in Ipso reference data so it appears in the selector after the next sync, so the
operator can then walk parcel boundaries or roads with the phone running Ipso.
Imagery and terrain update jobs can wait until a published road or parcel
establishes an extent.

## Sidebar overview

The sidebar has 4 main sections:

- Region selector
- Parcels
- Roads
- Drawings

### Region selector

The region selector is at the top of the sidebar. It lists current regions in
alphabetical order in a pulldown.

The selected region is sticky across tab navigation (i.e., if the operator
momentarily switches to another part of Abies).

Below the selector are two buttons: **Proprietà** (grey) **Nuova** (green)

Both open modals with standard Abies style (e.g., like Piano di Taglio > Nuovo),
with fields for the name and an optional textual description and "Annulla" and
"Salva" buttons.

If the region has only map content, **Proprietà** also offers a red **Elimina**
button. The confirmation names the compresa and counts its parcels, outlines,
roads and drawings. Confirming removes those items with the compresa. A region
used in a harvest plan, survey or other forestry record is protected. This
includes observations, saved Ipso walks and field uploads awaiting import.

### Parcel control

The parcel control is a non-foldable section.

The top part is a list of the region's parcels sorted in natural order (1, 2a,
2b, ..., 9, 10, ...), or "Nessuna particella" if there are none. The list is
variable height and up to approximately 300 px tall, enough for 6 full rows.
[Implementation note: lists here and in the Bosco view should all have the same
stretch behavior, height, and font size, an Abies constant.]

Every row contains a checkbox, a parcel name and a trash icon. The checkbox
includes the parcel on the map. The **Visibili** switch above the list
temporarily hides or restores the group without changing individual choices.
While the group is hidden, its checkboxes retain their values and are disabled.

Each list has a name filter that only changes list rows. The checkbox above
the list includes or excludes every row matching that filter; with no filter,
it applies to the whole list. Its label is **Tutti**, or **Tutti i risultati**
when filtering. It is checked when every matching item is included, unchecked
when none is included, and mixed otherwise. With no matches it is disabled.
The count, for example **4 di 50 scelti**, always refers to the whole list.
These controls also work for reference layers during an edit, whose preview
remains visible independently.

The parcel list interacts with the map: clicking a parcel on the list selects
the parcel on the map, and vice-versa.

Below the list are two buttons that become enabled when a parcel is selected:
**Proprietà** **Confini**

**Proprietà** opens a modal identical to that used in the Bosco parcel detail
page, with the addition that the parcel name is editable also. [Implementation
note: the modal code should be reused, not duplicated.] A parcel requires a
name and an economic class (**Comparto**). For a new parcel, the dropdown
selects the first configured class in alphabetical order by name (for example,
A). For an existing parcel, it shows the assigned class. Cadastral area may be
undefined (null in the database, rendered as '-' in the UI).

The trash icon on the parcel row asks for confirmation before deleting it.
The icon is muted and disabled on a parcel in use. Saved changes become
visible throughout Abies.

**Confini** makes the parcel's map editable:
- The parcel is highlighted and vertices become visible and movable. Edges
  acquire "insert vertex" controls [Implementation note: as in bosco/ep].
- The **Poligono** tool adds a piece to the highlighted parcel. The new piece
  may be separate from the rest of the parcel and is saved with **Salva**.
- The undo button on the map restores up to ten editing actions.
- The map toolbar offers **Annulla** and **Salva**.

**Annulla** prompts with the standard modal, and then resets the parcel's state
to what it was before the user pressed **Confini**.

**Salva** saves the changes and makes them visible throughout Abies.
Only closed polygons are saved as parcel outlines. If any contours are open,
a confirmation explains that they will be left out. A parcel referenced by
forestry records must keep at least one polygon.

Any map changes are persistent across tab navigation.

When a shared boundary is edited, the affected parcels are highlighted and
their changes are saved or canceled together.

### Road control

The top part is a list of the region's roads sorted in natural order, or
"Nessuna strada" if there are none, laid out identically to the parcel list.

The road list has the same hide/unhide affordance as the parcel list.

The road list interacts with the map: clicking a road on the list selects
the road on the map, and vice-versa.

Below the list are two buttons that become enabled when a road is selected:
**Proprietà** **Punti**

**Proprietà** opens a modal to edit the road's name or type. The trash icon on
the road row asks for confirmation before deleting it. Saved changes become
visible throughout Abies.

**Punti** makes the road editable on the map:
- Linea adds another component; splitting and whole-line removal allow
  trimming a section. Riduci vertici uses the same 5 m steps as drawings.
- Vertices become visible and movable, and segments provide insert-vertex
  controls [Implementation note: like in bosco/ep].
- The undo button on the map restores up to ten editing actions.
- The map toolbar offers **Annulla** and **Salva**.

**Annulla** prompts with the standard modal, and then resets the road's state
to what it was before the user pressed **Punti**.

**Salva** saves the changes and makes them visible throughout Abies.
The road must contain one line. Separate lines or points produce a blocking
error modal, preserving the edit until those parts are joined or removed.

Any map changes are persistent across tab navigation.

### Drawing control

The drawing control is a foldable section.

**Nuovo**, next to **Importa…**, opens a drawing session and makes **Linea**
and **Poligono** available on the map, even in an empty compresa. Finishing a
shape adds it to **Disegni** in the selected compresa. The polygon outline stays
open while the operator places vertices. After placing at least three vertices,
clicking the first one closes the outline. The operator can draw a boundary
this way and promote it to the compresa's first parcel. Canceling returns to
the previous selection.

Each drawing has a name and geometry. For imported drawings, the name is
chosen on import. The list includes hand-drawn and imported drawings until
they are deleted or promoted. Its visibility checkboxes, **Visibili** switch,
name filter and count work like those in the other lists. The trash icon on a
row deletes that drawing after confirmation. The **Azioni disegni** menu offers
**Elimina tutti i disegni…**. Its confirmation counts all drawings in the
compresa, including hidden drawings and those excluded by the filter.

The list interacts bidirectionally with the map just like for parcels and roads.

Below the list are the following buttons: **Modifica** **Promuovi**.

**Modifica** makes the drawing editable. The map shows the vertex tools and
allows new lines or polygons to be added. **Annulla** and **Salva** are in the
map toolbar. Clicking a line, point or polygon on the map selects that part
and shows its vertices. The map editing tools appear only during an edit.

**Promuovi** opens a modal with the destinations available for the selected
drawing. A line can become a new road. A polygon can become a new parcel or,
if the compresa already has parcels, the operator can choose **Aggiungi a
particella esistente** and select the parcel that will gain the piece. New
roads and parcels use the same property fields as **Proprietà**. The button
is disabled when there is no eligible drawing selected.

The operator can open **Promuovi** while editing. **Annulla** in the modal
returns to the drawing with the edits still on screen. The drawing's own
**Salva** and **Annulla** are still available. Confirming the promotion saves
the new road, new parcel or additional parcel piece and removes the drawing
in one operation. If it fails, the drawing remains available to edit.

**Promuovi** uses the whole drawing as it appears in the editor. In
**Modifica**, the operator can remove unwanted parts and use the rest for one
road or parcel. For example, if a walk follows a road through a gate and then
turns onto a side road, the operator can remove the side-road segment and the
gate point, join the traces on either side of the gate, and inspect the
connection before promoting the road. For a parcel, the operator can keep the
traces that follow its boundary and close the outline.

After promotion, the complete walk is also available for a fresh import under
**Da Ipso → Già importati**.

As always, map changes are persistent across tab navigation.

#### Importing new drawings

Above the drawing list, **Importa…** sits beside **Nuovo**. It opens a modal
where users can add drawings to the current view.

There are three tabs.

- **Da file** accepts multiple GeoJSON, GPX, georeferenced DXF and Shapefile
  datasets in one selection. Each geometry file creates its own drawing named
  after the file, including its extension. The name can be edited when
  importing a single file.
  One EPSG code applies to every DXF in the selection.
  Waypoints appear as points, each track segment appears as a separate line,
  and the rings of a polygon stay together. ASCII DXF supports points, lines,
  and straight polylines. A polyline becomes a polygon when its closed flag
  is set or its final coordinate exactly repeats its first coordinate.
  Text, circles, dimension annotations and block inserts are skipped on every
  layer. Blocks containing only text, circles or dimensions contribute to
  those annotation counts; other inserts are reported as skipped blocks.
  The layer name does not affect import. Geometry inside a block is not
  expanded into the drawing. Unsupported curves outside blocks are rejected.
  A file containing only skipped annotations cannot create an empty drawing.
  A Shapefile dataset uses several files with the same base name. The `.shp`
  contains geometry; the `.prj` identifies its coordinate system. Selecting
  them together avoids manual EPSG entry. Companions are matched automatically
  by base name among the selected files, ignoring case. The file picker cannot
  read unselected companions from the same directory. Without a matching
  `.prj`, a message below the picker asks for the EPSG code and the EPSG field
  becomes visible. A `.prj` takes precedence over that field when the selection
  also includes DXFs. Optional `.shx`, `.dbf`, `.cpg`
  and other index or metadata companions are grouped with their `.shp` and
  do not create extra drawings. Attribute tables and raster images are not
  imported. Missing `.shp` files and ambiguous duplicate companions produce
  an error for that dataset.
  Points, multipoints, lines, polygons, holes and disconnected pieces are
  preserved. Null records are skipped with a warning. Z/M values are omitted
  with a warning, since drawings store horizontal coordinates. Ring-orientation
  corrections reported by the reader are also shown as warnings.
  Every attempt replaces the import form with an **Esito importazione**
  dialog. It lists each filename and whether the file was imported, imported
  with warnings, or rejected with an error. Errors appear in red. Warnings
  report skipped texts, circles, dimension annotations and block inserts.
  A network failure can leave the result unconfirmed; its message asks the
  operator to check **Disegni** before trying again. A successful import
  remains successful if the workspace refresh fails, and the dialog asks
  the operator to reload the page.
  The result dialog always has one centered **Chiudi** button and also closes
  with Escape. Reimporting starts from a new file selection; the result dialog
  has no retry action. The EPSG field identifies the source coordinates before
  Abies puts the geometry on the map.
- **Da Ipso** opens on new uploads for this compresa. Previously imported walks
  are available under **Già importati**. Each walk appears once, with its name,
  date and operator. Importing it adds one named drawing to **Disegni**. An
  import from the Ipso inbox can open the same drawing directly. For example,
  if the operator pauses a trace to mark a gate and then resumes, that drawing
  contains the first line, the gate point and the second line, in recording
  order. The gap is visible on the map. **Modifica** lets the operator edit
  the parts individually. Hovering over a recorded point shows its accuracy
  and any note. On a phone, tapping the point opens the same tooltip.
- **Da rilevamento** offers a dropdown of existing tree surveys with mappable
  data in this compresa. Each entry shows the survey name, whether it is free or
  structured, and how many positions are available. Free surveys contribute
  one position for each geolocated tree. Structured surveys use the centers of
  the sample areas visited in that survey.

#### Deleting drawings

The trash icon on a row deletes that drawing. For an Ipso walk this removes
the whole working copy. Removing a single trace segment is an edit within
**Modifica**. The original field recording remains available under **Da Ipso
→ Già importati**, even after the processed upload is cleared from the inbox.
Survey drawings can likewise be imported again from the original survey.
Restoring a drawing imported from a file requires the original file.

Importing the same walk again opens its existing working copy. For example,
if the operator corrected the first
segment and removed the second, both decisions are preserved. Once the whole
drawing has been deleted or promoted, importing the walk again creates a
fresh drawing from the complete original recording.

## Working with vertices

The map toolbar supports drawing and editing geometry. The
operator can place vertices by hand, snap to measured points, or trace a run of
vertices along an existing line or parcel edge. The undo button steps back
through the last ten actions in the current edit, including placing or moving
a vertex, cutting or joining a line, and closing a parcel sketch. A shared
boundary change is one action and undo restores both sides.

In **Poligono** and **Confini**, hollow markers show vertices of nearby visible
parcels. Tapping a marker uses its exact coordinates. In **Confini**, the marker
is a destination for the selected vertex and also highlights during a nearby
drag. A thick orange ring marks a connection, including at junctions shared by
several parcels. Promotion preserves the coordinates, so the new parcel joins
the same boundary when it is edited later.

**Segui confine** is available from a connected vertex. After activating it,
the operator chooses another vertex on the same outline. Hovering over a
destination previews the shortest usable run. The destination adds every
intermediate vertex as one undoable action and turns off **Segui confine**.
In **Confini**, the run goes into the edge toward the destination. A destination
that is already adjacent to the selected vertex identifies that edge directly.

A drawing can be reshaped by moving or removing vertices, split at a vertex,
or joined to another line at an endpoint.

- **Rimuovi vertice** (trash) removes the selected vertex and reconnects any
  neighbors. A polygon ring must keep at least three vertices. A line can lose
  an endpoint, and removing one end of a single segment leaves a point.
  Removing that point removes the part from the edit.
- Selecting a line or polygon alone changes the trash button to **Elimina
  linea** or **Elimina poligono**, including parcel polygons in **Confini**.
  The whole polygon and its holes are removed in one undoable action. With a
  vertex selected, trash acts only on that vertex; a vertex that the shape
  needs leaves the trash button disabled.
- **Interrompi al vertice** (broken link) splits a line at an interior vertex,
  removing that vertex and retaining both disconnected pieces. A single
  remaining vertex becomes a Point, so a three-vertex line becomes two points.
  Both parts stay yellow; clicking either shows its editing handles. On a polygon, it removes the
  selected vertex and leaves its neighbors as the two ends of an open line.
  Other rings remain visible as separate lines.

Every part of an edited feature remains yellow, independently of which part
has handles. A background click clears the component and vertex selection;
clicking a component shows its vertices, and clicking a vertex selects it.
Background clicks still place vertices while a sketch tool is active.
- **Unisci estremi** (link) displays standalone points and line endpoints.
  Two points form a line, and a point can extend a line at either end.
  Selecting two endpoints joins their lines or closes one line into a polygon
  if it has at least three distinct vertices. **Punti** edits a published road
  as a single line. A drawing needs one line to become a road.

In a drawing or road, **Riduci vertici** increases the spacing for the selected line
or polygon by 5 m per press, starting at 5 m. Each pass reads the same vertices
in order and keeps each vertex at least that far from the last one retained.
The line keeps its endpoints. Polygon rings stay closed and keep their original
vertices if thinning would leave fewer than three distinct corners. Undo
restores the previous spacing and vertices. Changing the selected part or
changing its geometry starts a new reduction sequence.
Parcel boundaries do not offer thinning. Confini supports Linea alongside
Poligono so open pieces can be joined and closed before saving.

Saving a drawing or road after removing all its points asks for confirmation
that the whole feature should be deleted. A road that remains on the map
requires a single line. A parcel in use still requires a closed polygon.

When a shared edge is corrected, the affected parcel outlines are highlighted.
Moving a shared corner updates every outline that meets there. Inserting or
removing a vertex along a shared edge changes the outlines that use that edge.
A junction vertex is protected from removal when removal would separate the
outlines. The affected polygons are validated and changed in one transaction.

An ordinary boundary correction keeps the parcel identity and its records.
Renaming preserves the stable parcel ID, so related surveys, plans and
harvests remain attached to the same parcel under its new name.
Deletion of parcels or roads with dependent records is not allowed.

## Map coverage and background work

Bosco opens on the parcels and masks satellite overlays to the parcel
polygons. Satellite downloads request the bounding box of all published
parcels and roads, plus a margin. An access road can
extend that request while the satellite overlay stays within the parcels.

- Changing a road name or type updates the road overlay and lightweight
  print metadata. The same elevation and satellite data are reused.
- The first refresh and published parcel boundary changes check the imagery
  history back to 2015. The worker reuses saved rasters that already cover
  the required area, then rebuilds the parcel mask and statistics.
- Extending a road beyond the parcel bounds grows the required coverage.
  Abies checks the coverage already stored for each imagery date and terrain
  source. If it covers the new extent, no download is needed. If only the
  eastern edge extends beyond it, Abies downloads one strip. An expansion can
  require up to four rectangles. The north and south strips span the new width.
  The west and east strips cover the remaining height, so each corner is fetched
  once.
- The terrain worker also refreshes print-map context when published parcel
  or road geometry changes. Print metadata references separately cached
  contours and OSM vectors. The prepared rectangle includes roads and the
  500 m margin and remains available when requested bounds shrink.

Publishing map edits queues the corresponding background work. An hourly
consistency check also finds missed updates and newly imported sources.
**Aggiorna strati** at the bottom of the sidebar queues an immediate
refresh for the selected compresa and can retry a failed job. The published
vector map remains usable during refresh. [Satellite refresh](satellite-refresh.md)

## Bosco and printed maps

In Bosco, operators can show or hide each configured road type independently.
Forestry staff maintain these roads inside Abies, including logging trails
absent from OSM. Road markings that are part of a raster basemap remain
visible when an Abies road type is hidden.

Printable parcel maps offer roads, trails, water and labeled elevation
contours from the local print context. Roads, trails and water come from
OpenStreetMap; the context records its source and contour interval.
[Contour rendering and label placement](ui-maps.md#local-vector-context)

Hillshade choices appear in the shared basemap selector in Bosco and
Cartografia. Each resolution has its own layer. Terrain covers the prepared
rectangle with a 500 m margin; Topo appears outside it and through NoData gaps.
**Dati dei terreni** exports download rectangles and imports DTM GeoTIFFs or
provider ZIP archives. A preview shows coverage, duplicates and overlaps
before acceptance. [Terrain models and publication](terrain-models.md)
