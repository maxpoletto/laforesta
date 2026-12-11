# Ipso-Abies integration

Ipso is the mobile field PWA served by Abies under `/ipso/`. It is designed for
trusted crews using operator-managed devices, with a shared secret to prevent
trivial public abuse of the unauthenticated device endpoints.

This is not a per-device or per-user authentication scheme. A device that holds
the shared secret can read the Ipso reference data and stage uploads. Final import
into Abies still requires an authenticated Abies user with writer permission.

## Server and mobile storage

The Django application `apps/ipso` contains Abies's server-side inbox models,
views and migrations, alongside the browser assets. Its migrations run through
`manage.py migrate` on the Abies server, including the deployment migration
step, once per server database. For example, the inbox's `import_result` JSON
field stores the outcome of a completed import, and its historical counterpart
records that outcome in the audit log.

The mobile client is the PWA under `apps/ipso/static/ipso/pwa`. Its local
sessions and records live in the phone browser's IndexedDB, managed by
`store.js`. Django migrations do not execute on phones or modify that local
storage.

## Provisioning and secret

Production deployments set one secret:

- `ABIES_IPSO_SECRET`: shared bearer used by the Ipso PWA for reference downloads
  and staged uploads.

A new device is provisioned by opening:

```text
https://abies.example.org/ipso/#secret=<ABIES_IPSO_SECRET>
```

The fragment is not sent to the server as part of the initial page request. The
PWA reads it in the browser, stores it in `localStorage` under
`ipso.bearer_token`, clears the fragment from the address bar, and then sends it
as:

```http
Authorization: Bearer <secret>
```

Opening the provisioning link also writes an installation cookie,
`ipso.install_secret`. It is host-only, scoped to `/ipso/`, uses
`SameSite=Strict`, and is `Secure` on HTTPS. JavaScript reads it to recover the
bearer; the server does not accept cookies as Ipso authentication.

On iPhone, open the provisioning link in the browser, wait for the landing page,
then use **Add to Home Screen** and open the installed app. [iOS copies cookies
when creating the
app](https://webkit.org/blog/14787/webkit-features-in-safari-17-2/#login-cookies),
including from other browsers, but gives the app separate localStorage and
IndexedDB. Ipso recovers the cookie's secret into its own localStorage. The same
recovery code runs on Android. A provisioning fragment takes precedence over
localStorage; the cookie is used only when both are absent.

The requested cookie lifetime is one year; WebKit may cap JavaScript-created
cookies to seven days. The cookie is written only when opening a provisioning
link and is not renewed during normal use. After the first successful local
save, cookie expiry does not affect enrollment or offline operation. The copy
occurs at installation, so opening the link in the browser does not reprovision
an existing Home Screen app. Field records remain in their original storage
context and are not transferred by the cookie.

Ipso requests persistent storage at startup when the API is
available. Refusal or an API error displays **Memoria non protetta** without
interrupting the app. Enrollment and permission to retain storage are separate
concerns.

Existing installed clients keep using the stored `ipso.bearer_token`. To migrate
from the previous two-token deployment, set `ABIES_IPSO_SECRET` to the old
`ABIES_IPSO_UPLOAD_TOKEN` value if those devices should continue working.

Rotating `ABIES_IPSO_SECRET` revokes all Ipso devices at once. There is currently
no individual device enrollment, revocation list, audit identity, or token
expiry. If individual revocation becomes important, the next model should be a
server-side device credential table, not another global bootstrap secret.

## Abies -> Ipso data

The shell assets are public:

- `/ipso/`
- `/ipso/index.html`
- `/ipso/*.js`, CSS, manifest, and image assets listed by `apps.ipso.views`

Ipso's Italian UI catalog is `apps/ipso/static/ipso/pwa/strings_it.js`, served
as `/ipso/strings_it.js` and loaded before the classic scripts that use the
global `S` object. Node-test imports use the same catalog. A future language
uses a parallel `strings_<lang>.js` file and retargets the shell, asset allowlist,
precache and test-side imports. This is separate from the shared Abies ES-module
catalog: `/static/base/js/strings.js` remains its locale-neutral re-export,
and both that file and its `strings_it.js` dependency are precached for maps.

The service worker caches only shell/static assets. Protected data responses use
`Cache-Control: no-store`, and the service worker bypasses `no-store` requests.
The PWA instead keeps explicit, application-owned last-good snapshots of the
validated reference bundle and parcel features in its IndexedDB `meta` store.
This avoids putting bearer-protected responses in a shared HTTP cache while
still supporting an offline cold start.

Django generates `/ipso/version.js` from the shared Abies release version.
The Ipso landing page shows the same version as Impostazioni. The script supplies the
offline asset list and a fingerprint of its contents, including the service
worker and shared map assets. The fingerprint names the service-worker cache,
so changes to those assets can ship under the same release number. The upload
protocol and IndexedDB schema have their own compatibility versions.

The page registers the service worker with `updateViaCache: 'none'` and asks
it to check for updates on boot and whenever the app returns to the foreground. A
newly installed worker remains in `waiting` until either the app is fully closed
or the operator presses `Aggiorna app` on the landing page. The button appears
when a waiting worker exists. Pressing it requests activation. A change of
controlling worker reloads Ipso at the landing page, including when another tab
activates the worker during a field workflow.

Recording guards against overlapping saves and closing-session races.
The shared save handler acquires an in-progress guard before any await;
input events cannot re-enable Save while the operation runs. The short cooldown
starts after the durable insert. A successful insert consumes the form before
preferences, session refresh, map refresh and periodic backup. Those follow-ups
run independently: a failure is reported explicitly as **data saved**, not a
failed write inviting another insert. A failed insert retains the form for retry.
The same rules apply to trees and observations.

Protected data endpoints require the shared bearer:

- `/ipso/reference.json`
- `/ipso/map.geojson` (legacy alias `/ipso/terreni.geojson`)
- `/ipso/map-overlays.json`
- `/api/ipso/history/<mark|survey>/<id>/`

`reference.json` contains the current Abies reference bundle used by Ipso:

- active species, including canonical Abies species IDs and a `selectable`
  flag. Historical `Altro` stays in the reference metadata even if deactivated,
  but is not selectable. Each species includes its resolved `volume_coefficients`
  (or null); proxy equations are resolved by ID on the server;
- `species_names`, including retired species, for the same stable chart colors
  as Abies, and the site-wide `diameter_class_mode`;
- parcels, regions, parcel IDs, and coppice-management flags;
- active hypsometric parameters;
- sampling surveys, sample grids, sample areas, and existing max tree numbers;
- PAI preserved-tree context;
- active observation categories;
- `harvest_plan`: the explicitly active plan and its eligible, non-closed
  marking interventions, or null when no plan is active. Parcel-scoped coppice
  interventions are excluded; region-wide interventions remain eligible.
  Each item includes `operator_max_numbers`, the highest imported mark number
  per normalized operator name, for seeding field counters;
- work-package options used by Ipso modes;
- lightweight `history` metadata (kind, ID, year, label, tree count, and
  detail URL) for marks and surveys containing trees;
- a derived `reference_version` hash.

The history metadata is deliberately excluded from `reference_version` because
it is read-only orientation data, not field-session recording configuration.
The operational `operator_max_numbers` maps do contribute to that version.
Tree coordinates and measurements are never included in `reference.json`.

`map.geojson` contains database-backed parcel geometry for GPS-driven orientation and parcel
selection in the mobile app.

`map-overlays.json` supplies two GeoJSON collections for display on the device.
`roads` includes published roads with their type and compresa IDs. `drawings`
includes every saved cartography drawing, identified by drawing and compresa
ID, with its name and geometry. Provisioned devices can download these drawing
geometries. The response carries an ETag for conditional refresh.
Ipso saves the validated overlay geometry and ETag together in IndexedDB, so
an offline start or a failed refresh can use the last successful download.

The map's **Visualizza** screen controls parcel boundaries, roads by type, and
individual drawings. Boundaries and all road types start visible. Drawings
start hidden as a group, with every individual drawing enabled. Switches for
roads and drawings preserve their individual choices when a group is off.
The top eye shows or hides all drawings in the current list. **Conferma**
saves display preferences on the device and **Annulla** discards the changes.
Both return to the same map view while field recording continues.

Ipso and Abies use the same vendored GeographicLib WGS84 ellipsoid for distances
and parcel areas (`a = 6378137 m`, `f = 1 / 298.257223563`). The numerical
library and `base/js/geodesy.js` are precached for offline use. Proximity and
sample-radius inference use ellipsoidal distances. Explicit area IDs take
precedence over coordinate inference. See
[map coordinate and measurement conventions](ui-maps.md#coordinates-rendering-and-measurements).

On boot, Ipso opens IndexedDB before making either protected-data request. It
restores the last-good reference and parcel-feature snapshots. Open sessions
appear in their recording mode's setup screen; pending uploads still open the
retry/local-only prompt. Completed, exported, or abandoned local sessions
remain stored on the device but do not open a blocking startup prompt. When a
bearer is available, Ipso refreshes both resources opportunistically in the
background; only successfully parsed and shape-validated responses replace the
IndexedDB snapshots. A failed refresh leaves the snapshots in use and displays a
persistent warning that recent Abies changes may be unavailable.

A newly provisioned device still needs one successful online reference download
before it can start its first field session. After that, a reload, browser-process
eviction, phone restart, or loss of connectivity does not hide open or
pending-upload sessions. If no valid reference snapshot is available, existing
open sessions remain exportable and pending uploads remain retryable or
local-only, but recording cannot resume until reference data is available. Field
sessions and trees remain in IndexedDB throughout.

### Starting a field session

New **Martellata** sessions choose an **Intervento** from the active harvest
plan instead of choosing a compresa. The active plan name is shown above the
selector. An explicit intervention choice is required; its scope determines
the compresa and **Catastrofato** flag. With no active plan, no eligible items,
or a legacy reference bundle without this context, an explanatory message
blocks new martellate. Refreshing references adopts activation changes made
in Abies; an offline device uses its last successful reference download.

The session stores the chosen intervention's ID as `work_package_id=harvest:N`
and a `harvest_item` snapshot of its scope and label. Pause/resume and reference
refreshes preserve this context even if another plan becomes active. Existing
sessions without an intervention remain resumable and uploadable and do not
acquire a target automatically.

In mark recording, the parcel field is red unless fresh GPS identifies the
same parcel as the input and the intervention. For region-wide interventions,
the intervention only constrains the region. This scope is stored explicitly:
`harvest_item.parcel_id = null` means the whole compresa; a parcel ID limits it
to that parcel. Ipso uses this scope directly rather than deriving it from the
flags. Abies permits region-wide scope for **Catastrofato** or **Fitosanitario**;
**PSR** alone does not permit it. Unknown/stale GPS is red; manual
input remains available. Red is advisory: valid measurements, a selected parcel
and fresh GPS still permit saving. Import separately enforces the selected
destination's parcel/region scope through the excluded-row CSV workflow.

The parcel/sample-area picker stays unchanged while focused, so GPS updates
do not reset a native phone picker's scroll or pending selection. Detection and
recording context continue to update; the closed display is synchronized when
the operator moves to another field. Unchanged GPS readings do not rewrite it.

The landing page offers `Rilevamento alberi`, `Rilevamento punti`,
`Martellata` and `Osservazione`. For trees, the first option in
`Rilevamento` is `Rilevamento libero`. Selecting a named survey opens
its existing grid-based recording form.

With `ABIES_INSTANCE=dev`, the top bar uses the same orange as the Abies dev
logo. The instance setting is included in the offline shell metadata.

During a free tree survey, the title bar reads **Ipso › Rilevamento libero
alberi**. A structured survey shows its name directly after **Ipso ›**, using
the saved session name if the current reference bundle no longer contains it.
The generic **Rilevamento alberi** breadcrumb is omitted from active tree
surveys so the useful title has the available space.

The tree and point setup forms both use **Nuovo rilevamento** as their title;
observations use **Nuova osservazione**. When the device has open sessions for
that mode, a section above the new-session form lists **Rilevamenti da
continuare**, **Osservazioni da continuare**, or **Martellate da continuare**.
Each button shows the session date, compresa and name when available, newest
dates first. Predefined and free tree surveys share the tree-survey list.
Completed sessions and pending uploads are excluded.

**Fine** opens **Annulla**, **Pausa**, **Esporta**. **Pausa** commits the
unfinished entry to IndexedDB, stops GPS and releases the wake lock, then
returns to the landing page so another operation can start. It neither
downloads a CSV nor uploads anything. Recorded rows, session settings and the
unfinished entry remain on the device across reloads. This includes selected
species, group, numbering, measurements, manual parcel/sample-area choice,
observation text, categories, initial GPS position and prepared photo blobs.
Empty sessions can also be paused. A continuation button restores that session
and entry; point surveys resume with tracing stopped and require a new GPS fix.
An in-flight save or photo preparation must finish before pausing or exporting.
Pausing a point survey first flushes its current trace window and waits for
queued writes. **Esporta** retains the local CSV and staged-upload flow.

A point survey uses the same required `Operatore`, `Data` and `Compresa`
fields as a tree survey and also requires `Nome del rilevamento`. The local
CSV includes the three session fields alongside the recorded fixes.
Recording opens directly on the map, with the shared **Indietro**, GPS strip
and layers header. The map fills the remaining screen above **Registra punto /
Avvia traccia** and a full-width **Fine** button. There is no separate point
list or map destination. **Indietro** and **Fine** open the same
**Annulla / Pausa / Esporta** confirmation.

`Registra punto` and `Avvia traccia` both start green. Starting a trace
turns its button yellow and shows a red recording dot and the number of GPS
positions saved since tapping `Avvia traccia`. A one-second window starts
with the first fix in each group. Ipso saves the fix with the smallest
reported horizontal error in the window, retaining the first on a tie.
A single fix is saved when its window expires. Pausing, opening a point
note or ending the session saves the current winner immediately.
The dot pulses unless the device requests reduced motion.
`Pausa traccia` stops the current segment.
`Registra punto` captures the current fresh fix (or the
first fresh fix received in the form) and accepts an optional 200-character
note. Opening the form interrupts an active trace. While entering a note, the
recording actions and **Fine** are hidden; the map remains above the note
field and side-by-side **Salva / Annulla** buttons. **Indietro** is disabled
until the entry is saved or cancelled. The map resizes to keep these controls
visible when the keyboard opens. Saving or cancelling
resumes it at the next new fix. A discarded note adds no point. A loss of
fresh GPS fixes or hiding the app also breaks the segment. Reopening a saved
session starts with tracing paused. Each saved fix retains its original coordinates,
timestamp and reported horizontal accuracy in metres in IndexedDB, the CSV
and the staged session.

Annotated points show a permanent label of up to 16 characters plus an
ellipsis. Tapping a point shows its full annotation, latitude, longitude and
recorded GPS error. Each uninterrupted trace segment is drawn as a path;
tapping it shows **N. punti**, **Lunghezza** and **Errore GPS mediano**.
Length is the sum of WGS84 distances between saved consecutive fixes, and
median error uses their available recorded horizontal accuracies. A segment
with one fix remains selectable as a dot. Pauses, notes and missing GPS fixes
separate paths. New committed fixes update the existing map without moving
its viewport. **Inquadra la mappa** frames the recorded survey positions.

All recording modes and maps display the same GPS status strip: localized
coordinates in monospace and live GPS error to the nearest whole metre,
preceded by the green/yellow/red accuracy dot. Every map places this strip
between **Indietro** and **Visualizza** (the layers button), wrapping the GPS
text when needed on a narrow screen. History maps show their complete
operation description and mapped/total tree counts below that row, across
the available width without truncation. Other maps omit region and session
titles from this header. Parcel details remain available through map
tooltips. Waiting, stale fixes and
denied GPS permission use the same status text and red dot in both views. The
GPS dot and warning use the same rounded value. A fresh fix at 5.49 m
displays as ±5 m, and a fix at 5.50 m displays as ±6 m and shows the warning.
The operator can still record either fix. Trace selection uses full precision.

Optional A–Z groups belong only to martellate. They are carried in mark
upload records and CSV backups; surveys do not export operational groups.
Missing groups in old uploads remain valid without changing their checksums.

### Session tree list and dendrometric summary

Active martellate offer **Elenco / Riassunto**, **Gruppi / Mappa**, then a
full-width **Fine** button. Tree surveys offer **Elenco / Riassunto**, then
full-width **Mappa** and **Fine** buttons. Observations offer
**Elenco / Mappa**, then **Fine**. Each opens its destination directly, with no
active-session tabs or **Dati raccolti** title. **Indietro** at top left returns
to the unfinished recording entry. Lists fill the remaining viewport and scroll
with sticky column headers.

Operational groups appear only for martellate. Survey recording, lists and
navigation have no group controls. Legacy locally stored survey groups are
ignored. The **Gruppi** view lists group, tree count and locally estimated
volume, including unassigned trees and totals, using the same calculations as
**Riassunto**.

The summary stacks **Numero alberi**, **Volume** and **Area basimetrica**
vertically in its own scroll area. It reuses Abies' chart renderer, species
palette, five-centimeter classes, legend, totals and diameter statistics.
Counts and basal area include trees with unknown volume. Volumes are computed
from the recorded diameter/height and the downloaded species equation; a
message identifies partial totals when height or coefficients are missing.
Older offline bundles can still show counts and basal area.

Everything is computed from the current session's saved IndexedDB trees.
Deleting a tree refreshes the summary. Changing views and leaving the summary
release the chart instances. No aggregates or chart images are stored or
uploaded. Chart.js, the shared calculation
modules and chart CSS are part of the offline shell. Only the small equation,
palette and diameter-class metadata are added to the reference bundle.

The active mark list has a **Gruppo** column after **N.** and uses Abies'
pencil/trash assets. Mark species and group cells have colored dots matching
the map. The **Gruppi** table shows the same group dots, including a yellow
**Senza gruppo** entry; totals have no dot.
The pencil opens a separate draft for number, species,
parcel, group, diameter and height. GPS coordinates, accuracy, capture time
and record identity are retained. Parcel warnings use the saved position.
Estimated heights follow the existing equation/provenance rules when their
inputs change; changing only the group leaves measurements untouched.

Edits commit atomically in IndexedDB and check duplicate numbers and stale
local revisions. Number defaults follow the
[tree-number contract](#tree-number-contract). Frozen uploads cannot be
edited. Canceling writes nothing; a failed
storage write keeps the editor open. Editing does not reset the unfinished
next entry. Lists, groups, charts, maps and CSVs use the edited saved rows.

### Species catch-all choices

New-tree species pulldowns
use `Altra conifera` and `Altra latifoglia` instead of Altro in every recording
mode. The client honors `selectable=false` and also excludes Altro by name
when using an older cached reference bundle or a legacy sticky default. It
does not alter saved sessions or observations. Previously recorded Altro trees
remain displayable, exportable, and uploadable by their original species ID;
server staging/import continues accepting historical IDs.

On import, Abies estimates volume from each species' configured equation and
mass from its own density. The new catch-alls initially reference Abete bianco
and Faggio, respectively; these explicit references are editable in Abies
Settings. They do not change species identity, field measurements or height
auto-population. Historical Altro initially has no volume equation.

After deployment, connected devices must fetch the refreshed references and
activate the new shell with `Aggiorna app` (or fully close/reopen after the
update downloads). A disconnected device cannot receive new species IDs until
it reconnects; failed refreshes retain the last-good snapshot and warning.

### Species equation identity

Volume equations use species IDs; height equations use species and region
IDs. Both the Abies marks form and Ipso resolve these associations by ID.
Renaming a species in Settings therefore
preserves its configured height and volume associations.

`reference.json` includes an additive `hypsometry_by_id` map:

```json
{"hypsometry_by_id": {"3": {"17": {"a": 7.0306, "b": -4.2563, "hypso_param_set_id": 12}}}}
```

The outer key is region ID and the inner key is species ID. The legacy
name-keyed `ipsometrica` map remains available for installed older clients.
Ipso prefers the ID map when present; a missing pair means no automatic
height and never borrows an equation by name. Older last-good bundles without
this map still work through the legacy lookup.

A disconnected device keeps its last-good bundle. Saved sessions and pending
uploads retain their measurements and original species IDs. Abies applies
configured volume coefficients when importing new records; equation edits
do not rewrite stored estimates or intervention totals.

## Storico

`Storico` is a top-level Ipso screen for locating previously marked or measured
trees. It lists only aggregates that contain at least one tree; empty harvest
plan items and empty surveys are not historical field work yet.

A mark is the existing Abies aggregate of all `TreeMark` rows linked to one
`HarvestPlanItem`. Its year is `HarvestPlanItem.year_planned`, and its label is:

```text
Martellata: <region>/<parcel> (<flags>) <year> (<count> alberi)
```

For a region-wide plan item, where no single parcel exists, the scope is the
region name alone. The plan name is omitted. Applicable flags appear as
**catastrofate**, **fitosanitario**, **psr**, comma-separated in that order;
the flags and their parentheses are omitted when none apply. For example:
**Martellata: Capistrano (catastrofate) 2026 (265 alberi)** or
**Martellata: Serra/27 2027 (510 alberi)**.
A survey includes all `TreeSample` rows below all of its
`Sample` rows. Its sort year is the year of its latest sample date, and its label
is:

```text
Rilevamento: <survey name> (<count> alberi)
```

The combined list is sorted by descending year. Marks precede surveys when the
year is equal; labels provide the stable order within the same kind and year.
Both structured and unstructured surveys are eligible, including inactive
surveys, as long as they contain measurements.
The **Cerca…** field matches the displayed label and year, ignoring case and
accents. Returning from a history detail view restores the filter and scroll
position.

Selecting a row requests its `detail_url` with the shared bearer. The endpoint
returns the tree number, qualified parcel name, common species name and
canonical species ID, diameter, height, stored `volume_m3`, latitude and
longitude. It also returns the current `diameter_class_mode`, total tree count
and `mapped_tree_count`.

For marks, **Gruppi** adds counts and stored volume by group, including
**Senza gruppo** and a total. Survey history has no operational groups. Old
cached mark details refresh online to obtain group data; offline, their group
view explicitly reports unavailable groups.

The detail view has three shared tabs: **Elenco**, **Mappa** and **Riassunto**, with **Mappa** selected initially. The list is read-only and
scrolls within the remaining viewport, with sticky column headers. The summary
reuses the session charts, species palette and diameter-class settings, but
uses the volumes stored in Abies rather than evaluating today's equations.
Trees without coordinates appear in the list and summary; only the map omits
them. Trees without stored volume still contribute to counts and basal area,
and a message identifies partial volume totals.

The history map reuses the standard Ipso orientation map, including parcel
geometry, basemap chooser, `Indietro`, live GPS position, and heading
arrow. It initially fits the selected tree coordinates. Tapping a marked tree
opens its species, group, diameter in centimeters and height in meters.
Survey markers retain their standard green/yellow basemap colors.
The position pin centers on live GPS. The map icon fits the
selected trees in Storico, the session compresa during fieldwork, or all
compresa outlines when Mappa is opened from the landing page.

Active and historical martellata maps display tree markers in different colors,
by species or group. They open with **Colori per specie**, using the same full
species-name catalog and shared palette as Bosco and the charts. The palette
button below **Inquadra la mappa** toggles **Colori per gruppo**. Groups have
fixed A–Z colors from the shared categorical palette; unassigned trees are
always yellow in group mode. These categorical colors stay unchanged across
basemaps. Color changes update existing markers without moving the map or
closing an open popup. The selection is retained per operation while Ipso stays
open; a reload starts with species again.

The bottom caption identifies the current mode. It sits between the scale and
attribution when their actual widths leave enough room, otherwise just above
them. Resizing, zooming and changing basemaps update its position. The scale is
flush with the bottom-left corner, with a thin border and no text shadow. The
same colors appear to the left of species/group names in mark lists and group
tables. The palette button is unavailable for old offline history copies lacking
group data; species colors remain usable until the history detail can refresh
online. The icon, palette and species catalog are all available offline;
coloring adds no reference fields, stored aggregates or uploaded data.

History detail responses use `Cache-Control: no-store`, so the service worker
does not retain bearer-protected data. After shape and identity validation, the
PWA writes the response to an application-owned IndexedDB `meta` row keyed by
history kind and ID. A row is usable for one hour from its successful fetch.
At or after the one-hour boundary it is treated as expired and a network request
is required; an expired response is not used as an offline fallback. Failed or
invalid responses never replace a cached row.

All three tabs use this one response without additional downloads or persisted
aggregates. Older cached entries remain usable: unavailable list fields display
as **—**, and missing volumes produce the partial-total message. Changing tabs
preserves the map position and releases chart instances when the summary is
hidden.

## Local IndexedDB schema

IndexedDB schema v11 captures canonical identity at the moment data is recorded:
the session stores its region and selected survey IDs, and each observation
stores region, parcel, species, and (for sampling) sample-area IDs. Display names
remain alongside them solely for the operator UI and CSV export. Upload payloads
use the captured IDs directly, so later renames, deactivation, or name reuse do
not remap an observation. Pre-v7 sessions remain uploadable through a legacy
name-resolution fallback against their saved/current reference bundle. Schema
v9 also formalizes the timestamped history-detail rows in the existing `meta`
store; it does not alter saved session or tree records.

Schema v10 adds the optional session `recording_draft` and `survey_name` fields.
Paused sessions retain `status=open`; no upload payload is frozen until export.
Draft writes check that the session is still open, and saving its next tree or
observation clears the draft in the same transaction as the record insert, so
a reload cannot restore an entry that was already saved. Older sessions without
a draft resume with a fresh entry. The additive upgrade preserves existing
sessions, trees, protected-resource snapshots and pending-upload payloads.

Schema v11 stores the chosen marking intervention in two forms:

- `harvest_item` is an optional local copy of the intervention's ID, label,
  region and parcel IDs/names, damaged flag and downloaded operator number
  maxima at session creation. Ipso uses
  its scope for the red parcel warning and its label in the continuation list.
  It survives pause/resume and reference refreshes and is not sent in uploads.
- `work_package_id` is the existing source-context identifier, sent with the
  upload. For marks it is `harvest:N`, where N is the intervention ID; structured
  surveys use `sampling_survey:N`. Abies uses an eligible marking intervention
  to preselect the import destination, which the reviewer can change. Eligibility
  and parcel scope are checked against current Abies data during import.

The `meta` store holds each mark pair's remembered next number under
`next_number:harvest:<intervention ID>:<normalized operator>`. It is shared
across local sessions for that pair and does not decrease after edits or
deletions. Sessions without intervention context continue from their own saved
trees and are not assigned an intervention automatically.

## Ipso -> Abies data

When an operator ends a non-empty Ipso session, the PWA first downloads a local
CSV backup to the phone. A session that fits one request uses the original
endpoint. Larger sessions use ordered pages.

```text
POST /api/ipso/uploads/
POST /api/ipso/uploads/pages/
```

The request must include:

```http
Authorization: Bearer <secret>
X-Ipso-Session-Id: <uuid>
Content-Type: application/json or multipart/form-data
```

The upload body contains:

- `session`: UUID, mode, schema version, reference version, work package,
  operator, timestamps, region, and damage flag;
- `records`: canonical Abies IDs and measurements for the mode;
- optional `csv_text`: the local CSV text for operator/audit recovery;
- for observation uploads with photos, multipart file parts named
  `photo:<client_photo_id>`. Observation location comes from the device GPS
  snapshot captured when the observation form opens, with save-time GPS used
  only if no initial fix was available. Camera-captured photos also include
  the device GPS snapshot captured just
  before the camera opens; gallery photos stay location-free, and photo EXIF
  GPS is ignored because mobile providers commonly strip it.

The PWA sizes each page using the record, byte and photo limits from its
reference snapshot. The default is 500 raw records per request. A session can
span any number of pages. Each page carries the same session UUID, transfer
digest and total raw record count, its zero-based offset, and the corresponding
slice of records and CSV. On retry, an acknowledged page returns the next
missing offset. Abies publishes one inbox item only after receiving every
page. The staged CSV reconstructs the phone export byte for byte.

Each accepted page reserves its record and photo IDs for that session.
A repeated ID rejects the entire new page and leaves the previously
acknowledged offset available for retry. An identical replay is idempotent.
If publication is interrupted after the inbox files are written, the phone
can retry the final page once storage is available.

When the phone replays a completed session, Abies checks the server's staged
JSON, checksum, ready marker, CSV and expected photo files. If files are
missing, Abies requests the missing pages from the phone's saved copy and
rebuilds the inbox directory. Repair preserves the upload's identity,
reviewed mode and import or rejection history. Abies discards the temporary
page bodies once the files are restored.

Every tree save in `martellate`, `samples`, and `free_survey` requires a fresh
device GPS fix. Ipso stores and uploads that fix's latitude, longitude, and
browser-reported `acc_m`, rounded to whole meters. The Abies accuracy fields
remain nullable so historical and non-Ipso imports without accuracy continue
to load.

Ipso currently records every tree as high forest (`coppice=false`). Parcel
economic management never determines individual-tree morphology:
coppice-managed parcels may contain high-forest trees. The parcel and sample-
area coppice flags remain in `reference.json` as management metadata, but the
recording path does not use them to classify a tree. Coppice sampling must be
introduced later as an explicit recording workflow rather than inferred from
the parcel.

Tree recording and edit forms label the measurements **Diam (cm)** and
**Alt (m)**, matching the Abies tree tables.

Supported modes are:

- `martellate` — marked trees for a harvest-plan item. Recording requires a
  positive height, either calculated using the configured species/region
  equation or entered manually. When no equation is available, a red message
  asks the operator to enter the height; it disappears after a valid height is
  supplied. The measured-height label is **Altezza (h) misurata**. Its flag
  distinguishes field measurements from calculated heights;
- `samples` — predefined/grid-based tree surveys;
- `free_survey` — free/unstructured tree surveys;
- `points` — named sets of manual points and continuous trace segments;
- `observations` — point observations with text, categories, GPS, and
  optional photos. The recording form has separate controls for selecting
  existing gallery photos and opening the camera. Ipso ignores photo EXIF GPS;
  the observation position is the initial device GPS fix captured when the
  observation form opens, and camera photos carry the pre-camera device GPS
  snapshot as photo metadata. The photo list displays filename,
  original/upload size, and `ok`/`errore` conversion status.

The inbox groups consecutive fixes with the same trace segment ID. An explicit
point gets its own row and note. The complete point set remains available for
download. A writer can import it from the inbox or the cartography editor.
The editor retains the measured fixes separately from editable drawings. Ipso
can record points in an empty named compresa after the next reference sync.
Point uploads require the numeric compresa ID. When a recording refers to a
deleted compresa, the inbox asks the reviewer to choose a current compresa
and lets them change the drawing name. The recorded session and fixes remain
in the original upload.

The unauthenticated upload endpoint validates size, schema, session UUID,
record count, field types, known species/parcels/sample areas/hypsometric sets,
and mode-specific invariants. Observation uploads also validate category IDs
and photo checksums. It stages accepted uploads in `IpsoUpload` and writes
`upload.json`, `upload.sha256`, optional `export.csv`, and optional staged
photo files under `ABIES_IPSO_INBOX_DIR`.

Uploading does not directly mutate forestry records. It creates a staged inbox
item. A logged-in Abies user can view upload metadata and previews. Import or
rejection requires writer permission, and the import endpoints perform the final
mode-specific validation against the selected target. Martellate rows must fit
the selected harvest-plan item scope: exact parcel for parcel items, or same
region for region-wide items. All tree recording and import modes require a
positive height; measured and calculated heights are both accepted. Missing
heights are record errors, even when `h_measured=false`. Predefined sample rows
must fit the selected
survey grid; if the session records the survey chosen in Ipso, selecting
another survey is only accepted when it uses the same grid. Free-survey rows
must be imported into an unstructured survey, where the import creates one
`Sample(sample_area=NULL)` for the session. Observation imports do not use a
target selector; they create `Observation` rows, category assignments, and
photo metadata/files directly from the staged session.

Tree imports (`martellate`, `samples`, `free_survey`) validate the complete
session before writing. Each error names the original Ipso row ID displayed in
the preview, rather than its position in the uploaded array. Date, diameter,
height, coordinates and storage errors have specific explanations. Ambiguous
number/date groups are excluded together instead of choosing a winner.

A review with row errors contains the accepted/excluded counts and one error
line per excluded row. The user can cancel or import the accepted subset after
exporting a recovery CSV. That CSV uses the destination's ordinary import
headers and adds the Ipso row ID, error reasons and original JSON record. Blanks
and source values are preserved. Correct the excluded data and use the ordinary
CSV importer to recover it; the Ipso session itself cannot be imported again.
See [Importazione](page-importazione.md) for the review controls.

The server signs the reviewed upload/target/row selection for the authenticated
user. The CSV response supplies an export receipt bound to that same review.
Partial import requires both tokens. They expire after 30 minutes. Immediately
before writing, the server validates again under the write lock. A changed
selection or destination returns a fresh review and requires a fresh export;
no subset is committed from an obsolete review.

`REVIEW_SALT` and `EXPORT_SALT` in `import_review.py` are public purpose
namespaces for Django signing, not secret values. Django signs with the
server's secret key; the separate namespaces prevent a review token from
being accepted as proof of export. The `v1` suffix identifies the token
contract. These signatures establish integrity, not encryption.

`REVIEW_MAX_AGE` is the maximum token age in seconds, currently 30 minutes,
applied separately to the review and export receipt. It limits how long an
open review can be confirmed. On expiration the user reviews and exports
again; staged data and the persistent recovery download are not expired.
The timeout supplements the live destination/row revalidation rather than
replacing it.

Survey imports also warn about unmeasured heights and GPS/parcel disagreements
among the accepted records. These warnings are confirmed along with a partial
review; an otherwise valid session uses the standard proceed/abort warning
modal. The submitted parcel remains authoritative because GPS can be wrong
under tree cover. Observation imports retain their whole-session transaction.

Duplicate uploads with the same session ID and checksum are idempotent. A second
upload with the same session ID but different content marks the staged upload as
conflicted.

Authenticated inbox actions use the web API's nonce protocol (see
[data architecture](data-architecture.md)). Forestry changes, import state,
digest invalidations and the completed response receipt commit together.
Staged files and import rows are parsed before claiming the nonce/acquiring
the write lock; the transaction rechecks the upload's state/mode/checksum and
the selected target's version before applying those rows. A changed context
requires reloading and trying again. Rejected imports retain their diagnostic
message separately after rollback, but do not consume the nonce or keep partial
forestry writes. A diagnostic cannot overwrite an upload concurrently imported,
rejected, deleted or edited.

A successful partial import is terminal too: `state=imported`, displayed as
**Importato parzialmente**, with accepted/excluded counts in its summary. Its
`import_result` stores accepted source IDs, excluded source indices/IDs/reasons,
imported count and any idempotent duplicate count. This audited result commits
with the accepted domain records and nonce receipt. Replaying the same request
returns the same result; another import attempt is refused. The original staged
JSON remains intact, and writers can download the excluded-row CSV again from
the completed session.

Inbox deletion removes staged files only after the database commit. Mode edits
restore the previous staged payload/checksum if their nonce-backed transaction
rolls back normally. This is not a filesystem crash-recovery protocol: a process
or host interruption during a file rewrite can still require reconciliation,
and interrupted creation of observation photos can leave unreferenced files.

## Tree-number contract

### Starting-number defaults

Number defaults are editable suggestions. Marks may be saved without a number;
all survey trees require a positive integer before save, upload or import.
Submitted numbers are preserved, with PAI identifiers stored separately from
sample-local row numbers as described below.

Downloaded maxima use the last successful reference refresh and remain
available offline. When reference data has no mark maxima, defaults use known
local numbering data.

- **Martellate:** the counter is scoped to **(intervention, operator)**, using
  the intervention ID and the operator name normalized by trimming whitespace
  and ignoring case. With no known numbered trees or remembered counter for
  that pair, the field starts blank. Unnumbered trees do not start the counter.
  Once numbering begins, propose the pair's highest recorded number + 1,
  including previous sessions for that same pair and the downloaded Abies
  maximum. The highest known value from local work, the current reference and
  the captured session context wins.
  Remembered next numbers do not decrease after an edit or deletion.
  The operator may choose the first number, override a proposal, or clear it.
  A different intervention has an independent counter; changing parcels within
  the same intervention does not restart it.
  Blank numbers are stored and imported as `TreeMark.number = NULL`. Marks
  with diameter at or below 17 cm are stored unnumbered and do not advance the
  numbered-tree sequence, even if a number was entered.
- **Rilevamenti predefiniti:** numbering is scoped to the selected
  **(structured survey, sample area)**. Propose the maximum numbered tree in
  that area in the current local session + 1. If none exists locally, use the
  downloaded Abies maximum for that survey/area + 1; if neither exists,
  start at **1**. Selecting another area uses its own sequence; returning to
  an area continues it. There is no per-operator carry-over.
  Ipso rejects duplicates within the selected sample area in an upload and
  numbers already present in Abies for that survey/area. Abies rechecks the
  number and the sample area's survey/parcel membership. Its uniqueness rule
  also includes `shoot`, since coppice shoots can share a tree number; the
  current Ipso sample UI records only high-forest trees without shoots.
- **Rilevamenti liberi, ordinary trees:** each new Ipso session starts at
  **1**, then proposes its highest ordinary-tree number + 1. There is no
  existing survey or sample area to continue. The sequence belongs to that
  session, rather than to an operator, intervention or parcel, and never
  carries into another free session. PAI identifiers do not seed this
  ordinary-tree sequence. Numbers must be positive and unused within that
  session/sample; another sample in the same survey may reuse them. Abies
  imports the supplied numbers without assigning replacements to blank rows.
- **Rilevamenti liberi, PAI trees:** preserved-tree numbering is parcel-scoped.
  Propose the maximum locally recorded PAI number in the selected parcel + 1;
  otherwise use the downloaded PAI maximum for
  that parcel + 1, or **1** if neither exists. This number becomes
  `preserved_number` on import; Abies assigns the separate sample-local
  `number`. Starting a new free session does not reset PAI identity.

Pausing and resuming restores the unfinished number exactly, including a
deliberately blank field. It does not restart a sequence or replace a manual
entry. A blank survey draft must be completed before saving the tree.
Sessions without an intervention retain their saved numbers and are not
automatically attached to the currently active intervention.

Counter scope does not change mark uniqueness: Abies requires non-null tree
numbers to be unique across the entire destination intervention, regardless of
operator. Operators coordinate disjoint ranges, for example Mario starts at
1 and Luigi at 200. Separate operator defaults do not allow duplicate mark
numbers within that intervention.

If `reference.json` is stale, Ipso may propose an outdated next number. Import
code must still preserve the submitted number exactly, and mode-specific server
validation must reject invalid or conflicting rows rather than silently
auto-renumbering them.

### Local validation and session lifecycle

The UI preflight and IndexedDB append transaction share one number-scope rule.
The transaction rechecks uniqueness while holding the sessions/trees write
scope, so another tab cannot bypass the preflight. Blank numbers remain valid
where the mode allows them. Appends and deletes require an open session;
pending-upload, exported and abandoned records cannot be changed by a stale
recording tab. Freezing an upload checks its record identities and count against
the current transaction snapshot. If another tab changed the rows while CSV or
payload preparation ran, closing fails and leaves the session open for a fresh
export; it never freezes a payload silently missing those changes. Local-only
CSV export checks the same snapshot before marking an open session exported.

## Authorization boundaries

Device endpoints using the shared bearer:

- `GET /ipso/reference.json`
- `GET /ipso/map.geojson` (legacy alias `/ipso/terreni.geojson`)
- `GET /ipso/map-overlays.json`
- `GET /api/ipso/history/<mark|survey>/<id>/`
- `POST /api/ipso/uploads/`
- `POST /api/ipso/uploads/pages/`

Abies session login required:

- `GET /api/ipso/inbox/`
- `GET /api/ipso/uploads/<id>/`

Abies writer permission required:

- `POST /api/ipso/uploads/<id>/reject/`
- `POST /api/ipso/uploads/<id>/import-martellate/`
- `POST /api/ipso/uploads/<id>/import-samples/`
- `POST /api/ipso/uploads/<id>/import-free-survey/`
- `POST /api/ipso/uploads/<id>/import-observations/`

Abies admin permission required:

- `GET /api/ipso/uploads/<id>/download/`
- `POST /api/ipso/uploads/<id>/delete/`
- `POST /api/ipso/uploads/<id>/mode/`

The shared secret prevents casual unauthenticated reads/uploads. It does not
prove which device or operator made a request, and compromise of the secret gives
access to all bearer-protected Ipso device endpoints until the secret is rotated.

## Rate limiting and abuse controls

The upload endpoint has application-level controls:

- bearer check;
- request size cap: `ABIES_IPSO_UPLOAD_MAX_BYTES`, default 30 MiB;
- per-request record count cap: `ABIES_IPSO_UPLOAD_MAX_RECORDS`, default 500;
- in-memory rate limit: `ABIES_IPSO_UPLOAD_RATE_LIMIT` per
  `ABIES_IPSO_UPLOAD_RATE_WINDOW_S`;
- strict payload validation before staging;
- expired incomplete transfers are cleared when a new transfer starts, after
  30 days without an accepted new page.

The application rate-limit key uses Django `REMOTE_ADDR` by default. When the
request comes from a configured trusted proxy, Abies instead uses the first
address in `X-Forwarded-For`. Configure trusted proxy networks with
`ABIES_IPSO_UPLOAD_TRUSTED_PROXIES`; the deployment default covers loopback and
common Docker bridge networks.

Apache is the public edge and must sanitize forwarding headers before proxying
to Django. Do not let a public client choose its own `X-Forwarded-For`;
clients can spoof that header unless Apache overwrites or removes it.

Because `_UPLOAD_ATTEMPTS` is in-process memory, the app-level limit is per
Django process and resets on restart. Treat it as a modest backstop. Apache-side
controls can still be added for stronger DoS protection, but Apache
`mod_ratelimit` is bandwidth throttling, not request-count rate limiting.
