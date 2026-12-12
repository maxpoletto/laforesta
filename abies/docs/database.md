# Database model

Core relational tables that underpin Abies.  Per-domain JSON digests appear
in the individual page docs (`docs/page-*.md`).  Most mutable domain tables
inherit `version` (int), `created_at`, and `modified_at` columns; table
signatures below omit those inherited columns unless a timestamp has
domain-specific meaning.

`TimestampedModel.modified_at` advances on full and nonempty partial saves;
`save(update_fields=[])` remains a no-op. `created_at` stays fixed. The base
class does not increment `version`: accepted edit operations own that token,
while derived-only parent totals keep it unchanged. Infrastructure queryset
writes used only to acquire a lock do not create timestamps, versions or
history. User, SiteSettings and IpsoUpload have the separate contracts
described in their table definitions below.

Mutable domain tables are tracked by django-simple-history and surface in
the Controllo audit log; `docs/page-controllo.md` lists which tables are
audited and the contract that keeps that coverage complete.

## Species equation identity

`volume_equation` is a history-tracked TimestampedModel with a unique
`species_id`, matching the species foreign key already used by `hypso_param`.
It stores `b0`, `b1`, optional `b2` (Decimal(18,10)), and a free-text source,
or an explicit `proxy_species_id`. The two representations are mutually
exclusive. Its equation is `V_dm³ = b0 + b1 D²h [+ b2 D]`, with D in cm and
h in meters; divide by 1000 for m³. A proxy retains its own species identity
and density and uses the referenced species' coefficients.

Recognized new reference species receive initial coefficient/proxy defaults
once, using canonical common or Latin names at initialization. Later saves
preserve edited equations. Runtime estimates resolve equations by species ID.

Height rows retain `(param_set_id, region_id, species_id)` identity. Their
`source` records imported/computed/manual origin, and `origin_set_id` preserves
the original set when an unchanged row is copied into a later snapshot.
Manual equations may omit sample count `n` and fit quality `r2`; both are nullable.
Set sources additionally include `mixed`. Partial edits preserve all other
species/region pairs and archive the previous active snapshot.

Runtime height lookup uses region/species IDs, and volume lookup uses the
species-owned equation. Display names never select a runtime equation. Captured
tree heights, volumes and masses remain unchanged by reference edits.

## App metadata

- `terrain_source`: checksum (SHA-256 primary key), size and creation time.
  The immutable bytes live in `TERRAIN_DIR/sources/<checksum>.tif`.
- `terrain_dataset`: versioned, history-tracked name, active flag and current
  dataset-revision reference. Accepted interpretation changes retain earlier
  revisions and appear in Controllo.
- `terrain_dataset_revision`: UUID, dataset reference, immutable raster
  descriptors and provider metadata, and creation time. Raster descriptors
  refer to accepted source checksums and retain filenames and interpretation.
  `datasets/<UUID>/manifest.json` stores the same immutable input description.
- `terrain_revision`: UUID, compresa, input fingerprint, product manifest,
  creation time and supersession time. `terrain_refresh.terrain_revision_id`
  identifies the active print snapshot. Its manifest references numerical
  layer UUIDs and reusable contour and external-vector fingerprints.
- `terrain_layer`: UUID, compresa, resolution key, numerical fingerprint,
  manifest, active flag, creation and supersession times. At most one active
  product exists per compresa/resolution (a partial unique constraint).
  The manifest records immutable numerical sources and prepared coverage.
  Older complete tile directories are adopted with hard links, so each
  resolution has independent retention without duplicating raster bytes.
  Derived products have no domain edit version or audit history.
- `terrain_import`: private staging UUID, owner, lifecycle state, file offsets,
  inspection results, options and timestamps. Staging is not a domain edit
  and has no audit history; accepted datasets have their own audited record.


- used_nonce: (id:int, nonce:string, user_id:int, request_hash:string,
  response_json:text, created_at:datetime) — UNIQUE(nonce, user_id)
  - A successful authenticated API operation's replay receipt, retained for
    24 hours. `request_hash` is the SHA-256 identity of its method, path/query
    and normalized payload (including uploaded-file checksums).
  - The pending claim and completed response are written in the same
    transaction as the domain mutation; an empty pending response is never
    committed. Concurrent claims serialize on the unique constraint.
  - Legacy receipts with a blank `request_hash` preserve their former replay
    behavior until expiry. See [data architecture](data-architecture.md) for
    the request/transaction contract.

- user: extends AbstractUser with (role:string, login_method:string,
  landing_page:string, version:positive int)
  - role is one of `admin`, `writer`, `reader`.
  - login_method is one of `password`, `oauth`.
  - `landing_page` is a blank-or-same-site app URL used after login and by `/`.
  - Inherits from AbstractUser: username, password, email, first_name,
    last_name, is_active, date_joined.
  - AUTH_USER_MODEL = `apps.base.User` must be set before the first migration.
  - `version` starts at 1 and advances atomically on ordinary model saves,
    including partial saves. A `last_login`-only save or empty `update_fields`
    leaves it unchanged. Settings compares the submitted version under its
    account locks and rejects stale forms before any account mutations.
  - Direct bulk/queryset updates bypass `save()`;
    any account-changing bulk writer must advance the version explicitly.

- site_settings: singleton runtime settings row.
  - `default_landing_page` is the blank-or-same-site app URL used when a user
    has no personal landing page.
  - `diameter_class_mode` is `centered`, `shifted_up`, or `shifted_down` and
    defines how integer centimeter diameters map into five-centimeter classes
    across Bosco, Martellate, Rilevamenti, and their dendrometry CSV matrices.
  - The singleton is history-tracked. Both setting fields appear in Controllo;
    writes through Impostazioni attach the authenticated writer/admin as the
    history user.

OAuth provider credentials are supplied exclusively through environment
variables; see [security](security.md#ms-365-oauth-configuration). Allauth's
`socialaccount_socialapp` and `socialaccount_socialapp_sites` tables are retained
as empty compatibility tables for upstream migrations and token foreign keys.
Abies never consults them for provider configuration. `SocialAccount` identity
links and the token table retain their normal schema and cleanup behavior.

## Parcel map

- `base_mapcollection` keeps the GeoJSON collection members (such as its name
  and source bounding box) under primary key 1. The features array is assembled
  on read. An installation without a map returns an empty FeatureCollection.
- `base_mapfeature` stores one Polygon or MultiPolygon per row, its GeoJSON
  geometry and remaining feature members, and an optional protected parcel FK.
  The primary key is independent of the source feature ID. Primary-key order
  preserves import order. A parcel may have several independently versioned
  pieces. Unmatched features retain their source properties.
- `base_historicalmapfeature` stores complete revisions of the affected feature.
  The import establishes a baseline. Parcel metadata edits do not copy the
  geometry. Controllo identifies geometry edits by feature, parcel and version.

`base_cartographylease` stores transient edit ownership, one row per compresa
(`region_id` is the primary key). Its fields are `owner_id`, an unpredictable
UUID `token`, and `expires_at`. Acquiring or renewing extends ownership by five
minutes. Only the matching owner/token can renew an unexpired lease; expired
ownership can be replaced atomically. Old tokens cannot release a replacement.
The record has no domain edit version or audit history. Its lifetime is distinct
from the short SQLite write transaction used to acquire or verify it.

## Ipso staging

These tables, including their audit history, live in the Abies server database.
The `apps/ipso` Django migrations run during the server's `manage.py migrate`
step. The mobile PWA keeps its separate local IndexedDB storage; it does not
run these migrations. See [Ipso integration](ipso-abies.md#server-and-mobile-storage).

- ipso_upload: (id:int, session_id:string, mode:string, schema_version:int,
  reference_version:string, work_package_id:string, operator:string,
  record_count:int, record_date:string, checksum:string, inbox_path:string,
  state:string, received_at:datetime, updated_at:datetime,
  imported_at:datetime nullable, imported_by_id:int nullable,
  target_type:string, target_id:int nullable, error_summary:string,
  import_result:json, category_ids:json nullable, point_region_id:int nullable,
  region_ids:json nullable)
  - One completed Ipso mobile session staged for later import. `session_id` is
    unique, so identical client retries are idempotent and conflicting retries
    are marked `conflict`.
  - `record_date` is the earliest valid ISO date among staged records. It is
    persisted when the upload is staged so the import inbox can list historical
    uploads without reopening `upload.json` for every row. `updated_at` is
    refreshed on every state change.
  - `checksum` is the SHA-256 of the canonical staged JSON. `inbox_path` points
    to the directory containing `upload.json`, `upload.sha256`, optional
    `export.csv`, and, for observation uploads with photos, an optional
    `photos/` subdirectory containing staged photo blobs keyed by client photo
    id.
  - Successful domain import records `imported_at`, `imported_by`,
    `target_type`, and `target_id`; rejection/conflict details are stored in
    `error_summary`.
  - `import_result` records the completed tree import: `imported`,
    `skipped_duplicates`, `accepted_record_ids`, `excluded_count`, and
    `excluded` entries containing source array index, original Ipso record ID
    and error messages. It is audited with the terminal state change and
    written in the same transaction as the accepted forestry rows. An imported
    session with exclusions is displayed as **Importato parzialmente**; it
    cannot be imported or have its mode changed again. The staged source stays
    intact so its excluded rows can be exported for CSV correction/recovery.

  - For the `points` mode, `work_package_id` displays the point-set name and
    `record_count` counts explicit points and contiguous trace segments.
  - `category_ids` holds the distinct observation category IDs in the staged
    records. Settings uses them to protect categories awaiting import. For a
    legacy observation upload, it reads the verified staged payload.
  - `region_ids` includes the regions of the session and individual records.
    Cartografia checks both accepted pages and completed uploads so an operator
    cannot delete the compresa while fieldwork awaits import.

- ipso_ipsouploadpage: (id:int, session_id:string, offset:int, end:int,
  transfer:string, checksum:string, received_at:datetime, body:binary nullable,
  upload_id:int nullable, category_ids:json nullable, region_ids:json nullable)
  - One receipt per (session_id, offset). Offsets and the exclusive end count
    raw records. Pending pages retain their validated records, CSV slice and
    optional photos, plus their distinct observation category IDs. Finishing
    a session moves category tracking to the published `IpsoUpload`, links
    its receipts and clears their binary bodies in the same transaction.
    During repair a linked receipt temporarily holds its verified page again.
    Abandoned repair bodies expire after 30 days of inactivity. Deleting
    the completed upload also removes its receipts.

- ipso_ipsopendingidentifier: (id:int, page_id:int, session_id:string,
  kind:string, value:string)
  - The unique (session_id, kind, value) reserves a record or photo ID
    within an unfinished transfer. A rejected page rolls back its reservations.
    Publication or expiry releases them.

## Geographic concepts

- satellite_credentials: (singleton_id:int, client_id:string,
  encrypted_secret:text)
  - The installation's Copernicus credentials occupy at most one row.
    The encrypted secret uses a key derived from the instance's Django key.
    The edit version advances when an admin saves or removes the pair.
    History excludes the client ID and encrypted secret.

- terrain_refresh: (region_id:int, state:string, source:string,
  searched_through:date nullable, retry_at:datetime nullable,
  finished_at:datetime nullable, revision_id:uuid nullable,
  failure:json, requested_by_id:int nullable)
  - One durable job and status per compresa. `source` identifies the
    published map versions last processed. `revision_id` points at the
    active on-disk satellite revision. `failure` stores a reason code and
    an optional HTTP status. `requested_by_id` keeps the actor of a manual
    job until completion. History records the manual request and its outcome.

- satellite_revision: (id:uuid, region_id:int, superseded_at:datetime nullable)
  - Registry of immutable, published revision directories. Bosco pins the
    revision ID across requests. A superseded revision expires after 24 hours.

- satellite_season: (id:int, region_id:int, start:date, date:date nullable,
  geometry:string)
  - One record per compresa and seasonal window. The selected date may be
    empty. The parcel fingerprint identifies the geometry used for the search.

- region: (id:int, name:string, description:text, map_key:uuid,
  version:int, created_at:datetime, modified_at:datetime)
  - A compresa has a unique name and an optional description. Cartografia
    records edits in the audit history. Its ID stays the same after a rename.
  - Satellite imagery and printable-map context use the immutable, unique
    `map_key` as their directory name. Renaming a compresa preserves both
    datasets. A new compresa can reuse a name and gets its own directory.

- eclass: (id:int, name:string, description:string, coppice:bool,
  min_harvest_volume:int, version:int, created_at:datetime, modified_at:datetime)
  - A parcel economic class has a unique name (up to ten characters), an
    optional description, and a coppice or high-forest classification.
    `min_harvest_volume` is the minimum standing volume in m³/ha for harvesting.
  - Settings edits are versioned and audited. Parcels refer to the class by ID.
    An empty catalog starts with the six [settings defaults](page-impostazioni.md#reference-tables).

- parcel: (id:int, name:string, region_id:int, eclass_id:int,
  area_ha:decimal nullable, ave_age:int nullable, location_name:string,
  altitude_min_m:int nullable, altitude_max_m:int nullable, aspect:string,
  grade_pct:int nullable, desc_veg:string, desc_geo:string,
  cutting_plan:string, harvest_mechanism:string,
  intervention_interval:int nullable, standards_per_ha:int nullable)
  - Represents a forest parcel. `name` is typically an alphanumeric string like
    "11" or "2a".
  - `area_ha` is cadastral area in hectares, or null when it is unknown.
  - `ave_age` is the stated (official) average age of trees in the parcel. It
    may differ from the computed average of the age of sampled trees.
  - altitudes are in meters; `grade_pct` is the parcel's average slope.
  - `desc_veg` and `desc_geo` are strings that describe the vegetative and
    geologic state of the parcel, respectively. `cutting_plan` describes the
    applicable cutting prescription, and `harvest_mechanism` describes the
    expected extraction system.
  - `intervention_interval` and `standards_per_ha` apply only to coppice
    parcels. SQLite triggers enforce that both are NULL for high-forest
    parcels and both are non-NULL for coppice parcel writes.

- sample_grid: (id:int, name:string, description:string)
  - Denotes a set of sample areas (below). We use `grid` in the name because the
    sample areas are typically laid out on a uniformly spaced rectangular grid
    generated by the sample area generation tool (see `campionamenti.md`), but
    other geographical arrangements are of course possible.

- sample_area: (id:int, sample_grid_id:int, number:string, parcel_id:int, lat:real,
  lon:real, altitude_m:int, r_m:int, note:string nullable)
  - `number` is a manually assigned identifier (usually numeric, occasionally
    suffixed like "27 bis"). Unique per (grid, compresa); the schema's
    `unique_together(sample_grid, parcel, number)` is a weaker backstop, with
    full per-compresa uniqueness enforced in the application layer.
  - The sample area is always a circle of radius r_m meters centered at (lat,
    lon).
  - Due to measurement errors (e.g., at parcel boundaries), (lat, lon) may not
    be within the bounds of the stated parcel. (Both parcel id and (lat, lon)
    are recorded to allow finding these errors automatically in the future.)
  - `note` (optional) is an additional arbitrary string (e.g., for recording
    local conditions).

## Observations

- observation: (id:int, date:date, text:string, lat:real, lon:real,
  region_id:int nullable, acc_m:int nullable, operator:string, source:string,
  upload_session_id:string, client_record_id:string,
  import_fingerprint:string nullable, created_by_id:int nullable)
  - A point observation recorded in the forest. `lat` and `lon` are required;
    `region_id` scopes the observation to a compresa. It is nullable only for
    legacy/repair rows; new Ipso observation imports require a valid region.
    `acc_m` records GPS accuracy in meters when available. Line/polygon
    cartography is intentionally separate and not represented by this table.
  - `operator` is the field operator name when supplied by Ipso.
    `created_by_id` is the authenticated Abies user who created or imported
    the row. `source`, `upload_session_id`, `client_record_id`, and
    `import_fingerprint` preserve
    upload/import provenance without making observation rows depend on the
    lifecycle of `ipso_upload` rows. Non-empty `import_fingerprint` values are
    unique for idempotent imports.
  - Rows are history-tracked and appear in Controllo. Category join rows and
    photo metadata rows are not audited separately.

- observation_category_assignment: (id:int, observation_id:int,
  category_id:int)
  - Many-to-many join between observations and `observation_category`. Each
    observation must have at least one category, enforced by Abies write and
    import validation. Rows are unique per `(observation_id, category_id)`.
    Category deletion is protected while assignments exist; categories should
    normally be deactivated instead.

- observation_photo: (id:int, observation_id:int, file_path:string,
  content_type:string, size_bytes:int, width_px:int nullable,
  height_px:int nullable, checksum:string, original_filename:string,
  lat:float nullable, lon:float nullable, taken_at:datetime nullable)
  - Metadata for a photo stored on the filesystem, not in SQLite. `file_path`
    is a generated relative path under `OBSERVATION_MEDIA_DIR`
    (`data/observation-media` by default); user-provided filenames are kept
    only as display metadata and never used as storage paths.
  - `checksum` is the SHA-256 of the stored file content. `width_px` and
    `height_px` are optional because upload/import code may not always inspect
    image dimensions. `lat`/`lon` and `taken_at` are retained for structured
    import/backward compatibility; the Ipso PWA does not populate them from
    photo EXIF. `lat` and `lon` must be null together or non-null together.

## Trees

- tree: (id:int, species_id:int, estimated_birth_year:int nullable,
  coppice:bool)
  - Denotes a tree identity over time. Species, coppice morphology, and
    estimated birth year are tree-identity facts.
  - Observation rows (`tree_sample`, `tree_mark`) carry the authoritative
    parcel, GPS fix, GPS accuracy, operator/provenance, preserved-tree identity,
    and measurement facts for a specific field observation or operation.
  - Coppice is true if this tree has coppice morphology. There may be coppice
    trees in a non-coppice parcel and vice-versa.

This table may be initialized in bulk via import of existing CSV files.

Due to error in GPS measurements and transience of tree markings (spray paint,
etc.), it is possible for the same physical tree to appear more than once, e.g.
as part of a sample one year but as marked for cutting some years later (see
samples and marks below). Sampled trees are used for per-hectare biomass
estimates. Marked trees are normally used in high-forest parcels to
cross-check actual harvest mass totals; region-wide damaged/sick
interventions may also mark trees whose parcel is technically coppice.
A tree may in principle appear in both
roles (sampled one year, marked some years later), but this is rare; consumers
of either dataset should treat them as independent observations unless a row
explicitly reuses the same `tree_id`.

## Harvest plans

- harvest_plan: (id:int, year_start:int, year_end:int, name:text,
  description:text, active:bool)
  - Denotes a multi-year harvest plan, comprising all or most parcels.
  - `name` is a short name used for selector widgets (e.g., "Piano di taglio
    2026-2040"), `description` is a longer text (sentence to short paragraph).
  - `active` selects the operational plan offered for new Ipso martellate.
    Set explicitly through **Piano attualmente attivo** in **Modifica piano**;
    activating a plan deactivates the previous one atomically, advancing both
    edit versions and histories. At most one plan can be active; none is allowed.
    Bosco defaults to this plan but its view selector only changes the URL.

- harvest_plan_item: (id:int, harvest_plan_id:int, region_id:int nullable,
  parcel_id:int nullable, state:int, year_planned:int,
  date_actual:date nullable, volume_planned_m3:decimal nullable,
  volume_marked_m3:decimal nullable, volume_actual_m3:decimal,
  intervention_area_ha:decimal nullable, damaged:bool, unhealthy:bool,
  psr:bool, note:string nullable)
  - Denotes a calendar item in the harvest plan, i.e., that the given parcel
    will be cut in the given year.
  - We specify both `region_id` and `parcel_id` because some operations (e.g.,
    collecting storm-damaged plants) are approved region-wide. A trigger
    enforces (`region_id` is null XOR `parcel_id` is null).
  - Manual and calendar-import target edits must retain every linked mark in
    scope: a parcel item includes only that parcel; a region item includes all
    parcels in that region. Safe widening/narrowing does not move the marks.
    Linked harvests separately prevent changes to the target and worksite flags.
    These parent-edit checks live in shared application validation because
    child-row constraints alone do not guard edits to their parent.
  - `state` is an enum: `planned=0, marked=1, open=2, harvesting=3, closed=4`.
    Transitions normally move forward. The sole backward transition is the
    admin-only `closed → open` reopen operation. Coppice items skip `marked`.

    | Transition | Mechanism |
    |---|---|
    | `planned → marked` | automatic: first `tree_mark` insert |
    | `planned/marked → open` | manual: `harvest_transition` (open=true) |
    | `open → harvesting` | automatic: first linked `harvest` insert |
    | `harvesting → closed` | manual: `harvest_transition` (open=false) |
    | `closed → open` | manual, admin-only: `harvest_transition` (open=true) |
  - `year_planned` is the planned year.
  - The existing `base_historicalharvestplanitem` table also has nullable JSON
    `mark_changes`, populated for selected marked-tree metadata edits and
    explicit height/volume/mass recalculation. Each element contains a `row_id`,
    the recorded tree `number`, and `before`/`after` dictionaries with `group`,
    `operator`, `h_m`, `volume_m3` and/or `mass_q`. Measurements retain canonical
    decimal strings or nulls. One event represents the whole batch, including
    any updated intervention total. Metadata-only edits leave the parent
    unchanged; a recalculated total follows the derived-write timestamp policy
    while preserving its edit version and lifecycle.
  - `date_actual` is the date of the earliest `tree_mark` (and so the date
    of the implicit `planned → marked` transition). NULL while state is
    still `planned`. For coppice items it is set by the manual
    Apri-cantiere transition.
  - Open / close events live in `harvest_transition` and link back via
    `harvest_transition.harvest_plan_item_id`. Reopening retains the original
    pair and appends another open event; closing again appends another close
    event.
  - Volumes are all in m³. `planned` comes from the plan, `marked` is the
    (cached, materialized) sum of `tree_mark.volume_m3` for all tree_marks
    under this item, `actual` is the sum of `harvest.volume_m3` for all
    harvests linked back to this item. `planned` and `marked` are null
    for coppice harvest plan items, but `actual` is not (once there have
    been some harvests).
  - `intervention_area_ha` is the area cut this year (only set for coppice
    items where staged cuts split a parcel across multiple years; NULL for
    a whole-parcel cut).
  - The boolean flags (`damaged`, `unhealthy`, `psr`) correspond to those in
    `harvest`. See that table for details.
  - `note` carries free-text annotations from the import — typically used by
    coppice continuation rows (e.g., `Cont. intervento 2028`).
  - Deletion is **blocked at the schema level** while a linked
    `tree_mark` or `harvest` exists: both foreign keys use ON DELETE PROTECT.
    Lifecycle state alone is not a deletion condition because it remains
    advanced after those substantive records are removed. System-managed
    `harvest_transition` history belongs to the item and uses ON DELETE
    CASCADE, so it requires no separate user action.
  - The View/Edit-harvest-plan-item modal carries an "Esporta"
    button that dumps the item's `tree_mark` and `harvest` rows as a
    zip (see `piano-di-taglio.md`). The dangerous-delete flow reuses
    that endpoint as a forced-download step before the user clears
    the dependencies. In practice plan-item deletion only matters for
    demo/test cleanup; real operational data should not be deleted.

- harvest_transition: (id:int, harvest_plan_item_id:int, open:bool,
  date:date, note:string)
  - Denotes an opening or reopening (`open = true`) or closing
    (`open = false`) of a harvest plan item. An item can have multiple
    open/close pairs when an admin reopens it.
  - `date` is a user-specified date.
  - `note` is user-specified text, often a regional permit number.
  - Opening dates and notes can be corrected in the Intervento edit form,
    guarded by the parent item's version. Corrections preserve the event ID
    and lifecycle state. Events are audited in `base_historicalharvesttransition`.
    Initial history baselines supply a before value for event corrections;
    baselines do not appear as user writes.
  - ON DELETE CASCADE from `harvest_plan_item`: transition rows are
    system-managed lifecycle history and disappear with their owning item.

- harvest_detail: (id:int, description:text, interval:int nullable)
  - A reusable harvest instruction, e.g., "Preferentially cut white firs of
    diameter 20-40cm". `interval` denotes the harvest interval for coppice
    parcels (nullable for non-coppice).

- parcel_plan_detail: (harvest_plan_id:int, parcel_id:int,
  harvest_detail_id:int) — PK is (harvest_plan_id, parcel_id)
  - Maps a harvest detail to a parcel within a plan.

## Operations on specific trees

### Surveys and samples

- survey: (id:int, name:string, sample_grid_id:int nullable,
  description:string, active:bool)
  - Represents a high-level tree survey, typically consisting of one or more
    samples.
  - `name` is a short human-readable label used in pulldowns and cross-page
    references (e.g., `Bosco completo 2026`); unique within the app.
  - `active` is true if this survey is being used to compute dendrometric data
    (see page-impostazioni.md > Dendrometric data). Any number of surveys (or
    none) may have this flag set to true at the same time, but only structured
    surveys can be active. The database enforces `active = false OR
    sample_grid_id IS NOT NULL`.
  - Structured surveys are associated with a `sample_grid` of physical sample
    areas. Unstructured surveys have `sample_grid_id = NULL`; they are not
    statistically expandable and cannot be selected for dendrometric settings.
    They may still be used as hypsometry sources when they contain measured
    high-forest tree rows (see "Hypsometric parameters" below).
  - For structured surveys, each sample area is visited at most once. A
    structured survey is "complete" when every sample area in the survey's
    sample grid has been visited. Unstructured surveys count dated samples but
    have no grid-wide completeness denominator.

- sample: (id:int, sample_area_id:int nullable, survey_id:int, date:date)
  - Represents a dated group of tree measurements in a survey. Structured
    samples point at one sample area; unstructured samples have
    `sample_area_id = NULL`.
  - Schema-level triggers enforce the survey/sample-area invariant on INSERT
    and UPDATE of `sample`: structured surveys require a sample area whose
    `sample_grid_id` matches the survey's `sample_grid_id`; unstructured
    surveys require `sample_area_id = NULL`.
  - `UNIQUE(sample_area_id, survey_id)` enforces one structured sample per
    sample area and survey. Because SQL unique constraints allow multiple NULL
    values, unstructured sample grouping is source-specific application logic
    rather than a database uniqueness rule.

- tree_sample: (id:int, sample_id:int, tree_id:int, parcel_id:int,
  number:int, preserved_number:int nullable, shoot:int, standard:bool,
  d_cm:int, h_m:decimal nullable, l10_mm:int, pressler_coeff:decimal,
  h_measured:bool, volume_m3:decimal nullable, mass_q:decimal nullable,
  lat:real nullable, lon:real nullable, acc_m:int nullable,
  operator:string, note:string, import_fingerprint:string nullable)
  - Measurement of a tree during a sample visit. PK is synthetic `id`.
    Two uniqueness constraints are enforced. `UNIQUE(sample_id, tree_id,
    shoot)` prevents measuring the same physical tree/shoot twice in one sample.
    `UNIQUE(sample_id, number, shoot)` prevents two different tree rows from
    reusing the same sample-local tree/stump number and shoot within one sample.
  - `parcel_id` is the parcel asserted for this observation. It is non-null.
    For structured samples it must match `sample.sample_area.parcel_id`; for
    unstructured samples it is supplied by the row.
  - `number`: 1-based counter of trees within a sample. It reflects the
    operator/sample sequencing and is also the physical identity anchor in the
    structured-sample convention. Separate unstructured samples may restart
    this sequence; uniqueness never extends to their whole survey.
  - `preserved_number`: optional parcel-scoped number for a preserved/PAI tree.
    A non-null value is positive and is unique within `(sample, parcel)`. Across
    samples, rows with the same `(parcel_id, preserved_number)` must reuse the
    same `tree_id`. The current preserved-tree state is the latest row for each
    `(parcel_id, preserved_number)`, ordered by `sample.date DESC` then
    `tree_sample.id DESC`.
  - `shoot`: 1-based counter for coppice shoots from one stump; 0 for
    non-coppice. Coppice rows may share the same `number` when their `shoot`
    differs.
  - `standard` ("matricina"): coppice shoot kept for growth, not harvested.
    False for non-coppice.
  - `h_m` is required for dendrometric sample rows and may be NULL only for
    preserved/PAI rows whose historical height is unknown.
  - `h_measured` records whether `h_m` was measured in the field. Rows with
    `h_measured = false` may still be valid sample measurements, but they are
    not eligible for computing hypsometric parameters. When `h_m` is NULL,
    `h_measured` is false.
  - `l10_mm`: width (mm) of outer ten rings. 0 if tree was not cored.
  - `volume_m3`: computed from (d_cm, h_m, species_id) through the species'
    configured volume equation. JS previews use those same coefficients; the
    server computes authoritative values for manual, CSV and Ipso entry.
    `mass_q` = `volume_m3 × species.density`. Both NULL for coppice rows
    (coppice harvests are mass-based at parcel level, not per-tree).
  - `lat`, `lon`, and `acc_m` are the GPS fix and reported accuracy for this
    observation, when present. `operator`, `note`, and `import_fingerprint`
    carry row-level provenance and idempotency metadata.
  - Trees are decoupled from tree_samples to track growth over time.
  - Explicit bulk recalculation writes one historical survey event with
    `sample_changes`, a JSON snapshot of the changed measurements' numbers,
    region/parcel/plot/date/shoot identity and before/after values. It does not
    advance the survey's edit version or timestamp. Ordinary sampled-tree
    measurements remain individually untracked; a no-op batch adds no event.

#### Deletion semantics

Deleting a `survey` cascades to its `sample` rows and onward to their
`tree_sample` rows.  Deleting a `sample` cascades to its `tree_sample`
rows.  `tree` rows are never cascade-deleted along sample paths: a sampled
tree may be referenced by multiple `tree_sample` rows over time or otherwise
carry independent significance.

These cascades can destroy person-weeks of field-survey work.  The UI
raises strong warnings before any survey or sample delete and forces an
export of the affected rows (equivalent to "Esporta") before the
operation can proceed.  See `campionamenti.md` for the flow.

### Preserved trees

Preserved/PAI trees are represented by `tree_sample` rows with a non-null
`preserved_number`.

New rows created with Bosco/PAI **+ Aggiungi** or the preserved-tree CSV
import are stored in the single canonical unstructured survey
`Alberi da preservare`. This is a write destination, not an ownership
boundary: current PAI state is resolved across every survey because any
survey may contain preserved-tree observations.

- `preserved_number` is scoped to a parcel, not to a sample.
- `tree_sample.number` remains the sample-local operator sequence number.
- The stable preserved-tree identity is `(parcel_id, preserved_number)`.
- All rows with the same `(parcel_id, preserved_number)` point to the same
  `tree_id`.
- The current preserved-tree row is the latest row for that identity by
  `sample.date DESC`, with `tree_sample.id DESC` as a deterministic tie-breaker.
- Historical imported PAI rows may have unknown dates or heights. Legacy PAI
  rows whose date is unknown are migrated into generated unstructured samples
  dated `1970-01-01`. That sentinel date means "legacy unknown date", not a
  real measurement date. The generated migration samples are grouped by
  `(date, parcel)`, so unknown-date legacy rows produce one
  `1970-01-01` sample per parcel. Unknown heights are stored as `h_m=NULL`
  and `h_measured=false`.

This lets preserved trees have repeated measurement history while keeping the
same tree identity.

### Marks

A mark ("martellata" in Italian) is an operation during which an agronomist
marks trees for upcoming felling. Marks are only performed in high-forest
parcels; they do not apply to coppice forests.

There is no separate `mark` aggregate row: a mark is simply the set of
`tree_mark` rows that share a `harvest_plan_item_id`. The per-mark
aggregate volume is materialized on `harvest_plan_item.volume_marked_m3`
(see above) so the calendar view never needs to scan `tree_mark` to
display totals.

- tree_mark: (id:int, harvest_plan_item_id:int, tree_id:int, parcel_id:int,
  group:string optional (A–Z),
  number:int nullable, lat:real nullable, lon:real nullable,
  acc_m:int nullable, date:date, d_cm:int, h_m:decimal nullable,
  h_measured:bool, volume_m3:decimal nullable, mass_q:decimal nullable,
  operator:string, import_fingerprint:string nullable)
  - A (high-forest) tree being marked for felling. PK is the synthetic
    `id`; `UNIQUE(harvest_plan_item_id, tree_id)` enforces the natural
    key.
  - `harvest_plan_item_id` ties this tree mark back to the intervento.
    For parcel-scoped items, `parcel_id` must match the item's parcel. For
    region-wide items, `parcel_id` must be in the item's region. ON DELETE
    PROTECT from the plan item — deleting a plan item with tree_marks is blocked
    at the DB level (see harvest_plan_item deletion note above).
  - `number` is the operator-assigned tree sequence number within the
    item. It may be null for marked trees that were not physically numbered
    in the field. Abies manual entry proposes `max(number)+1` across the whole
    item, regardless of operator, but the user may clear it. Ipso's separate
    starting defaults are defined in the
    [tree-number contract](ipso-abies.md#tree-number-contract).
    CSV and Ipso imports preserve blank values as null. Numbered
    marks are unique within a harvest-plan item:
    `UNIQUE(harvest_plan_item_id, number)`. Multiple null numbers are allowed.
  - `date` is the day the mark was recorded.
  - `d_cm` and `h_m` indicate size at time of marking. New mark entry and
    imports require a positive height, measured or calculated. Stored marks
    can represent an unknown height as NULL; it is never represented as zero.
  - `h_measured` records whether `h_m` came from a hypsometer measurement in
    the field (true) or from the active hypsometric parameter set (false).
    During mark entry, `h_m` is auto-populated from that set, keyed by (region,
    species) (see "Hypsometric parameters" below), and the operator may
    override; saving an override sets `h_measured = true`. The
    `tree_mark_h_measured_false_without_h_m` constraint requires
    `h_measured = false` when `h_m` is null.
  - `volume_m3` is computed from (d_cm, h_m, species_id) via the configured equation
    at write time. `mass_q` is `volume_m3 × species.density`. The
    `tree_mark_no_derived_values_without_h_m` constraint requires both to
    remain null when height is unknown. New calculations without a configured
    volume equation are also unavailable. Equation/density edits do not change
    stored values; explicit bulk recalculation preserves existing values when
    a required equation is missing.
    Aggregate volume treats null values as no volume contribution; it does not
    infer a zero-volume tree.
  - `lat`, `lon`, `acc_m`, `parcel_id`, and `operator` are populated from the
    offline-first `ipso` PWA at marking time (see `ipso/`) or from manual/CSV
    entry. `acc_m` is the reported GPS accuracy in meters; null when the source
    has no GPS reading.
  - `import_fingerprint` is the content hash of the source CSV row, used
    for idempotent re-uploads (see `piano-di-taglio.md` "Importa CSV
    martellate"). Null for manually entered tree marks.
  - Recording a marked tree always creates a new `tree` row; deleting a
    tree_mark cascades to its `tree` row. The `tree_id` FK is, in practice, not
    a cross-link to any other observation of the same physical tree. (Use
    region, parcel, sample area number, `tree_sample.number`, and `shoot` to
    identify the same physical tree/shoot.)

## Harvest plan item materialization

`harvest_plan_item.volume_marked_m3` and `volume_actual_m3` are
materialized aggregates. The invalidation chain (write → updates) is:

| Write                                       | Bumps                                            |
|---------------------------------------------|--------------------------------------------------|
| `tree_mark` insert / update / delete        | `harvest_plan_item.volume_marked_m3`; first insert also auto-advances `state` to `marked` and sets `date_actual` |
| `harvest` insert / update / delete          | `harvest_plan_item.volume_actual_m3`; first insert also auto-advances `state` from `open` to `harvesting` |
| `harvest_species` insert / update / delete  | `harvest.volume_m3`, then cascades to `harvest_plan_item.volume_actual_m3` |
| `harvest_transition` insert (open=true)     | `harvest_plan_item.state := open`                |
| `harvest_transition` insert (open=false)    | `harvest_plan_item.state := closed`              |

All updates also mark the relevant digests stale (per `abies/CLAUDE.md`
"JSON digest regeneration"). Use `build_harvest_plan_item_record()` in
`apps/base/digests.py` from both the digest generator and every write
view, with `TestDigestInvalidation` coverage for each row above.

## Harvests (cutting operations)

Although a harvest physically affects individual trees, the schema does not
track that link. For high-forest parcels the last per-tree record is the mark;
for coppice parcels there is no per-tree harvest record at all.

- harvest: (id:int, date:date, region_id:int nullable,
  parcel_id:int nullable, harvest_plan_item_id:int nullable, product_id:int,
  crew_id:int, record1:int nullable, record2:int nullable, mass_q:decimal,
  volume_m3:decimal, damaged:bool, unhealthy:bool, psr:bool, note:text,
  import_fingerprint:string nullable)
  - Denotes a cutting/harvesting operation by one crew on a given day.
  - `region_id` and `parcel_id` are mutually exclusive FKs: exactly one must
    be set (XOR). Parcel-level harvests set `parcel_id`; region-wide harvests
    (e.g., catastrofato / fitosanitario events approved compresa-wide) set
    `region_id` and leave `parcel_id` NULL. This mirrors the same XOR on
    `harvest_plan_item`. Enforced by triggers
    `harvest_region_xor_parcel_{insert,update}` (see trigger table below).
  - `harvest_plan_item_id` links to a plan item (intervento). NULL for
    historical imports; mandatory for new harvests (item must be in state
    `open` or `harvesting`). First harvest auto-advances item state to
    `harvesting`. ON DELETE PROTECT — delete linked harvests first.
  - `product_id`: type of produced material (logs, chips, etc.).
  - `volume_m3`: materialized at write time from the species breakdown:
    `SUM(mass_q × percent/100 / species.density)`. Recomputed on any
    change to `mass_q` or `harvest_species` rows.
  - `record1`, `record2`: optional paper bill-of-goods IDs ("vdp"/"prot").
    `record2` is legacy, not displayed.
  - `damaged`, `unhealthy`, `psr`: boolean flags displayed as "Catastrofato",
    "Fitosanitario", "PSR" in a "Note" column. A linked harvest must include
    every flag set on its plan item (enforced by triggers
    `harvest_flags_consistency_{insert,update}`). Administrators can add or
    remove flags specific to individual harvests.
    The CSV importer translates the Italian strings to booleans.
  - `note`: free-text annotation ("Altre note" column).
  - `import_fingerprint` is the content hash of the source CSV row, used
    for idempotent re-imports. Null for manually entered harvest rows.
  - Parcel/region consistency: if linked to a plan item, the harvest's
    `parcel_id` must match the item's parcel (or the harvest's `region_id`
    must match the item's `region_id` for region-wide harvests). Enforced by
    triggers `harvest_parcel_consistency_{insert,update}` (see trigger table
    below).

  **Harvest triggers** (all on `prelievi_harvest`):

  | Trigger | Event | Enforces |
  |---|---|---|
  | `harvest_region_xor_parcel_insert` | BEFORE INSERT | exactly one of `region_id` / `parcel_id` is non-NULL |
  | `harvest_region_xor_parcel_update` | BEFORE UPDATE OF `region_id, parcel_id` | same XOR invariant on update |
  | `harvest_parcel_consistency_insert` | BEFORE INSERT | if `harvest_plan_item_id` set: `parcel_id` matches item's parcel or item's region; or (region-wide) `region_id` matches item's `region_id` |
  | `harvest_parcel_consistency_update` | BEFORE UPDATE OF `parcel_id, region_id, harvest_plan_item_id` | same consistency check on update |
  | `harvest_flags_consistency_insert` | BEFORE INSERT | includes all linked item's flags |
  | `harvest_flags_consistency_update` | BEFORE UPDATE OF `damaged, unhealthy, psr, harvest_plan_item_id` | same required flags on update |

- historicalharvest additionally stores `species_masses:json nullable`;
  this field belongs only to the history table, not to `harvest`.
  - On deletion it contains a list of objects with `species_id`,
    `species_name` (captured at deletion) and `mass_q` (canonical decimal
    string). Each non-zero amount is `harvest.mass_q × percent / 100`, without
    display rounding or grouping of minor species.
  - `NULL` means no species snapshot was captured. Insert/edit history has
    `NULL`; a captured deletion with no non-zero species masses has `[]`.
  - A `pre_delete` hook reads the breakdown before cascading child deletion;
    simple-history attaches it to the deletion record in the same transaction.
    Rolling back the deletion also rolls back this snapshot.

- harvest_species: (harvest_id:int, species_id:int, percent:int) — PK is
  (harvest_id, species_id)

- harvest_tractor: (harvest_id:int, tractor_id:int, percent:int) — PK is
  (harvest_id, tractor_id)

  Harvest_species and harvest_tractor denote the production breakdown of a
  single harvest operation. The percentages for species and tractors must each
  sum to 100, enforced by client-side JS validation and server-side Django
  validation (not by SQL constraints).

  Deleting a harvest cascades to its harvest_species and harvest_tractor
  rows. Crews, tractors, and species are never deleted — they are deactivated
  via their `active` flag.

## Squadre data

The Django app and database table names use the `mannesi` identifier; the
user-facing page and API are Squadre.

- mannesi_hours: (id:int, date:date, crew_id:int, hours:decimal,
  note:string)

  See page-squadre.md > Ore

- mannesi_credits: (id:int, date:date, crew_id:int, mass_q:decimal,
  note:string)

  See page-squadre.md > Acconti

## Hypsometric parameters

Per-(region, species) hypsometric regression coefficients (`h = a·ln(D) + b`),
used to auto-populate `h_m` in the mark-entry form and exported to Ipso. Global
(not plan-scoped). The settings UI, compute/import flow, and behavior are
documented in [`hypsometry.md`](hypsometry.md).

Computed parameter sets consume eligible `tree_sample` rows from the selected
surveys. Eligibility is row-based, not survey-type-based: the row must have
`h_measured = true` and must point to a non-coppice `tree`. Therefore both
structured and unstructured surveys can be selected for hypsometry if they have
at least one eligible row. Region attribution comes from
`tree_sample.parcel.region`, not from `sample.sample_area`, so unstructured
samples can participate. This is independent of `survey.active`, which is only
the dendrometry setting.

- hypso_param_set: (id:int, source:string, min_n:int nullable,
  use_for_height_plots:bool, superseded_at:datetime nullable)
  - One set of parameters and the interval during which it was live.
  - `source` is `computed`, `imported`, `manual`, or `mixed` when a partial
    update retains rows from another source. Each row retains its own origin.
  - `min_n` is the minimum per-(region, species) sample count used when
    computing (normally NULL for a wholly imported/manual set).
  - `use_for_height_plots` is enabled by accepting a computation whose source
    surveys should also feed Bosco's diameter/height scatter plot; partial
    edits can retain that choice in a mixed set. (Other Bosco
    dendrometry charts use the Parametri dendrometrici surveys.)
  - The implicit `created_at` is when the set became active; `superseded_at`
    is when it stopped. A NULL `superseded_at` marks the single currently
    active set — at most one row has it NULL, upheld by the single write path
    (compute / import / clear each close the current set before opening the
    next, in one transaction). Superseded sets are retained, forming a
    "which parameters were live when" log.

- hypso_param: (id:int, param_set_id:int, region_id:int, species_id:int,
  func:string, a:decimal, b:decimal, r2:decimal nullable, n:int nullable,
  source:string, origin_set_id:int nullable) — UNIQUE(param_set_id,
  region_id, species_id)
  - One (region, species) regression within a set. `param_set_id` →
    hypso_param_set (ON DELETE CASCADE); `region_id` / `species_id` are
    PROTECT.
  - `func` is the regression family (currently always `"ln"`).
  - `n` is the sample count for this fit; `r2` the coefficient of
    determination (diagnostic display, not used in the D→h mapping). Both may
    be omitted for an equation entered without measured fit statistics.
  - `source` records computed/imported/manual origin; `origin_set_id` is a
    protected reference to the original snapshot for unchanged copied rows.
  - Immutable once written: even a popup edit publishes a complete new
    snapshot, copying all untouched pairs and their provenance. Rows carry
    django-simple-history entries so Controllo records the actual coefficients.

- params_surveys: many-to-many (`hypso_param_set` ↔ `survey`)
  - Provenance: the surveys whose samples fed a computed set. Mixed snapshots
    can retain the chart's survey selection; a copied row's `origin_set`
    identifies its original computation's surveys. It is not the historical log.

## Other parameters

Most of these are configurable in the Settings section.

- tractor: (id:int, name:string nullable, manufacturer:string, model:string,
  year:int nullable, active:bool)
  - Represents a tractor. `name` is an optional short human-readable label
    (unique when set, e.g., "Bob Cat"); used as the display name in the
    tractor CSV bootstrap (`tractors.csv`). `year` denotes date of manufacture
    (nullable for tractors with unknown manufacture year).
  - Retired tractors have active=false.

- crew: (id:int, name:string, notes:string, active:bool)
  - Represents a team of workers, e.g., a group of lumberjacks.

- species: (id:int, common_name:string, latin_name:string, sort_order:int,
  density:decimal, pressler_default:decimal, minor:bool, active:bool,
  botanical_type:string)
  - Represents a tree species.
  - sort_order controls display ordering everywhere species appear. Catch-all
    entries like "Altro" use a high value (999) to sort last.
  - `density` is wood density in q/m³ (quintals per cubic meter; typical range
    5–9). Used to derive per-tree mass `m = volume_m3 × density` for both
    samples and marks.
  - pressler_default is the default value of the Pressler dendrometric
    coefficient for this species. By default, 2.0 for all species.
  - `botanical_type` is `conifer` or `broadleaf`, represented by a single Tipo
    dropdown (Conifera/Latifoglia) in Settings. Blank is reserved for
    legacy Altro and unrecognized existing custom taxa pending classification.
    New species entered in Settings require a classification. Minor species
    aggregate into the corresponding catch-all in Prelievi.
  - `Altra conifera` (sort order 997) and `Altra latifoglia` (998) are selectable
    catch-alls. Their density and Pressler defaults initially copy current
    Abete bianco / Abies alba and Faggio / Fagus sylvatica, respectively;
    the canonical values are 9.00 / 10.50 q/m³ and 2.00 / 2.00.
    Their tree-volume equations initially reference Abete (`Abete bianco`) and
    Faggio as explicit, configurable proxies in `volume_equation`, respectively.
    Mass still uses each catch-all's own current density. This does not alias
    height-regression parameters or relabel trees. Historical Altro initially
    has no volume equation. See the species equation identity section above;
    runtime calculations resolve IDs rather than common names.
    `Altro` (999) remains reference data for existing trees, harvests, backups,
    and offline Ipso records, but cannot be selected for a newly entered tree
    or harvest. Classification changes are audited and preserve captured
    species identities and scientific measurements.

- product: (id:int, name:string)
  - Implements an extensible enum of harvested product types: (1: "Tronchi", 2:
    "Cippato", 3: "Ramaglia", 4: "Pertiche-Puntelli", 5: "Pertiche-Tronchi")

- observation_category: (id:int, name:string, sort_order:int, active:bool)
  - Admin-managed category list for field observations. Default active rows
    are "fitosanitario", "viabilità", and "rifiuti".
  - `sort_order` (`Ordine`) controls display order in settings and Ipso reference data.
  - Unused categories can be deleted. Deactivating a category preserves its ID
    for existing observations and incoming Ipso uploads.

- road_type: (id:int, name:string, description:text, sort_order:int, active:bool)
  - Site-wide road and trail classification managed in Impostazioni. Names are
    unique. The optional description explains the classification.
  - `sort_order` (`Ordine`) controls display order, lowest first. Types may share
    the same value. Deactivating or renaming a type preserves its ID.
  - Versioned and audited. [Settings](page-impostazioni.md#reference-tables)
    lists the four initial types.

### Cartography workspace

A classified road is a `MapFeature` with a region, road type, name and
LineString geometry. The parcel map and road overlay are delivered separately.
The road overlay includes only published rows.

`MapPointSet` stores a named, immutable copy of the normalized Ipso records
from one accepted session. Its unique session ID survives inbox deletion.
`MapDrawing` holds a region's editable geometry, per-fix accuracy and notes,
and an edit version. Its ordered parts keep trace segments and individual
points together. A recorded walk has at most one working copy. Importing the
walk opens that copy, or restores the complete recording if the copy has
been deleted or promoted. Hand-drawn shapes and copied parts have no source.
