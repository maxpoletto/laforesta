# Audit page ("Controllo")

Path: /controllo — visible to all users.

Read-only sortable-table of writes to the domain tables, sourced from
django-simple-history. Columns: time/date, user, table name,
action (insert/edit/delete), value before, value after.

Events default to newest first using the full stored timestamp, including
microseconds, across all models. Exact timestamp ties use the model's stable
label and numeric history ID, descending. Event `row_id` values are stable
`<model-label>:<history-id>` strings rather than generated row numbers.

The digest's `Data/Ora` value is canonical UTC ISO 8601 with microseconds. A
hidden `timestamp_label` supplies the visible site-local date/time including
seconds. Header sorting uses the precise UTC value in either direction, so
events within one second and around daylight-saving transitions retain their
chronological order. CSV exports preserve the UTC timestamp and microseconds.

Stored protocol codes are rendered through their localized model-choice
labels. In particular, Ipso upload modes, lifecycle states, and destination
types appear as Italian labels rather than values such as `free_survey`,
`received`, or `harvest_plan_item`.
An Ipso destination appears once, combining its type and readable survey or
harvest-plan-item name. Names resolve from the current referenced record, as
with other audit references; a deleted destination falls back to its type and
`#ID`. Destination changes show the resolved name in both the before and after
records.

Insert rows have an empty previous value and the full audited record in
the next value. Delete rows do the opposite. Update rows show the full
audited projection before and after, not only changed fields, so recovery
work has context for edits such as parcel changes. Omitted-field-only
updates are suppressed; password-only user updates are displayed as
`Password modificata.`. Materialized harvest-plan item volume
recalculations are intentionally omitted because the underlying marks and
harvest rows carry the meaningful operational changes.

## Selected marked-tree corrections

A bulk correction to **Gruppo** or **Operatore** produces one update event
under **Voce piano di taglio**. The existing intervention history carries a
`mark_changes` JSON snapshot with each changed tree's stable ID, recorded
number, and old and new metadata. The two audit columns identify trees by their
recorded numbers, or **(senza numero)** when unnumbered, beside the intervention
context. Subsequent tree edits or deletion do not change this frozen breakdown.
The event records the acting user and time without changing the intervention's
edit token, timestamps or materialized totals. No-op batches create no event.

Tree recalculations record the changed heights, volumes and masses in the same
frozen format. Marked-tree batches belong to their intervention; sampled-tree
batches belong to their survey and include parcel, plot, date and shoot
context. Measured heights remain unchanged. Survey recalculation leaves the
survey's metadata edit token and timestamp unchanged.

## Deleted harvests

For a deleted harvest, the previous value includes the species breakdown in
quintals, for example `Specie (q): Abete: 100, Castagno: 50`. Each amount is the
harvest's total mass multiplied by that species' percentage. Zero amounts are
omitted; minor or inactive species keep their own names rather than being
combined into an "other" category. Fractional amounts use the active locale's
decimal separator and retain enough precision to show every non-zero amount.

The server captures these species names, IDs and masses before deleting the
harvest's child rows. It saves the snapshot with the deletion history in the
same transaction. This applies to single-row, multi-row and ORM queryset
deletions. A later species rename does not change the captured breakdown.
History entries without a captured snapshot still display the harvest's other
audited fields; a missing breakdown does not mean the harvest had no species.

## Coverage

Every model carrying `HistoricalRecords()` is audited. The authoritative
runtime check is Django's app registry: every model whose `history`
attribute is a `simple_history.manager.HistoryManager` is recorded by
django-simple-history and is expected to appear in
`apps.base.digests._audit_configs()`.

The audit generator (`apps/base/digests.py:generate_audit`) builds its
rows from `_audit_configs()` and asserts that config covers exactly the
set of history-tracked models (`_tracked_models()`); the contract is
locked by `test_audit_covers_all_tracked_models`. Adding
`HistoricalRecords()` to a model without wiring it into `_audit_configs()`
fails that test, so the log can never silently drop a tracked table. To
stop auditing a model, remove its `HistoricalRecords()` rather than
dropping it from the config.

### History-tracked models

Terrain datasets record accepted revisions under **Modello del terreno**.
Their audit projection includes name, active state and edit version; numerical
rasters and immutable product manifests remain outside the audit digest.

| App/model | Base table | History table | Controllo label | Notes |
| --- | --- | --- | --- | --- |
| `base.Crew` | `base_crew` | `base_historicalcrew` | `Squadra` | Crew reference table. |
| `base.Eclass` | `base_eclass` | `base_historicaleclass` | `Classe economica` | Parcel economic classes. The migration establishes the first before-value for later edits. |
| `base.HarvestPlan` | `base_harvestplan` | `base_historicalharvestplan` | `Piano di taglio` | Plan header. |
| `base.HarvestPlanItem` | `base_harvestplanitem` | `base_historicalharvestplanitem` | `Voce piano di taglio` | Worksite/plan-item state and materialized volumes. |
| `base.HarvestTransition` | `base_harvesttransition` | `base_historicalharvesttransition` | `Transizione cantiere` | Opening/closing events, including date and permit-note corrections. |
| `base.HypsoParam` | `base_hypsoparam` | `base_historicalhypsoparam` | `Parametro ipsometrico` | Individual regression coefficients. |
| `base.HypsoParamSet` | `base_hypsoparamset` | `base_historicalhypsoparamset` | `Set parametri ipsometrici` | Regression set metadata and archive/supersession state. |
| `base.Observation` | `base_observation` | `base_historicalobservation` | `Osservazione` | Field observations. |
| `base.ObservationCategory` | `base_observationcategory` | `base_historicalobservationcategory` | `Categoria di osservazioni` | Observation reference table. |
| `base.Parcel` | `base_parcel` | `base_historicalparcel` | `Particella` | Parcel metadata. |
| `base.MapFeature` | `base_mapfeature` | `base_historicalmapfeature` | `Elemento cartografico` | Parcel geometry revisions. |
| `base.RoadType` | `base_roadtype` | `base_historicalroadtype` | `Tipo di viabilità` | Road and trail classification. |
| `base.SampleArea` | `base_samplearea` | `base_historicalsamplearea` | `Area di saggio` | Sample plot metadata. |
| `base.SampleGrid` | `base_samplegrid` | `base_historicalsamplegrid` | `Griglia di campionamento` | Grid metadata. |
| `base.SatelliteCredentials` | `base_satellitecredentials` | `base_historicalsatellitecredentials` | `Credenziali API satellitare` | Credential edits record the actor and revision. Both client ID and secret are excluded. |
| `base.SiteSettings` | `base_sitesettings` | `base_historicalsitesettings` | `Impostazioni sito` | Site landing-page default and diameter-class convention. |
| `base.Species` | `base_species` | `base_historicalspecies` | `Specie` | Species reference table. |
| `base.Survey` | `base_survey` | `base_historicalsurvey` | `Rilevamento` | Survey metadata and one frozen before/after event per changed tree-recalculation batch. |
| `base.Tractor` | `base_tractor` | `base_historicaltractor` | `Trattore` | Tractor reference table. |
| `base.User` | `base_user` | `base_historicaluser` | `Utente` | App users and roles. |
| `base.VolumeEquation` | `base_volumeequation` | `base_historicalvolumeequation` | `Equazione di volume` | Species-owned coefficients or an explicit proxy reference. |
| `ipso.IpsoUpload` | `ipso_ipsoupload` | `ipso_historicalipsoupload` | `Upload Ipso` | Staged PWA upload lifecycle. |
| `mannesi.ProductionCredit` | `mannesi_credits` | `mannesi_historicalproductioncredit` | `Acconto squadre` | Production credits/acconti. |
| `mannesi.WorkHour` | `mannesi_hours` | `mannesi_historicalworkhour` | `Ore squadre` | Team work hours. |
| `prelievi.Harvest` | `prelievi_harvest` | `prelievi_historicalharvest` | `Prelievo` | Harvest rows, including parcel and plan-item links; deletion snapshots also retain species masses. |

Existing worksite transitions receive baseline snapshots when their history
table is introduced. These snapshots establish before values for later edits;
they do not appear as inserts performed by a user. Subsequent event writes
include the responsible user and the full before/after record.

### Important non-tracked model types

These do not expose a `HistoryManager`, so they are not directly recorded
in the Controllo audit digest:

- `base.Sample`: intentionally excluded; imports create one sample per
  visited sample area, and those rows add high-volume noise. Sample
  metadata still appears through `SampleGrid`, `SampleArea`, and `Survey`.
- `base.Tree`: intentionally excluded; bulk CSV/PWA imports would swamp
  the log.
- `base.TreeSample`: intentionally excluded; these are per-tree
  measurements and are the highest-volume sampling rows. Explicit batch
  recalculations are recorded once on their survey, including readable tree
  numbers and parcel/plot/date/shoot context.
- `base.TreeMark`: intentionally excluded; martellate CSV/PWA imports are
  bulk-ish; the linked `HarvestPlanItem` aggregate is audited instead.
- Junction/detail tables such as `prelievi.HarvestSpecies`,
  `prelievi.HarvestTractor`, `base.HypsoParamSetSurvey`,
  `base.ObservationCategoryAssignment`, `base.ObservationPhoto`, and other
  many-to-many or child rows are not individually audited unless
  represented by an audited parent or aggregate row.
- Bootstrap/reference-only tables without `HistoricalRecords()`, such as
  `Region`, `Product`, and `HarvestDetail`, are not audited.
