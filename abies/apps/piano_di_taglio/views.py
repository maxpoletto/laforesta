"""Piano di taglio API views.

Read endpoints (digest passthrough), plan + plan-item CRUD, plan-level
and per-item CSV import/export, and the cantiere transition save view.

Form endpoints follow the standard Abies idiom (see
`apps.prelievi.views`): a GET returns an HTML fragment, a POST processes
the submission and returns a generic patches/deletes envelope or a
``validation_error`` / ``conflict`` payload.
"""

import re
from dataclasses import dataclass
from datetime import date as date_type

from django.contrib.auth.decorators import login_required
from django.core.exceptions import ValidationError
from django.db import IntegrityError, transaction
from django.db.models import Q
from django.db.models.deletion import ProtectedError
from django.http import Http404, HttpResponse, JsonResponse
from django.template.loader import render_to_string
from django.views.decorators.http import require_http_methods, require_POST

from apps.base.auth import require_writer
from apps.base.deletion import parse_delete_rows, lock_delete_rows
from apps.base.idempotency import begin_nonce_write
from apps.base.species import selectable_species
from apps.base.csv_validation import CsvRow
from apps.base import csv_io
from apps.base.dendrometry import current_diameter_class_mode
from apps.base.dendrometry_export import render_tree_dendrometry_csvs
from apps.base.numparse import (
    coord_float, int_or_none, parse_decimal, positive_int_list,
)
from apps.base.responses import (
    check_delete_version,
    conflict_response, csv_error_list, parse_json_body, row_delete,
    row_patch, submitted_version, success_response,
    validation_error,
)
from apps.base.digests import (
    build_harvest_plan_item_record,
    build_harvest_plan_record,
    build_tree_mark_record,
    mark_stale,
    serve_digest,
)
from apps.base.models import (
    HarvestPlan,
    HarvestPlanItem,
    HarvestPlanItemState,
    HarvestTransition,
    Parcel,
    Region,
    Role,
    Species,
    Tree,
    TreeMark,
    natural_sort_key,
    parcel_sort_key,
)
from apps.piano_di_taglio import csv_plan
from apps.piano_di_taglio.mark_import import (
    render_mark_csv,
    MARK_CSV_SPECIES_HEADERS, MarkImportRow,
    csv_mark_fingerprint, import_mark_rows, normalize_mark_group,
    legacy_csv_mark_fingerprint, mark_parcel_matches_item,
    mark_volume_and_mass,
    next_mark_number as _next_mark_number,
    rematerialize_volume_marked as _rematerialize_volume_marked,
)
from apps.piano_di_taglio.plan_item_validation import (
    plan_item_invariant_errors,
)
from apps.piano_di_taglio.totals import lock_plan_items, refresh_marked_total
from apps.piano_di_taglio.dependencies import marked_tree_dependencies
from apps.prelievi import csv_harvests
from apps.prelievi.models import Harvest
from config import strings as S
from config.constants import (
    DATA_ID,
    DIGEST_FUTURE_PRODUCTION,
    FIELD_GROUP, FIELD_ACC_M,
    FIELD_ACTIVE,
    FIELD_DATA_IDS,
    FIELD_COPPICE_FILE,
    FIELD_CHECK_ONLY,
    FIELD_D_CM,
    FIELD_DAMAGED,
    FIELD_DATE,
    FIELD_DESCRIPTION,
    FIELD_FILE,
    FIELD_HIGHFOREST_FILE,
    FIELD_H_M,
    FIELD_H_MEASURED,
    FIELD_HARVEST_PLAN_ID,
    FIELD_HARVEST_PLAN_ITEM_ID,
    FIELD_INTERVENTION_AREA_HA,
    FIELD_LAT,
    FIELD_LON,
    FIELD_MASS_Q,
    FIELD_NAME,
    FIELD_NOTE,
    FIELD_NUMBER,
    FIELD_OPEN,
    FIELD_OPENING_DATE_PREFIX,
    FIELD_OPENING_NOTE_PREFIX,
    FIELD_OPERATOR,
    FIELD_ROW_IDS,
    FIELD_PARCEL_ID,
    FIELD_PSR,
    FIELD_REGION_ID,
    FIELD_SPECIES_ID,
    FIELD_UNHEALTHY,
    FIELD_VOLUME_M3,
    FIELD_VOLUME_PLANNED_M3,
    FIELD_YEAR_END,
    FIELD_YEAR_PLANNED,
    FIELD_YEAR_START,
    HTML,
    MESSAGE,
    RECORD,
    ROW_ID, ROWS,
    STATUS,
    STATUS_NOT_FOUND,
    TRANSITION_RECORDS,
    VERSION,
    is_truthy,
)


_MARK_NUMBER_MISSING = object()


# ---------------------------------------------------------------------------
# Digest passthrough endpoints
# ---------------------------------------------------------------------------

@login_required
def plans_data_view(request):
    return serve_digest(request, 'harvest_plans')


@login_required
def items_data_view(request):
    return serve_digest(request, 'harvest_plan_items')


@login_required
def mark_trees_data_view(request, item_id: int):
    """Per-item tree-mark digest, lazily generated on first hit."""
    if item_id <= 0:
        raise Http404
    return serve_digest(request, f'mark_trees_{item_id}')


# ---------------------------------------------------------------------------
# Plan CRUD
# ---------------------------------------------------------------------------

@login_required
@require_writer
@require_POST
def plan_save_view(request):
    """Save plan metadata and explicitly switch the operational active plan."""
    body, error = parse_json_body(request)
    if error:
        return error
    plan_id = int_or_none(body.get(ROW_ID))

    name, description, year_start, year_end, errors = _parse_plan_body(body)
    if errors:
        return validation_error(errors)

    if plan_id is None and body.get(ROW_ID) not in (None, ''):
        return validation_error([S.ERR_ROW_ID_INVALID])
    begin_nonce_write(request)
    with transaction.atomic():
        # Acquire SQLite's write lock before reading versions or the active
        # flag. This no-op does not alter edit clocks or create audit events.
        HarvestPlan.objects.filter(active=True).update(active=True)
        plans = list(HarvestPlan.objects.select_for_update().order_by('id'))
        plan = next((p for p in plans if p.id == plan_id), None)
        if plan_id is not None:
            if plan is None:
                return JsonResponse({STATUS: STATUS_NOT_FOUND}, status=404)
            if plan.version != submitted_version(body):
                return conflict_response(data_id='harvest_plans', row_id=plan.id,
                                         record=build_harvest_plan_record(plan))
        if HarvestPlan.objects.filter(name__iexact=name).exclude(pk=plan_id).exists():
            return validation_error([S.ERR_PLAN_NAME_DUPLICATE])
        active = is_truthy(body[FIELD_ACTIVE]) if FIELD_ACTIVE in body else bool(plan and plan.active)
        changed = []
        if active:
            for other in plans:
                if other.active and other.id != plan_id:
                    other.active = False
                    other.version += 1
                    other.save()
                    changed.append(other)
        if plan is None:
            plan = HarvestPlan()
        else:
            plan.version += 1
        plan.name, plan.description = name, description
        plan.year_start, plan.year_end, plan.active = year_start, year_end, active
        plan.save()
        mark_stale('harvest_plans', DIGEST_FUTURE_PRODUCTION, 'audit')
        return success_response(
            request, body, data_id='harvest_plans', row_id=plan.id,
            patches=[row_patch('harvest_plans', p.id, build_harvest_plan_record(p))
                     for p in [plan, *changed]],
            invalidates={FIELD_DATA_IDS: [DIGEST_FUTURE_PRODUCTION]},
        )


def _items_have_deletion_dependencies(items) -> bool:
    """Whether plan items still own user-entered marks or harvests."""
    return bool(_item_deletion_blockers(items))


def _item_deletion_blockers(items) -> set[int]:
    """Intervention IDs with protected records, for actionable batch errors."""
    field = FIELD_HARVEST_PLAN_ITEM_ID
    return set(TreeMark.objects.filter(harvest_plan_item__in=items)
               .values_list(field, flat=True).distinct()) | set(
        Harvest.objects.filter(harvest_plan_item__in=items)
        .values_list(field, flat=True).distinct()
    )


@login_required
@require_writer
@require_POST
def plan_delete_view(request, plan_id: int):
    """Delete a HarvestPlan when its items have no marks or harvests.

    The CSV-download forced-step is handled client-side. Worksite transitions
    are owned lifecycle history and cascade with their plan items; user-entered
    marks and harvests must be removed explicitly.
    """
    body, error = parse_json_body(request)
    if error:
        return error
    check_only = is_truthy(body.get(FIELD_CHECK_ONLY))
    plan = HarvestPlan.objects.filter(id=plan_id).first()
    if plan is None:
        return JsonResponse({STATUS: STATUS_NOT_FOUND}, status=404)
    if not check_only and plan.version != submitted_version(body):
        return conflict_response(
            data_id='harvest_plans', row_id=plan.id,
            record=build_harvest_plan_record(plan),
        )

    items = HarvestPlanItem.objects.filter(harvest_plan=plan)
    if _items_have_deletion_dependencies(items):
        return validation_error([S.ERR_PLAN_HAS_DEPENDENCIES])
    if check_only:
        return JsonResponse({})

    begin_nonce_write(request)
    with transaction.atomic():
        error = check_delete_version(
            plan, body, data_id='harvest_plans', record_fn=build_harvest_plan_record,
        )
        if error:
            return error
        try:
            # Plan items, their transitions, and ParcelPlanDetail cascade.
            plan.delete()
        except ProtectedError:
            return validation_error([S.ERR_PLAN_HAS_DEPENDENCIES])
        mark_stale(
            'harvest_plans', 'harvest_plan_items',
            DIGEST_FUTURE_PRODUCTION, 'audit',
        )
    return success_response(
        request, body,
        data_id='harvest_plans', row_id=plan_id,
        deletes=[row_delete('harvest_plans', plan_id)],
    )


# ---------------------------------------------------------------------------
# Plan CSV import — single endpoint dispatching on which base64 CSV field(s) are present
# ---------------------------------------------------------------------------


@login_required
@require_writer
@require_POST
def plan_csv_import_view(request):
    """Create a HarvestPlan from CSVs, or upsert CSV rows into an existing one.

    JSON fields:
      - ``harvest_plan_id`` — optional: target an existing plan for upsert.
        When set, ``name``/``description`` are ignored and the existing
        plan's are kept; rows from the CSVs are upserted (see below).
      - ``name``            — required when ``harvest_plan_id`` is absent.
      - ``description``     — optional plan description (create path only).
      - ``fustaia_file``    — optional base64 CSV bytes for piano.csv.
      - ``ceduo_file``      — optional base64 CSV bytes for ceduo.csv.

    At least one CSV must be attached.  Abies-exported rows carry an optional
    ``ID`` column so duplicate-looking rows round-trip exactly.  Hand-authored
    rows without ``ID`` keep the legacy upsert key
    ``(harvest_plan, parcel, year_planned)``.
    """
    body, error = parse_json_body(request)
    if error:
        return error
    plan_id = int_or_none(body.get(FIELD_HARVEST_PLAN_ID))
    if plan_id is not None:
        target_plan = HarvestPlan.objects.filter(id=plan_id).first()
        if target_plan is None:
            return validation_error([S.ERR_PLAN_NOT_FOUND])
        name = target_plan.name
        description = target_plan.description
    else:
        target_plan = None
        name = (body.get(FIELD_NAME) or '').strip()
        description = (body.get(FIELD_DESCRIPTION) or '').strip()
        if not name:
            return validation_error([S.ERR_PLAN_NAME_REQUIRED])
        if HarvestPlan.objects.filter(name__iexact=name).exists():
            return validation_error([S.ERR_PLAN_NAME_DUPLICATE])

    try:
        highforest_upload = csv_io.json_file_bytes(body, FIELD_HIGHFOREST_FILE)
        coppice_upload = csv_io.json_file_bytes(body, FIELD_COPPICE_FILE)
    except csv_io.CsvError as e:
        return validation_error([str(e)])

    highforest_csv = csv_plan.read_optional(
        highforest_upload, csv_plan.HIGHFOREST_REQUIRED, csv_plan.HIGHFOREST_OPTIONAL)
    coppice_csv = csv_plan.read_optional(
        coppice_upload, csv_plan.COPPICE_REQUIRED, csv_plan.COPPICE_OPTIONAL)
    if highforest_csv is None and coppice_csv is None:
        return validation_error([S.ERR_CSV_NO_FILES])
    for result in (highforest_csv, coppice_csv):
        if isinstance(result, csv_plan.CsvError):
            return validation_error([result.message])

    idx = csv_plan.db_indexes()
    errors: list[str] = []
    highforest_rows = (
        csv_plan.parse_highforest_rows(highforest_csv, idx.parcels, idx.regions, errors)
        if highforest_csv else []
    )
    coppice_rows = (
        csv_plan.parse_coppice_rows(coppice_csv, idx.parcels, errors)
        if coppice_csv else []
    )
    if errors:
        return csv_error_list(errors)

    try:
        begin_nonce_write(request)
        plan, n_items = csv_plan.apply(
            target_plan=target_plan, name=name, description=description,
            highforest_rows=highforest_rows, coppice_rows=coppice_rows,
        )
    except csv_plan.PlanItemValidationError as exc:
        return csv_error_list(exc.errors)

    return success_response(
        request, body,
        data_id='harvest_plans', row_id=plan.id,
        patches=[row_patch('harvest_plans', plan.id, build_harvest_plan_record(plan))],
        extra={'n_items': n_items},
    )


# ---------------------------------------------------------------------------
# Plan-level Esporta — zip of fustaia.csv + ceduo.csv
# ---------------------------------------------------------------------------

@login_required
def plan_export_view(request, plan_id: int):
    """Return a zip of the fustaia + ceduo CSVs in the active install locale's
    CSV format (``;``+``,`` for Italian, ``,``+``.`` for a dot-decimal locale),
    matching the per-table CSV export.

    Each CSV carries the full column set of the corresponding calendar
    table (display column names, not only the round-trip-required
    subset).  The importer accepts both naming conventions, so a freshly
    exported plan re-imports cleanly.
    """
    plan = HarvestPlan.objects.filter(id=plan_id).first()
    if plan is None:
        return JsonResponse({STATUS: STATUS_NOT_FOUND}, status=404)

    safe_name = _safe_filename(plan.name)
    return csv_io.zip_csv_response(
        csv_plan.render_plan_csvs(plan),
        f'piano_{safe_name}.zip',
    )


@login_required
def plan_section_export_view(request, plan_id: int, section: str):
    """Return one section CSV using the same renderer as the plan zip."""
    plan = HarvestPlan.objects.filter(id=plan_id).first()
    if plan is None:
        return JsonResponse({STATUS: STATUS_NOT_FOUND}, status=404)
    try:
        content = csv_plan.render_plan_section_csv(plan, section)
        filename = csv_plan.PLAN_SECTION_FILENAMES[section]
    except ValueError as exc:
        raise Http404 from exc

    response = HttpResponse(content, content_type='text/csv; charset=utf-8')
    response['Content-Disposition'] = f'attachment; filename="{filename}"'
    response['Cache-Control'] = 'no-store'
    return response


# ---------------------------------------------------------------------------
# Plan-item CRUD
# ---------------------------------------------------------------------------

@login_required
def item_data_view(request, item_id: int):
    """Modal metadata for one HarvestPlanItem.

    Returns the current materialised digest row plus the item's
    HarvestTransition rows (Apri / Chiudi / Riapri events). Used by the
    View/Edit modal to render the metadata pane.
    """
    item = (HarvestPlanItem.objects
            .select_related('parcel__region', 'parcel__eclass',
                            'region', 'harvest_plan')
            .filter(id=item_id)
            .first())
    if item is None:
        return JsonResponse({STATUS: STATUS_NOT_FOUND}, status=404)
    transitions = list(HarvestTransition.objects
                       .filter(harvest_plan_item=item)
                       .order_by('date', 'id'))
    return JsonResponse({
        DATA_ID: 'harvest_plan_items',
        ROW_ID: item.id,
        RECORD: build_harvest_plan_item_record(item),
        TRANSITION_RECORDS: [_transition_record(t) for t in transitions],
    })


@login_required
@require_writer
def item_form_view(request, item_id: int | None = None):
    """Form fragment for the Nuovo intervento / edit-item modal.

    Query params (add path only):
      ?plan=<id>  — required: the plan the new item will live under.
    """
    item = plan = None
    if item_id:
        item = (HarvestPlanItem.objects
                .select_related('harvest_plan', 'parcel__region',
                                'parcel__eclass', 'region')
                .filter(id=item_id)
                .first())
        if item is None:
            raise Http404
        plan = item.harvest_plan
    else:
        plan_id = int_or_none(request.GET.get('plan'))
        if plan_id is None:
            raise Http404('plan required')
        plan = HarvestPlan.objects.filter(id=plan_id).first()
        if plan is None:
            raise Http404
    regions = list(Region.objects.order_by('name'))
    parcels = sorted(Parcel.objects.select_related('region', 'eclass'),
                     key=parcel_sort_key)
    return JsonResponse({HTML: render_to_string(
        'piano_di_taglio/_item_form.html', {
            'item': item, 'plan': plan,
            'regions': regions, 'parcels': parcels,
            'today_year': date_type.today().year,
            'openings': (item.transitions.filter(open=True).order_by('date', 'id')
                         if item else []),
            'opening_date_prefix': FIELD_OPENING_DATE_PREFIX,
            'opening_note_prefix': FIELD_OPENING_NOTE_PREFIX,
        }, request=request,
    )})


@login_required
@require_writer
@require_POST
def item_save_view(request):
    """Create or update a HarvestPlanItem."""
    body, error = parse_json_body(request)
    if error:
        return error
    item_id = int_or_none(body.get(ROW_ID))

    parsed, errors = _parse_item_body(body)
    if errors:
        return validation_error(errors)

    begin_nonce_write(request)
    with transaction.atomic():
        if item_id is not None:
            item = HarvestPlanItem.objects.select_for_update().filter(
                id=item_id,
            ).first()
            if item is None:
                return JsonResponse({STATUS: STATUS_NOT_FOUND}, status=404)
            version = submitted_version(body)
            if item.version != version:
                item = (HarvestPlanItem.objects
                        .select_related('parcel__region', 'parcel__eclass',
                                        'region', 'harvest_plan')
                        .get(id=item.id))
                return conflict_response(
                    data_id='harvest_plan_items', row_id=item.id,
                    record=build_harvest_plan_item_record(item),
                )
            # PSR is import-owned and absent from the manual edit form.
            if FIELD_PSR not in body:
                parsed['psr'] = item.psr
            invariant_errors = plan_item_invariant_errors(item, parsed)
            if invariant_errors:
                return validation_error(invariant_errors)
            opening_updates, opening_errors = _parse_opening_body(body, item)
            if opening_errors:
                return validation_error(opening_errors)
            for field, value in parsed.items():
                setattr(item, field, value)
            item.version += 1
            try:
                item.clean()
                item.save()
                for opening in opening_updates:
                    opening.save(update_fields=['date', 'note'])
            except ValidationError as exc:
                return validation_error(_validation_error_messages(exc))
            except IntegrityError:
                return validation_error([S.ERROR_GENERIC])
        else:
            if any(key.startswith((FIELD_OPENING_DATE_PREFIX, FIELD_OPENING_NOTE_PREFIX))
                   for key in body):
                return validation_error([S.ERR_OPENING_NOT_FOUND])
            plan_id = int_or_none(body.get(FIELD_HARVEST_PLAN_ID))
            if plan_id is None:
                return validation_error([S.ERR_PLAN_ITEM_NOT_FOUND])
            plan = HarvestPlan.objects.filter(id=plan_id).first()
            if plan is None:
                return validation_error([S.ERR_PLAN_ITEM_NOT_FOUND])
            item = HarvestPlanItem(
                harvest_plan=plan,
                state=HarvestPlanItemState.PLANNED,
                **parsed,
            )
            try:
                item.clean()
                item.save()
            except ValidationError as exc:
                return validation_error(_validation_error_messages(exc))
            except IntegrityError:
                return validation_error([S.ERROR_GENERIC])
        mark_stale('harvest_plan_items', DIGEST_FUTURE_PRODUCTION, 'audit')

    item = (HarvestPlanItem.objects
            .select_related('parcel__region', 'parcel__eclass',
                            'region', 'harvest_plan')
            .get(id=item.id))
    return success_response(
        request, body,
        data_id='harvest_plan_items', row_id=item.id,
        patches=[row_patch(
            'harvest_plan_items', item.id, build_harvest_plan_item_record(item),
        )],
    )


def _parse_opening_body(body, item):
    """Validate corrections to existing openings owned by this item.

    The item version guards these child edits too. Opening/closing state and
    event identity stay server-owned; omitted fields retain their values.
    """
    submitted = {key for key in body if key.startswith((
        FIELD_OPENING_DATE_PREFIX, FIELD_OPENING_NOTE_PREFIX,
    ))}
    if not submitted:
        return [], []
    openings = list(item.transitions.select_for_update().filter(open=True).order_by('id'))
    allowed = {f'{prefix}{opening.id}' for opening in openings
               for prefix in (FIELD_OPENING_DATE_PREFIX, FIELD_OPENING_NOTE_PREFIX)}
    if submitted - allowed:
        return [], [S.ERR_OPENING_NOT_FOUND]

    updates, errors = [], []
    for opening in openings:
        date_key = f'{FIELD_OPENING_DATE_PREFIX}{opening.id}'
        note_key = f'{FIELD_OPENING_NOTE_PREFIX}{opening.id}'
        if date_key not in body and note_key not in body:
            continue
        date = opening.date
        if date_key in body:
            raw = str(body[date_key] or '').strip()
            if not raw:
                errors.append(S.ERR_TRANSITION_DATE_REQUIRED)
                continue
            try:
                date = date_type.fromisoformat(raw)
            except ValueError:
                errors.append(S.ERR_DATE_INVALID)
                continue
        note = opening.note
        if note_key in body:
            note = body[note_key]
            if not isinstance(note, str) or len(note.strip()) > 255:
                errors.append(S.ERR_OPENING_NOTE_INVALID)
                continue
            note = note.strip()
        if (date, note) == (opening.date, opening.note):
            continue
        if (opening.id == openings[0].id and date != opening.date
                and item.date_actual == opening.date
                and not item.tree_marks.exists()):
            # Apri cantiere supplies date_actual when no marking date exists.
            item.date_actual = date
        opening.date = date
        opening.note = note
        updates.append(opening)
    return updates, errors


def _validation_error_messages(exc: ValidationError) -> list[str]:
    if hasattr(exc, 'message_dict'):
        return [str(message)
                for messages in exc.message_dict.values()
                for message in messages]
    return [str(message) for message in exc.messages]


@login_required
@require_writer
@require_POST
def item_delete_view(request, item_id: int | None = None):
    """Delete interventions only after all their marks and harvests are gone."""
    body, error = parse_json_body(request)
    if error:
        return error
    rows, error = parse_delete_rows(body, row_id=item_id)
    if error:
        return error
    queryset = HarvestPlanItem.objects.select_related(
        'parcel__region', 'parcel__eclass', 'region', 'harvest_plan',
    )
    if ROWS in body:
        plan_id = int_or_none(body.get(FIELD_HARVEST_PLAN_ID))
        if not plan_id or is_truthy(body.get(FIELD_CHECK_ONLY)):
            return validation_error([S.ERR_DELETE_SCOPE_INVALID])
        queryset = queryset.filter(harvest_plan_id=plan_id)
    if is_truthy(body.get(FIELD_CHECK_ONLY)):
        if not queryset.filter(pk=item_id).exists():
            return JsonResponse({STATUS: STATUS_NOT_FOUND}, status=404)
        if _items_have_deletion_dependencies(queryset.filter(pk=item_id)):
            return validation_error([S.ERR_PLAN_ITEM_HAS_DEPS])
        return JsonResponse({})
    begin_nonce_write(request)
    try:
        with transaction.atomic():
            objects, error = lock_delete_rows(
                queryset, rows, data_id='harvest_plan_items',
                record_fn=build_harvest_plan_item_record,
            )
            if error:
                return error
            blockers = _item_deletion_blockers(queryset.filter(pk__in=rows))
            if blockers:
                messages = [S.ERR_PLAN_ITEM_HAS_DEPS]
                if ROWS in body:
                    messages.extend(S.ERR_DELETE_PROTECTED_ROW.format(
                        identity=str(item), row_id=item.pk,
                    ) for item in objects if item.pk in blockers)
                return validation_error(messages)
            for item in objects:
                item.delete()
            mark_stale('harvest_plan_items', DIGEST_FUTURE_PRODUCTION, 'audit')
            return success_response(
                request, body, data_id='harvest_plan_items',
                row_id=item_id if ROWS not in body else None,
                deletes=[row_delete('harvest_plan_items', pk) for pk in rows],
            )
    except ProtectedError:
        return validation_error([S.ERR_PLAN_ITEM_HAS_DEPS])


# ---------------------------------------------------------------------------
# Per-item Esporta — zip of martellate_<id>.csv + prelievi_<id>.csv
# ---------------------------------------------------------------------------

@login_required
def item_export_view(request, item_id: int):
    """Zip with this item's tree_marks and linked harvests.

    Reused as the forced-download step before per-item deletion.
    """
    item = (HarvestPlanItem.objects
            .select_related('parcel__region', 'region', 'harvest_plan')
            .filter(id=item_id)
            .first())
    if item is None:
        return JsonResponse({STATUS: STATUS_NOT_FOUND}, status=404)

    harvests_qs = (Harvest.objects
                   .filter(harvest_plan_item=item)
                   .select_related(
                       'parcel__region', 'region', 'crew', 'product',
                   )
                   .order_by('date', 'id'))
    prelievi_csv = csv_harvests.render_csv(harvests_qs)

    region_name = (item.region or item.parcel.region).name
    parcel_name = item.parcel.name if item.parcel else ''
    parts = [str(item.year_planned), region_name, parcel_name]
    safe_name = _safe_filename('-'.join(p for p in parts if p))
    return csv_io.zip_csv_response(
        [
            (S.CSV_FILE_TREE_MARKS.format(item.id), render_mark_csv(item)),
            (f'prelievi_{item.id}.csv', prelievi_csv),
        ],
        f'{safe_name}.zip',
    )


@login_required
@require_http_methods(['GET', 'POST'])
def mark_csv_export_view(request, item_id: int):
    item = HarvestPlanItem.objects.filter(pk=item_id).first()
    if item is None:
        raise Http404
    row_ids = None
    if request.method == 'POST':
        body, error = parse_json_body(request)
        if error:
            return error
        row_ids, valid = positive_int_list(body.get(FIELD_ROW_IDS))
        if not valid:
            return validation_error([S.ERR_ROW_ID_INVALID])
    response = HttpResponse(render_mark_csv(item, row_ids=row_ids),
                            content_type='text/csv; charset=utf-8')
    response['Content-Disposition'] = f'attachment; filename="{S.CSV_FILE_TREE_MARKS.format(item.pk)}"'
    response['Cache-Control'] = 'no-store'
    return response


@login_required
@require_http_methods(['GET', 'POST'])
@transaction.atomic
def mark_dendrometry_export_view(request, item_id: int):
    """Zip combined and, for multi-parcel marks, per-parcel matrices."""
    item = HarvestPlanItem.objects.filter(id=item_id).first()
    if item is None:
        return JsonResponse({STATUS: STATUS_NOT_FOUND}, status=404)

    row_ids = None
    if request.method == 'POST':
        body, error = parse_json_body(request)
        if error:
            return error
        row_ids, row_ids_ok = positive_int_list(body.get(FIELD_ROW_IDS))
        if not row_ids_ok:
            return validation_error([S.ERR_TREE_DENDROMETRY_ROW_IDS])

    marks = (TreeMark.objects
             .filter(harvest_plan_item=item)
             .select_related('tree__species')
             .order_by('tree__species__common_name', 'd_cm', 'id'))
    parcels = sorted(
        marks.order_by().values('parcel_id', 'parcel__name').distinct(),
        key=lambda parcel: natural_sort_key(parcel['parcel__name']),
    )
    if row_ids is not None:
        marks = marks.filter(id__in=set(row_ids))
    marks = list(marks)
    diameter_class_mode = current_diameter_class_mode()
    files = render_tree_dendrometry_csvs(marks, diameter_class_mode=diameter_class_mode)
    if len(parcels) > 1:
        parcel_marks = {parcel['parcel_id']: [] for parcel in parcels}
        for mark in marks:
            parcel_marks[mark.parcel_id].append(mark)
        folders = set()
        for parcel in parcels:
            folder = S.CSV_DIR_DENDROMETRY_PARCEL.format(
                _safe_filename(parcel['parcel__name']),
            )
            while folder.casefold() in folders:
                folder += f'_{parcel["parcel_id"]}'
            folders.add(folder.casefold())
            files.extend(
                (f'{folder}/{filename}', content)
                for filename, content in render_tree_dendrometry_csvs(
                    parcel_marks[parcel['parcel_id']],
                    diameter_class_mode=diameter_class_mode,
                )
            )

    return csv_io.zip_csv_response(
        files,
        S.ZIP_FILE_MARK_DENDROMETRY.format(item.id),
    )


# ---------------------------------------------------------------------------
# Apri / Chiudi / Riapri cantiere
# ---------------------------------------------------------------------------

# Valid (current_state, open_flag) -> new_state transitions.
_ALLOWED_TRANSITIONS = {
    (HarvestPlanItemState.PLANNED, True):     HarvestPlanItemState.OPEN,
    (HarvestPlanItemState.MARKED, True):      HarvestPlanItemState.OPEN,
    (HarvestPlanItemState.OPEN, False):       HarvestPlanItemState.CLOSED,
    (HarvestPlanItemState.HARVESTING, False): HarvestPlanItemState.CLOSED,
    (HarvestPlanItemState.CLOSED, True):      HarvestPlanItemState.OPEN,
}


@login_required
@require_writer
@require_POST
def transition_save_view(request):
    """Open, close, or reopen a cantiere and update its plan-item state.

    Writers can use the normal forward transitions. Reopening a closed
    cantiere is the sole backward transition and is restricted to admins.
    """
    body, error = parse_json_body(request)
    if error:
        return error
    item_id = int_or_none(body.get(FIELD_HARVEST_PLAN_ITEM_ID))
    open_flag = is_truthy(body.get(FIELD_OPEN))
    date_raw = (body.get(FIELD_DATE) or '').strip()
    note = (body.get(FIELD_NOTE) or '').strip()

    if item_id is None:
        return validation_error([S.ERR_PLAN_ITEM_NOT_FOUND])
    if not date_raw:
        return validation_error([S.ERR_TRANSITION_DATE_REQUIRED])
    try:
        date = date_type.fromisoformat(date_raw)
    except ValueError:
        return validation_error([S.ERR_DATE_INVALID])

    begin_nonce_write(request)
    with transaction.atomic():
        item = HarvestPlanItem.objects.select_for_update().filter(
            id=item_id,
        ).first()
        if item is None:
            return JsonResponse({STATUS: STATUS_NOT_FOUND}, status=404)
        cur = HarvestPlanItemState(item.state)
        if (cur == HarvestPlanItemState.CLOSED and open_flag
                and request.user.role != Role.ADMIN):
            return JsonResponse({MESSAGE: S.ERR_FORBIDDEN}, status=403)
        new_state = _ALLOWED_TRANSITIONS.get((cur, open_flag))
        if new_state is None:
            return validation_error([S.ERR_TRANSITION_INVALID_STATE])

        transition = HarvestTransition.objects.create(
            harvest_plan_item=item, open=open_flag, date=date, note=note,
        )
        item.state = new_state
        # Set date_actual on Apri-cantiere if it isn't already set
        # (auto-mark sets it from the first TreeMark date).
        if open_flag and item.date_actual is None:
            item.date_actual = date
        item.version += 1
        item.save()
        mark_stale('harvest_plan_items', DIGEST_FUTURE_PRODUCTION, 'audit')

    item = (HarvestPlanItem.objects
            .select_related('parcel__region', 'parcel__eclass',
                            'region', 'harvest_plan')
            .get(id=item.id))
    item_record = build_harvest_plan_item_record(item)
    return success_response(
        request, body,
        patches=[row_patch('harvest_plan_items', item_record[0], item_record)],
    )


# ---------------------------------------------------------------------------
# Tree-mark form + CRUD
# ---------------------------------------------------------------------------

@login_required
@require_writer
def mark_form_view(request, mark_id: int | None = None):
    """Return the HTML fragment for adding or editing a TreeMark.

    Query params (add path only):
      ?item=<id>  — required: the HarvestPlanItem under which the mark lives.
    """
    from config.constants import FIELD_SORT_ORDER
    tm = tree = None
    if mark_id:
        tm = (TreeMark.objects
              .select_related('tree__species', 'harvest_plan_item__parcel__region',
                              'harvest_plan_item__region')
              .filter(id=mark_id).first())
        if tm is None:
            raise Http404
        item = tm.harvest_plan_item
        tree = tm.tree
    else:
        item_id = int_or_none(request.GET.get('item'))
        if item_id is None:
            raise Http404
        item = (HarvestPlanItem.objects
                .select_related('parcel__region', 'region')
                .filter(id=item_id).first())
        if item is None:
            raise Http404

    species = list(selectable_species(existing_id=tree.species_id if tree else None))
    region_name = (item.region or item.parcel.region).name if (item.region or item.parcel) else ''
    parcel_name = item.parcel.name if item.parcel else ''

    # Region-wide items: offer a parcel pulldown.
    parcel_choices = None
    selected_parcel_id = None
    if item.region_id and not item.parcel_id:
        parcel_choices = list(
            Parcel.objects.filter(region=item.region)
            .order_by('name')
        )
        if tm:
            selected_parcel_id = tm.parcel_id

    next_number = tm.number if tm else _next_mark_number(item.id)

    ctx = {
        'tm': tm,
        'tree': tree,
        'item': item,
        'species': species,
        'region_name': region_name,
        'parcel_name': parcel_name,
        'parcel_choices': parcel_choices,
        'selected_parcel_id': selected_parcel_id,
        'next_number': next_number,
        'group_options': list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'),
        'date': tm.date.isoformat() if tm else date_type.today().isoformat(),
        'operator': tm.operator if tm else '',
        'selected_species_id': tree.species_id if tree else (
            species[0].id if species else None
        ),
        'd_cm': tm.d_cm if tm else '',
        'h_m': tm.h_m if tm else '',
        'lat': round(tm.lat, 5) if tm and tm.lat is not None else '',
        'lon': round(tm.lon, 5) if tm and tm.lon is not None else '',
        # Shared _tree_fields.html context.
        'show_ceduo': False,
        'show_l10': False,
        'is_edit': False,
    }
    return JsonResponse({HTML: render_to_string(
        'piano_di_taglio/_mark_form.html', ctx, request=request,
    )})


def _parse_optional_mark_number(body: dict):
    if FIELD_NUMBER not in body:
        return _MARK_NUMBER_MISSING, None
    raw = body.get(FIELD_NUMBER)
    if raw in (None, ''):
        return None, None
    number = int_or_none(raw)
    if number is None or number <= 0:
        return None, S.ERR_MARK_NUMBER_INVALID
    return number, None


@login_required
@require_writer
@require_POST
def mark_save_view(request):
    """Create or update a single TreeMark (manual entry or pencil-edit).

    The client may compute a live preview of volume_m3 and mass_q, but the
    server persists only values recomputed through the shared import path.
    """
    body, error = parse_json_body(request)
    if error:
        return error
    row_id = int_or_none(body.get(ROW_ID))
    item_id = int_or_none(body.get(FIELD_HARVEST_PLAN_ITEM_ID))
    species_id = int_or_none(body.get(FIELD_SPECIES_ID))
    d_cm = int_or_none(body.get(FIELD_D_CM))
    h_value = body.get(FIELD_H_M)
    h_raw = '' if h_value is None else str(h_value).strip()
    h_m = parse_decimal(h_raw)
    h_measured = is_truthy(body.get(FIELD_H_MEASURED))
    lat = coord_float(parse_decimal(body.get(FIELD_LAT)))
    lon = coord_float(parse_decimal(body.get(FIELD_LON)))
    acc_m = int_or_none(body.get(FIELD_ACC_M))
    operator = (body.get(FIELD_OPERATOR) or '').strip()
    date_raw = (body.get(FIELD_DATE) or '').strip()
    try:
        group = normalize_mark_group(body.get(FIELD_GROUP))
    except ValueError as error:
        return validation_error([str(error)])
    number, number_error = _parse_optional_mark_number(body)
    parcel_id = int_or_none(body.get(FIELD_PARCEL_ID))

    errors = []
    if number_error:
        errors.append(number_error)
    if item_id is None:
        errors.append(S.ERR_PLAN_ITEM_NOT_FOUND)
    if species_id is None:
        errors.append(S.ERR_MARK_SPECIES_REQUIRED)
    if d_cm is None or d_cm <= 0:
        errors.append(S.ERR_MARK_D_REQUIRED)
    if h_m is None or h_m <= 0:
        errors.append(S.ERR_MARK_H_REQUIRED)
    if h_m is None:
        h_measured = False
    if not operator:
        errors.append(S.ERR_MARK_OPERATOR_REQUIRED)
    if not date_raw:
        errors.append(S.ERR_DATE_REQUIRED)
    else:
        try:
            date = date_type.fromisoformat(date_raw)
        except ValueError:
            errors.append(S.ERR_DATE_INVALID)
            date = None
    if errors:
        return validation_error(errors)

    item = (HarvestPlanItem.objects
            .select_related('parcel__region', 'region')
            .filter(id=item_id).first())
    if item is None:
        return validation_error([S.ERR_PLAN_ITEM_NOT_FOUND])
    if item.state == HarvestPlanItemState.CLOSED:
        return validation_error([S.ERR_MARK_ITEM_CLOSED])
    if row_id:
        mark_item_id = (TreeMark.objects
                        .filter(id=row_id)
                        .values_list(FIELD_HARVEST_PLAN_ITEM_ID, flat=True)
                        .first())
        if mark_item_id is None:
            return JsonResponse({STATUS: STATUS_NOT_FOUND}, status=404)
        if mark_item_id != item.id:
            return validation_error([S.ERR_MARK_ITEM_MISMATCH])

    species = Species.objects.filter(id=species_id).first()
    if species is None:
        return validation_error([S.ERR_MARK_SPECIES_REQUIRED])
    if not species.selectable and not TreeMark.objects.filter(
            id=row_id, tree__species=species).exists():
        return validation_error([S.ERR_LEGACY_SPECIES_NEW])
    volume_m3, mass_q = mark_volume_and_mass(d_cm, h_m, species)
    if number is not _MARK_NUMBER_MISSING and number is not None:
        duplicate = TreeMark.objects.filter(
            harvest_plan_item_id=item.id, number=number,
        )
        if row_id:
            duplicate = duplicate.exclude(id=row_id)
        if duplicate.exists():
            return validation_error([S.ERR_MARK_NUMBER_DUPLICATE.format(number)])

    parcel = _resolve_mark_parcel(item, parcel_id)
    if isinstance(parcel, JsonResponse):
        return parcel

    begin_nonce_write(request)
    with transaction.atomic():
        item = lock_plan_items([item.id]).get(item.id)
        if item is None:
            return validation_error([S.ERR_PLAN_ITEM_NOT_FOUND])
        if item.state == HarvestPlanItemState.CLOSED:
            return validation_error([S.ERR_MARK_ITEM_CLOSED])
        parcel = _resolve_mark_parcel(item, parcel_id)
        if isinstance(parcel, JsonResponse):
            return parcel
        if row_id:
            # Update existing mark.
            tm = (TreeMark.objects
                  .select_related('tree')
                  .filter(id=row_id).first())
            if tm is None:
                return JsonResponse({STATUS: STATUS_NOT_FOUND}, status=404)
            version = submitted_version(body)
            if tm.version != version:
                fresh_tm = (TreeMark.objects
                            .select_related('tree__species', 'parcel')
                            .get(id=tm.id))
                return conflict_response(
                    data_id=f'mark_trees_{item.id}', row_id=fresh_tm.id,
                    record=build_tree_mark_record(fresh_tm),
                )
            if number is not _MARK_NUMBER_MISSING:
                tm.number = number
            measurements_changed = (tm.d_cm != d_cm or tm.h_m != h_m
                                    or tm.tree.species_id != species.id)
            if FIELD_GROUP in body:
                tm.group = group
            tm.date = date
            tm.d_cm = d_cm
            tm.h_m = h_m
            tm.h_measured = h_measured
            if measurements_changed:
                tm.volume_m3 = volume_m3
                tm.mass_q = mass_q
            tm.parcel = parcel
            tm.lat = lat
            tm.lon = lon
            tm.acc_m = acc_m
            tm.operator = operator
            tm.version += 1
            tm.save()
            tree = tm.tree
            tree.species = species
            tree.save()
        else:
            # Create new mark + tree.
            tree = Tree.objects.create(species=species)
            tm = TreeMark.objects.create(
                harvest_plan_item=item, tree=tree, parcel=parcel,
                number=None if number is _MARK_NUMBER_MISSING else number, group=group,
                date=date, d_cm=d_cm, h_m=h_m,
                h_measured=h_measured,
                volume_m3=volume_m3, mass_q=mass_q,
                lat=lat, lon=lon, acc_m=acc_m,
                operator=operator,
            )
        if row_id:
            _rematerialize_volume_marked(item.id)
        else:
            refresh_marked_total(item.id, mark_date=date)
        dependencies = marked_tree_dependencies([item.id])
        mark_stale(*dependencies.data_ids)

    tm = (TreeMark.objects
          .select_related('tree__species', 'parcel')
          .get(id=tm.id))
    item_fresh = (HarvestPlanItem.objects
                  .select_related('parcel__region', 'parcel__eclass',
                                  'region', 'harvest_plan')
                  .get(id=item.id))
    mark_record = build_tree_mark_record(tm)
    item_record = build_harvest_plan_item_record(item_fresh)
    return success_response(
        request, body,
        data_id=f'mark_trees_{item.id}', row_id=tm.id,
        invalidates=dependencies.invalidates(f'mark_trees_{item.id}', 'harvest_plan_items'),
        patches=[
            row_patch(f'mark_trees_{item.id}', tm.id, mark_record),
            row_patch('harvest_plan_items', item_record[0], item_record),
        ],
    )


@login_required
@require_writer
@require_POST
def mark_delete_view(request):
    """Delete selected marks; retain the intervention's lifecycle state."""
    body, error = parse_json_body(request)
    if error:
        return error
    rows, error = parse_delete_rows(body)
    if error:
        return error
    queryset = TreeMark.objects.select_related('tree__species', 'parcel', 'harvest_plan_item')
    if ROWS in body:
        scope = int_or_none(body.get(FIELD_HARVEST_PLAN_ITEM_ID))
        if not scope:
            return validation_error([S.ERR_DELETE_SCOPE_INVALID])
        queryset = queryset.filter(harvest_plan_item_id=scope)
    begin_nonce_write(request)
    with transaction.atomic():
        item_ids = set(queryset.filter(pk__in=rows).values_list('harvest_plan_item_id', flat=True))
        items = lock_plan_items(item_ids)
        objects, error = lock_delete_rows(
            queryset, rows, data_id=lambda tm: f'mark_trees_{tm.harvest_plan_item_id}',
            record_fn=build_tree_mark_record,
        )
        if error:
            return error
        if any(item.state == HarvestPlanItemState.CLOSED for item in items.values()):
            return validation_error([S.ERR_MARK_ITEM_CLOSED])
        tree_ids = {tm.tree_id for tm in objects}
        deletes = [row_delete(f'mark_trees_{tm.harvest_plan_item_id}', tm.pk) for tm in objects]
        for tm in objects:
            tm.delete()
        # Trees reused by measurements or other marks remain live.
        Tree.objects.filter(pk__in=tree_ids, treemark__isnull=True,
                            treesample__isnull=True).delete()
        for item_id in sorted(item_ids):
            _rematerialize_volume_marked(item_id)
        dependencies = marked_tree_dependencies(item_ids)
        mark_stale(*dependencies.data_ids)
        patches = [row_patch('harvest_plan_items', item.pk, build_harvest_plan_item_record(item))
                   for item in HarvestPlanItem.objects.select_related(
                       'parcel__region', 'parcel__eclass', 'region', 'harvest_plan',
                   ).filter(pk__in=item_ids).order_by('pk')]
        data_id = deletes[0][DATA_ID]
        return success_response(
            request, body, data_id=data_id,
            row_id=next(iter(rows)) if ROWS not in body else None,
            invalidates=dependencies.invalidates(data_id, 'harvest_plan_items'),
            patches=patches, deletes=deletes,
        )


# ---------------------------------------------------------------------------
# Tree-mark CSV import
# ---------------------------------------------------------------------------

@login_required
@require_writer
@require_POST
def mark_csv_import_view(request):
    """Import tree marks from an ipso CSV file.

    Server-side ``tabacchi_volume_m3`` fills volume and mass for each
    row.  The ``import_fingerprint`` (SHA-256 of the row content) deduplicates
    re-imports: existing fingerprints are silently skipped.
    """
    body, error = parse_json_body(request)
    if error:
        return error
    item_id = int_or_none(body.get(FIELD_HARVEST_PLAN_ITEM_ID))
    try:
        upload = csv_io.json_file_bytes(body, FIELD_FILE)
    except csv_io.CsvError as e:
        return validation_error([str(e)])

    if item_id is None:
        return validation_error([S.ERR_PLAN_ITEM_NOT_FOUND])
    if upload is None:
        return validation_error([S.ERR_CSV_FILE_REQUIRED])

    item = (HarvestPlanItem.objects
            .select_related('parcel__region', 'region')
            .filter(id=item_id).first())
    if item is None:
        return validation_error([S.ERR_PLAN_ITEM_NOT_FOUND])
    if item.state == HarvestPlanItemState.CLOSED:
        return validation_error([S.ERR_MARK_ITEM_CLOSED])

    result = csv_plan.read_optional(upload, required={
        'date': [S.CSV_COL_DATA],
        'region_name': [S.CSV_COL_REGION],
        'parcel_name': [S.CSV_COL_PARCEL],
        'species_name': MARK_CSV_SPECIES_HEADERS,
        'd_cm': [S.CSV_COL_D_CM],
        'h_m': [S.CSV_COL_H_M],
        'lat': [S.CSV_COL_LAT],
        'lon': [S.CSV_COL_LON],
    }, optional={
        'damaged': [S.CSV_COL_DAMAGED],
        'number': [S.CSV_COL_NUMBER],
        'group': [S.COL_GROUP],
        'h_measured': [S.CSV_COL_H_MEASURED],
        'acc_m': [S.CSV_COL_ACC_M],
        'operator': [S.CSV_COL_OPERATOR],
    })
    if isinstance(result, csv_plan.CsvError):
        return validation_error([result.message])
    reader, rows = result.reader, result.rows

    # Resolve lookups.
    parcel_map = {}
    for p in Parcel.objects.select_related('region').all():
        parcel_map[(p.region.name.lower(), p.name.lower())] = p
    species_map = {sp.common_name.lower(): sp
                   for sp in Species.objects.all()}

    errors = []
    parsed = []
    for i, row in enumerate(rows, start=1):
        cells = CsvRow(reader, row, i + 1, labels=result.columns)
        date = cells.date('date', formats=('%d/%m/%Y',))
        d_cm = cells.integer('d_cm', positive=True)
        h_m = cells.decimal('h_m', positive=True, storage=('base.TreeMark', 'h_m'))
        lat, lon = cells.coordinates('lat', 'lon')
        acc_m = cells.integer('acc_m', required=False, minimum=0)
        h_measured = cells.boolean('h_measured')
        number = cells.integer('number', required=False, positive=True)
        try:
            group = normalize_mark_group(cells.raw('group'))
        except ValueError as error:
            errors.append(str(error))
            continue
        if not cells.validate(errors):
            continue
        region_name = cells.raw('region_name')
        parcel_name = cells.raw('parcel_name')
        species_name = cells.raw('species_name')
        operator = cells.raw('operator')

        parcel = parcel_map.get((region_name.lower(), parcel_name.lower()))
        if parcel is None:
            errors.append(S.ERR_CSV_PARCEL_NOT_FOUND.format(
                i + 1, region_name, parcel_name))
            continue
        if not mark_parcel_matches_item(item, parcel):
            errors.append(S.ERR_MARK_ROW_TARGET_MISMATCH.format(i + 1))
            continue

        species = species_map.get(species_name.lower())
        if species is None:
            errors.append(S.ERR_CSV_SPECIES_NOT_FOUND.format(i + 1, species_name))
            continue

        parsed.append(MarkImportRow(
            date=date, parcel=parcel, species=species,
            number=number, group=group, d_cm=d_cm, h_m=h_m, h_measured=h_measured,
            lat=lat, lon=lon, acc_m=acc_m, operator=operator,
            fingerprint=csv_mark_fingerprint(
                source_row=i, date=date, parcel_id=parcel.id,
                species_id=species.id, number=number, d_cm=d_cm, h_m=h_m,
                h_measured=h_measured, lat=lat, lon=lon, acc_m=acc_m,
                operator=operator, group=group,
            ),
            legacy_fingerprints=(
                (legacy_csv_mark_fingerprint(
                    date=date, species_name=species_name, d_cm=d_cm, h_m=h_m,
                    lat=lat, lon=lon, operator=operator,
                ),) if h_m is not None and not group else ()
            ),
        ))

    if errors:
        return validation_error(errors)

    begin_nonce_write(request)
    import_result = import_mark_rows(item, parsed)
    if import_result.errors:
        return validation_error(import_result.errors)

    item_fresh = (HarvestPlanItem.objects
                  .select_related('parcel__region', 'parcel__eclass',
                                  'region', 'harvest_plan')
                  .get(id=item.id))
    item_record = build_harvest_plan_item_record(item_fresh)
    return success_response(
        request, body,
        patches=[row_patch('harvest_plan_items', item_record[0], item_record)],
        invalidates=marked_tree_dependencies([item.id]).invalidates('harvest_plan_items'),
        extra={
            'imported': import_result.imported,
            'skipped_duplicates': import_result.skipped_duplicates,
        },
    )


# ---------------------------------------------------------------------------
# Mark helpers
# ---------------------------------------------------------------------------

def _resolve_mark_parcel(item, parcel_id):
    """Determine the parcel for a new tree mark.

    Parcel-scoped items: use the item's parcel.
    Region-wide items: require an explicit parcel_id in the request.
    """
    if parcel_id is None and item.parcel_id is not None:
        parcel = item.parcel
    elif parcel_id is None:
        return validation_error([S.ERR_MARK_PARCEL_REQUIRED])
    else:
        parcel = Parcel.objects.filter(id=parcel_id).first()
        if parcel is None:
            return validation_error([S.ERR_MARK_PARCEL_REQUIRED])
    if not mark_parcel_matches_item(item, parcel):
        return validation_error([S.ERR_MARK_PARCEL_NOT_IN_TARGET])
    return parcel


def _parse_plan_body(body):
    """Extract + validate plan fields.  Returns (name, description,
    year_start, year_end, errors)."""
    errors = []
    name = (body.get(FIELD_NAME) or '').strip()
    description = (body.get(FIELD_DESCRIPTION) or '').strip()
    if not name:
        errors.append(S.ERR_PLAN_NAME_REQUIRED)
    try:
        year_start = int(body.get(FIELD_YEAR_START))
        year_end = int(body.get(FIELD_YEAR_END))
    except (TypeError, ValueError):
        errors.append(S.ERROR_GENERIC)
        return name, description, 0, 0, errors
    if year_end < year_start:
        errors.append(S.ERR_PLAN_YEAR_RANGE)
    return name, description, year_start, year_end, errors


def _parse_item_body(body):
    """Extract + validate plan-item fields.  Returns (parsed_dict, errors).

    The form cascade always submits both `region_id` and `parcel_id`.
    Storage is `region XOR parcel`, so the server normalises: when
    `parcel_id` is set, the row is parcel-scoped and the submitted
    `region_id` is dropped (it's redundant — derivable via
    `parcel.region`).  A blank `parcel_id` means a region-wide item,
    which is only valid when one of `damaged`/`unhealthy` is checked.
    """
    errors: list[str] = []
    region_id = int_or_none(body.get(FIELD_REGION_ID))
    parcel_id = int_or_none(body.get(FIELD_PARCEL_ID))
    damaged = is_truthy(body.get(FIELD_DAMAGED))
    unhealthy = is_truthy(body.get(FIELD_UNHEALTHY))
    psr = is_truthy(body.get(FIELD_PSR))
    if parcel_id is not None:
        # Parcel-scoped item: region is implicit through parcel.
        region_id = None
    elif region_id is not None:
        # Region-wide item: only valid for catastrofato / fitosanitario.
        if not (damaged or unhealthy):
            errors.append(S.ERR_PLAN_ITEM_REGION_REQUIRES_FLAG)
    else:
        errors.append(S.ERR_PLAN_ITEM_REGION_REQUIRED)
    try:
        year_planned = int(body.get(FIELD_YEAR_PLANNED))
    except (TypeError, ValueError):
        errors.append(S.ERR_DATE_REQUIRED)
        year_planned = 0
    volume = parse_decimal(body.get(FIELD_VOLUME_PLANNED_M3))
    if volume is not None and volume <= 0:
        errors.append(S.ERR_PLAN_ITEM_VOLUME_NEGATIVE)
        volume = None
    area = parse_decimal(body.get(FIELD_INTERVENTION_AREA_HA))
    if area is not None and area <= 0:
        errors.append(S.ERR_PLAN_ITEM_AREA_NEGATIVE)
        area = None
    note = (body.get(FIELD_NOTE) or '').strip()

    parsed = {
        'region_id': region_id,
        'parcel_id': parcel_id,
        'year_planned': year_planned,
        'volume_planned_m3': volume,
        'intervention_area_ha': area,
        'damaged': damaged,
        'unhealthy': unhealthy,
        'psr': psr,
        'note': note,
    }
    return parsed, errors


def _transition_record(t) -> list:
    """One-row payload for HarvestTransition (used in the modal data
    response and on transition save)."""
    return [t.id, t.harvest_plan_item_id, t.open,
            t.date.isoformat(), t.note]


_SAFE_RE = re.compile(r'[^A-Za-z0-9._-]+')


def _safe_filename(s: str) -> str:
    return _SAFE_RE.sub('_', s).strip('_') or 'plan'
