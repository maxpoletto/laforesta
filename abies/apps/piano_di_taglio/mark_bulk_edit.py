"""Explicit, atomic metadata corrections and recalculation of selected marks."""
from decimal import Decimal, ROUND_HALF_UP
from math import isfinite, log

from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.http import JsonResponse
from django.views.decorators.http import require_POST

from apps.base.auth import require_writer
from apps.base.deletion import lock_delete_rows, parse_delete_rows
from apps.base.digests import build_harvest_plan_item_record, build_tree_mark_record, mark_stale
from apps.base.equations import estimate_volume_and_mass, lock_species
from apps.base.idempotency import begin_nonce_write
from apps.base.models import (
    HYPSO_FUNC_LN, HarvestPlanItem, HarvestPlanItemState, HypsoParam, TreeMark,
    VolumeEquation, tree_mass_q,
)
from apps.base.numparse import int_or_none
from apps.base.responses import parse_json_body, row_patch, success_response, validation_error
from apps.piano_di_taglio.mark_import import normalize_mark_group
from apps.piano_di_taglio.dependencies import marked_tree_dependencies
from apps.piano_di_taglio.totals import lock_plan_items, refresh_marked_total
from config import strings as S
from config.constants import (
    FIELD_DATA_IDS, FIELD_GROUP, FIELD_HARVEST_PLAN_ITEM_ID, FIELD_H_M,
    FIELD_MASS_Q, FIELD_OPERATOR, FIELD_RECALCULATE_HEIGHTS,
    FIELD_RECALCULATE_MASS, FIELD_RECALCULATE_VOLUMES, FIELD_VOLUME_M3,
    ROWS, STATUS, STATUS_NOT_FOUND,
)

RECALCULATION_FIELDS = (FIELD_RECALCULATE_HEIGHTS, FIELD_RECALCULATE_VOLUMES, FIELD_RECALCULATE_MASS)
METADATA_FIELDS = (FIELD_GROUP, FIELD_OPERATOR)


def _estimated_height(mark, parameters):
    parameter = parameters.get((mark.parcel.region_id, mark.tree.species_id))
    if parameter is None or parameter.func != HYPSO_FUNC_LN or mark.d_cm <= 0:
        return None
    value = float(parameter.a) * log(mark.d_cm) + float(parameter.b)
    if not isfinite(value) or value <= 0:
        return None
    height = Decimal(str(value)).quantize(Decimal('.01'), rounding=ROUND_HALF_UP)
    return height if height > 0 else None


def _recalculated_values(mark, requested, parameters, equations):
    values = {}
    height = mark.h_m
    if not mark.h_measured and (requested[FIELD_RECALCULATE_HEIGHTS]
            or (requested[FIELD_RECALCULATE_VOLUMES] and height is None)):
        estimate = _estimated_height(mark, parameters)
        if estimate is not None and estimate != height:
            height = values[FIELD_H_M] = estimate
    if mark.d_cm > 0 and (requested[FIELD_RECALCULATE_VOLUMES] or FIELD_H_M in values):
        volume, mass = estimate_volume_and_mass(mark.d_cm, height, mark.tree.species, equations=equations)
        if volume is not None:
            values.update({FIELD_VOLUME_M3: volume, FIELD_MASS_Q: mass})
    volume = values.get(FIELD_VOLUME_M3, mark.volume_m3)
    if requested[FIELD_RECALCULATE_MASS] and volume is not None:
        values[FIELD_MASS_Q] = tree_mass_q(volume, mark.tree.species.density)
    return {key: value for key, value in values.items() if getattr(mark, key) != value}


def _snapshot(values):
    # JSON audit snapshots retain canonical stored precision, including nulls.
    return {key: str(value) if isinstance(value, Decimal) else value for key, value in values.items()}


@login_required
@require_writer
@require_POST
def save(request):
    body, error = parse_json_body(request)
    if error:
        return error
    changes = body.get('changes')
    if (not isinstance(changes, dict) or not changes
            or set(changes) - {*METADATA_FIELDS, *RECALCULATION_FIELDS}
            or any(not isinstance(value, str) for key, value in changes.items() if key in METADATA_FIELDS)
            or any(type(value) is not bool for key, value in changes.items() if key in RECALCULATION_FIELDS)):
        return validation_error([S.ERR_MARK_BULK_FIELDS])
    requested = {key: changes.get(key, False) for key in RECALCULATION_FIELDS}
    changes = {key: value.strip() for key, value in changes.items() if key in METADATA_FIELDS}
    if not changes and not any(requested.values()):
        return validation_error([S.ERR_MARK_BULK_FIELDS])
    if FIELD_GROUP in changes:
        try:
            changes[FIELD_GROUP] = normalize_mark_group(changes[FIELD_GROUP])
        except ValueError as error:
            return validation_error([str(error)])
    if FIELD_OPERATOR in changes and (not changes[FIELD_OPERATOR]
            or len(changes[FIELD_OPERATOR]) > TreeMark._meta.get_field('operator').max_length):
        return validation_error([S.ERR_MARK_BULK_OPERATOR])
    item_id = int_or_none(body.get(FIELD_HARVEST_PLAN_ITEM_ID))
    if not item_id or ROWS not in body:
        return validation_error([S.ERR_MARK_BULK_SELECTION])
    rows, error = parse_delete_rows(body, selection_error=S.ERR_MARK_BULK_SELECTION)
    if error:
        return error
    begin_nonce_write(request)
    data_id = f'mark_trees_{item_id}'
    with transaction.atomic():
        if any(requested.values()):
            # Hold the same boundary as equation/density editors for the whole batch.
            lock_species()
        item = lock_plan_items([item_id]).get(item_id)
        if not item:
            return JsonResponse({STATUS: STATUS_NOT_FOUND}, status=404)
        if item.state == HarvestPlanItemState.CLOSED:
            return validation_error([S.ERR_MARK_ITEM_CLOSED])
        queryset = TreeMark.objects.filter(harvest_plan_item_id=item_id).select_related('tree__species', 'parcel')
        # Selection membership and versions use the same write-boundary checks as deletion.
        objects, error = lock_delete_rows(queryset, rows, data_id=data_id, record_fn=build_tree_mark_record)
        if error:
            return error
        parameters, equations = {}, {}
        if requested[FIELD_RECALCULATE_HEIGHTS] or requested[FIELD_RECALCULATE_VOLUMES]:
            parameters = {(p.region_id, p.species_id): p for p in HypsoParam.objects.filter(
                param_set__superseded_at__isnull=True,
                region_id__in={tm.parcel.region_id for tm in objects},
                species_id__in={tm.tree.species_id for tm in objects},
            )}
            # Include proxy targets, which can be species outside the selection.
            equations = {eq.species_id: eq for eq in VolumeEquation.objects.all()}
        snapshots, patches = [], []
        volume_changed = False
        for tm in objects:
            updates = {**changes, **_recalculated_values(tm, requested, parameters, equations)}
            before = {key: getattr(tm, key) for key in updates}
            if before == updates:
                continue
            volume_changed |= FIELD_VOLUME_M3 in updates
            snapshots.append({'row_id': tm.pk, 'number': tm.number,
                              'before': _snapshot(before), 'after': _snapshot(updates)})
            for key, value in updates.items():
                setattr(tm, key, value)
            tm.version += 1
            tm.save(update_fields=[*updates, 'version'])
            patches.append(row_patch(data_id, tm.pk, build_tree_mark_record(tm)))
        if volume_changed:
            refresh_marked_total(item_id, record_history=False)
            item = HarvestPlanItem.objects.select_related(
                'parcel__region', 'parcel__eclass', 'region', 'harvest_plan',
            ).get(pk=item_id)
            patches.append(row_patch('harvest_plan_items', item_id, build_harvest_plan_item_record(item)))
        invalidates = None
        if snapshots:
            # The existing history manager can add an event without changing the parent.
            HarvestPlanItem.history.bulk_history_create(
                [item], update=True, default_user=request.user,
                custom_historical_attrs={'mark_changes': snapshots},
            )
            if volume_changed:
                dependencies = marked_tree_dependencies([item_id])
                mark_stale(*dependencies.data_ids)
                invalidates = dependencies.invalidates(data_id, 'harvest_plan_items')
            else:
                mark_stale(data_id, 'audit')
                invalidates = {FIELD_DATA_IDS: ['audit']}
        return success_response(request, body, data_id=data_id, patches=patches, invalidates=invalidates)
