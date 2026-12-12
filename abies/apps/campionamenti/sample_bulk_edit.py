"""Atomic, versioned recalculation of explicitly selected survey measurements."""
from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.http import JsonResponse
from django.views.decorators.http import require_POST

from apps.base.auth import require_writer
from apps.base.deletion import lock_delete_rows, parse_delete_rows
from apps.base.digests import build_tree_sample_record, mark_stale
from apps.base.equations import lock_species
from apps.base.idempotency import begin_nonce_write
from apps.base.models import Survey, TreeSample
from apps.base.numparse import int_or_none
from apps.base.responses import parse_json_body, row_patch, success_response, validation_error
from apps.base.tree_recalculation import RECALCULATION_FIELDS, recalculated_values, recalculation_inputs, snapshot_values
from apps.campionamenti.views import _preserved_cache_state, _preserved_cache_changes
from config import strings as S
from config.constants import (
    BOSCO_TREE_DIGESTS, DIGEST_PARCELS, DIGEST_PRESERVED_TREES, FIELD_DATA_IDS, FIELD_SURVEY_ID,
    ROWS, STATUS, STATUS_NOT_FOUND,
)


@login_required
@require_writer
@require_POST
def save(request):
    body, error = parse_json_body(request)
    if error:
        return error
    changes = body.get('changes')
    if (not isinstance(changes, dict) or not changes or set(changes) - set(RECALCULATION_FIELDS)
            or any(type(value) is not bool for value in changes.values()) or not any(changes.values())):
        return validation_error([S.ERR_TREE_RECALCULATION_FIELDS])
    requested = {key: changes.get(key, False) for key in RECALCULATION_FIELDS}
    survey_id = int_or_none(body.get(FIELD_SURVEY_ID))
    if not survey_id or ROWS not in body:
        return validation_error([S.ERR_TREE_BULK_SELECTION])
    rows, error = parse_delete_rows(body, selection_error=S.ERR_TREE_BULK_SELECTION)
    if error:
        return error
    begin_nonce_write(request)
    data_id = f'sampled_trees_{survey_id}'
    with transaction.atomic():
        lock_species()
        survey = Survey.objects.select_for_update().filter(pk=survey_id).first()
        if survey is None:
            return JsonResponse({STATUS: STATUS_NOT_FOUND}, status=404)
        queryset = TreeSample.objects.filter(sample__survey_id=survey_id).select_related(
            'sample__survey', 'sample__sample_area', 'parcel__region', 'tree__species',
        )
        objects, error = lock_delete_rows(queryset, rows, data_id=data_id, record_fn=build_tree_sample_record)
        if error:
            return error
        parameters, equations = recalculation_inputs(objects, requested)
        preserved_keys = {(row.parcel_id, row.preserved_number) for row in objects if row.preserved_number is not None}
        preserved_before = _preserved_cache_state(preserved_keys, set())
        snapshots, patches = [], []
        for row in objects:
            updates = recalculated_values(row, requested, parameters, equations,
                                          volume_enabled=not row.tree.coppice)
            if not updates:
                continue
            before = {key: getattr(row, key) for key in updates}
            snapshots.append({
                'row_id': row.pk, 'number': row.number,
                'context': {'region': row.parcel.region.name, 'parcel': row.parcel.name,
                           'area': row.sample.sample_area.number if row.sample.sample_area_id else None,
                           'date': row.sample.date.isoformat(), 'shoot': row.shoot},
                'before': snapshot_values(before), 'after': snapshot_values(updates),
            })
            for key, value in updates.items():
                setattr(row, key, value)
            row.version += 1
            row.save(update_fields=[*updates, 'version'])
            patches.append(row_patch(data_id, row.pk, build_tree_sample_record(row)))
        invalidates = None
        if snapshots:
            Survey.history.bulk_history_create([survey], update=True, default_user=request.user,
                custom_historical_attrs={'sample_changes': snapshots})
            dependencies = [DIGEST_PARCELS, *BOSCO_TREE_DIGESTS, 'audit']
            mark_stale(data_id, *dependencies)
            preserved_after = _preserved_cache_state(preserved_keys, set())
            preserved_patches, _ = _preserved_cache_changes(preserved_before, preserved_after)
            patches.extend(preserved_patches)
            invalidates = {FIELD_DATA_IDS: [key for key in dependencies if key != DIGEST_PRESERVED_TREES]}
        return success_response(request, body, data_id=data_id, patches=patches, invalidates=invalidates)
