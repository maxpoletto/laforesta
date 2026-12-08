"""Explicit, atomic corrections to selected marked-tree metadata."""
from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.http import JsonResponse
from django.views.decorators.http import require_POST

from apps.base.auth import require_writer
from apps.base.deletion import lock_delete_rows, parse_delete_rows
from apps.base.digests import build_tree_mark_record, mark_stale
from apps.base.idempotency import begin_nonce_write
from apps.base.models import HarvestPlanItem, HarvestPlanItemState, TreeMark
from apps.base.numparse import int_or_none
from apps.base.responses import parse_json_body, row_patch, success_response, validation_error
from apps.piano_di_taglio.mark_import import normalize_mark_group
from apps.piano_di_taglio.totals import lock_plan_items
from config import strings as S
from config.constants import (
    FIELD_DATA_IDS, FIELD_GROUP, FIELD_HARVEST_PLAN_ITEM_ID, FIELD_OPERATOR, ROWS, STATUS, STATUS_NOT_FOUND,
)


@login_required
@require_writer
@require_POST
def save(request):
    body, error = parse_json_body(request)
    if error:
        return error
    changes = body.get('changes')
    if (not isinstance(changes, dict) or not changes or set(changes) - {FIELD_GROUP, FIELD_OPERATOR}
            or any(not isinstance(value, str) for value in changes.values())):
        return validation_error([S.ERR_MARK_BULK_FIELDS])
    changes = {key: value.strip() for key, value in changes.items()}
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
        snapshots, patches = [], []
        for tm in objects:
            before = {key: getattr(tm, key) for key in changes}
            if before == changes:
                continue
            snapshots.append({'row_id': tm.pk, 'number': tm.number, 'before': before, 'after': changes})
            for key, value in changes.items():
                setattr(tm, key, value)
            tm.version += 1
            tm.save(update_fields=[*changes, 'version'])
            patches.append(row_patch(data_id, tm.pk, build_tree_mark_record(tm)))
        if snapshots:
            # The existing history manager can add an event without changing the parent.
            HarvestPlanItem.history.bulk_history_create(
                [item], update=True, default_user=request.user,
                custom_historical_attrs={'mark_changes': snapshots},
            )
            mark_stale(data_id, 'audit')
    return success_response(request, body, data_id=data_id, patches=patches,
                            invalidates={FIELD_DATA_IDS: ['audit']} if snapshots else None)
