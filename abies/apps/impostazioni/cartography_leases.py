"""Edit entry returns authoritative geometry together with live ownership."""
from uuid import UUID

from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.http import JsonResponse
from django.shortcuts import get_object_or_404
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_POST
from django.views.decorators.gzip import gzip_page

from apps.base import cartography_leases as leases
from apps.base.auth import require_writer
from apps.base.map_data import map_geojson
from apps.base.models import Region
from apps.base.responses import parse_json_body, validation_error
from apps.impostazioni.cartography import workspace_data
from config import strings as S


@login_required
@require_writer
@require_POST
@never_cache
@gzip_page
@leases.lease_errors
@transaction.atomic
def manage(request, region_id, action):
    body, error = parse_json_body(request)
    if error:
        return error
    # Lease control is live operational state, not a replayable domain write.
    if 'nonce' in body:
        return validation_error([S.ERR_JSON_FIELD_INVALID])
    try:
        token = UUID(str(body.get('token')))
    except (ValueError, TypeError, AttributeError):
        return validation_error([S.ERR_JSON_FIELD_INVALID])
    if action == 'release':
        return JsonResponse({'released': leases.release(region_id, request.user, token)})
    if action == 'acquire':
        record = leases.acquire(region_id, request.user, token, expected=body.get('baseline'))
    elif action == 'renew':
        record = leases.renew(region_id, request.user, token)
    else:
        return validation_error([S.ERR_JSON_FIELD_INVALID])
    payload = {'token': str(record.token), 'expires_at': record.expires_at.isoformat()}
    if action == 'acquire':
        region = get_object_or_404(Region, pk=region_id)
        payload.update(baseline=leases.baseline(region_id), workspace=workspace_data(region), geo=map_geojson())
    return JsonResponse(payload)
