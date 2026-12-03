"""Queue and inspect a compresa's terrain refresh."""
from django.contrib.auth.decorators import login_required
from django.http import HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_http_methods

from apps.base.auth import require_writer
from apps.base.models import Region, TerrainRefresh
from apps.base.responses import validation_error
from apps.base.numparse import parse_decimal
from apps.bosco.terrain_extent import area_catalog
from apps.bosco.map_context_data import MapContextError
from apps.bosco.terrain_queue import enqueue, has_parcels
from config import strings as S


@login_required
@require_writer
@never_cache
@require_http_methods(['GET'])
def areas(request):
    margin = parse_decimal(request.GET.get('margin', '500'))
    try:
        if margin is None:
            raise ValueError
        rows = area_catalog(float(margin))
        format_name = request.GET.get('format')
        if not format_name:
            return JsonResponse({'regions': rows, 'margin': float(margin)})
        ids = [int(value) for value in request.GET.get('regions', '').split(',')]
        selected = [row for row in rows if row['id'] in ids and row['bounds']]
        if not selected or len(selected) != len(set(ids)):
            raise ValueError
        if format_name == 'geojson':
            features = []
            for row in selected:
                west, south, east, north = row['bounds']
                features.append({'type': 'Feature', 'properties': {
                    'region_id': row['id'], 'name': row['name'], 'margin_m': float(margin),
                }, 'geometry': {'type': 'Polygon', 'coordinates': [[
                    [west, south], [east, south], [east, north], [west, north], [west, south],
                ]]}})
            response = JsonResponse({'type': 'FeatureCollection', 'features': features},
                                    content_type='application/geo+json')
            extension = 'geojson'
        elif format_name == 'text':
            lines = []
            for row in selected:
                west, south, east, north = row['bounds']
                lines.extend([row['name'], f'{S.TERRAIN_EXPORT_MARGIN}: {margin}',
                              f'{S.TERRAIN_EXPORT_SOUTHWEST}: {south:.6f}, {west:.6f}',
                              f'{S.TERRAIN_EXPORT_NORTHEAST}: {north:.6f}, {east:.6f}',
                              f'{S.TERRAIN_EXPORT_BBOX}:',
                              f'{west:.6f},{south:.6f},{east:.6f},{north:.6f}', ''])
            response = HttpResponse('\n'.join(lines), content_type='text/plain; charset=utf-8')
            extension = 'txt'
        else:
            raise ValueError
        response['Content-Disposition'] = f'attachment; filename="terrain-areas.{extension}"'
        return response
    except (ValueError, MapContextError):
        return validation_error([S.TERRAIN_EXPORT_INVALID])


def job_status(region_id, job=None):
    if job is None:
        job = TerrainRefresh.objects.filter(pk=region_id).first()
    available = has_parcels(region_id)
    state = job.state if job and available else ''
    message = S.TERRAIN_REFRESH_MESSAGES.get(state, '')
    if state in (TerrainRefresh.State.FAILED, TerrainRefresh.State.WAITING) and job.failure:
        message = S.TERRAIN_REFRESH_FAILURES.get(job.failure.get('kind'), message)
        status = job.failure.get('status')
        if status == 429:
            message = S.TERRAIN_REFRESH_QUOTA
        elif status:
            message = S.TERRAIN_REFRESH_HTTP_STATUS.format(message=message.rstrip('.'), status=status)
    return {
        'available': available,
        'state': state,
        'message': message,
    }


@login_required
@require_writer
@never_cache
@require_http_methods(['GET', 'POST'])
def refresh(request, region_id):
    get_object_or_404(Region, pk=region_id)
    if request.method == 'POST':
        job = enqueue(region_id, requested_by=request.user)
        if job is None:
            return validation_error([S.TERRAIN_REFRESH_NO_PARCELS])
        return JsonResponse(job_status(region_id, job), status=202)
    return JsonResponse(job_status(region_id))
