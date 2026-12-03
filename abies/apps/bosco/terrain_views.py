"""Readers see only complete published terrain revisions."""
from django.contrib.auth.decorators import login_required
from django.http import Http404, JsonResponse
from django.shortcuts import get_object_or_404
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET

from apps.base.http import CACHE_NO_CACHE, conditional_file_response
from apps.base.models import Region, TerrainRefresh, TerrainRevision
from apps.bosco import terrain_products as products, terrain_storage as storage


@login_required
@never_cache
@require_GET
def catalog(request, region_id):
    region = get_object_or_404(Region, pk=region_id)
    job = TerrainRefresh.objects.select_related('terrain_revision').filter(pk=region_id).first()
    row = job.terrain_revision if job else None
    layers = []
    available = products.ready(row, region.map_key)
    if available:
        for descriptor in row.manifest['layers']:
            base = f'/api/bosco/terrain/{region.pk}/{row.pk}/'
            layers.append({**descriptor, 'url': base + 'hillshade/' + descriptor['key'] + '/{z}/{x}/{y}.png',
                           'thumbnail': base + 'thumbnail-' + descriptor['key'] + '.png'})
    return JsonResponse({'revision': str(row.pk) if available else None, 'layers': layers})


@login_required
@require_GET
def tile(request, region_id, revision, layer, z=None, x=None, y=None):
    row = get_object_or_404(TerrainRevision.objects.select_related('region'), pk=revision, region_id=region_id)
    descriptor = next((item for item in row.manifest['layers'] if item['key'] == layer), None)
    if descriptor is None:
        raise Http404
    root = storage.revision_path(row.region.map_key, row.pk)
    if z is None:
        path = root / f'thumbnail-{layer}.png'
    else:
        if not (0 <= z <= descriptor['nativeZoom'] and 0 <= x < 2 ** z and 0 <= y < 2 ** z):
            raise Http404
        path = root / 'hillshade' / layer / str(z) / str(x) / f'{y}.png'
    try:
        return conditional_file_response(request, path, content_type='image/png',
                                         cache_control=CACHE_NO_CACHE, use_etag=True)
    except FileNotFoundError as exc:
        raise Http404 from exc
