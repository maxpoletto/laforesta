"""Readers see only complete published terrain revisions."""
import hashlib

from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.http import Http404, JsonResponse
from django.shortcuts import get_object_or_404
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET
from django.utils.cache import get_conditional_response

from apps.base.http import CACHE_NO_CACHE, conditional_file_response
from apps.base.models import Region, TerrainLayer, TerrainRefresh, TerrainRevision
from apps.bosco import terrain_products as products, terrain_storage as storage


@login_required
@never_cache
@require_GET
@transaction.atomic
def catalog(request, region_id):
    region = get_object_or_404(Region, pk=region_id)
    job = TerrainRefresh.objects.select_related('terrain_revision').filter(pk=region_id).first()
    row = job.terrain_revision if job else None
    layers = []
    available = products.ready(row, region.map_key)
    active = list(TerrainLayer.objects.filter(region=region, active=True).select_related('region'))
    if active:
        descriptors = [(product.pk, product.manifest['layer']) for product in active if products.layer_ready(product)]
    else:
        descriptors = [(row.pk, item) for item in row.manifest['layers']] if available else []
    for product_id, descriptor in descriptors:
        if descriptor.get('coverage', 1) > 0:
            base = f'/api/bosco/terrain/{region.pk}/{product_id}/'
            layers.append({**descriptor, 'id': str(product_id),
                           'url': base + 'hillshade/' + descriptor['key'] + '/{z}/{x}/{y}.png',
                           'thumbnail': base + 'thumbnail-' + descriptor['key'] + '.png'})
    from apps.base.map_data import map_representation
    current_print = available and row.fingerprint == products.inputs(region)['fingerprint']
    print_context = {'id': str(row.pk), 'url': f'/api/bosco/map-context/{region.pk}/?revision={row.pk}',
                     'geometry': map_representation()[1], 'roads': map_representation(roads=True)[1]} if current_print else None
    for kind in ('contours', 'vectors'):
        if print_context and row.manifest.get(kind):
            key = row.manifest[kind]
            print_context[kind] = {'id': key, 'url': f'/api/bosco/terrain/{region.pk}/{kind}/{key}/'}
    response = JsonResponse({'revision': str(row.pk) if available else None, 'print': print_context, 'layers': layers})
    etag = 'W/"' + hashlib.sha256(response.content).hexdigest() + '"'
    response['ETag'] = etag
    return get_conditional_response(request, etag=etag, response=response)


@login_required
@require_GET
def tile(request, region_id, revision, layer, z=None, x=None, y=None):
    product = TerrainLayer.objects.select_related('region').filter(pk=revision, region_id=region_id, key=layer).first()
    if product:
        descriptor, root = product.manifest['layer'], products.layer_root(product)
    else:
        row = get_object_or_404(TerrainRevision.objects.select_related('region'), pk=revision, region_id=region_id)
        descriptor = next((item for item in row.manifest['layers'] if item['key'] == layer), None)
        root = storage.revision_path(row.region.map_key, row.pk)
    if descriptor is None:
        raise Http404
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


@login_required
@require_GET
def context_resource(request, region_id, fingerprint, kind):
    if not TerrainRevision.objects.filter(region_id=region_id, **{f'manifest__{kind}': fingerprint}).exists():
        raise Http404
    try:
        return conditional_file_response(request, storage.context_product_path(kind, fingerprint), content_type='application/geo+json',
                                         content_encoding='gzip', cache_control=CACHE_NO_CACHE, use_etag=True)
    except FileNotFoundError as exc:
        raise Http404 from exc
