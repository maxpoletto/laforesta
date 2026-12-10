"""Run automatic and imported DTMs through one regional publication."""
import gzip
import json
from collections import defaultdict
from io import BytesIO

from django.conf import settings

from apps.base.models import TerrainDataset, TerrainLayer, TerrainRefresh
from apps.bosco import hillshade, terrain_context, terrain_products as products, terrain_rasters as rasters
from apps.bosco import terrain_storage as storage


INGV_METADATA = {'provider': 'INGV TINITALY 1.1',
                 'reference': 'https://doi.org/10.13127/tinitaly/1.1', 'priority': 0}


def ensure_ingv(region, bounds):
    name = f'INGV {region.map_key}'
    dataset = TerrainDataset.objects.filter(name=name, active=True).select_related('current_revision').first()
    if dataset and dataset.current_revision:
        for item in dataset.current_revision.rasters:
            west, south, east, north = dataset.current_revision.metadata.get('requested_bounds', item['bounds'])
            if (west <= bounds[0] and south <= bounds[1] and east >= bounds[2] and north >= bounds[3]
                    and storage.source_path(item['source']).is_file()):
                return
    raw = hillshade.download_dem(bounds)
    source = storage.store_source(BytesIO(raw))
    descriptor = rasters.describe(storage.source_path(source.pk))
    storage.accept_dataset(name, [{'source': source.pk, 'filename': 'tinitaly.tif', **descriptor}],
                           {**INGV_METADATA, 'requested_bounds': bounds}, dataset=dataset)


def build(region, progress=lambda: None):
    region.refresh_from_db(fields=['name', 'version'])
    captured = products.inputs(region)
    if not captured['bounds']:
        return None
    previous = list(TerrainLayer.objects.filter(region=region, active=True).select_related('region'))
    prepared = captured['bounds']
    for product in previous:
        prepared = products.expanded_bounds(product.manifest['layer']['bounds'], prepared)
    ensure_ingv(region, prepared)
    captured = products.inputs(region)
    job = TerrainRefresh.objects.select_related('terrain_revision').filter(pk=region.pk).first()
    if (job and products.ready(job.terrain_revision, region.map_key, check_tiles=True)
            and job.terrain_revision.fingerprint == captured['fingerprint'] and products.layers_current(region)):
        return job.terrain_revision
    groups = defaultdict(list)
    for item in products.inputs(region, prepared)['rasters']:
        groups[f'{max(1, round(item["resolution"]))}m'].append(item)
    active = {row.key: row for row in previous}
    # Existing complete installations can adopt their numerical products in
    # place. The old input signature proves the sources only before an edit;
    # newer manifests retain the numerical source snapshot explicitly.
    if not previous and job and products.ready(job.terrain_revision, region.map_key, check_tiles=True):
        old = job.terrain_revision
        old_bounds = old.manifest['bounds']
        legacy_description = {key: value for key, value in captured.items() if key not in ('region', 'fingerprint', 'rasters')}
        import hashlib
        legacy_signature = hashlib.sha256(json.dumps(legacy_description, sort_keys=True).encode()).hexdigest()
        for descriptor in old.manifest.get('layers', []):
            key = descriptor['key']
            old_items = [item for item in old.manifest.get('sources', [])
                         if f'{max(1, round(item["resolution"]))}m' == key]
            current_items = [item for item in products.inputs(region, old_bounds)['rasters']
                             if f'{max(1, round(item["resolution"]))}m' == key]
            if old.fingerprint not in (captured['fingerprint'], legacy_signature) and (not old_items or
                    products.numerical_fingerprint(old_items, old_bounds) != products.numerical_fingerprint(current_items, old_bounds)):
                continue
            if not products.contains(old_bounds, captured['bounds']):
                continue
            active[key] = TerrainLayer.objects.create(region=region, key=key, legacy_revision=old,
                fingerprint=products.numerical_fingerprint(current_items, old_bounds),
                manifest={'layer': descriptor, 'sources': current_items})
    usable, product_ids = {}, []
    for key, items in sorted(groups.items()):
        product = active.get(key)
        bounds = products.expanded_bounds(product.manifest['layer']['bounds'] if product else None, prepared)
        items = [item for item in products.inputs(region, bounds)['rasters']
                 if f'{max(1, round(item["resolution"]))}m' == key]
        fingerprint = products.numerical_fingerprint(items, bounds)
        if not (product and product.fingerprint == fingerprint and products.layer_ready(product, check_tiles=True)):
            with storage.staging() as layer_stage:
                descriptor = rasters.build_layer(items, bounds, layer_stage, key, progress)
                product = products.publish_layer(region, layer_stage, key, items, bounds, descriptor)
            if product is None:
                return None
        elif product.manifest['sources'] != items:
            # Attribution is presentation metadata. Update the catalog without
            # replacing immutable tile bytes or changing numerical identity.
            product.manifest = {**product.manifest, 'sources': items,
                                'layer': {**product.manifest['layer'], **rasters.source_credits(items)}}
            product.save(update_fields=['manifest'])
        product_ids.append(str(product.pk))
        if product.manifest['layer']['coverage'] > 0:
            usable[key] = items
    obsolete = TerrainLayer.objects.filter(region=region, active=True).exclude(key__in=groups)
    from django.utils import timezone
    obsolete.update(active=False, superseded_at=timezone.now())
    with storage.staging() as stage:
        payload = terrain_context.build(region, {**captured, 'prepared_bounds': prepared}, usable, progress)
        with gzip.open(stage / 'print-context.json.gz', 'wt') as stream:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False)
        return products.publish(region, stage, captured, {'layers': [], 'products': product_ids,
                                 'contours': payload['build'].get('contour_product')})
