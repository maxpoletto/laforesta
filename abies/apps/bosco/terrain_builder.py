"""Run automatic and imported DTMs through one regional publication."""
import gzip
from collections import defaultdict
from io import BytesIO

from django.conf import settings

from apps.base.models import TerrainDataset
from apps.bosco import hillshade, map_context, terrain_products as products, terrain_rasters as rasters
from apps.bosco import terrain_storage as storage
from apps.bosco.map_context_data import context_is_current, context_path, read_context


INGV_METADATA = {'provider': 'INGV TINITALY 1.1', 'license': 'CC BY 4.0',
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
    captured = products.inputs(region)
    if not captured['bounds']:
        return None
    ensure_ingv(region, captured['bounds'])
    captured = products.inputs(region)
    from apps.base.models import TerrainRefresh
    job = TerrainRefresh.objects.select_related('terrain_revision').filter(pk=region.pk).first()
    if (job and products.ready(job.terrain_revision, region.map_key)
            and job.terrain_revision.fingerprint == captured['fingerprint']
            and context_is_current(region, settings.MAP_CONTEXT_DIR)):
        return job.terrain_revision
    with storage.staging() as stage:
        groups = defaultdict(list)
        for item in captured['rasters']:
            nominal = max(1, round(item['resolution']))
            groups[f'{nominal}m'].append(item)
        layers = [rasters.build_layer(items, captured['bounds'], stage, key, progress)
                  for key, items in sorted(groups.items())]
        # Existing vector generation remains reusable while its publication
        # becomes part of the complete terrain revision.
        map_context.ensure_context(region, settings.MAP_CONTEXT_DIR)
        payload = read_context(context_path(settings.MAP_CONTEXT_DIR, region.map_key))
        with gzip.open(stage / 'print-context.json.gz', 'wt') as stream:
            import json
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False)
        return products.publish(region, stage, captured, {'layers': layers})
