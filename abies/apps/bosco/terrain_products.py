"""Atomic compresa publications, independent of satellite acquisition state."""
import gzip
import hashlib
import json
import os
import re
import zlib
from datetime import timedelta
from shutil import rmtree
from uuid import uuid4

from django.conf import settings
from django.db import transaction
from django.db.models import F
from django.utils import timezone
from shapely.geometry import box

from apps.base.models import Region, TerrainDataset, TerrainLayer, TerrainRefresh, TerrainRevision
from apps.base.http import file_content_etag
from apps.bosco import terrain_storage as storage
from config.constants import (
    TERRAIN_PIPELINE_VERSION, TERRAIN_CONTOUR_INTERVAL_M, TERRAIN_CONTOUR_VERSION, TERRAIN_VECTOR_VERSION,
)

RETENTION = timedelta(minutes=10)


def inputs(region, bounds=None):
    from apps.bosco.terrain_extent import area_catalog
    from apps.bosco.terrain_queue import map_signatures

    if bounds is None:
        bounds = next(row['bounds'] for row in area_catalog() if row['id'] == region.pk)
    rasters, revisions = [], []
    if bounds:
        extent = box(*bounds)
        for dataset in TerrainDataset.objects.filter(active=True).select_related('current_revision').order_by('pk'):
            revision = dataset.current_revision
            if not revision:
                continue
            matching = [r for r in revision.rasters if extent.intersects(box(*r['bounds']))]
            if matching:
                revisions.append(str(revision.pk))
                rasters.extend({**r, 'dataset': dataset.pk, 'metadata': revision.metadata} for r in matching)
    description = {'geometry': map_signatures(region.pk).get(region.pk), 'bounds': bounds,
                   'datasets': revisions, 'pipeline': TERRAIN_PIPELINE_VERSION,
                   'contour_settings': {'interval': TERRAIN_CONTOUR_INTERVAL_M, 'version': TERRAIN_CONTOUR_VERSION},
                   'vector_version': TERRAIN_VECTOR_VERSION,
                   'region': list(Region.objects.values_list('pk', 'name', 'version').get(pk=region.pk))}
    signature = hashlib.sha256(json.dumps(description, sort_keys=True).encode()).hexdigest()
    return {**description, 'fingerprint': signature, 'rasters': rasters}


def ready(revision, map_key, *, check_tiles=False):
    if not revision:
        return False
    root = storage.revision_path(map_key, revision.pk)
    try:
        present = ((root / 'manifest.json').is_file() and (root / 'print-context.json.gz').is_file()
                   and all((root / f'thumbnail-{layer["key"]}.png').is_file()
                           for layer in revision.manifest.get('layers', [])))
        expected = revision.manifest.get('context_sha256')
        present = present and (not expected or file_content_etag(root / 'print-context.json.gz') == f'"{expected}"')
        for kind in ('contours', 'vectors'):
            if revision.manifest.get(kind):
                present = present and context_ready(kind, revision.manifest[kind], revision.manifest.get(kind + '_sha256'))
        if present and check_tiles:
            validate(root, revision.manifest)
            for product_id in revision.manifest.get('products', []):
                product = TerrainLayer.objects.filter(pk=product_id).first()
                if product is None or not layer_ready(product, check_tiles=True):
                    return False
        return present
    except (OSError, ValueError, EOFError, zlib.error):
        return False


def validate(stage, manifest):
    with gzip.open(stage / 'print-context.json.gz', 'rt') as stream:
        context = json.load(stream)
    if context.get('type') != 'FeatureCollection' or not isinstance(context.get('features'), list):
        raise ValueError('Invalid terrain print context')
    validate_layers(stage, manifest.get('layers', []))


def validate_layers(stage, layers):
    from apps.bosco.terrain_rasters import tile_range

    keys = set()
    for layer in layers:
        if layer.get('coverage') == 0:
            continue
        key = layer['key']
        if not re.fullmatch('[a-z0-9-]+', key) or key in keys or not 0 <= layer['nativeZoom'] <= 20:
            raise ValueError('Invalid terrain layer')
        keys.add(key)
        if not (stage / f'thumbnail-{key}.png').is_file() or not (stage / 'hillshade' / key).is_dir():
            raise ValueError('Incomplete terrain layer')
        for zoom in range(layer['nativeZoom'] + 1):
            xs, ys = tile_range(layer['bounds'], zoom)
            for x in xs:
                path = stage / 'hillshade' / key / str(zoom) / str(x)
                try:
                    with os.scandir(path) as entries:
                        actual = {entry.name for entry in entries if entry.is_file(follow_symlinks=False)}
                except FileNotFoundError as exc:
                    raise ValueError('Incomplete terrain tile pyramid') from exc
                if actual != {f'{y}.png' for y in ys}:
                    raise ValueError('Incomplete terrain tile pyramid')
    if any(path.is_symlink() for path in stage.rglob('*')):
        raise ValueError('Terrain publication contains symlinks')


def publish(region, stage, captured, manifest):
    revision = uuid4()
    with (stage / 'print-context.json.gz').open('rb') as stream:
        context_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    manifest = {**manifest, 'revision': str(revision), 'region': str(region.map_key),
                'fingerprint': captured['fingerprint'], 'bounds': captured['bounds'], 'schema': 1,
                'sources': captured['rasters'], 'context_sha256': context_hash}
    for kind in ('contours', 'vectors'):
        if manifest.get(kind):
            manifest[kind + '_sha256'] = file_content_etag(storage.context_product_path(kind, manifest[kind])).strip('"')
    validate(stage, manifest)
    storage.write_json(stage / 'manifest.json', manifest)
    storage.promote(stage, storage.revision_path(region.map_key, revision))
    with transaction.atomic():
        jobs = _locked_job(region)
        if jobs is None:
            return None
        if inputs(region)['fingerprint'] != captured['fingerprint']:
            jobs.update(state=TerrainRefresh.State.QUEUED)
            return None
        previous = jobs.get().terrain_revision_id
        row = TerrainRevision.objects.create(pk=revision, region=region,
                                              fingerprint=captured['fingerprint'], manifest=manifest)
        if previous:
            TerrainRevision.objects.filter(pk=previous).update(superseded_at=timezone.now())
        jobs.update(terrain_revision=row)
        return row


def contains(outer, inner):
    return bool(outer and inner and outer[0] <= inner[0] and outer[1] <= inner[1]
                and outer[2] >= inner[2] and outer[3] >= inner[3])


def context_ready(kind, key, expected=None):
    try:
        path = storage.context_product_path(kind, key)
        if expected:
            return file_content_etag(path) == f'"{expected}"'
        with gzip.open(path, 'rt') as stream:
            data = json.load(stream)
        return data.get('type') == 'FeatureCollection' and isinstance(data.get('features'), list)
    except (OSError, ValueError, EOFError, zlib.error):
        return False


def expanded_bounds(previous, requested):
    if not previous:
        return requested
    return [min(previous[0], requested[0]), min(previous[1], requested[1]),
            max(previous[2], requested[2]), max(previous[3], requested[3])]


def numerical_fingerprint(items, bounds):
    from apps.bosco.terrain_rasters import cache_key, numerical_sources
    return cache_key([numerical_sources(items), bounds, TERRAIN_PIPELINE_VERSION])


def layers_current(region):
    """Check sources over retained coverage, including parts outside a shrunken map."""
    rows = list(TerrainLayer.objects.filter(region=region, active=True))
    if not rows:
        return True  # Complete older publications use their print input contract.
    requested = inputs(region)['bounds']
    if not requested:
        return True
    extent = requested
    for row in rows:
        extent = expanded_bounds(row.manifest['layer']['bounds'], extent)
    expected = {f'{max(1, round(item["resolution"]))}m' for item in inputs(region, extent)['rasters']}
    if expected != {row.key for row in rows}:
        return False
    for row in rows:
        bounds = row.manifest['layer']['bounds']
        items = [item for item in inputs(region, bounds)['rasters'] if f'{max(1, round(item["resolution"]))}m' == row.key]
        if not contains(bounds, requested) or numerical_fingerprint(items, bounds) != row.fingerprint:
            return False
    return True


def layer_root(product):
    return storage.layer_path(product.region.map_key, product.pk)


def layer_ready(product, *, check_tiles=False):
    try:
        root = layer_root(product)
        if not (root / 'manifest.json').is_file():
            return False
        descriptor = product.manifest['layer']
        if check_tiles:
            validate_layers(root, [descriptor])
        return descriptor.get('coverage') == 0 or (root / f'thumbnail-{product.key}.png').is_file()
    except (OSError, ValueError, KeyError):
        return False


def publish_layer(region, stage, key, items, bounds, descriptor):
    """Only numerical changes or insufficient coverage can invalidate this work."""
    product_id = uuid4()
    fingerprint = numerical_fingerprint(items, bounds)
    manifest = {'layer': descriptor, 'sources': items, 'fingerprint': fingerprint}
    validate_layers(stage, [descriptor])
    storage.write_json(stage / 'manifest.json', manifest)
    storage.promote(stage, storage.layer_path(region.map_key, product_id))
    with transaction.atomic():
        jobs = _locked_job(region)
        if jobs is None:
            return None
        current = inputs(region)
        latest = [item for item in inputs(region, bounds)['rasters'] if f'{max(1, round(item["resolution"]))}m' == key]
        if not contains(bounds, current['bounds']) or numerical_fingerprint(latest, bounds) != fingerprint:
            jobs.update(state=TerrainRefresh.State.QUEUED)
            return None
        TerrainLayer.objects.filter(region=region, key=key, active=True).update(active=False, superseded_at=timezone.now())
        return TerrainLayer.objects.create(pk=product_id, region=region, key=key,
                                            fingerprint=fingerprint, manifest=manifest)


def _locked_job(region):
    # Obtain SQLite's writer before even a get_or_create SELECT. Upgrading a
    # read snapshot after a concurrent commit would fail immediately in WAL.
    if not Region.objects.filter(pk=region.pk).update(name=F('name')):
        return None
    TerrainRefresh.objects.get_or_create(region=region)
    return TerrainRefresh.objects.filter(pk=region.pk)


def prune(now):
    cutoff = now - RETENTION
    for revision in TerrainRevision.objects.filter(superseded_at__lte=cutoff,
                                                   terrainrefresh__isnull=True).select_related('region'):
        path = storage.revision_path(revision.region.map_key, revision.pk)
        if path.is_dir():
            rmtree(path)
        revision.delete()
    referenced = {pk for manifest in TerrainRevision.objects.values_list('manifest', flat=True)
                  for pk in manifest.get('products', [])}
    for product in TerrainLayer.objects.filter(active=False, superseded_at__lte=cutoff).select_related('region'):
        if str(product.pk) in referenced:
            continue
        path = layer_root(product)
        if path.is_dir():
            rmtree(path)
        product.delete()
    known = {str(pk) for pk in TerrainRevision.objects.values_list('pk', flat=True)}
    for path in settings.TERRAIN_DIR.glob('regions/*/revisions/*'):
        if path.is_dir() and not path.is_symlink() and path.name not in known and path.stat().st_mtime < cutoff.timestamp():
            rmtree(path)
    known_layers = {str(pk) for pk in TerrainLayer.objects.values_list('pk', flat=True)}
    for path in settings.TERRAIN_DIR.glob('regions/*/layers/*'):
        if path.is_dir() and not path.is_symlink() and path.name not in known_layers and path.stat().st_mtime < cutoff.timestamp():
            rmtree(path)
    for kind in ('contours', 'vectors'):
        referenced = {manifest.get(kind) for manifest in TerrainRevision.objects.values_list('manifest', flat=True)}
        for path in settings.TERRAIN_DIR.glob(f'{kind}/*.json.gz'):
            if path.name.removesuffix('.json.gz') not in referenced and path.stat().st_mtime < cutoff.timestamp():
                path.unlink()


def recover():
    """Called under the worker's exclusive process lock, never while building."""
    root = settings.TERRAIN_DIR / '.staging'
    cutoff = (timezone.now() - RETENTION).timestamp()
    if root.is_dir():
        for path in root.iterdir():
            if path.is_dir() and not path.is_symlink() and path.stat().st_mtime < cutoff:
                rmtree(path)
