"""Content-addressed sources and durable immutable terrain publications."""
import hashlib
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

from django.conf import settings
from django.db import transaction
from django.db.models import F

from apps.base.digests import mark_stale
from apps.base.file_io import fsync_directory
from apps.base.models import TerrainDataset, TerrainDatasetRevision, TerrainSource
from apps.base.runtime_snapshot import runtime_snapshot_lock


def source_path(checksum):
    if not re.fullmatch('[a-f0-9]{64}', checksum):
        raise ValueError('Invalid terrain checksum')
    return settings.TERRAIN_DIR / 'sources' / f'{checksum}.tif'


def dataset_path(revision):
    return settings.TERRAIN_DIR / 'datasets' / str(UUID(str(revision)))


def revision_path(map_key, revision):
    return settings.TERRAIN_DIR / 'regions' / str(UUID(str(map_key))) / 'revisions' / str(UUID(str(revision)))


def layer_path(map_key, product):
    return settings.TERRAIN_DIR / 'regions' / str(UUID(str(map_key))) / 'layers' / str(UUID(str(product)))


def contour_path(fingerprint):
    return context_product_path('contours', fingerprint)


def context_product_path(kind, fingerprint):
    if kind not in ('contours', 'vectors'):
        raise ValueError('Invalid context product')
    if not re.fullmatch('[a-f0-9]{64}', fingerprint):
        raise ValueError('Invalid context fingerprint')
    return settings.TERRAIN_DIR / kind / f'{fingerprint}.json.gz'


def sync_tree(path):
    for root, _, files in os.walk(path, topdown=False):
        for name in files:
            with (Path(root) / name).open('rb') as stream:
                os.fsync(stream.fileno())
        fsync_directory(root)


def sync_parents(path):
    """Persist newly created ancestor entries as well as the final rename."""
    while True:
        fsync_directory(path)
        if path == settings.TERRAIN_DIR.parent:
            break
        path = path.parent


@contextmanager
def staging():
    root = settings.TERRAIN_DIR / '.staging'
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as directory:
        yield Path(directory)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')))


def promote(stage, destination):
    sync_tree(stage)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage.rename(destination)
    sync_parents(destination.parent)


def store_source(stream):
    with runtime_snapshot_lock(settings.RUNTIME_SNAPSHOT_LOCK_PATH), staging() as stage:
        path = stage / 'source.tif'
        checksum = hashlib.sha256()
        size = 0
        with path.open('wb') as output:
            while chunk := stream.read(1024 * 1024):
                checksum.update(chunk)
                size += len(chunk)
                output.write(chunk)
        key = checksum.hexdigest()
        destination = source_path(key)
        sync_tree(stage)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            # Hard-link publication cannot overwrite a concurrent identical source.
            try:
                os.link(path, destination)
            except FileExistsError:
                pass
        if destination.stat().st_size != size:
            raise OSError('Corrupt terrain source object')
        sync_parents(destination.parent)
        return TerrainSource.objects.get_or_create(checksum=key, defaults={'size': size})[0]


def accept_dataset(name, rasters, metadata, user=None, *, dataset=None, metadata_files=(), revision_id=None, accepted=None):
    """Publish files first; acceptance and its history share one DB transaction."""
    for raster in rasters:
        source = TerrainSource.objects.get(pk=raster['source'])
        if source_path(source.pk).stat().st_size != source.size:
            raise OSError('Missing terrain source object')
    revision = revision_id or uuid4()
    with runtime_snapshot_lock(settings.RUNTIME_SNAPSHOT_LOCK_PATH), staging() as stage:
        write_json(stage / 'manifest.json', {'rasters': rasters, 'metadata': metadata})
        for item in metadata_files:
            path = stage / 'metadata' / item['checksum']
            path.parent.mkdir(exist_ok=True)
            with item['path'].open('rb') as source, path.open('wb') as output:
                import shutil
                shutil.copyfileobj(source, output)
        if dataset_path(revision).exists():
            if (dataset_path(revision) / 'manifest.json').read_bytes() != (stage / 'manifest.json').read_bytes():
                raise ValueError('Terrain acceptance changed')
        else:
            promote(stage, dataset_path(revision))
        with transaction.atomic():
            if dataset:
                TerrainDataset.objects.filter(pk=dataset.pk).update(version=F('version'))
                dataset.refresh_from_db()
                dataset.version += 1
            else:
                dataset = TerrainDataset(name=name)
                dataset.save_without_historical_record()
            revision_record = TerrainDatasetRevision.objects.create(pk=revision, dataset=dataset,
                                                                     rasters=rasters, metadata=metadata)
            dataset.name, dataset.current_revision = name, revision_record
            dataset._history_user = user
            dataset.save()
            if accepted:
                accepted(dataset)
            mark_stale('audit')
    return dataset
