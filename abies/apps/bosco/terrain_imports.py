"""Private upload inspection and acceptance, owned by the terrain worker."""
import hashlib
import json
import logging
import shutil
import stat
from pathlib import PurePosixPath
from uuid import UUID, uuid5
from zipfile import BadZipFile, ZipFile

import rasterio
from django.conf import settings
from django.db import transaction
from django.db.models import F
from shapely.geometry import box

from apps.base.models import TerrainDataset, TerrainImport, TerrainSource
from apps.bosco import terrain_rasters as rasters
from apps.bosco.terrain_extent import area_catalog
from config import strings as S

logger = logging.getLogger(__name__)
MAX_FILES = 100
MAX_FILE_BYTES = 2 * 1024 ** 3
MAX_UPLOAD_BYTES = 6 * 1024 ** 3
MAX_EXTRACT_BYTES = 8 * 1024 ** 3
CHUNK_BYTES = 4 * 1024 ** 2
METADATA_EXTENSIONS = {'.xml', '.csv', '.shp', '.shx', '.dbf', '.prj', '.cst', '.cpg', '.txt', '.pdf'}


class ReviewChanged(Exception):
    """Accepted inputs changed while this reviewed import was queued."""


def directory(key):
    return settings.TERRAIN_DIR / '.uploads' / str(UUID(str(key)))


def inspect_upload(upload):
    root = directory(upload.pk)
    extracted = root / 'inspection'
    if extracted.exists():
        shutil.rmtree(extracted)
    extracted.mkdir()
    files, metadata = [], []
    expanded = 0
    for entry in upload.files:
        path = root / entry['id']
        if path.stat().st_size != entry['size']:
            raise ValueError('Incomplete terrain upload')
        if entry['name'].lower().endswith('.zip'):
            with ZipFile(path) as archive:
                members = archive.infolist()
                if len(members) > 2000:
                    raise ValueError('Too many ZIP entries')
                validated = []
                for member in members:
                    name = PurePosixPath(member.filename)
                    if (name.is_absolute() or '..' in name.parts or '\\' in member.filename
                            or ':' in member.filename or stat.S_ISLNK(member.external_attr >> 16)
                            or member.flag_bits & 1):
                        raise ValueError('Invalid ZIP entry')
                    if member.is_dir():
                        continue
                    expanded += member.file_size
                    if expanded > MAX_EXTRACT_BYTES or member.file_size > MAX_FILE_BYTES:
                        raise ValueError('ZIP expanded size exceeded')
                    suffix = name.suffix.lower()
                    is_raster = suffix in {'.tif', '.tiff'}
                    if not is_raster and suffix not in METADATA_EXTENSIONS:
                        raise ValueError('Unsupported archive entry')
                    if suffix in METADATA_EXTENSIONS and member.file_size > 5 * 1024 ** 2:
                        raise ValueError('Oversized metadata')
                    validated.append((member, str(name), is_raster))
                if not any(is_raster for _, _, is_raster in validated):
                    raise ValueError('No DTM rasters')
                for member, name, is_raster in validated:
                    target = extracted / str(len(files) + len(metadata))
                    with archive.open(member) as source, target.open('wb') as output:
                        shutil.copyfileobj(source, output, length=1024 ** 2)
                    (files if is_raster else metadata).append((name, target))
        else:
            files.append((entry['name'], path))
    if not files or len(files) > 1000:
        raise ValueError('No DTM rasters')
    datasets = list(TerrainDataset.objects.filter(active=True).select_related('current_revision').order_by('pk'))
    result = {'rasters': [], 'errors': [], 'metadata_files': [],
              'dataset_revisions': [str(d.current_revision_id) for d in datasets]}
    for filename, path in metadata:
        with path.open('rb') as stream:
            checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
        result['metadata_files'].append({'filename': filename, 'path': str(path.relative_to(root)), 'checksum': checksum})
    extents = area_catalog()
    for filename, path in files:
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_PAM_ENABLED=False):
                descriptor = rasters.describe(path, upload.options.get('crs'))
            with path.open('rb') as stream:
                checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
            footprint = box(*descriptor['bounds'])
            overlaps = []
            for dataset in datasets:
                if dataset.current_revision and any(
                        max(1, round(other['resolution'])) == max(1, round(descriptor['resolution']))
                        and footprint.intersection(box(*other['bounds'])).area > 0
                        and other['source'] != checksum for other in dataset.current_revision.rasters):
                    overlaps.append(dataset.name)
            result['rasters'].append({**descriptor, 'filename': filename, 'source': checksum,
                                      'path': str(path.relative_to(root)),
                                      'duplicate': TerrainSource.objects.filter(pk=checksum).exists(),
                                      'overlaps': overlaps,
                                      'regions': [area['name'] for area in extents if area['bounds']
                                                  and footprint.intersects(box(*area['bounds']))]})
        except (ValueError, OSError, rasterio.errors.RasterioError) as exc:
            logger.info('Terrain inspection failed for %s: %s', filename, exc)
            message = S.TERRAIN_CRS_MISSING if 'CRS is missing' in str(exc) else S.TERRAIN_RASTER_INVALID
            result['errors'].append({'filename': filename, 'message': message})
    return result


def accept_upload(upload):
    from apps.bosco import terrain_storage as storage
    from apps.bosco.terrain_queue import enqueue

    root = directory(upload.pk)
    descriptors = []
    for entry in upload.result['rasters']:
        with (root / entry['path']).open('rb') as stream:
            source = storage.store_source(stream)
        if source.pk != entry['source']:
            raise ValueError('Staged terrain changed after review')
        descriptors.append({key: value for key, value in entry.items()
                            if key not in ('path', 'regions', 'duplicate', 'overlaps')})
    priorities = [0]
    for dataset in TerrainDataset.objects.filter(active=True).select_related('current_revision'):
        if dataset.current_revision:
            priorities.append(dataset.current_revision.metadata.get('priority', 0))
    metadata = {key: upload.options.get(key, '') for key in ('provider', 'acquired')}
    metadata['priority'] = min(priorities) - 1 if upload.options.get('preference') == 'existing' else max(priorities) + 1
    metadata['files'] = [{k: v for k, v in item.items() if k != 'path'} for item in upload.result['metadata_files']]
    files = [{**item, 'path': root / item['path']} for item in upload.result['metadata_files']]
    revision = uuid5(upload.pk, json.dumps([upload.options, metadata], sort_keys=True))

    def accepted(dataset):
        current = [str(pk) for pk in TerrainDataset.objects.filter(active=True).exclude(pk=dataset.pk)
                   .order_by('pk').values_list('current_revision_id', flat=True)]
        if current != upload.result['dataset_revisions']:
            raise ReviewChanged
        upload.state = 'accepted'
        upload.result['dataset'] = dataset.pk
        upload.save(update_fields=['state', 'result', 'modified_at'])
        for area in area_catalog():
            if area['bounds'] and any(box(*area['bounds']).intersects(box(*item['bounds'])) for item in descriptors):
                enqueue(area['id'], requested_by=upload.user, terrain_only=True)

    storage.accept_dataset(upload.options['name'], descriptors, metadata, upload.user,
                           metadata_files=files, revision_id=revision, accepted=accepted)
    try:
        shutil.rmtree(root)
    except OSError:
        logger.warning('Could not remove accepted terrain upload %s', upload.pk)


def process_pending():
    with transaction.atomic():
        rows = TerrainImport.objects.filter(state__in=['inspect', 'accept'])
        rows.update(state=F('state'))
        upload = rows.order_by('created_at').first()
        if upload:
            operation = upload.state
            upload.state = 'inspecting' if operation == 'inspect' else 'accepting'
            upload.save(update_fields=['state', 'modified_at'])
    if not upload:
        return False
    try:
        if operation == 'inspect':
            upload.result = inspect_upload(upload)
            upload.state = 'review'
        else:
            accept_upload(upload)
    except ReviewChanged:
        upload.result = {'failure': S.TERRAIN_REVIEW_STALE, 'errors': [
            {'filename': upload.files[0]['name'], 'message': S.TERRAIN_REVIEW_STALE},
        ]}
        upload.state = 'review'
    except (OSError, ValueError, RuntimeError, BadZipFile) as exc:
        logger.warning('Terrain archive inspection failed for %s: %s', upload.pk, exc)
        upload.result, upload.state = {'failure': S.TERRAIN_IMPORT_FAILED}, 'failed'
    upload.save(update_fields=['result', 'state', 'modified_at'])
    return True
