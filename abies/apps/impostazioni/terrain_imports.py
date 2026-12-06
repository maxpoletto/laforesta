"""Small upload requests; numerical work belongs to the terrain worker."""
import os
from uuid import UUID

from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.db.models import F
from django.http import JsonResponse
from django.shortcuts import get_object_or_404
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_http_methods

from apps.base.auth import require_writer
from apps.base.models import TerrainDataset, TerrainImport
from apps.base.idempotency import begin_nonce_write, complete_nonce_write
from apps.base.responses import parse_json_body, validation_error
from apps.bosco import terrain_imports as uploads
from config import strings as S

METADATA_FIELDS = ('name', 'provider', 'acquired')


def status(upload):
    return {'id': str(upload.pk), 'state': upload.state, 'files': upload.files,
            'result': upload.result, 'options': upload.options}


def accepted_response(request, upload, code=200):
    payload = status(upload)
    complete_nonce_write(request, payload)
    return JsonResponse(payload, status=code)


@login_required
@require_writer
@never_cache
@require_http_methods(['GET', 'POST'])
def create(request):
    if request.method == 'GET':
        upload = TerrainImport.objects.filter(user=request.user).exclude(state='accepted').order_by('-modified_at').first()
        return JsonResponse(status(upload) if upload else {'id': None})
    body, error = parse_json_body(request)
    if error:
        return error
    try:
        key = UUID(body['id'])
        files = body['files']
        if not isinstance(files, list) or not 1 <= len(files) <= uploads.MAX_FILES:
            raise ValueError
        normalized = []
        for entry in files:
            file_id = str(UUID(entry['id']))
            name, size = entry['name'], entry['size']
            if (not isinstance(name, str) or not 1 <= len(name) <= 255 or type(size) is not int
                    or not 0 < size <= uploads.MAX_FILE_BYTES or not name.lower().endswith(('.tif', '.tiff', '.zip'))):
                raise ValueError
            normalized.append({'id': file_id, 'name': name, 'size': size, 'offset': 0})
        if (len({item['id'] for item in normalized}) != len(normalized)
                or sum(item['size'] for item in normalized) > uploads.MAX_UPLOAD_BYTES):
            raise ValueError
    except (ValueError, KeyError, TypeError, AttributeError):
        return validation_error([S.TERRAIN_UPLOAD_INVALID])
    begin_nonce_write(request)
    upload, created = TerrainImport.objects.get_or_create(pk=key, defaults={'user': request.user, 'files': normalized})
    if upload.user_id != request.user.pk or any(
            {k: v for k, v in actual.items() if k != 'offset'} != {k: v for k, v in expected.items() if k != 'offset'}
            for actual, expected in zip(upload.files, normalized)) or len(upload.files) != len(normalized):
        return validation_error([S.TERRAIN_UPLOAD_RETRY])
    uploads.directory(upload.pk).mkdir(parents=True, exist_ok=True)
    return accepted_response(request, upload, 201 if created else 200)


@login_required
@require_writer
@never_cache
@require_http_methods(['GET', 'POST'])
def details(request, import_id, action=None):
    upload = get_object_or_404(TerrainImport, pk=import_id, user=request.user)
    if request.method == 'GET':
        return JsonResponse(status(upload))
    body, error = parse_json_body(request)
    if error:
        return error
    begin_nonce_write(request)
    if action == 'accept':
        if upload.state == 'accepted':
            return accepted_response(request, upload)
        if upload.state != 'review' or upload.result.get('errors') or not upload.result.get('rasters'):
            return validation_error([S.TERRAIN_IMPORT_NOT_READY])
        metadata = {key: body.get(key, upload.options.get(key, '')) for key in (*METADATA_FIELDS, 'preference')}
        if any(not isinstance(value, str) or len(value) > 200 for value in metadata.values()) or not metadata['name'].strip():
            return validation_error([S.TERRAIN_UPLOAD_INVALID])
        if any(item['overlaps'] for item in upload.result['rasters']) and metadata['preference'] not in ('existing', 'new'):
            return validation_error([S.TERRAIN_OVERLAP_REQUIRED])
        with transaction.atomic():
            rows = TerrainImport.objects.filter(pk=upload.pk, state='review')
            if not rows.update(state='accept'):
                return validation_error([S.TERRAIN_IMPORT_NOT_READY])
            current = [str(pk) for pk in TerrainDataset.objects.filter(active=True).order_by('pk').values_list('current_revision_id', flat=True)]
            if current != upload.result['dataset_revisions']:
                transaction.set_rollback(True)
                return validation_error([S.TERRAIN_REVIEW_STALE])
            upload.state = 'accept'
            upload.options.update(metadata)
            upload.save(update_fields=['state', 'options', 'modified_at'])
        return accepted_response(request, upload, 202)
    if action != 'inspect':
        return validation_error([S.TERRAIN_IMPORT_NOT_READY])
    with transaction.atomic():
        rows = TerrainImport.objects.filter(pk=upload.pk)
        rows.update(state=F('state'))
        upload.refresh_from_db()
        if upload.state not in ('uploading', 'review', 'failed') or any(
                item['offset'] != item['size'] for item in upload.files):
            return validation_error([S.TERRAIN_IMPORT_NOT_READY])
        epsg = body.get('epsg', '')
        if epsg and (not isinstance(epsg, str) or not epsg.isdigit() or len(epsg) > 6):
            return validation_error([S.TERRAIN_CRS_MISSING])
        metadata = {key: body[key] for key in METADATA_FIELDS if key in body}
        if any(not isinstance(value, str) or len(value) > 200 for value in metadata.values()):
            return validation_error([S.TERRAIN_UPLOAD_INVALID])
        upload.options.update(metadata)
        upload.options.pop('crs', None)
        if epsg:
            upload.options['crs'] = f'EPSG:{epsg}'
        upload.state = 'inspect'
        upload.save(update_fields=['options', 'state', 'modified_at'])
    return accepted_response(request, upload, 202)


@login_required
@require_writer
@never_cache
@require_http_methods(['PUT'])
def chunk(request, import_id, file_id):
    upload = get_object_or_404(TerrainImport, pk=import_id, user=request.user)
    try:
        offset = int(request.GET['offset'])
        if offset < 0:
            raise ValueError
        raw = request.read(uploads.CHUNK_BYTES + 1)
        if not 0 < len(raw) <= uploads.CHUNK_BYTES:
            raise ValueError
        with transaction.atomic():
            rows = TerrainImport.objects.filter(pk=upload.pk)
            rows.update(state=F('state'))
            upload.refresh_from_db()
            entry = next(item for item in upload.files if item['id'] == str(file_id))
            if upload.state != 'uploading' or offset > entry['offset'] or offset + len(raw) > entry['size']:
                raise ValueError
            path = uploads.directory(upload.pk) / str(file_id)
            with path.open('r+b' if path.exists() else 'w+b') as stream:
                stream.seek(0, 2)
                if stream.tell() < offset:
                    raise ValueError
                stream.seek(offset)
                if offset < entry['offset']:
                    if offset + len(raw) > entry['offset'] or stream.read(len(raw)) != raw:
                        raise ValueError
                else:
                    stream.write(raw)
                    stream.truncate()
                    stream.flush()
                    os.fsync(stream.fileno())
                    entry['offset'] = offset + len(raw)
            upload.save(update_fields=['files', 'modified_at'])
        return JsonResponse({'offset': entry['offset']})
    except (KeyError, ValueError, StopIteration):
        return validation_error([S.TERRAIN_UPLOAD_RETRY])
