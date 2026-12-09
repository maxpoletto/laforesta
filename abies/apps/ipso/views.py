"""Serve the Ipso offline PWA from the Abies origin."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import shutil
import time
import tempfile
import zipfile
from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass
from datetime import date as date_type, timezone
from decimal import Decimal, InvalidOperation
from ipaddress import ip_address, ip_network
from pathlib import Path

from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.contrib.staticfiles import finders
from django.core.exceptions import RequestDataTooBig
from django.core.files import File
from django.db import IntegrityError, transaction
from django.db.models import Count, Max, Q
from django.http import FileResponse, Http404, HttpRequest, HttpResponse, JsonResponse
from django.utils import timezone as django_timezone
from django.utils.dateparse import parse_datetime
from django.utils.cache import get_conditional_response, patch_vary_headers
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.gzip import gzip_page
from django.views.decorators.http import require_GET, require_POST, require_http_methods

from apps.base.auth import require_admin, require_writer
from apps.base.validation import read_json_body
from apps.base.idempotency import (
    after_nonce_rollback, begin_nonce_write, on_nonce_rollback,
)
from apps.base.http import (
    CACHE_NO_CACHE, CACHE_NO_STORE, apply_cache_control,
    conditional_file_response, file_content_etag,
)
from apps.base.digests import mark_stale
from apps.base.map_data import map_response, road_geojson
from apps.base.models import (
    HYPSO_FUNC_LN, HarvestPlanItem, HarvestPlanItemState, HypsoParam,
    HypsoParamSet, MapDrawing, Observation, ObservationCategory,
    ObservationCategoryAssignment, ObservationPhoto, Parcel, Region, SampleArea,
    Species, Survey, TreeMark, TreeSample,
    natural_sort_key, parcel_sort_key,
)
from apps.base.numparse import coord_float, int_or_none, to_decimal
from apps.base.observation_images import (
    PhotoError, UploadBudget, check_photo_count, inspect_photo, prepare_photo, read_photo,
)
from apps.base.observation_storage import (
    atomic_write_observation_photo, normalize_observation_photo_content_type,
    observation_photo_absolute_path, observation_photo_relative_path,
    sniff_observation_photo_content_type,
)
from apps.base.preserved_trees import latest_preserved_tree_samples
from apps.base.responses import (
    row_delete, success_response, validation_error, warning_response,
)
from apps.base.tree_import_warnings import tree_import_warnings
from apps.campionamenti import csv_trees
from apps.ipso import staging as ipso_staging, upload_pages
from apps.ipso.staging import lock_prepared_upload as _lock_prepared_upload
from apps.ipso.staging import claim_upload_import as _claim_upload_import
from apps.ipso.staging import read_staged_payload as _read_staged_payload
from apps.ipso.import_validation import RowErrors, record_id
from apps.ipso.import_review import (
    EXPORT_SALT, TreeImportReview, read_review_token, recovery_csv,
)
from apps.ipso.importers import (
    _int_ids, free_survey_import_rows, record_measurements, sample_import_rows,
)
from apps.ipso.models import IpsoUpload, IpsoUploadMode, IpsoUploadPage, IpsoUploadState, IpsoUploadTargetType
from apps.piano_di_taglio.mark_import import (
    MarkImportRow, import_mark_rows, ipso_mark_fingerprint, normalize_mark_group,
    mark_number_duplicate_errors, mark_parcel_matches_item,
)
from config import strings as S
from config.constants import (
    DIAMETER_CLASS_CENTERED, FIELD_DIAMETER_CLASS_MODE, FIELD_VOLUME_COEFFICIENTS,
    FIELD_VOLUME_M3, FIELD_GROUP, IPSO_REF_SPECIES_NAMES,
    COLUMNS, DETAIL, DIGEST_OBSERVATIONS, DUPLICATE, ERROR, FIELD_ACC_M,
    FIELD_CHECKSUM, FIELD_COPPICE, FIELD_DAMAGED, FIELD_CLIENT_PHOTO_ID,
    FIELD_CLIENT_RECORD_ID, FIELD_ERROR_SUMMARY,
    FIELD_ID, FIELD_NAME,
    FIELD_CATEGORY_IDS, FIELD_CATEGORIES, FIELD_CONTENT_TYPE,
    FIELD_MAX_BYTES,
    FIELD_COMPLETED_AT, FIELD_CREATED_AT, FIELD_CSV_TEXT, FIELD_DATE, FIELD_ERRORS,
    FIELD_DETAIL_URL,
    FIELD_D_CM, FIELD_ESTIMATED_BIRTH_YEAR, FIELD_HARVEST_PLAN_ITEM_ID,
    FIELD_H_M, FIELD_H_MEASURED, FIELD_HYPSO_PARAM_SET_ID, FIELD_KIND,
    FIELD_LABEL, FIELD_LAT,
    FIELD_LON, FIELD_L10_MM, FIELD_MODE, FIELD_MODE_LABEL, FIELD_NOTE,
    FIELD_NUMBER, FIELD_OPERATOR, FIELD_ORIGINAL_FILENAME, FIELD_PARCEL_ID,
    FIELD_PARCEL, FIELD_PHOTO_COUNT, FIELD_PHOTOS, FIELD_PRESERVED,
    FIELD_PRESSLER_COEFF, FIELD_RECEIVED_AT, FIELD_RECORD_DATE,
    FIELD_REASON, FIELD_REFERENCE_VERSION, FIELD_REFERENCE_VERSION_LABEL,
    FIELD_REGION_ID, FIELD_REGIONS, FIELD_SEQ,
    FIELD_SAMPLE_AREA_ID, FIELD_SAMPLE_GRID_ID, FIELD_SCHEMA_VERSION,
    FIELD_SESSION_ID, FIELD_SHOOT, FIELD_SORT_ORDER, FIELD_SPECIES,
    FIELD_SELECTABLE, FIELD_SPECIES_ID, FIELD_STANDARD,
    FIELD_SIZE_BYTES, FIELD_TARGET_ID, FIELD_TARGET_LABEL, FIELD_TARGET_TYPE,
    FIELD_TEXT, FIELD_TREE_ID, FIELD_TREE_PRESERVED_ID, FIELD_IMPORTED_AT,
    FIELD_STATE, FIELD_STATE_LABEL, FIELD_TAKEN_AT, FIELD_TREE_COUNT,
    FIELD_MAPPED_TREE_COUNT, FIELD_TREES, FIELD_WIDTH_PX, FIELD_YEAR,
    FIELD_HEIGHT_PX,
    FIELD_SURVEY_ID, FIELD_WARNINGS_CONFIRMED,
    FIELD_WORK_PACKAGE_ID, FIELD_WORK_PACKAGE_LABEL, FILE_ERROR, IMPORTED,
    IPSO_ERROR_AUTH, IPSO_ERROR_CONFLICT, IPSO_ERROR_INVALID_PAYLOAD,
    IPSO_ERROR_RATE_LIMITED, IPSO_ERROR_TOO_LARGE, IPSO_MODE_FREE_SURVEY,
    IPSO_MODE_MARTELLATE, IPSO_MODE_OBSERVATIONS, IPSO_MODE_POINTS, IPSO_MODE_SAMPLES,
    IPSO_REF_GENERATED_AT,
    IPSO_REF_HISTORY, IPSO_REF_HARVEST_PLAN, IPSO_REF_HYPSOMETRY, IPSO_REF_HYPSOMETRY_IDS, IPSO_REF_OBSERVATION_CATEGORIES,
    IPSO_REF_PAI, IPSO_REF_OPERATOR_MAX_NUMBERS,
    IPSO_REF_PARCELS, IPSO_REF_UPLOAD,
    IPSO_REF_PRESERVED_TREES, IPSO_REF_SAMPLE_AREA_MAX_NUMBERS,
    DATA_ID_IPSO_UPLOADS, IPSO_UPLOAD_MAX_BYTES_DEFAULT,
    IPSO_REF_SAMPLE_AREAS, IPSO_REF_SAMPLING, IPSO_REF_SPECIES,
    IPSO_REF_SURVEYS, IPSO_REF_WORK_PACKAGES,
    IPSO_REFERENCE_JSON, IPSO_REFERENCE_LEGACY_CONVERTED,
    IPSO_REFERENCE_VERSION_KEYS,
    IPSO_HISTORY_MARK, IPSO_HISTORY_SURVEY,
    IPSO_TARGET_HARVEST_PLAN_ITEM, IPSO_TARGET_OBSERVATIONS,
    IPSO_TARGET_SURVEY, IPSO_TERRENI_GEOJSON,
    IPSO_WORK_PACKAGE_HARVEST_PREFIX,
    IPSO_WORK_PACKAGE_SAMPLING_SURVEY, IPSO_WORK_PACKAGE_SAMPLING_SURVEY_PREFIX,
    IPSO_UPLOAD_CONFIG_JS, IPSO_UPLOAD_FILE_CSV, IPSO_UPLOAD_FILE_JSON,
    IPSO_UPLOAD_FILE_PHOTOS_DIR,
    IPSO_UPLOAD_FILE_SHA256, IPSO_UPLOAD_MODES,
    IPSO_UPLOAD_MULTIPART_PAYLOAD_FIELD,
    IPSO_UPLOAD_MULTIPART_PHOTO_PREFIX, MESSAGE,
    OK,
    PENDING_COUNT, PRESSLER_DEFAULT, RECORD_COUNT, RECORDS, ROW_ID, ROWS,
    SESSION, SKIPPED_DUPLICATES, STORED_AS, SUGGESTED_TARGET_ID, TARGETS,
    TREE_H_QUANTUM, UPLOAD, is_truthy,
)

SCHEMA_VERSION = 1
UPLOAD_SCHEMA_VERSION = 1
ALLOWED_UPLOAD_MODES = set(IPSO_UPLOAD_MODES)

ASSET_CONTENT_TYPES = {
    '.css': 'text/css; charset=utf-8',
    '.gif': 'image/gif',
    '.html': 'text/html; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8',
    '.png': 'image/png',
    '.webmanifest': 'application/manifest+json',
    '.webp': 'image/webp',
}


@dataclass(frozen=True)
class ObservationImportRow:
    date: date_type
    text: str
    lat: float
    lon: float
    region: Region
    acc_m: int | None
    operator: str
    categories: list[ObservationCategory]
    client_record_id: str
    fingerprint: str
    photos: list[tuple[dict, Path]]


ASSET_FILES = {
    'app.js',
    'dendrometry.js',
    'groups.js',
    'mark-editor.js',
    'constants.js',
    'csv.js',
    'download.js',
    'format.js',
    'geo.js',
    'point-recorder.js',
    'gps.js',
    'index.html',
    'ipso.js',
    'manifest.webmanifest',
    'map.js',
    'map-layers.js',
    'modes.js',
    'numpad.js',
    'palette.js',
    'parcel-locator.js',
    'photo.js',
    'session.js',
    'store.js',
    'strings_it.js',
    'style.css',
    'sw.js',
    'upload-flow.js',
    'upload.js',
    'img/brand-logo.gif',
    'img/icon-192.png',
    'img/icon-512.png',
    'img/icon-512-maskable.png',
    'img/map.webp',
    'img/palette.png',
    'img/layers.webp',
}

SHARED_SHELL_FILES = (
    'base/img/icons/pencil.webp',
    'base/img/icons/trash.webp',
    'vendor/chartjs/chart.umd.js',
    'base/css/dendrometry.css',
    'base/js/constants.js',
    'base/js/dendrometry.js',
    'base/js/charts.js',
    'base/js/digests.js',
    'base/js/volume.js',
    'vendor/leaflet/leaflet.css',
    'base/css/map-basemaps.css',
    'vendor/leaflet/leaflet.js',
    'base/js/map-common.js',
    'base/js/map-palette.js',
    'base/js/map-tools.js',
    'base/js/palette-core.js',
    'base/js/geo.js',
    'base/js/geodesy.js',
    'vendor/geographiclib/geographiclib-geodesic.min.js',
    'base/js/strings.js',
    'base/js/strings_it.js',
    'base/js/format.js',
    'base/img/basemap-osm.png',
    'base/img/basemap-topo.png',
    'base/img/basemap-sat.png',
    'base/img/icons/pin.webp',
    'impostazioni/img/hide.webp',
    'impostazioni/img/show.webp',
)

_DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')
_SESSION_ID_RE = re.compile(
    r'^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-'
    r'[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$'
)
_BEARER_PREFIX = 'Bearer '
_UPLOAD_ATTEMPTS = defaultdict(deque)


class UploadValidationError(ValueError):
    pass


@require_GET
def index(request: HttpRequest) -> HttpResponse:
    return _asset_response(request, 'index.html')


@require_GET
def asset(request: HttpRequest, asset_path: str) -> HttpResponse:
    if asset_path in {IPSO_REFERENCE_JSON, IPSO_TERRENI_GEOJSON, IPSO_UPLOAD_CONFIG_JS}:
        raise Http404
    if asset_path == 'version.js':
        return _version_response(request)
    return _asset_response(request, asset_path)


def _asset_response(request: HttpRequest, asset_path: str) -> HttpResponse:
    if asset_path not in ASSET_FILES:
        raise Http404
    path = _static_path(asset_path)
    content_type = ASSET_CONTENT_TYPES.get(Path(asset_path).suffix)
    if content_type is None:
        raise Http404
    return conditional_file_response(
        request, path, content_type=content_type, cache_control=CACHE_NO_CACHE, use_etag=True,
    )


def _static_path(asset_path: str) -> Path:
    found = finders.find(f'ipso/pwa/{asset_path}')
    if not found:
        raise Http404
    return Path(found)


def _shared_shell_path(name: str) -> str | Path | None:
    # Hosted static files come from collectstatic, with minified JS in production.
    if not settings.DEBUG and settings.STATIC_ROOT:
        collected = Path(settings.STATIC_ROOT) / name
        if collected.is_file():
            return collected
    return finders.find(name)


def _version_response(request: HttpRequest) -> HttpResponse:
    paths = {f'./{name}': finders.find(f'ipso/pwa/{name}') for name in sorted(ASSET_FILES)}
    paths.update((f'/static/{name}', _shared_shell_path(name)) for name in SHARED_SHELL_FILES)
    shell = ['./', './version.js', *(url for url in paths if url != './sw.js')]
    metadata = (f'const APP_VERSION = {json.dumps(settings.ABIES_VERSION)};\n'
                f'const IPSO_SHELL = {json.dumps(shell)};\n')
    build = hashlib.sha256(metadata.encode())
    # Include the worker itself. The shared HTTP ETag cache keeps revalidation
    # cheap and detects changed assets even across same-second local edits.
    for path in paths.values():
        try:
            etag = file_content_etag(path) if path else '-'
        except FileNotFoundError:
            etag = '-'
        build.update(etag.encode())

    body = f'{metadata}const APP_BUILD = {json.dumps(build.hexdigest())};\n'.encode()
    etag = f'"{hashlib.sha256(body).hexdigest()}"'
    response = HttpResponse(body, content_type=ASSET_CONTENT_TYPES['.js'], headers={'ETag': etag})
    apply_cache_control(response, CACHE_NO_CACHE)
    return get_conditional_response(request, etag=etag, response=response)


@require_GET
def reference_json(request: HttpRequest) -> HttpResponse:
    """Current-client reference bundle, generated from Abies data.

    The existing Ipso UI still consumes the legacy display fields
    (`common`, `compresa`, `particella`) while the integrated upload path uses
    the added canonical Abies IDs (`id`, `region_id`, `parcel_id`).
    """
    if not _upload_authorized(request):
        return _auth_error()
    sampling = _sampling_context()
    pai = _pai_context()
    height_names, height_ids = _height_equation_references()
    payload = {
        FIELD_SCHEMA_VERSION: SCHEMA_VERSION,
        IPSO_REF_GENERATED_AT: django_timezone.now().astimezone(timezone.utc)
                       .isoformat(timespec='seconds').replace('+00:00', 'Z'),
        IPSO_REF_SPECIES: _species_rows(),
        IPSO_REF_SPECIES_NAMES: list(Species.objects.order_by('common_name').values_list('common_name', flat=True)),
        FIELD_REGIONS: list(Region.objects.order_by('name').values('id', 'name')),
        IPSO_REF_PARCELS: _parcel_rows(),
        IPSO_REF_HYPSOMETRY: height_names,
        IPSO_REF_HYPSOMETRY_IDS: height_ids,
        IPSO_REF_SAMPLING: sampling,
        IPSO_REF_PAI: pai,
        IPSO_REF_OBSERVATION_CATEGORIES: _observation_category_rows(),
        IPSO_REF_UPLOAD: _upload_limits(),
        IPSO_REF_WORK_PACKAGES: _work_packages(sampling),
        IPSO_REF_HISTORY: _history_rows(),
        IPSO_REF_HARVEST_PLAN: _ipso_harvest_plan(),
        FIELD_DIAMETER_CLASS_MODE: _diameter_class_mode(),
    }
    payload[FIELD_REFERENCE_VERSION] = _reference_version(payload)
    response = _json_response(
        payload, content_type='application/json', cache_control=CACHE_NO_STORE,
    )
    return _authorized_data_response(response)


def _diameter_class_mode() -> str:
    from apps.base.models import SiteSettings
    return (SiteSettings.objects.filter(singleton_id=1)
            .values_list(FIELD_DIAMETER_CLASS_MODE, flat=True).first()
            or DIAMETER_CLASS_CENTERED)


def _species_rows() -> list[dict]:
    from apps.base.equations import coefficients_for_species
    from apps.base.models import VolumeEquation

    equations = {equation.species_id: equation for equation in VolumeEquation.objects.all()}
    def coefficients(species_id):
        values = coefficients_for_species(species_id, equations)
        return [float(value) for value in values] if values is not None else None

    return [
        {
            'id': sp.id,
            'common': sp.common_name,
            'latin': sp.latin_name,
            'sort_order': sp.sort_order,
            'density': float(sp.density),
            FIELD_SELECTABLE: sp.selectable,
            FIELD_VOLUME_COEFFICIENTS: coefficients(sp.id),
        }
        for sp in Species.objects.filter(
            Q(active=True) | Q(common_name=S.SPECIES_OTHER),
        ).order_by('sort_order', 'common_name')
    ]


def _parcel_rows() -> list[dict]:
    parcels = sorted(
        Parcel.objects.select_related('region', 'eclass'),
        key=parcel_sort_key,
    )
    return [
        {
            FIELD_REGION_ID: p.region_id,
            'region_name': p.region.name,
            FIELD_PARCEL_ID: p.id,
            'compresa': p.region.name,
            'particella': p.name,
            FIELD_COPPICE: p.eclass.coppice,
        }
        for p in parcels
    ]


def _upload_limits() -> dict:
    return {
        FIELD_MAX_BYTES: _setting_int(
            'IPSO_UPLOAD_MAX_BYTES', IPSO_UPLOAD_MAX_BYTES_DEFAULT
        ),
        'max_records': _setting_int('IPSO_UPLOAD_MAX_RECORDS', 500),
        'photo_limits': {
            'max_photo_bytes': settings.OBSERVATION_PHOTO_MAX_BYTES,
            'max_total_bytes': settings.OBSERVATION_UPLOAD_MAX_BYTES,
            'max_pixels': settings.OBSERVATION_PHOTO_MAX_PIXELS,
            'max_per_observation': settings.OBSERVATION_MAX_PHOTOS,
            'max_files': settings.OBSERVATION_UPLOAD_MAX_PHOTOS,
        },
    }


def _observation_category_rows() -> list[dict]:
    return [
        {
            FIELD_ID: category.id,
            FIELD_NAME: category.name,
            FIELD_SORT_ORDER: category.sort_order,
        }
        for category in (
            ObservationCategory.objects
            .filter(active=True)
            .order_by('sort_order', 'name', 'id')
        )
    ]


def _sampling_context() -> dict:
    surveys = list(
        Survey.objects
        .filter(sample_grid__isnull=False)
        .select_related('sample_grid')
        .order_by('name', 'id')
    )
    grid_ids = {s.sample_grid_id for s in surveys}
    areas = []
    if grid_ids:
        areas = list(
            SampleArea.objects
            .filter(sample_grid_id__in=grid_ids)
            .select_related('sample_grid', 'parcel__region', 'parcel__eclass')
        )
        areas.sort(key=lambda a: (
            a.sample_grid.name, parcel_sort_key(a.parcel),
            natural_sort_key(a.number), a.id,
        ))
    max_numbers = _sample_area_max_numbers_by_survey(
        [s.id for s in surveys], [a.id for a in areas],
    )
    return {
        IPSO_REF_SURVEYS: [
            {
                FIELD_SURVEY_ID: s.id,
                'name': s.name,
                FIELD_SAMPLE_GRID_ID: s.sample_grid_id,
                'sample_grid_name': s.sample_grid.name,
                IPSO_REF_SAMPLE_AREA_MAX_NUMBERS: max_numbers.get(s.id, {}),
            }
            for s in surveys
        ],
        IPSO_REF_SAMPLE_AREAS: [
            {
                FIELD_SAMPLE_AREA_ID: a.id,
                FIELD_SAMPLE_GRID_ID: a.sample_grid_id,
                FIELD_REGION_ID: a.parcel.region_id,
                FIELD_PARCEL_ID: a.parcel_id,
                'compresa': a.parcel.region.name,
                'particella': a.parcel.name,
                FIELD_NUMBER: a.number,
                FIELD_LAT: a.lat,
                FIELD_LON: a.lon,
                'r_m': a.r_m,
                FIELD_COPPICE: a.parcel.eclass.coppice,
            }
            for a in areas
        ],
    }


def _sample_area_max_numbers_by_survey(
        survey_ids: list[int], area_ids: list[int],
) -> dict[int, dict[str, int]]:
    if not survey_ids or not area_ids:
        return {}
    rows = (
        TreeSample.objects
        .filter(sample__survey_id__in=survey_ids, sample__sample_area_id__in=area_ids)
        .values('sample__survey_id', 'sample__sample_area_id')
        .annotate(max_number=Max(FIELD_NUMBER))
    )
    out: dict[int, dict[str, int]] = defaultdict(dict)
    for row in rows:
        max_number = row['max_number']
        if max_number is not None:
            out[row['sample__survey_id']][str(row['sample__sample_area_id'])] = max_number
    return dict(out)


def _pai_context() -> dict:
    rows = (
        latest_preserved_tree_samples()
        .select_related('sample', 'tree__species', 'parcel__region')
        .order_by('parcel__region__name', 'parcel__name', 'preserved_number', 'id')
    )
    return {
        IPSO_REF_PRESERVED_TREES: [
            {
                FIELD_TREE_PRESERVED_ID: p.id,
                FIELD_TREE_ID: p.tree_id,
                FIELD_REGION_ID: p.parcel.region_id,
                FIELD_PARCEL_ID: p.parcel_id,
                'compresa': p.parcel.region.name,
                'particella': p.parcel.name,
                FIELD_SPECIES_ID: p.tree.species_id,
                FIELD_NUMBER: p.preserved_number,
                FIELD_ESTIMATED_BIRTH_YEAR: p.tree.estimated_birth_year,
                FIELD_DATE: p.sample.date.isoformat(),
                FIELD_D_CM: p.d_cm,
                FIELD_H_M: str(p.h_m) if p.h_m is not None else None,
                FIELD_H_MEASURED: p.h_measured,
                FIELD_LAT: p.lat,
                FIELD_LON: p.lon,
                FIELD_ACC_M: p.acc_m,
                FIELD_OPERATOR: p.operator,
                FIELD_NOTE: p.note,
                FIELD_COPPICE: p.tree.coppice,
            }
            for p in rows
        ],
    }


def _work_packages(sampling: dict) -> list[dict]:
    return [
        {
            'id': f"{IPSO_WORK_PACKAGE_SAMPLING_SURVEY_PREFIX}{s[FIELD_SURVEY_ID]}",
            'kind': IPSO_WORK_PACKAGE_SAMPLING_SURVEY,
            'label': s['name'],
            FIELD_SURVEY_ID: s[FIELD_SURVEY_ID],
            'sample_grid_id': s['sample_grid_id'],
        }
        for s in sampling[IPSO_REF_SURVEYS]
    ]


def _history_rows() -> list[dict]:
    """Lightweight index for the Ipso history screen.

    Tree coordinates and measurements deliberately stay out of reference.json;
    they are returned only by history_detail(). Empty plan items and surveys are
    not history yet, so only aggregates containing at least one tree are listed.
    """
    rows = []
    mark_items = (
        HarvestPlanItem.objects
        .filter(tree_marks__isnull=False)
        .select_related('region', 'parcel__region')
        .annotate(tree_count=Count('tree_marks'))
    )
    for item in mark_items:
        rows.append(_history_mark_row(item, item.tree_count))

    surveys = (
        Survey.objects
        .filter(sample__treesample__isnull=False)
        .annotate(
            tree_count=Count('sample__treesample'),
            latest_date=Max('sample__date'),
        )
    )
    for survey in surveys:
        rows.append(_history_survey_row(
            survey, survey.tree_count,
            survey.latest_date.year if survey.latest_date else 0,
        ))

    rows.sort(key=lambda row: (
        -row[FIELD_YEAR],
        0 if row[FIELD_KIND] == IPSO_HISTORY_MARK else 1,
        natural_sort_key(row[FIELD_LABEL]),
        row[FIELD_ID],
    ))
    return rows


def _history_mark_row(item: HarvestPlanItem, tree_count: int) -> dict:
    if item.parcel_id:
        scope = f'{item.parcel.region.name}/{item.parcel.name}'
    else:
        scope = item.region.name
    flags = [label for enabled, label in (
        (item.damaged, S.IPSO_HISTORY_FLAG_DAMAGED),
        (item.unhealthy, S.IPSO_HISTORY_FLAG_UNHEALTHY),
        (item.psr, S.IPSO_HISTORY_FLAG_PSR),
    ) if enabled]
    if flags:
        scope += f' ({", ".join(flags)})'
    year = item.year_planned
    return {
        FIELD_KIND: IPSO_HISTORY_MARK,
        FIELD_ID: item.id,
        FIELD_YEAR: year,
        FIELD_TREE_COUNT: tree_count,
        FIELD_LABEL: S.IPSO_HISTORY_MARK_LABEL.format(
            scope, year,
            _history_tree_count_label(tree_count),
        ),
        FIELD_DETAIL_URL: f'/api/ipso/history/{IPSO_HISTORY_MARK}/{item.id}/',
    }


def _history_survey_row(survey: Survey, tree_count: int, year: int) -> dict:
    return {
        FIELD_KIND: IPSO_HISTORY_SURVEY,
        FIELD_ID: survey.id,
        FIELD_YEAR: year,
        FIELD_TREE_COUNT: tree_count,
        FIELD_LABEL: S.IPSO_HISTORY_SURVEY_LABEL.format(
            survey.name, _history_tree_count_label(tree_count),
        ),
        FIELD_DETAIL_URL: f'/api/ipso/history/{IPSO_HISTORY_SURVEY}/{survey.id}/',
    }


def _history_tree_count_label(tree_count: int) -> str:
    noun = S.TREE if tree_count == 1 else S.TREES
    return f'{tree_count} {noun}'


@require_GET
def history_detail(
        request: HttpRequest, history_kind: str, history_id: int,
) -> HttpResponse:
    """Return one mark/survey's trees for all three on-demand history tabs."""
    if not _upload_authorized(request):
        return _auth_error()
    if history_kind == IPSO_HISTORY_MARK:
        payload = _history_mark_detail(history_id)
    elif history_kind == IPSO_HISTORY_SURVEY:
        payload = _history_survey_detail(history_id)
    else:
        raise Http404
    payload[FIELD_DIAMETER_CLASS_MODE] = _diameter_class_mode()
    response = _json_response(
        payload, content_type='application/json', cache_control=CACHE_NO_STORE,
    )
    return _authorized_data_response(response)


def _history_mark_detail(history_id: int) -> dict:
    try:
        item = (
            HarvestPlanItem.objects
            .select_related('region', 'parcel__region')
            .get(pk=history_id)
        )
    except HarvestPlanItem.DoesNotExist as exc:
        raise Http404 from exc
    marks = list(
        TreeMark.objects
        .filter(harvest_plan_item=item)
        .select_related('tree__species', 'parcel__region')
        .order_by('date', 'number', 'id')
    )
    trees = [_history_tree_row(mark) for mark in marks]
    payload = _history_mark_row(item, len(trees))
    for row, mark in zip(trees, marks):
        row[FIELD_GROUP] = mark.group
    payload[FIELD_MAPPED_TREE_COUNT] = _mapped_tree_count(trees)
    payload[FIELD_TREES] = trees
    return payload


def _history_survey_detail(history_id: int) -> dict:
    try:
        survey = Survey.objects.get(pk=history_id)
    except Survey.DoesNotExist as exc:
        raise Http404 from exc
    samples = list(
        TreeSample.objects
        .filter(sample__survey=survey)
        .select_related('sample', 'tree__species', 'parcel__region')
        .order_by('sample__date', 'number', 'shoot', 'id')
    )
    trees = [_history_tree_row(sample) for sample in samples]
    year = max((sample.sample.date.year for sample in samples), default=0)
    payload = _history_survey_row(survey, len(trees), year)
    payload[FIELD_MAPPED_TREE_COUNT] = _mapped_tree_count(trees)
    payload[FIELD_TREES] = trees
    return payload


def _history_tree_row(tree_record: TreeMark | TreeSample) -> dict:
    return {
        FIELD_NUMBER: tree_record.number,
        FIELD_PARCEL: f'{tree_record.parcel.region.name}/{tree_record.parcel.name}',
        FIELD_VOLUME_M3: float(tree_record.volume_m3) if tree_record.volume_m3 is not None else None,
        FIELD_SPECIES_ID: tree_record.tree.species_id,
        FIELD_SPECIES: tree_record.tree.species.common_name,
        FIELD_D_CM: tree_record.d_cm,
        FIELD_H_M: str(tree_record.h_m) if tree_record.h_m is not None else None,
        FIELD_LAT: tree_record.lat,
        FIELD_LON: tree_record.lon,
    }


def _mapped_tree_count(trees: list[dict]) -> int:
    return sum(
        row[FIELD_LAT] is not None and row[FIELD_LON] is not None
        for row in trees
    )


def _height_equation_references() -> tuple[dict, dict]:
    active = HypsoParamSet.objects.active().first()
    if active is None:
        return {}, {}
    out: dict[str, dict[str, dict[str, float]]] = {}
    by_id = {}
    params = (HypsoParam.objects
              .filter(param_set=active, func=HYPSO_FUNC_LN)
              .select_related('region', 'species')
              .order_by('region__name', 'species__common_name'))
    for p in params:
        equation = {
            'a': float(p.a),
            'b': float(p.b),
            FIELD_HYPSO_PARAM_SET_ID: active.id,
        }
        out.setdefault(p.region.name, {})[p.species.common_name] = equation
        by_id.setdefault(str(p.region_id), {})[str(p.species_id)] = equation
    return out, by_id


def _reference_version(payload: dict) -> str:
    raw = json.dumps({
        key: payload[key]
        for key in IPSO_REFERENCE_VERSION_KEYS
    }, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()[:20]


@require_GET
def device_map(request: HttpRequest) -> HttpResponse:
    if not _upload_authorized(request):
        return _auth_error()
    return _authorized_data_response(map_response(request, CACHE_NO_STORE))


@require_GET
@gzip_page
def device_map_overlays(request: HttpRequest) -> HttpResponse:
    if not _upload_authorized(request):
        return _auth_error()
    with transaction.atomic():
        roads = road_geojson()
        drawings = [{
            'type': 'Feature', 'id': pk,
            'properties': {'name': name, 'region_id': region_id},
            'geometry': {'type': 'GeometryCollection', 'geometries': [
                {'type': part['type'], 'coordinates': part['coordinates']} for part in parts
            ]},
        } for pk, region_id, name, parts in MapDrawing.objects.values_list(
            'id', 'region_id', 'name', 'parts',
        )]
    response = _json_response({
        'roads': roads,
        'drawings': {'type': 'FeatureCollection', 'features': drawings},
    }, content_type='application/json')
    etag = 'W/"' + hashlib.sha256(response.content).hexdigest() + '"'
    response['ETag'] = etag
    return _authorized_data_response(get_conditional_response(request, etag=etag, response=response))


IPSO_INBOX_STATE_COL = '_ipso_state'

INBOX_COLUMNS = [
    ROW_ID, IPSO_INBOX_STATE_COL, S.IPSO_COL_RECEIVED, S.COL_DATE,
    S.IPSO_COL_MODE, S.IPSO_COL_OPERATOR, S.IPSO_COL_RECORDS,
    S.IPSO_COL_STATE, S.IPSO_COL_WORK_PACKAGE, S.IPSO_COL_TARGET,
    S.IPSO_COL_ERROR,
]
STATE_LABELS = dict(IpsoUploadState.choices)
MODE_LABELS = dict(IpsoUploadMode.choices)
REFERENCE_LABELS = {
    IPSO_REFERENCE_LEGACY_CONVERTED: S.IPSO_REFERENCE_LEGACY_CONVERTED,
}
STAGED_UPLOAD_ARCHIVE_FILES = (
    IPSO_UPLOAD_FILE_JSON,
    IPSO_UPLOAD_FILE_SHA256,
    IPSO_UPLOAD_FILE_CSV,
)
_SHA256_RE = re.compile(r'^[0-9a-f]{64}$')
_CLIENT_PHOTO_ID_RE = re.compile(r'^[A-Za-z0-9_-]{1,100}$')


@login_required
@require_GET
def inbox_data(request: HttpRequest) -> JsonResponse:
    uploads = list(IpsoUpload.objects.order_by('-received_at'))
    labels = _upload_label_maps(uploads)
    payload = {
        COLUMNS: INBOX_COLUMNS,
        ROWS: [_inbox_row(u, labels) for u in uploads],
        PENDING_COUNT: sum(1 for u in uploads if u.state == IpsoUploadState.RECEIVED),
    }
    return _api_json(payload)


@login_required
@require_GET
def upload_detail(request: HttpRequest, upload_id: int) -> JsonResponse:
    upload = _get_upload(upload_id)
    payload, file_error = _read_staged_payload(upload)
    session = payload.get(SESSION, {}) if payload else {}
    records = payload.get(RECORDS, []) if payload else []
    preview = _preview_records(records, upload.mode)
    targets, suggested_target_id = _upload_targets(upload)
    recovery = {}
    if (request.user.can_modify and upload.mode == IPSO_MODE_POINTS
            and upload.state == IpsoUploadState.RECEIVED and not file_error
            and not Region.objects.filter(pk=session.get(FIELD_REGION_ID)).exists()):
        recovery[FIELD_REGIONS] = list(Region.objects.order_by('name').values('id', 'name'))
    return _api_json({
        UPLOAD: _upload_metadata(upload),
        SESSION: session,
        RECORDS: preview,
        RECORD_COUNT: len(preview),
        FILE_ERROR: file_error,
        TARGETS: targets,
        SUGGESTED_TARGET_ID: suggested_target_id,
        **recovery,
    })


@login_required
@require_writer
@require_POST
def reject_upload(request: HttpRequest, upload_id: int) -> JsonResponse:
    try:
        body = _request_json_or_empty(request)
        reason = _reject_reason(body)
    except UploadValidationError as e:
        return validation_error([str(e)])

    begin_nonce_write(request)
    with transaction.atomic():
        upload = _get_upload(upload_id, for_update=True)
        if upload.state != IpsoUploadState.RECEIVED:
            return validation_error([S.IPSO_ERR_UPLOAD_NOT_REJECTABLE])
        upload.state = IpsoUploadState.REJECTED
        upload.error_summary = reason
        upload.save(update_fields=['state', 'error_summary'])
        data = _upload_metadata(upload)
    return success_response(request, body, extra={UPLOAD: data})


@login_required
@require_admin
@require_GET
def download_upload(request: HttpRequest, upload_id: int) -> HttpResponse:
    upload = _get_upload(upload_id)
    files = _staged_upload_files(upload)
    if not files:
        raise Http404
    # Keep an arbitrarily long photo session off the worker's heap.
    archive = tempfile.TemporaryFile()
    try:
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as target:
            for name, path in files:
                target.write(path, name)
        archive.seek(0)
        response = FileResponse(archive, as_attachment=True,
                                filename=_upload_archive_filename(upload), content_type='application/zip')
    except BaseException:
        archive.close()
        raise
    response['Cache-Control'] = 'no-store'
    return response


@login_required
@require_admin
@require_POST
def delete_upload(request: HttpRequest, upload_id: int) -> JsonResponse:
    try:
        body = _request_json_or_empty(request)
    except UploadValidationError as e:
        return validation_error([str(e)])

    begin_nonce_write(request)
    with transaction.atomic():
        upload = _get_upload(upload_id, for_update=True)
        inbox_path = Path(upload.inbox_path)
        upload.delete()
        transaction.on_commit(lambda: _remove_staged_upload_files(inbox_path))
    return success_response(
        request, body,
        data_id=DATA_ID_IPSO_UPLOADS, row_id=upload_id,
        deletes=[row_delete(DATA_ID_IPSO_UPLOADS, upload_id)],
    )


@login_required
@require_admin
@require_POST
def update_upload_mode(request: HttpRequest, upload_id: int) -> JsonResponse:
    try:
        body = _request_json(request)
        mode = _str(body, FIELD_MODE)
    except UploadValidationError as e:
        return validation_error([str(e)])
    if mode == IPSO_MODE_POINTS or mode not in ALLOWED_UPLOAD_MODES:
        return validation_error([S.IPSO_ERR_MODE_UNSUPPORTED])

    upload = _get_upload(upload_id)
    if upload.mode == IPSO_MODE_POINTS:
        return validation_error([S.IPSO_ERR_MODE_UNSUPPORTED])
    if upload.state == IpsoUploadState.IMPORTED:
        return validation_error([S.IPSO_ERR_IMPORTED_CANNOT_EDIT_MODE])
    payload, file_error = _read_staged_payload(upload)
    if file_error:
        return validation_error([file_error])
    session = payload.get(SESSION) if isinstance(payload, dict) else None
    if not isinstance(session, dict):
        return validation_error([S.IPSO_ERR_FIELD_OBJECT.format(SESSION)])
    original_payload, original_checksum = deepcopy(payload), upload.checksum
    session[FIELD_MODE] = mode
    checksum = _payload_checksum(payload)

    begin_nonce_write(request)
    with transaction.atomic():
        current = _get_upload(upload_id, for_update=True)
        if current.state == IpsoUploadState.IMPORTED:
            return validation_error([S.IPSO_ERR_IMPORTED_CANNOT_EDIT_MODE])
        if current.mode != upload.mode or current.checksum != upload.checksum:
            return validation_error([S.IPSO_ERR_IMPORT_CONTEXT_CHANGED])
        upload = current
        inbox_path = Path(upload.inbox_path)
        on_nonce_rollback(request, lambda: ipso_staging.write_payload_files(
            inbox_path, original_payload, original_checksum,
        ))
        ipso_staging.write_payload_files(inbox_path, payload, checksum)
        upload.mode = mode
        upload.checksum = checksum
        upload.category_ids = ipso_staging.observation_category_ids(payload[RECORDS])
        update_fields = ['mode', 'checksum', FIELD_CATEGORY_IDS]
        if upload.state != IpsoUploadState.REJECTED:
            upload.error_summary = ''
            update_fields.append('error_summary')
        upload.save(update_fields=update_fields)
        data = _upload_metadata(upload)
    return success_response(request, body, extra={UPLOAD: data})


def _prepare_tree_review(upload, body):
    mode = upload.mode
    if upload.state != IpsoUploadState.RECEIVED:
        return None, validation_error([S.IPSO_ERR_UPLOAD_NOT_RECEIVED])
    if mode == IPSO_MODE_MARTELLATE:
        item_id = _int(body, FIELD_HARVEST_PLAN_ITEM_ID)
        target = HarvestPlanItem.objects.filter(pk=item_id).first()
        if target is None:
            return None, validation_error([S.ERR_PLAN_ITEM_NOT_FOUND])
        if target.state == HarvestPlanItemState.CLOSED:
            return None, validation_error([S.ERR_MARK_ITEM_CLOSED])
        if not _is_valid_martellate_target(target):
            return None, validation_error([S.IPSO_ERR_INVALID_MARTELLATE_TARGET])
    else:
        target = Survey.objects.filter(pk=_int(body, FIELD_SURVEY_ID)).first()
        if target is None:
            return None, validation_error([S.IPSO_ERR_INVALID_SAMPLES_TARGET])
        if mode == IPSO_MODE_SAMPLES:
            if target.sample_grid_id is None:
                return None, validation_error([S.ERR_SURVEY_STRUCTURED_REQUIRED])
            source_grid = _source_survey_grid_id(upload.work_package_id)
            if source_grid is not None and target.sample_grid_id != source_grid:
                return None, validation_error([S.IPSO_ERR_SAMPLES_TARGET_GRID_MISMATCH])
        elif target.sample_grid_id is not None:
            return None, validation_error([S.ERR_SURVEY_UNSTRUCTURED_REQUIRED])
    payload, file_error = _read_staged_payload(upload)
    if file_error:
        return None, validation_error([file_error])
    records = payload.get(RECORDS) if isinstance(payload, dict) else None
    if not isinstance(records, list) or not records or any(not isinstance(row, dict) for row in records):
        return None, validation_error([S.IPSO_ERR_IMPORT_RECORDS_ARRAY])
    issues = {}
    if mode == IPSO_MODE_MARTELLATE:
        rows, errors = _martellate_import_rows(upload, payload, target, issues=issues)
    else:
        parser = sample_import_rows if mode == IPSO_MODE_SAMPLES else free_survey_import_rows
        rows, errors = parser(payload, target, issues=issues)
    if errors and not issues:
        return None, validation_error(errors)
    review = TreeImportReview(upload, payload, target, rows, issues)
    review.validate_groups_and_storage()
    if mode != IPSO_MODE_MARTELLATE:
        review.warnings = tree_import_warnings(
            review.rows, first_row_number=1,
            row_numbers=[record_id(records[i - 1], i) for i in review.accepted_indices],
        )
    return review, None


def _import_tree_upload(request, upload_id, mode):
    try:
        body = _request_json(request)
        upload = _get_upload(upload_id)
        if upload.mode != mode:
            return validation_error([S.IPSO_ERR_MODE_UNSUPPORTED])
        review, error = _prepare_tree_review(upload, body)
    except UploadValidationError as exc:
        return validation_error([str(exc)])
    if error:
        if upload.state != IpsoUploadState.RECEIVED:
            return error
        errors = json.loads(error.content).get(FIELD_ERRORS, [S.ERROR_GENERIC])
        return _upload_validation_error(upload, errors, request=request)
    token = body.get('review_token')
    if token and not review.token_matches(token, request.user):
        return review.response(request.user, S.IPSO_IMPORT_REVIEW_CHANGED)
    if review.issues:
        if not review.rows or not token or not review.token_matches(
                body.get('export_token'), request.user, salt=EXPORT_SALT):
            _upload_validation_error(upload, [messages[0] for _, messages in sorted(review.issues.items())], request=request)
            return review.response(request.user, S.IPSO_IMPORT_EXPORT_REQUIRED)
    if review.warnings and not is_truthy(body.get(FIELD_WARNINGS_CONFIRMED)):
        return warning_response(review.warnings)
    try:
        begin_nonce_write(request)
        with transaction.atomic():
            current, error = _lock_prepared_upload(upload)
            if error:
                return error
            # Destination edits and newly conflicting tree identities can happen
            # after review/export even though the uploaded source is unchanged.
            locked_target = type(review.target).objects.select_for_update().filter(pk=review.target.pk).first()
            if locked_target is None:
                return validation_error([S.IPSO_ERR_IMPORT_CONTEXT_CHANGED])
            fresh, error = _prepare_tree_review(current, body)
            if error:
                return error
            if fresh.snapshot(request.user) != review.snapshot(request.user):
                return fresh.response(request.user, S.IPSO_IMPORT_REVIEW_CHANGED)
            review = fresh
            if mode == IPSO_MODE_MARTELLATE:
                result = import_mark_rows(review.target, review.rows)
                if result.errors:
                    return _upload_validation_error(current, result.errors, request=request)
                imported, skipped = result.imported, result.skipped_duplicates
                target_type = IPSO_TARGET_HARVEST_PLAN_ITEM
            else:
                result = csv_trees.apply(review.target, review.rows)
                imported, skipped = result['n_trees'], 0
                target_type = IPSO_TARGET_SURVEY
            current.import_result = review.outcome(imported, skipped)
            if not _claim_upload_import(current, request.user, target_type, review.target.pk):
                return _rollback_upload_not_received_response()
            data = _upload_metadata(current)
    except IntegrityError:
        message = S.IPSO_ERR_IMPORT_MARK_CONFLICT if mode == IPSO_MODE_MARTELLATE else S.IPSO_ERR_IMPORT_SAMPLE_CONFLICT
        return _upload_validation_error(upload, [message], request=request)
    extra = {IMPORTED: imported, SKIPPED_DUPLICATES: skipped,
             'excluded_count': len(review.issues), UPLOAD: data}
    invalidates = None
    if mode == IPSO_MODE_MARTELLATE:
        from apps.piano_di_taglio.dependencies import marked_tree_dependencies
        invalidates = marked_tree_dependencies([review.target.pk]).invalidates()
    return success_response(request, body, extra=extra, invalidates=invalidates)


@login_required
@require_writer
@require_POST
def import_martellate_upload(request, upload_id):
    return _import_tree_upload(request, upload_id, IPSO_MODE_MARTELLATE)


@login_required
@require_writer
@require_POST
def import_samples_upload(request, upload_id):
    return _import_tree_upload(request, upload_id, IPSO_MODE_SAMPLES)


@login_required
@require_writer
@require_POST
def import_free_survey_upload(request, upload_id):
    return _import_tree_upload(request, upload_id, IPSO_MODE_FREE_SURVEY)


@login_required
@require_writer
@require_http_methods(['GET', 'POST'])
def export_excluded_rows(request, upload_id):
    upload = _get_upload(upload_id)
    if request.method == 'GET':
        if upload.state != IpsoUploadState.IMPORTED or not upload.import_result.get('excluded'):
            raise Http404
        payload, error = _read_staged_payload(upload)
        if error:
            return validation_error([error])
        return recovery_csv(upload, payload, upload.import_result['excluded'])
    try:
        body = _request_json(request)
        token = body.get('review_token')
        snapshot = read_review_token(token, request.user, upload_id)
        if snapshot is None or upload.mode not in {IPSO_MODE_MARTELLATE, IPSO_MODE_SAMPLES, IPSO_MODE_FREE_SURVEY}:
            return validation_error([S.IPSO_IMPORT_TOKEN_INVALID])
        target_field = FIELD_HARVEST_PLAN_ITEM_ID if upload.mode == IPSO_MODE_MARTELLATE else FIELD_SURVEY_ID
        review, error = _prepare_tree_review(upload, {target_field: snapshot['target']})
        if error:
            return error
        if not review.token_matches(token, request.user):
            return review.response(request.user, S.IPSO_IMPORT_REVIEW_CHANGED)
        return review.export(request.user)
    except UploadValidationError as exc:
        return validation_error([str(exc)])


@login_required
@require_writer
@require_POST
def import_observations_upload(request: HttpRequest, upload_id: int) -> JsonResponse:
    try:
        body = _request_json_or_empty(request)
    except UploadValidationError as e:
        return validation_error([str(e)])

    upload = _get_upload(upload_id)
    if upload.mode != IPSO_MODE_OBSERVATIONS:
        return validation_error([S.IPSO_ERR_MODE_UNSUPPORTED])
    if upload.state != IpsoUploadState.RECEIVED:
        return validation_error([S.IPSO_ERR_UPLOAD_NOT_RECEIVED])
    payload, file_error = _read_staged_payload(upload)
    if file_error:
        return _upload_validation_error(upload, [file_error], request=request)
    with tempfile.TemporaryDirectory() as scratch:
        rows, errors = _observation_import_rows(upload, payload, Path(scratch))
        if errors:
            return _upload_validation_error(upload, errors, request=request)

        try:
            begin_nonce_write(request)
            with transaction.atomic():
                upload, error = _lock_prepared_upload(upload)
                if error:
                    return error
                imported = _apply_observation_import_rows(
                    upload, rows, request.user,
                )
                if not _claim_upload_import(
                        upload, request.user, IPSO_TARGET_OBSERVATIONS, None):
                    return _rollback_upload_not_received_response()
                mark_stale(DIGEST_OBSERVATIONS, 'audit')
                data = _upload_metadata(upload)
        except IntegrityError:
            upload = _get_upload(upload_id)
            return _upload_validation_error(
                upload, [S.IPSO_ERR_IMPORT_OBSERVATION_CONFLICT], request=request,
            )
    return success_response(request, body, extra={
        IMPORTED: imported,
        UPLOAD: data,
    })


@csrf_exempt
@require_POST
def upload_session(request: HttpRequest, paged=False) -> JsonResponse:
    if _upload_rate_limited(request):
        return _api_json({OK: False, ERROR: IPSO_ERROR_RATE_LIMITED}, status=429)
    if _upload_too_large(request):
        return _api_json({
            OK: False,
            ERROR: IPSO_ERROR_TOO_LARGE,
            DETAIL: S.IPSO_ERR_UPLOAD_TOO_LARGE,
        }, status=413)
    if not _upload_authorized(request):
        return _auth_error()
    try:
        payload, photo_files = _request_upload_payload(request)
        normalized, csv_text, staged_photo_files = _validate_upload_payload(
            payload, request, photo_files,
        )
        if paged:
            offset = _int(payload, 'offset')
            total = _int(payload, 'total')
            transfer = _str(payload, 'transfer')
            if (offset < 0 or total > 2**63 - 1 or offset + len(normalized[RECORDS]) > total
                    or not _SHA256_RE.fullmatch(transfer)):
                raise UploadValidationError(S.IPSO_ERR_UPLOAD_PAGE)
            seen_photos = set()
            for row in normalized[RECORDS]:
                for photo in row.get(FIELD_PHOTOS, []):
                    key = photo[FIELD_CLIENT_PHOTO_ID]
                    if key not in staged_photo_files:
                        raise UploadValidationError(S.IPSO_ERR_UPLOAD_PHOTO_MISSING.format(key))
                    if key in seen_photos:
                        raise UploadValidationError(S.IPSO_ERR_UPLOAD_PAGE)
                    seen_photos.add(key)
            result = upload_pages.receive_page(
                normalized, csv_text, staged_photo_files, offset, total, transfer, _validate_reference_ids,
            )
            return _api_json({OK: True, **result})
        _validate_reference_ids(normalized[SESSION][FIELD_MODE], normalized[RECORDS])
    except upload_pages.PageConflict:
        return _api_json({OK: False, ERROR: IPSO_ERROR_CONFLICT, DETAIL: S.IPSO_ERR_UPLOAD_PAGE}, status=409)
    except PhotoError as e:
        return _api_json({
            OK: False, ERROR: IPSO_ERROR_TOO_LARGE if e.status_code == 413 else IPSO_ERROR_INVALID_PAYLOAD,
            DETAIL: str(e),
        }, status=413 if e.status_code == 413 else 422)
    except UploadValidationError as e:
        return _api_json({OK: False, ERROR: IPSO_ERROR_INVALID_PAYLOAD, DETAIL: str(e)}, status=422)

    checksum = _payload_checksum(normalized)
    session_id = normalized[SESSION][FIELD_SESSION_ID]
    try:
        with transaction.atomic():
            inbox_path = _upload_inbox_path(session_id)
            upload = IpsoUpload.objects.create(
                **ipso_staging.upload_model_fields(normalized, checksum, inbox_path)
            )
            if IpsoUploadPage.objects.filter(session_id=session_id, upload__isnull=True).exists():
                raise upload_pages.PageConflict
            if upload.mode == IPSO_MODE_OBSERVATIONS:
                # Recheck under the writer lock before accepting these category references.
                _validate_observation_category_ids(normalized[RECORDS])
            _write_upload_files(
                inbox_path, normalized, checksum, csv_text, staged_photo_files,
            )
    except UploadValidationError as e:
        return _api_json({OK: False, ERROR: IPSO_ERROR_INVALID_PAYLOAD, DETAIL: str(e)}, status=422)
    except upload_pages.PageConflict:
        return _api_json({OK: False, ERROR: IPSO_ERROR_CONFLICT, DETAIL: S.IPSO_ERR_UPLOAD_PAGE}, status=409)
    except IntegrityError:
        return _duplicate_upload_response(
            session_id, normalized, checksum, csv_text, staged_photo_files,
        )

    return _api_json({
        OK: True,
        STORED_AS: upload.inbox_path,
        DUPLICATE: False,
    })


def _duplicate_upload_response(
        session_id: str, payload: dict, checksum: str, csv_text: str | None,
        staged_photo_files: dict[str, bytes] | None = None,
) -> JsonResponse:
    existing = IpsoUpload.objects.filter(session_id=session_id).first()
    if existing is None:
        return _api_json({OK: False, ERROR: IPSO_ERROR_CONFLICT}, status=409)
    if hmac.compare_digest(existing.checksum, checksum):
        _write_upload_files(
            Path(existing.inbox_path), payload, checksum, csv_text,
            staged_photo_files,
        )
        return _api_json({
            OK: True,
            STORED_AS: existing.inbox_path,
            DUPLICATE: True,
        })
    if existing.state == IpsoUploadState.RECEIVED:
        existing.state = IpsoUploadState.CONFLICT
        existing.error_summary = S.IPSO_ERR_DUPLICATE_SESSION_CONTENT
        existing.save(update_fields=['state', 'error_summary'])
    return _api_json({OK: False, ERROR: IPSO_ERROR_CONFLICT}, status=409)


def _get_upload(upload_id: int, *, for_update: bool = False) -> IpsoUpload:
    qs = IpsoUpload.objects
    if for_update:
        qs = qs.select_for_update()
    try:
        return qs.get(id=upload_id)
    except IpsoUpload.DoesNotExist as e:
        raise Http404 from e


def _inbox_row(upload: IpsoUpload, labels: dict | None = None) -> list:
    return [
        upload.id,
        upload.state,
        _format_dt(upload.received_at),
        _upload_record_date(upload),
        _mode_label(upload.mode),
        upload.operator,
        upload.record_count,
        _upload_state_label(upload),
        _work_package_label(upload, labels),
        _target_label(upload, labels),
        upload.error_summary,
    ]


def _upload_state_label(upload):
    if upload.state == IpsoUploadState.IMPORTED and upload.import_result.get('excluded_count'):
        return S.IPSO_STATE_PARTIAL
    return STATE_LABELS.get(upload.state, upload.state)


def _upload_metadata(upload: IpsoUpload, labels: dict | None = None) -> dict:
    return {
        FIELD_ID: upload.id,
        FIELD_SESSION_ID: upload.session_id,
        FIELD_MODE: upload.mode,
        FIELD_MODE_LABEL: _mode_label(upload.mode),
        FIELD_SCHEMA_VERSION: upload.schema_version,
        FIELD_REFERENCE_VERSION: upload.reference_version,
        FIELD_REFERENCE_VERSION_LABEL: _reference_label(upload.reference_version),
        FIELD_WORK_PACKAGE_ID: upload.work_package_id,
        FIELD_WORK_PACKAGE_LABEL: _work_package_label(upload, labels),
        FIELD_OPERATOR: upload.operator,
        FIELD_RECORD_DATE: _upload_record_date(upload),
        RECORD_COUNT: upload.record_count,
        FIELD_CHECKSUM: upload.checksum,
        FIELD_STATE: upload.state,
        FIELD_STATE_LABEL: _upload_state_label(upload),
        FIELD_RECEIVED_AT: _format_dt(upload.received_at),
        FIELD_IMPORTED_AT: _format_dt(upload.imported_at),
        FIELD_TARGET_TYPE: upload.target_type,
        FIELD_TARGET_ID: upload.target_id,
        FIELD_TARGET_LABEL: _target_label(upload, labels),
        FIELD_ERROR_SUMMARY: upload.error_summary,
        'import_result': upload.import_result,
    }


def _staged_upload_files(upload: IpsoUpload) -> list[tuple[str, Path]]:
    root = Path(upload.inbox_path)
    if not root.is_dir():
        return []
    files = []
    for name in STAGED_UPLOAD_ARCHIVE_FILES:
        path = root / name
        if path.is_file():
            files.append((name, path))
    photo_root = root / IPSO_UPLOAD_FILE_PHOTOS_DIR
    if photo_root.is_dir():
        for path in sorted(photo_root.rglob('*')):
            if not path.is_file() or path.name.endswith('.tmp'):
                continue
            rel = path.relative_to(root).as_posix()
            files.append((rel, path))
    return files


def _upload_archive_filename(upload: IpsoUpload) -> str:
    return f'ipso-upload-{upload.session_id}.zip'


def _remove_staged_upload_files(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)


def _upload_label_maps(uploads: list[IpsoUpload]) -> dict:
    harvest_item_ids = set()
    survey_ids = set()
    for upload in uploads:
        if upload.mode == IPSO_MODE_POINTS:
            continue
        harvest_id = _prefixed_int(
            upload.work_package_id, IPSO_WORK_PACKAGE_HARVEST_PREFIX,
        )
        if harvest_id is not None:
            harvest_item_ids.add(harvest_id)
        survey_id = _prefixed_int(
            upload.work_package_id, IPSO_WORK_PACKAGE_SAMPLING_SURVEY_PREFIX,
        )
        if survey_id is not None:
            survey_ids.add(survey_id)
        if upload.target_type == IPSO_TARGET_HARVEST_PLAN_ITEM and upload.target_id:
            harvest_item_ids.add(upload.target_id)
        if upload.target_type == IPSO_TARGET_SURVEY and upload.target_id:
            survey_ids.add(upload.target_id)
    harvest_items = []
    if harvest_item_ids:
        harvest_items = (HarvestPlanItem.objects
                         .select_related(
                             'harvest_plan', 'parcel__region',
                             'parcel__eclass', 'region',
                         )
                         .filter(id__in=harvest_item_ids))
    surveys = []
    if survey_ids:
        surveys = (Survey.objects
                   .select_related('sample_grid')
                   .filter(id__in=survey_ids))
    return {
        IPSO_TARGET_HARVEST_PLAN_ITEM: {
            item.id: _harvest_item_label(item) for item in harvest_items
        },
        IPSO_TARGET_SURVEY: {
            survey.id: _survey_label(survey) for survey in surveys
        },
    }


def _prefixed_int(raw: str, prefix: str) -> int | None:
    text = (raw or '').strip()
    if not text.startswith(prefix):
        return None
    value = text.split(':', 1)[1]
    return int(value) if value.isdigit() else None


def _work_package_label(upload: IpsoUpload, labels: dict | None = None) -> str:
    raw = (upload.work_package_id or '').strip()
    if upload.mode == IPSO_MODE_POINTS:
        return raw
    item_id = _prefixed_int(raw, IPSO_WORK_PACKAGE_HARVEST_PREFIX)
    if item_id is not None:
        if labels is not None:
            return labels[IPSO_TARGET_HARVEST_PLAN_ITEM].get(item_id, '')
        item = (HarvestPlanItem.objects
                .select_related(
                    'harvest_plan', 'parcel__region',
                    'parcel__eclass', 'region',
                )
                .filter(id=item_id).first())
        if item is not None:
            return _harvest_item_label(item)
    survey_id = _prefixed_int(raw, IPSO_WORK_PACKAGE_SAMPLING_SURVEY_PREFIX)
    if survey_id is not None:
        if labels is not None:
            return labels[IPSO_TARGET_SURVEY].get(survey_id, '')
        survey = (Survey.objects
                  .select_related('sample_grid')
                  .filter(id=survey_id).first())
        if survey is not None:
            return _survey_label(survey)
    return ''


def _target_label(upload: IpsoUpload, labels: dict | None = None) -> str:
    if upload.target_type == IPSO_TARGET_HARVEST_PLAN_ITEM and upload.target_id:
        if labels is not None:
            return labels[IPSO_TARGET_HARVEST_PLAN_ITEM].get(upload.target_id, '')
        item = (HarvestPlanItem.objects
                .select_related('harvest_plan', 'parcel__region', 'parcel__eclass', 'region')
                .filter(id=upload.target_id).first())
        if item is not None:
            return _harvest_item_label(item)
    if upload.target_type == IPSO_TARGET_SURVEY and upload.target_id:
        if labels is not None:
            return labels[IPSO_TARGET_SURVEY].get(upload.target_id, '')
        survey = Survey.objects.select_related('sample_grid').filter(id=upload.target_id).first()
        if survey is not None:
            return _survey_label(survey)
    if upload.target_type == IpsoUploadTargetType.POINT_SET:
        return upload.import_result.get('point_set_name') or upload.work_package_id
    if upload.target_type and upload.target_id:
        return f'{upload.target_type}:{upload.target_id}'
    return ''


def _format_dt(value) -> str:
    if not value:
        return ''
    return django_timezone.localtime(value).strftime('%Y-%m-%d %H:%M')


def _mode_label(mode: str) -> str:
    return MODE_LABELS.get(mode, mode)


def _reference_label(reference_version: str) -> str:
    raw = (reference_version or '').strip()
    return REFERENCE_LABELS.get(raw, raw)


def _upload_record_date(upload: IpsoUpload) -> str:
    return upload.record_date or ''


def _preview_sequence(value, fallback: int):
    if type(value) is int:
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return int(text)
        if text:
            return text
    return fallback


def _preview_decimal(value):
    if value is None or value == '':
        return value
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return value
    return float(number) if number.is_finite() else value


def _preview_records(records: list, mode: str = '') -> list[dict]:
    if not isinstance(records, list):
        return []
    if mode == IPSO_MODE_POINTS:
        out = []
        for row in records:
            segment = row['segment']
            if segment and out and out[-1]['segment'] == segment:
                out[-1]['fix_count'] += 1
                out[-1]['end_at'] = row[FIELD_TAKEN_AT]
                out[-1][FIELD_ACC_M] = max(out[-1][FIELD_ACC_M], row[FIELD_ACC_M])
                continue
            out.append({
                FIELD_SEQ: len(out) + 1, 'segment': segment, FIELD_NOTE: row[FIELD_NOTE],
                FIELD_TAKEN_AT: row[FIELD_TAKEN_AT], 'end_at': row[FIELD_TAKEN_AT], 'fix_count': 1,
                FIELD_LAT: None if segment else row[FIELD_LAT],
                FIELD_LON: None if segment else row[FIELD_LON], FIELD_ACC_M: row[FIELD_ACC_M],
            })
        return out
    if mode == IPSO_MODE_OBSERVATIONS:
        return _preview_observation_records(records)
    species_ids = _int_ids(records, FIELD_SPECIES_ID)
    parcel_ids = _int_ids(records, FIELD_PARCEL_ID)
    sample_area_ids = _int_ids(records, FIELD_SAMPLE_AREA_ID)
    species = {
        sp.id: sp.common_name
        for sp in Species.objects.filter(id__in=species_ids)
    }
    parcels = {
        p.id: f'{p.region.name} {p.name}'
        for p in Parcel.objects.filter(id__in=parcel_ids).select_related('region')
    }
    sample_areas = {
        a.id: a.number
        for a in SampleArea.objects.filter(id__in=sample_area_ids)
    }
    out = []
    for i, row in enumerate(records, start=1):
        if not isinstance(row, dict):
            continue
        out.append({
            FIELD_SEQ: _preview_sequence(row.get(FIELD_CLIENT_RECORD_ID), i),
            FIELD_DATE: row.get(FIELD_DATE, ''),
            FIELD_PARCEL: parcels.get(row.get(FIELD_PARCEL_ID), str(row.get(FIELD_PARCEL_ID, ''))),
            FIELD_SAMPLE_AREA_ID: sample_areas.get(row.get(FIELD_SAMPLE_AREA_ID), ''),
            FIELD_SPECIES: species.get(row.get(FIELD_SPECIES_ID), str(row.get(FIELD_SPECIES_ID, ''))),
            FIELD_NUMBER: row.get(FIELD_NUMBER),
            FIELD_D_CM: row.get(FIELD_D_CM),
            FIELD_H_M: _preview_decimal(row.get(FIELD_H_M)),
            FIELD_H_MEASURED: bool(row.get(FIELD_H_MEASURED)),
            FIELD_LAT: row.get(FIELD_LAT),
            FIELD_LON: row.get(FIELD_LON),
            FIELD_ACC_M: row.get(FIELD_ACC_M),
        })
    return out


def _preview_observation_records(records: list) -> list[dict]:
    category_ids = set()
    for row in records:
        if not isinstance(row, dict):
            continue
        for value in row.get(FIELD_CATEGORY_IDS, []):
            if type(value) is int:
                category_ids.add(value)
    categories = {
        category.id: category.name
        for category in ObservationCategory.objects.filter(id__in=category_ids)
    }
    out = []
    for i, row in enumerate(records, start=1):
        if not isinstance(row, dict):
            continue
        row_category_ids = [
            value for value in row.get(FIELD_CATEGORY_IDS, [])
            if type(value) is int
        ]
        photos = row.get(FIELD_PHOTOS, [])
        photo_count = len(photos) if isinstance(photos, list) else 0
        out.append({
            FIELD_SEQ: _preview_sequence(row.get(FIELD_CLIENT_RECORD_ID), i),
            FIELD_DATE: row.get(FIELD_DATE, ''),
            FIELD_TEXT: row.get(FIELD_TEXT, ''),
            FIELD_CATEGORIES: ', '.join(
                categories.get(category_id, str(category_id))
                for category_id in row_category_ids
            ),
            FIELD_PHOTO_COUNT: photo_count,
            FIELD_LAT: row.get(FIELD_LAT),
            FIELD_LON: row.get(FIELD_LON),
            FIELD_ACC_M: row.get(FIELD_ACC_M),
        })
    return out


def _reject_reason(body: dict) -> str:
    reason = body.get(FIELD_REASON, '') if isinstance(body, dict) else ''
    return reason.strip() or S.IPSO_REJECT_DEFAULT_REASON


def _upload_targets(upload: IpsoUpload) -> tuple[list[dict], int | None]:
    if upload.mode == IPSO_MODE_MARTELLATE:
        return _martellate_targets(), _suggested_harvest_item_id(upload.work_package_id)
    if upload.mode == IPSO_MODE_SAMPLES:
        return _survey_targets(structured=True), _suggested_survey_id(upload.work_package_id)
    if upload.mode == IPSO_MODE_FREE_SURVEY:
        return _survey_targets(structured=False), None
    if upload.mode == IPSO_MODE_OBSERVATIONS:
        return [], None
    return [], None


def _martellate_targets() -> list[dict]:
    items = (HarvestPlanItem.objects
             .select_related('harvest_plan', 'parcel__region', 'parcel__eclass', 'region')
             .exclude(state=HarvestPlanItemState.CLOSED)
             .order_by('harvest_plan__name', 'year_planned', 'id'))
    out = []
    for item in items:
        if _is_valid_martellate_target(item):
            out.append({'id': item.id, 'label': _harvest_item_label(item)})
    return out


def _ipso_harvest_plan():
    from apps.base.models import HarvestPlan

    plan = HarvestPlan.objects.filter(active=True).first()
    if plan is None:
        return None
    eligible = [item for item in (plan.harvestplanitem_set
                .select_related('parcel__region', 'parcel__eclass', 'region', 'harvest_plan')
                .exclude(state=HarvestPlanItemState.CLOSED).order_by('year_planned', 'id'))
                if _is_valid_martellate_target(item)]
    maxima = defaultdict(dict)
    for row in (TreeMark.objects.filter(harvest_plan_item_id__in=[item.id for item in eligible], number__gt=0)
                .values('harvest_plan_item_id', 'operator').annotate(max_number=Max('number'))):
        operator = row['operator'].strip().lower()
        if not operator:
            continue
        numbers = maxima[row['harvest_plan_item_id']]
        numbers[operator] = max(numbers.get(operator, 0), row['max_number'])
    items = []
    for item in eligible:
        region = item.parcel.region if item.parcel_id else item.region
        items.append({
            'id': item.id, 'label': _harvest_item_label(item),
            'region_id': region.id, 'region_name': region.name,
            'parcel_id': item.parcel_id,
            'parcel_name': item.parcel.name if item.parcel_id else '',
            'damaged': item.damaged,
            IPSO_REF_OPERATOR_MAX_NUMBERS: maxima[item.id],
        })
    return {'id': plan.id, 'name': plan.name, 'items': items}


def _is_valid_martellate_target(item: HarvestPlanItem) -> bool:
    if item.state == HarvestPlanItemState.CLOSED:
        return False
    return not (item.parcel_id and item.parcel.eclass.coppice)


def _harvest_item_label(item: HarvestPlanItem) -> str:
    if item.parcel_id:
        area = f'{item.parcel.region.name} {item.parcel.name}'
    elif item.region_id:
        area = item.region.name
    else:
        area = '-'
    state = HarvestPlanItemState(item.state).label
    base = f'{item.harvest_plan.name} - {area} - {item.year_planned} ({state})'
    note = _short_target_note(item.note)
    return f'{base} - {note}' if note else base


def _short_target_note(note: str | None, limit: int = 20) -> str:
    text = ' '.join((note or '').split())
    if len(text) <= limit:
        return text
    return f'{text[:limit]}…'


def _suggested_harvest_item_id(work_package_id: str) -> int | None:
    raw = (work_package_id or '').strip()
    if raw.startswith(IPSO_WORK_PACKAGE_HARVEST_PREFIX):
        raw = raw.split(':', 1)[1]
    if not raw.isdigit():
        return None
    item_id = int(raw)
    item = (HarvestPlanItem.objects
            .select_related('parcel__eclass')
            .filter(id=item_id).first())
    if item is not None and _is_valid_martellate_target(item):
        return item_id
    return None


def _survey_targets(*, structured: bool) -> list[dict]:
    surveys = (Survey.objects
               .filter(sample_grid__isnull=not structured)
               .select_related('sample_grid')
               .order_by('name', 'id'))
    return [{'id': survey.id, 'label': _survey_label(survey)} for survey in surveys]


def _survey_label(survey: Survey) -> str:
    grid_name = survey.sample_grid.name if survey.sample_grid_id else S.NO_SAMPLE_GRID
    return f'{survey.name} - {grid_name}'


def _suggested_survey_id(work_package_id: str) -> int | None:
    raw = (work_package_id or '').strip()
    if raw.startswith(IPSO_WORK_PACKAGE_SAMPLING_SURVEY_PREFIX):
        raw = raw.split(':', 1)[1]
    if not raw.isdigit():
        return None
    survey_id = int(raw)
    if Survey.objects.filter(id=survey_id, sample_grid__isnull=False).exists():
        return survey_id
    return None


def _source_survey_grid_id(work_package_id: str) -> int | None:
    survey_id = _suggested_survey_id(work_package_id)
    if survey_id is None:
        return None
    return (Survey.objects
            .filter(id=survey_id)
            .values_list('sample_grid_id', flat=True)
            .first())


def _upload_validation_error(
        upload: IpsoUpload, errors: list[str], *, request=None,
) -> JsonResponse:
    summary = errors[0] if errors else S.ERROR_GENERIC

    def save_diagnostic():
        # Do not overwrite a concurrent import, rejection, deletion or edit.
        with transaction.atomic():
            current = IpsoUpload.objects.select_for_update().filter(
                pk=upload.pk, state=IpsoUploadState.RECEIVED,
                checksum=upload.checksum, updated_at=upload.updated_at,
            ).first()
            if current is not None:
                current.error_summary = summary
                current.save(update_fields=['error_summary'])

    if request is None or not after_nonce_rollback(request, save_diagnostic):
        save_diagnostic()
    return validation_error(errors)


def _rollback_upload_not_received_response() -> JsonResponse:
    transaction.set_rollback(True)
    return validation_error([S.IPSO_ERR_UPLOAD_NOT_RECEIVED])


def _staged_mark_number(record: dict, index: int) -> tuple[int | None, str | None]:
    raw = record.get(FIELD_NUMBER)
    if raw is None:
        return None, None
    number = int_or_none(raw)
    if number is None:
        return None, S.IPSO_ERR_RECORD_NUMBER_INVALID.format(index)
    if number <= 0:
        return None, S.IPSO_ERR_RECORD_NUMBER_POSITIVE.format(index)
    return number, None


def _martellate_import_rows(
        upload: IpsoUpload, payload: dict, item: HarvestPlanItem, *, issues=None,
) -> tuple[list[MarkImportRow], list[str]]:
    session = payload.get(SESSION, {}) if isinstance(payload, dict) else {}
    records = payload.get(RECORDS, []) if isinstance(payload, dict) else []
    if not isinstance(records, list):
        return [], [S.IPSO_ERR_IMPORT_RECORDS_ARRAY]

    species_ids = _int_ids(records, FIELD_SPECIES_ID)
    parcel_ids = _int_ids(records, FIELD_PARCEL_ID)
    sample_area_ids = _int_ids(records, FIELD_SAMPLE_AREA_ID)
    species = {
        sp.id: sp
        for sp in Species.objects.filter(id__in=species_ids)
    }
    parcels = {
        p.id: p
        for p in Parcel.objects.filter(id__in=parcel_ids).select_related('region', 'eclass')
    }
    session_operator = (
        (session.get(FIELD_OPERATOR) or '').strip()
        if isinstance(session, dict) else ''
    )

    rows = []
    errors = RowErrors(issues)
    for index, record in enumerate(records, start=1):
        i = record_id(record, index)
        if not isinstance(record, dict):
            errors.add(index, S.IPSO_ERR_IMPORT_RECORD_INVALID.format(i))
            continue
        parcel = parcels.get(record.get(FIELD_PARCEL_ID))
        if parcel is None:
            errors.add(index, S.IPSO_ERR_IMPORT_RECORD_PARCEL_NOT_FOUND.format(i))
            continue
        if parcel.eclass.coppice and item.parcel_id is not None:
            errors.add(index, S.IPSO_ERR_IMPORT_RECORD_COPPICE_MARTELLATE.format(i))
            continue
        if not mark_parcel_matches_item(item, parcel):
            errors.add(index, S.IPSO_ERR_IMPORT_RECORD_MARK_TARGET_MISMATCH.format(i))
            continue
        sp = species.get(record.get(FIELD_SPECIES_ID))
        if sp is None:
            errors.add(index, S.IPSO_ERR_IMPORT_RECORD_SPECIES_NOT_FOUND.format(i))
            continue
        problems = []
        measurements = record_measurements(record, errors=problems)
        if measurements is None:
            errors.add(index, S.IPSO_ERR_IMPORT_MEASUREMENTS.format(i, '; '.join(problems)))
            continue
        number, number_error = _staged_mark_number(record, i)
        if number_error:
            errors.add(index, number_error)
            continue
        operator = (record.get(FIELD_OPERATOR) or session_operator).strip()
        rows.append(MarkImportRow(
            date=measurements.date,
            parcel=parcel,
            species=sp,
            number=number,
            d_cm=measurements.d_cm,
            h_m=measurements.h_m,
            h_measured=bool(record.get(FIELD_H_MEASURED)),
            lat=record.get(FIELD_LAT),
            lon=record.get(FIELD_LON),
            acc_m=record.get(FIELD_ACC_M),
            operator=operator,
            group=record.get(FIELD_GROUP, ''),
            fingerprint=ipso_mark_fingerprint(upload.session_id, record),
        ))
    return rows, errors.messages


def _observation_import_rows(
        upload: IpsoUpload, payload: dict, scratch: Path,
) -> tuple[list[ObservationImportRow], list[str]]:
    session = payload.get(SESSION, {}) if isinstance(payload, dict) else {}
    records = payload.get(RECORDS, []) if isinstance(payload, dict) else []
    if not isinstance(records, list):
        return [], [S.IPSO_ERR_IMPORT_RECORDS_ARRAY]

    category_ids = {
        category_id
        for record in records if isinstance(record, dict)
        for category_id in record.get(FIELD_CATEGORY_IDS, [])
        if type(category_id) is int
    }
    categories = {
        category.id: category
        for category in ObservationCategory.objects.filter(id__in=category_ids)
    }
    region_ids = {
        region_id
        for record in records if isinstance(record, dict)
        for region_id in [record.get(FIELD_REGION_ID)]
        if type(region_id) is int
    }
    session_region_id = (
        session.get(FIELD_REGION_ID) if isinstance(session, dict) else None
    )
    if type(session_region_id) is int:
        region_ids.add(session_region_id)
    regions = {
        region.id: region
        for region in Region.objects.filter(id__in=region_ids)
    }
    session_operator = (
        (session.get(FIELD_OPERATOR) or '').strip()
        if isinstance(session, dict) else ''
    )

    rows = []
    fingerprints = set()
    errors = []
    for i, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            errors.append(S.IPSO_ERR_IMPORT_RECORD_INVALID.format(i))
            continue
        category_ids = record.get(FIELD_CATEGORY_IDS, [])
        if not category_ids:
            errors.append(S.IPSO_ERR_RECORD_CATEGORY_REQUIRED.format(i))
            continue
        row_categories = []
        for category_id in category_ids:
            category = categories.get(category_id)
            if category is None:
                errors.append(
                    S.IPSO_ERR_UNKNOWN_OBSERVATION_CATEGORY_ID.format(category_id)
                )
                break
            row_categories.append(category)
        if len(row_categories) != len(category_ids):
            continue
        region_id = record.get(FIELD_REGION_ID)
        if type(region_id) is not int:
            region_id = session_region_id
        region = regions.get(region_id)
        if region is None:
            errors.append(S.IPSO_ERR_IMPORT_RECORD_REGION_NOT_FOUND.format(i))
            continue
        photos, photo_error = _staged_observation_photos(upload, record, i, scratch)
        if photo_error:
            errors.append(photo_error)
            continue
        try:
            row_date = date_type.fromisoformat(str(record.get(FIELD_DATE)))
            lat = float(record.get(FIELD_LAT))
            lon = float(record.get(FIELD_LON))
        except (TypeError, ValueError):
            errors.append(S.IPSO_ERR_IMPORT_RECORD_COORDS_REQUIRED.format(i))
            continue
        fingerprint = _observation_import_fingerprint(upload.session_id, record)
        if fingerprint in fingerprints:
            errors.append(S.IPSO_ERR_IMPORT_OBSERVATION_CONFLICT)
            continue
        fingerprints.add(fingerprint)
        rows.append(ObservationImportRow(
            date=row_date,
            text=(record.get(FIELD_TEXT) or '').strip(),
            lat=lat,
            lon=lon,
            region=region,
            acc_m=record.get(FIELD_ACC_M),
            operator=session_operator,
            categories=row_categories,
            client_record_id=record.get(FIELD_CLIENT_RECORD_ID, ''),
            fingerprint=fingerprint,
            photos=photos,
        ))
    if fingerprints and Observation.objects.filter(
            import_fingerprint__in=fingerprints,
    ).exists():
        errors.append(S.IPSO_ERR_IMPORT_OBSERVATION_CONFLICT)
    if errors:
        return [], errors
    return rows, []


def _apply_observation_import_rows(
        upload: IpsoUpload, rows: list[ObservationImportRow], user,
) -> int:
    imported = 0
    for row in rows:
        observation = Observation.objects.create(
            date=row.date,
            text=row.text,
            lat=row.lat,
            lon=row.lon,
            region=row.region,
            acc_m=row.acc_m,
            operator=row.operator,
            source='ipso',
            upload_session_id=upload.session_id,
            client_record_id=row.client_record_id,
            import_fingerprint=row.fingerprint,
            created_by=user,
        )
        ObservationCategoryAssignment.objects.bulk_create([
            ObservationCategoryAssignment(
                observation=observation, category=category,
            )
            for category in row.categories
        ])
        for photo, path in row.photos:
            _store_observation_photo(observation, photo, path.read_bytes())
        imported += 1
    return imported


def _observation_import_fingerprint(session_id: str, record: dict) -> str:
    raw = json.dumps({
        FIELD_SESSION_ID: session_id,
        FIELD_CLIENT_RECORD_ID: record.get(FIELD_CLIENT_RECORD_ID),
        FIELD_DATE: record.get(FIELD_DATE),
        FIELD_TEXT: record.get(FIELD_TEXT),
        FIELD_CATEGORY_IDS: record.get(FIELD_CATEGORY_IDS, []),
        FIELD_LAT: record.get(FIELD_LAT),
        FIELD_LON: record.get(FIELD_LON),
        FIELD_ACC_M: record.get(FIELD_ACC_M),
        FIELD_PHOTOS: [
            photo.get(FIELD_CHECKSUM)
            for photo in record.get(FIELD_PHOTOS, [])
            if isinstance(photo, dict)
        ],
    }, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return f'v1:{hashlib.sha256(raw.encode()).hexdigest()}'


def _staged_observation_photos(
        upload: IpsoUpload, record: dict, index: int, scratch: Path,
) -> tuple[list[tuple[dict, Path]], str | None]:
    photos = []
    budget = UploadBudget()
    try:
        check_photo_count(len(record.get(FIELD_PHOTOS, [])))
    except PhotoError as exc:
        return [], str(exc)
    root = Path(upload.inbox_path) / IPSO_UPLOAD_FILE_PHOTOS_DIR
    for photo in record.get(FIELD_PHOTOS, []):
        client_photo_id = photo.get(FIELD_CLIENT_PHOTO_ID, '')
        path = root / client_photo_id
        try:
            with path.open('rb') as stream:
                content = read_photo(File(stream), budget)
        except FileNotFoundError:
            return [], S.IPSO_ERR_UPLOAD_PHOTO_MISSING.format(client_photo_id)
        except PhotoError as exc:
            return [], str(exc)
        checksum = hashlib.sha256(content).hexdigest()
        expected = photo.get(FIELD_CHECKSUM, '')
        if not hmac.compare_digest(checksum, expected):
            return [], S.IPSO_ERR_UPLOAD_PHOTO_CHECKSUM.format(client_photo_id)
        content_type = normalize_observation_photo_content_type(
            photo.get(FIELD_CONTENT_TYPE, ''), content,
        ) or sniff_observation_photo_content_type(content)
        if content_type is None:
            return [], S.IPSO_ERR_UPLOAD_PHOTO_UNSUPPORTED.format(client_photo_id)
        try:
            prepared = prepare_photo(content)
        except PhotoError as exc:
            return [], str(exc)
        # Keep staged/wire metadata intact for upload identity and fingerprints.
        stored_photo = {
            **photo, FIELD_CONTENT_TYPE: 'image/jpeg',
            FIELD_CHECKSUM: hashlib.sha256(prepared.content).hexdigest(),
            FIELD_WIDTH_PX: prepared.width, FIELD_HEIGHT_PX: prepared.height,
        }
        prepared_path = scratch / stored_photo[FIELD_CHECKSUM]
        prepared_path.write_bytes(prepared.content)
        photos.append((stored_photo, prepared_path))
    return photos, None


def _store_observation_photo(
        observation: Observation, photo: dict, content: bytes,
) -> None:
    checksum = photo[FIELD_CHECKSUM]
    relative_path = observation_photo_relative_path(
        observation.id,
        checksum,
        original_filename=photo.get(FIELD_ORIGINAL_FILENAME, ''),
        content_type=photo.get(FIELD_CONTENT_TYPE, ''),
    )
    absolute_path = observation_photo_absolute_path(relative_path)
    atomic_write_observation_photo(absolute_path, content)
    ObservationPhoto.objects.create(
        observation=observation,
        file_path=relative_path,
        content_type=photo.get(FIELD_CONTENT_TYPE, ''),
        size_bytes=len(content),
        checksum=checksum,
        original_filename=photo.get(FIELD_ORIGINAL_FILENAME, ''),
        width_px=photo.get(FIELD_WIDTH_PX),
        height_px=photo.get(FIELD_HEIGHT_PX),
        lat=photo.get(FIELD_LAT),
        lon=photo.get(FIELD_LON),
        taken_at=_parse_photo_taken_at(photo.get(FIELD_TAKEN_AT, '')),
    )


def _configured_ipso_secret() -> str:
    return str(getattr(settings, 'IPSO_SECRET', '') or '').strip()


def _upload_authorized(request: HttpRequest) -> bool:
    expected = _configured_ipso_secret()
    if not expected:
        return False
    header = request.headers.get('Authorization', '')
    if not header.startswith(_BEARER_PREFIX):
        return False
    return hmac.compare_digest(header[len(_BEARER_PREFIX):], expected)


def _auth_error() -> JsonResponse:
    response = _api_json({OK: False, ERROR: IPSO_ERROR_AUTH}, status=401)
    response['WWW-Authenticate'] = 'Bearer'
    return response


def _authorized_data_response(response: HttpResponse) -> HttpResponse:
    patch_vary_headers(response, ['Authorization'])
    return response


def _upload_rate_limited(request: HttpRequest) -> bool:
    limit = _setting_int('IPSO_UPLOAD_RATE_LIMIT', 60)
    window_s = _setting_int('IPSO_UPLOAD_RATE_WINDOW_S', 60)
    if limit <= 0 or window_s <= 0:
        return False
    now = time.monotonic()
    cutoff = now - window_s
    attempts = _UPLOAD_ATTEMPTS[_upload_rate_key(request)]
    while attempts and attempts[0] <= cutoff:
        attempts.popleft()
    if len(attempts) >= limit:
        return True
    attempts.append(now)
    return False


def _upload_rate_key(request: HttpRequest) -> str:
    remote_addr = request.META.get('REMOTE_ADDR') or ''
    forwarded_for = request.META.get('HTTP_X_FORWARDED_FOR') or ''
    if forwarded_for and _request_from_trusted_proxy(remote_addr):
        client_ip = forwarded_for.split(',', 1)[0].strip()
        try:
            return str(ip_address(client_ip))
        except ValueError:
            pass
    return remote_addr or 'unknown'


def _request_from_trusted_proxy(remote_addr: str) -> bool:
    try:
        addr = ip_address(remote_addr)
    except ValueError:
        return False
    for proxy in getattr(settings, 'IPSO_UPLOAD_TRUSTED_PROXIES', ()):
        try:
            if addr in ip_network(str(proxy), strict=False):
                return True
        except ValueError:
            continue
    return False


def _upload_too_large(request: HttpRequest) -> bool:
    max_bytes = _setting_int(
        'IPSO_UPLOAD_MAX_BYTES', IPSO_UPLOAD_MAX_BYTES_DEFAULT
    )
    if max_bytes <= 0:
        return False
    content_length = request.META.get('CONTENT_LENGTH')
    if content_length:
        try:
            return int(content_length) > max_bytes
        except ValueError:
            pass
    try:
        return len(request.body) > max_bytes
    except RequestDataTooBig:
        return True


def _setting_int(name: str, default: int) -> int:
    try:
        return int(getattr(settings, name, default))
    except (TypeError, ValueError):
        return default


def _request_upload_payload(request: HttpRequest) -> tuple[dict, dict[str, dict]]:
    content_type = (request.content_type or '').split(';', 1)[0].strip().lower()
    if content_type == 'multipart/form-data':
        return _request_multipart_payload(request)
    return _request_json(request), {}


def _request_multipart_payload(request: HttpRequest) -> tuple[dict, dict[str, dict]]:
    payload_text = request.POST.get(IPSO_UPLOAD_MULTIPART_PAYLOAD_FIELD)
    if getattr(request, 'photo_upload_error', None):
        raise request.photo_upload_error
    if not payload_text:
        raise UploadValidationError(
            S.IPSO_ERR_FIELD_REQUIRED.format(IPSO_UPLOAD_MULTIPART_PAYLOAD_FIELD)
        )
    try:
        payload = json.loads(payload_text)
    except json.JSONDecodeError as e:
        raise UploadValidationError(S.IPSO_ERR_JSON_MALFORMED) from e
    if not isinstance(payload, dict):
        raise UploadValidationError(S.IPSO_ERR_PAYLOAD_OBJECT)
    return payload, _multipart_photo_files(request)


def _multipart_photo_files(request: HttpRequest) -> dict[str, dict]:
    files = {}
    budget = UploadBudget()
    for field_name, uploaded_files in request.FILES.lists():
        if not field_name.startswith(IPSO_UPLOAD_MULTIPART_PHOTO_PREFIX):
            continue
        client_photo_id = field_name[len(IPSO_UPLOAD_MULTIPART_PHOTO_PREFIX):]
        if not _CLIENT_PHOTO_ID_RE.match(client_photo_id):
            raise UploadValidationError(
                S.IPSO_ERR_FIELD_STRING.format(FIELD_CLIENT_PHOTO_ID)
            )
        if client_photo_id in files:
            raise UploadValidationError(
                S.IPSO_ERR_FIELD_STRING.format(FIELD_CLIENT_PHOTO_ID)
            )
        if len(uploaded_files) != 1:
            raise UploadValidationError(
                S.IPSO_ERR_FIELD_STRING.format(FIELD_CLIENT_PHOTO_ID)
            )
        uploaded = uploaded_files[0]
        content = read_photo(uploaded, budget)
        checksum = hashlib.sha256(content).hexdigest()
        content_type = normalize_observation_photo_content_type(
            uploaded.content_type or '', content,
        )
        if content_type is None:
            raise UploadValidationError(
                S.IPSO_ERR_UPLOAD_PHOTO_UNSUPPORTED.format(client_photo_id)
            )
        inspect_photo(content)
        files[client_photo_id] = {
            'content': content,
            FIELD_CHECKSUM: checksum,
            FIELD_CONTENT_TYPE: content_type,
            FIELD_ORIGINAL_FILENAME: uploaded.name or '',
            FIELD_SIZE_BYTES: len(content),
        }
    return files


def _request_json(request: HttpRequest) -> dict:
    try:
        payload = read_json_body(request)
    except ValueError as e:
        raise UploadValidationError(S.IPSO_ERR_JSON_MALFORMED) from e
    if not isinstance(payload, dict):
        raise UploadValidationError(S.IPSO_ERR_PAYLOAD_OBJECT)
    return payload


def _request_json_or_empty(request: HttpRequest) -> dict:
    if not request.body:
        return {}
    return _request_json(request)


def _validate_upload_payload(
        payload: dict, request: HttpRequest,
        photo_files: dict[str, dict] | None = None,
) -> tuple[dict, str | None, dict[str, bytes]]:
    session = _dict(payload, SESSION)
    records = _list(payload, RECORDS)
    if not records:
        raise UploadValidationError(S.IPSO_ERR_RECORDS_EMPTY)
    max_records = _setting_int('IPSO_UPLOAD_MAX_RECORDS', 500)
    if max_records > 0 and len(records) > max_records:
        raise UploadValidationError(S.IPSO_ERR_RECORDS_TOO_MANY.format(max_records))
    csv_text = payload.get(FIELD_CSV_TEXT)
    if csv_text is not None and not isinstance(csv_text, str):
        raise UploadValidationError(S.IPSO_ERR_CSV_TEXT_STRING)

    normalized_session = _normalize_session(session)
    header_id = request.headers.get('X-Ipso-Session-Id', '')
    if header_id and header_id != normalized_session[FIELD_SESSION_ID]:
        raise UploadValidationError(S.IPSO_ERR_HEADER_SESSION_MISMATCH)

    normalized_records = [
        _normalize_record(normalized_session[FIELD_MODE], i, row)
        for i, row in enumerate(records, start=1)
    ]
    staged_photo_files = _attach_photo_files(
        normalized_records, photo_files or {},
    )
    return (
        {SESSION: normalized_session, RECORDS: normalized_records},
        csv_text,
        staged_photo_files,
    )


def _normalize_session(session: dict) -> dict:
    session_id = _str(session, FIELD_SESSION_ID)
    if not _SESSION_ID_RE.match(session_id):
        raise UploadValidationError(S.IPSO_ERR_SESSION_ID_UUID)
    mode = _str(session, FIELD_MODE)
    if mode not in ALLOWED_UPLOAD_MODES:
        raise UploadValidationError(S.IPSO_ERR_MODE_UNSUPPORTED)
    schema_version = _int(session, FIELD_SCHEMA_VERSION)
    if schema_version != UPLOAD_SCHEMA_VERSION:
        raise UploadValidationError(S.IPSO_ERR_SCHEMA_VERSION_UNSUPPORTED)
    normalized = {
        FIELD_SESSION_ID: session_id,
        FIELD_MODE: mode,
        FIELD_SCHEMA_VERSION: schema_version,
        FIELD_REFERENCE_VERSION: _opt_str(session, FIELD_REFERENCE_VERSION),
        FIELD_WORK_PACKAGE_ID: _opt_str(session, FIELD_WORK_PACKAGE_ID),
        FIELD_OPERATOR: _opt_str(session, FIELD_OPERATOR),
        FIELD_CREATED_AT: _opt_str(session, FIELD_CREATED_AT),
        FIELD_COMPLETED_AT: _opt_str(session, FIELD_COMPLETED_AT),
        FIELD_DAMAGED: _bool(session, FIELD_DAMAGED),
    }
    if mode == IPSO_MODE_POINTS:
        name = _str(session, FIELD_NAME)
        if len(name) > 100:
            raise UploadValidationError(S.IPSO_ERR_FIELD_STRING.format(FIELD_NAME))
        normalized[FIELD_NAME] = name
    region_id = session.get(FIELD_REGION_ID)
    if mode == IPSO_MODE_POINTS and (type(region_id) is not int or not 0 < region_id <= 2**53 - 1):
        raise UploadValidationError(S.IPSO_ERR_POINT_REGION_REQUIRED)
    if region_id is not None:
        normalized[FIELD_REGION_ID] = _int(session, FIELD_REGION_ID)
    return normalized


def _normalize_record(mode: str, index: int, row: object) -> dict:
    if not isinstance(row, dict):
        raise UploadValidationError(S.IPSO_ERR_RECORD_OBJECT.format(index))
    date = _str(row, FIELD_DATE)
    if not _DATE_RE.match(date):
        raise UploadValidationError(S.IPSO_ERR_RECORD_DATE_INVALID.format(index))
    if mode == IPSO_MODE_POINTS:
        # Preserve the device measurement, including sub-metre precision.
        lat, lon, acc = (row.get(key) for key in (FIELD_LAT, FIELD_LON, FIELD_ACC_M))
        taken_at = _opt_datetime_string(row, FIELD_TAKEN_AT)
        segment = _opt_str(row, 'segment')
        note = _opt_str(row, FIELD_NOTE)
        if (any(type(value) not in (int, float) for value in (lat, lon, acc))
                or not -90 <= lat <= 90 or not -180 <= lon <= 180 or not 0 <= acc < float('inf')
                or not taken_at or len(note) > 200
                or (segment and (not _SESSION_ID_RE.fullmatch(segment) or note))):
            raise UploadValidationError(S.IPSO_ERR_POINT_INVALID.format(index))
        return {
            FIELD_CLIENT_RECORD_ID: _str(row, FIELD_CLIENT_RECORD_ID),
            FIELD_DATE: date, FIELD_LAT: lat, FIELD_LON: lon, FIELD_ACC_M: acc,
            FIELD_TAKEN_AT: taken_at, 'segment': segment or None, FIELD_NOTE: note,
        }
    if mode == IPSO_MODE_OBSERVATIONS:
        return _normalize_observation_record(index, row, date)

    d_cm = _int(row, FIELD_D_CM)
    if d_cm is not None and d_cm <= 0:
        raise UploadValidationError(S.IPSO_ERR_RECORD_D_CM_POSITIVE.format(index))

    h_m = _decimal(row, FIELD_H_M)
    if h_m is not None and h_m <= 0:
        raise UploadValidationError(S.IPSO_ERR_RECORD_H_M_POSITIVE.format(index))

    number = _opt_int(row, FIELD_NUMBER)
    if number is not None and number <= 0:
        raise UploadValidationError(S.IPSO_ERR_RECORD_NUMBER_POSITIVE.format(index))
    if mode == IPSO_MODE_SAMPLES and number is None:
        raise UploadValidationError(S.IPSO_ERR_RECORD_NUMBER_REQUIRED.format(index))

    sample_area_id = _opt_int(row, FIELD_SAMPLE_AREA_ID)
    if mode == IPSO_MODE_SAMPLES and sample_area_id is None:
        raise UploadValidationError(S.IPSO_ERR_RECORD_SAMPLE_AREA_REQUIRED.format(index))

    hypso_param_set_id = _opt_int(row, FIELD_HYPSO_PARAM_SET_ID)
    if (
            mode not in {IPSO_MODE_MARTELLATE, IPSO_MODE_FREE_SURVEY}
            and hypso_param_set_id is not None
    ):
        raise UploadValidationError(
            S.IPSO_ERR_RECORD_HYPSO_ONLY_MARTELLATE.format(index)
        )

    normalized = {
        FIELD_CLIENT_RECORD_ID: _str(row, FIELD_CLIENT_RECORD_ID),
        FIELD_DATE: date,
        FIELD_REGION_ID: _int(row, FIELD_REGION_ID),
        FIELD_PARCEL_ID: _int(row, FIELD_PARCEL_ID),
        FIELD_SPECIES_ID: _int(row, FIELD_SPECIES_ID),
        FIELD_NUMBER: number,
        FIELD_D_CM: d_cm,
        FIELD_H_M: format(h_m, 'f') if h_m is not None else None,
        FIELD_H_MEASURED: _bool(row, FIELD_H_MEASURED),
        FIELD_HYPSO_PARAM_SET_ID: hypso_param_set_id,
        FIELD_LAT: _opt_coord_float(row, FIELD_LAT),
        FIELD_LON: _opt_coord_float(row, FIELD_LON),
        FIELD_ACC_M: _opt_int(row, FIELD_ACC_M),
    }
    if mode == IPSO_MODE_MARTELLATE:
        # Omitted legacy fields stay omitted so staged checksums remain stable.
        if FIELD_GROUP in row:
            try:
                normalized[FIELD_GROUP] = normalize_mark_group(row[FIELD_GROUP])
            except ValueError as error:
                raise UploadValidationError(str(error)) from error
        normalized[FIELD_OPERATOR] = _opt_str(row, FIELD_OPERATOR)
    if mode == IPSO_MODE_SAMPLES:
        pressler_coeff = _opt_decimal(row, FIELD_PRESSLER_COEFF) or PRESSLER_DEFAULT
        shoot = _opt_int(row, FIELD_SHOOT) or 0
        l10_mm = _opt_int(row, FIELD_L10_MM) or 0
        if pressler_coeff <= 0 or shoot < 0 or l10_mm < 0:
            raise UploadValidationError(S.IPSO_ERR_RECORD_SAMPLE_FIELDS_INVALID.format(index))
        normalized.update({
            FIELD_SAMPLE_AREA_ID: sample_area_id,
            FIELD_COPPICE: _opt_bool(row, FIELD_COPPICE),
            FIELD_SHOOT: shoot,
            FIELD_STANDARD: _opt_bool(row, FIELD_STANDARD) or False,
            FIELD_L10_MM: l10_mm,
            FIELD_PRESSLER_COEFF: format(pressler_coeff, 'f'),
            FIELD_PRESERVED: _opt_bool(row, FIELD_PRESERVED) or False,
            FIELD_OPERATOR: _opt_str(row, FIELD_OPERATOR),
            FIELD_NOTE: _opt_str(row, FIELD_NOTE),
        })
    elif mode == IPSO_MODE_FREE_SURVEY:
        preserved = _opt_bool(row, FIELD_PRESERVED) or False
        if preserved and number is None:
            raise UploadValidationError(S.IPSO_ERR_RECORD_NUMBER_REQUIRED.format(index))
        normalized.update({
            FIELD_PRESERVED: preserved,
            FIELD_OPERATOR: _opt_str(row, FIELD_OPERATOR),
            FIELD_NOTE: _opt_str(row, FIELD_NOTE),
        })
    return normalized


def _normalize_observation_record(index: int, row: dict, date: str) -> dict:
    text = _str(row, FIELD_TEXT)
    lat = _opt_coord_float(row, FIELD_LAT)
    lon = _opt_coord_float(row, FIELD_LON)
    if lat is None or lon is None:
        raise UploadValidationError(
            S.IPSO_ERR_IMPORT_RECORD_COORDS_REQUIRED.format(index)
        )
    return {
        FIELD_CLIENT_RECORD_ID: _str(row, FIELD_CLIENT_RECORD_ID),
        FIELD_DATE: date,
        FIELD_REGION_ID: _opt_int(row, FIELD_REGION_ID),
        FIELD_TEXT: text,
        FIELD_CATEGORY_IDS: _required_observation_category_ids(row, index),
        FIELD_LAT: lat,
        FIELD_LON: lon,
        FIELD_ACC_M: _opt_int(row, FIELD_ACC_M),
        FIELD_PHOTOS: _normalize_observation_photos(index, row),
    }


def _required_observation_category_ids(row: dict, index: int) -> list[int]:
    category_ids = _int_list(row, FIELD_CATEGORY_IDS, index)
    if not category_ids:
        raise UploadValidationError(
            S.IPSO_ERR_RECORD_CATEGORY_REQUIRED.format(index)
        )
    return category_ids


def _int_list(row: dict, key: str, index: int) -> list[int]:
    raw = row.get(key, [])
    if raw is None:
        return []
    if not isinstance(raw, list) or any(type(value) is not int for value in raw):
        raise UploadValidationError(
            S.IPSO_ERR_RECORD_CATEGORY_IDS_INVALID.format(index)
        )
    return raw


def _normalize_observation_photos(index: int, row: dict) -> list[dict]:
    raw = row.get(FIELD_PHOTOS, [])
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise UploadValidationError(S.IPSO_ERR_RECORD_PHOTOS_INVALID.format(index))
    check_photo_count(len(raw))
    photos = []
    seen = set()
    for photo in raw:
        if not isinstance(photo, dict):
            raise UploadValidationError(
                S.IPSO_ERR_RECORD_PHOTOS_INVALID.format(index)
            )
        client_photo_id = _str(photo, FIELD_CLIENT_PHOTO_ID)
        if not _CLIENT_PHOTO_ID_RE.match(client_photo_id):
            raise UploadValidationError(
                S.IPSO_ERR_RECORD_PHOTOS_INVALID.format(index)
            )
        if client_photo_id in seen:
            raise UploadValidationError(
                S.IPSO_ERR_RECORD_PHOTOS_INVALID.format(index)
            )
        seen.add(client_photo_id)
        size_bytes = _opt_int(photo, FIELD_SIZE_BYTES)
        if size_bytes is not None and size_bytes < 0:
            raise UploadValidationError(
                S.IPSO_ERR_RECORD_PHOTOS_INVALID.format(index)
            )
        width_px = _opt_int(photo, FIELD_WIDTH_PX)
        height_px = _opt_int(photo, FIELD_HEIGHT_PX)
        if (width_px is None) != (height_px is None):
            raise UploadValidationError(
                S.IPSO_ERR_RECORD_PHOTOS_INVALID.format(index)
            )
        if ((width_px is not None and width_px <= 0) or
                (height_px is not None and height_px <= 0)):
            raise UploadValidationError(
                S.IPSO_ERR_RECORD_PHOTOS_INVALID.format(index)
            )
        checksum = _opt_str(photo, FIELD_CHECKSUM)
        if checksum and not _SHA256_RE.match(checksum):
            raise UploadValidationError(
                S.IPSO_ERR_RECORD_PHOTOS_INVALID.format(index)
            )
        out = {
            FIELD_CLIENT_PHOTO_ID: client_photo_id,
            FIELD_CONTENT_TYPE: _opt_str(photo, FIELD_CONTENT_TYPE),
            FIELD_SIZE_BYTES: size_bytes or 0,
            FIELD_WIDTH_PX: width_px,
            FIELD_HEIGHT_PX: height_px,
            FIELD_ORIGINAL_FILENAME: _opt_str(photo, FIELD_ORIGINAL_FILENAME),
            FIELD_LAT: _opt_coord_float(photo, FIELD_LAT),
            FIELD_LON: _opt_coord_float(photo, FIELD_LON),
            FIELD_TAKEN_AT: _opt_datetime_string(photo, FIELD_TAKEN_AT),
        }
        if (out[FIELD_LAT] is None) != (out[FIELD_LON] is None):
            raise UploadValidationError(
                S.IPSO_ERR_RECORD_PHOTOS_INVALID.format(index)
            )
        if checksum:
            out[FIELD_CHECKSUM] = checksum
        photos.append(out)
    return photos


def _attach_photo_files(
        records: list[dict], photo_files: dict[str, dict],
) -> dict[str, bytes]:
    staged = {}
    for record in records:
        for photo in record.get(FIELD_PHOTOS, []):
            client_photo_id = photo[FIELD_CLIENT_PHOTO_ID]
            info = photo_files.get(client_photo_id)
            if info is None:
                if photo.get(FIELD_CHECKSUM):
                    continue
                raise UploadValidationError(
                    S.IPSO_ERR_UPLOAD_PHOTO_MISSING.format(client_photo_id)
                )
            photo[FIELD_CHECKSUM] = info[FIELD_CHECKSUM]
            photo[FIELD_CONTENT_TYPE] = info[FIELD_CONTENT_TYPE]
            photo[FIELD_ORIGINAL_FILENAME] = (
                photo.get(FIELD_ORIGINAL_FILENAME) or info[FIELD_ORIGINAL_FILENAME]
            )
            photo[FIELD_SIZE_BYTES] = info[FIELD_SIZE_BYTES]
            staged[client_photo_id] = info['content']
    return staged


def _validate_observation_category_ids(records: list[dict]) -> None:
    for index, record in enumerate(records, start=1):
        if not record.get(FIELD_CATEGORY_IDS, []):
            raise UploadValidationError(
                S.IPSO_ERR_RECORD_CATEGORY_REQUIRED.format(index)
            )
    category_ids = {
        category_id
        for record in records
        for category_id in record.get(FIELD_CATEGORY_IDS, [])
    }
    valid_ids = set(
        ObservationCategory.objects
        .filter(id__in=category_ids)
        .values_list('id', flat=True)
    )
    missing = category_ids - valid_ids
    if missing:
        raise UploadValidationError(
            S.IPSO_ERR_UNKNOWN_OBSERVATION_CATEGORY_ID.format(min(missing))
        )


def _validate_reference_ids(mode: str, records: list[dict]) -> None:
    if mode == IPSO_MODE_POINTS:
        return
    if mode == IPSO_MODE_OBSERVATIONS:
        _validate_observation_category_ids(records)
        return
    species_ids = {r[FIELD_SPECIES_ID] for r in records}
    parcel_ids = {r[FIELD_PARCEL_ID] for r in records}
    sample_area_ids = {
        r[FIELD_SAMPLE_AREA_ID] for r in records
        if mode == IPSO_MODE_SAMPLES and r.get(FIELD_SAMPLE_AREA_ID) is not None
    }
    hypso_ids = {
        r[FIELD_HYPSO_PARAM_SET_ID] for r in records
        if r[FIELD_HYPSO_PARAM_SET_ID] is not None
    }
    valid_species = set(Species.objects.filter(id__in=species_ids).values_list('id', flat=True))
    parcels = {
        p.id: p.region_id
        for p in Parcel.objects.filter(id__in=parcel_ids).select_related('region')
    }
    sample_areas = {
        area.id: area.parcel_id
        for area in SampleArea.objects.filter(id__in=sample_area_ids)
    }
    missing_species = species_ids - valid_species
    if missing_species:
        raise UploadValidationError(S.IPSO_ERR_UNKNOWN_SPECIES_ID.format(min(missing_species)))
    missing_parcels = parcel_ids - set(parcels)
    if missing_parcels:
        raise UploadValidationError(S.IPSO_ERR_UNKNOWN_PARCEL_ID.format(min(missing_parcels)))
    missing_sample_areas = sample_area_ids - set(sample_areas)
    if missing_sample_areas:
        raise UploadValidationError(S.IPSO_ERR_UNKNOWN_SAMPLE_AREA_ID.format(min(missing_sample_areas)))
    valid_hypso = set(HypsoParamSet.objects.filter(id__in=hypso_ids).values_list('id', flat=True))
    missing_hypso = hypso_ids - valid_hypso
    if missing_hypso:
        raise UploadValidationError(S.IPSO_ERR_UNKNOWN_HYPSO_PARAM_SET_ID.format(min(missing_hypso)))
    for i, row in enumerate(records, start=1):
        if parcels[row[FIELD_PARCEL_ID]] != row[FIELD_REGION_ID]:
            raise UploadValidationError(S.IPSO_ERR_RECORD_PARCEL_REGION.format(i))
        if mode == IPSO_MODE_SAMPLES:
            if sample_areas[row[FIELD_SAMPLE_AREA_ID]] != row[FIELD_PARCEL_ID]:
                raise UploadValidationError(S.IPSO_ERR_RECORD_SAMPLE_AREA_PARCEL.format(i))


def _payload_checksum(payload: dict) -> str:
    return ipso_staging.payload_checksum(payload)


def _upload_inbox_path(session_id: str) -> Path:
    return ipso_staging.upload_inbox_path(session_id)


def _write_upload_files(
        session_dir: Path, payload: dict, checksum: str, csv_text: str | None,
        staged_photo_files: dict[str, bytes] | None = None,
) -> Path:
    return ipso_staging.write_upload_files(
        session_dir, payload, checksum, csv_text, staged_photo_files,
    )


def _dict(payload: dict, key: str) -> dict:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise UploadValidationError(S.IPSO_ERR_FIELD_OBJECT.format(key))
    return value


def _list(payload: dict, key: str) -> list:
    value = payload.get(key)
    if not isinstance(value, list):
        raise UploadValidationError(S.IPSO_ERR_FIELD_ARRAY.format(key))
    return value


def _str(payload: dict, key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise UploadValidationError(S.IPSO_ERR_FIELD_REQUIRED.format(key))
    return value.strip()


def _opt_str(payload: dict, key: str) -> str:
    value = payload.get(key, '')
    if value is None:
        return ''
    if not isinstance(value, str):
        raise UploadValidationError(S.IPSO_ERR_FIELD_STRING.format(key))
    return value.strip()


def _int(payload: dict, key: str) -> int:
    value = payload.get(key)
    if type(value) is not int:
        raise UploadValidationError(S.IPSO_ERR_FIELD_INTEGER.format(key))
    return value


def _opt_int(payload: dict, key: str) -> int | None:
    value = payload.get(key)
    if value is None:
        return None
    if type(value) is not int:
        raise UploadValidationError(S.IPSO_ERR_FIELD_INTEGER_NULL.format(key))
    return value


def _bool(payload: dict, key: str) -> bool:
    value = payload.get(key)
    if type(value) is not bool:
        raise UploadValidationError(S.IPSO_ERR_FIELD_BOOLEAN.format(key))
    return value


def _opt_bool(payload: dict, key: str) -> bool | None:
    value = payload.get(key)
    if value is None:
        return None
    if type(value) is not bool:
        raise UploadValidationError(S.IPSO_ERR_FIELD_BOOLEAN.format(key))
    return value


def _opt_coord_float(payload: dict, key: str) -> float | None:
    value = payload.get(key)
    if value is None:
        return None
    if type(value) not in {int, float}:
        raise UploadValidationError(S.IPSO_ERR_FIELD_NUMBER_NULL.format(key))
    out = coord_float(to_decimal(value, '.'))
    if out is None:
        raise UploadValidationError(S.IPSO_ERR_FIELD_FINITE.format(key))
    return out


def _opt_datetime_string(payload: dict, key: str) -> str:
    value = _opt_str(payload, key)
    if not value:
        return ''
    _parse_photo_taken_at(value)
    return value


def _parse_photo_taken_at(value: str):
    if not value:
        return None
    try:
        out = parse_datetime(value)
    except ValueError:
        out = None
    if out is None or django_timezone.is_naive(out):
        raise UploadValidationError(
            S.IPSO_ERR_FIELD_STRING.format(FIELD_TAKEN_AT)
        )
    return out


def _opt_decimal(payload: dict, key: str) -> Decimal | None:
    value = payload.get(key)
    if value is None:
        return None
    return _decimal(payload, key)


def _decimal(payload: dict, key: str) -> Decimal:
    value = payload.get(key)
    if type(value) not in {int, float, str}:
        raise UploadValidationError(S.IPSO_ERR_FIELD_DECIMAL.format(key))
    dec = to_decimal(value, '.')
    if dec is None:
        raise UploadValidationError(S.IPSO_ERR_FIELD_DECIMAL_FINITE.format(key))
    return dec


def _json_response(
        payload: dict, *, content_type: str,
        cache_control: str = CACHE_NO_STORE,
) -> HttpResponse:
    response = HttpResponse(
        json.dumps(payload, ensure_ascii=False, separators=(',', ':')),
        content_type=content_type,
    )
    apply_cache_control(response, cache_control)
    return response


def _api_json(payload: dict, *, status: int = 200) -> JsonResponse:
    response = JsonResponse(payload, status=status)
    apply_cache_control(response, CACHE_NO_STORE)
    return response
