"""Shared test fixtures."""

import json
import math
import subprocess
import struct
import sys
from datetime import date
from decimal import Decimal
from itertools import count
from pathlib import Path

import pytest
from django.conf import settings as django_settings

from django.core.management import call_command

from apps.base.models import (
    Crew, Eclass, Parcel, Product, Region, Role, Sample, SampleArea,
    SampleGrid, Species, Survey, Tractor, Tree, TreeSample, User,
)
from apps.base.species import initial_botanical_type


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='session', autouse=True)
def localized_template_links():
    """Materialize the same active-locale template aliases as deployment."""
    language = django_settings.LANGUAGE_CODE.split('-', 1)[0]
    subprocess.run(
        [sys.executable, PROJECT_ROOT / 'bin/link-templates.py', f'_{language}'],
        cwd=PROJECT_ROOT,
        check=True,
    )


@pytest.fixture(autouse=True)
def isolated_generated_data(settings, tmp_path):
    """Keep tests from writing generated artifacts into the dev instance."""
    settings.DIGEST_DIR = tmp_path / 'digests'
    settings.OBSERVATION_THUMBNAIL_DIR = tmp_path / 'thumbnails'
    settings.RUNTIME_SNAPSHOT_LOCK_PATH = tmp_path / '.runtime-snapshot.lock'
    settings.GEO_DIR = tmp_path / 'geo'
    settings.SATELLITE_DIR = tmp_path / 'satellite'
    settings.MAP_CONTEXT_DIR = tmp_path / 'map-context'
    settings.TERRAIN_DIR = tmp_path / 'terrain'


@pytest.fixture
def regions(db):
    return [Region.objects.create(name=n) for n in ('Capistrano', 'Fabrizia', 'Serra')]


@pytest.fixture
def eclasses(db):
    items = []
    for name, coppice in [('A', False), ('B', False), ('F', True)]:
        obj, _ = Eclass.objects.get_or_create(name=name, defaults={'coppice': coppice})
        items.append(obj)
    return items


@pytest.fixture
def species(db):
    data = [
        ('Abete', 'Abies alba', 10, Decimal('9.00'), False),
        ('Castagno', 'Castanea sativa', 20, Decimal('9.20'), False),
        ('Acero', 'Acer pseudoplatanus', 60, Decimal('9.50'), True),
        ('Altro', '', 999, Decimal('9.00'), False),
        ('Altra conifera', '', 997, Decimal('9.00'), False),
        ('Altra latifoglia', '', 998, Decimal('10.50'), False),
    ]
    return [Species.objects.create(common_name=c, latin_name=l, sort_order=o,
                                   density=d, minor=m,
                                   botanical_type=initial_botanical_type(c, l))
            for c, l, o, d, m in data]


@pytest.fixture
def tractors(db):
    return [
        Tractor.objects.create(manufacturer='Fiat', model='110-90'),
        Tractor.objects.create(manufacturer='Landini', model='135'),
    ]


@pytest.fixture
def crews(db):
    return [
        Crew.objects.create(name='Alfa'),
        Crew.objects.create(name='Beta'),
    ]


@pytest.fixture
def products(db):
    return [
        Product.objects.create(name='Tronchi'),
        Product.objects.create(name='Cippato'),
    ]


@pytest.fixture
def parcels(db, regions, eclasses):
    return [
        Parcel.objects.create(name='1', region=regions[0], eclass=eclasses[0],
                              area_ha=Decimal('10.5')),
        Parcel.objects.create(name='2', region=regions[0], eclass=eclasses[1],
                              area_ha=Decimal('5.0')),
        Parcel.objects.create(name='1', region=regions[1], eclass=eclasses[0],
                              area_ha=Decimal('8.0')),
    ]


@pytest.fixture
def import_parcel_map(tmp_path):
    def _write(*parcels):
        centers = {}
        features = []
        for index, parcel in enumerate(parcels):
            lon = 16.0 + index
            lat = 38.0 + index
            delta = 0.1
            centers[parcel.id] = {'lat': lat, 'lon': lon}
            ring = [
                [lon - delta, lat - delta],
                [lon + delta, lat - delta],
                [lon + delta, lat + delta],
                [lon - delta, lat + delta],
                [lon - delta, lat - delta],
            ]
            features.append({
                'type': 'Feature',
                'properties': {
                    'layer': parcel.region.name,
                    'name': f'{parcel.region.name}-{parcel.name}',
                },
                'geometry': {'type': 'Polygon', 'coordinates': [ring]},
            })
        path = tmp_path / 'map.geojson'
        path.write_text(json.dumps({
            'type': 'FeatureCollection',
            'features': features,
        }), encoding='utf-8')
        call_command('build_geo', path)
        return centers
    return _write


@pytest.fixture
def admin_user(db):
    return User.objects.create_user(
        username='testadmin', password='testpass123!',
        role=Role.ADMIN,
    )


@pytest.fixture
def writer_user(db):
    return User.objects.create_user(
        username='testwriter', password='testpass123!',
        role=Role.WRITER,
    )


@pytest.fixture
def reader_user(db):
    return User.objects.create_user(
        username='testreader', password='testpass123!',
        role=Role.READER,
    )


@pytest.fixture
def hypso_samples(db, regions, eclasses, species):
    """A survey supporting a clean Abete fit in region 0.

    - region0 / Abete: 12 non-coppice samples on h = a·ln(D) + b.
    - region0 / Castagno: 3 samples (below a typical min_n).
    - one coppice Abete sample that compute_params must exclude.
    """
    a_true, b_true = 7.0, -4.0
    parcel = Parcel.objects.create(
        name='H1', region=regions[0], eclass=eclasses[0],
        area_ha=Decimal('5.0'),
    )
    grid = SampleGrid.objects.create(name='Hypso grid')
    area = SampleArea.objects.create(
        sample_grid=grid, parcel=parcel, number='1', lat=0.0, lon=0.0,
    )
    survey = Survey.objects.create(name='Hypso survey', sample_grid=grid)
    sample = Sample.objects.create(
        sample_area=area, survey=survey, date=date(2024, 9, 15),
    )
    counter = count(1)

    def add(sp, d_cm, coppice=False):
        tree = Tree.objects.create(species=sp, coppice=coppice)
        h = a_true * math.log(d_cm) + b_true
        TreeSample.objects.create(
            sample=sample, tree=tree, parcel=parcel, shoot=0, standard=False,
            number=next(counter), d_cm=d_cm, h_m=Decimal(str(round(h, 2))),
            h_measured=True,
        )

    abete_diam = [8, 10, 12, 15, 18, 20, 24, 28, 32, 36, 40, 45]
    for d in abete_diam:
        add(species[0], d)
    for d in (10, 20, 30):
        add(species[1], d)
    add(species[0], 50, coppice=True)
    return {
        'survey': survey, 'region': regions[0], 'species': species[0],
        'a': a_true, 'b': b_true, 'n_abete': len(abete_diam),
    }


@pytest.fixture
def jpeg_with_exif_gps():
    return _jpeg_with_exif_gps


def _jpeg_with_exif_gps(lat=38.512345, lon=16.123455):
    from test.image_helpers import image_bytes
    lat_ref = b'S' if lat < 0 else b'N'
    lon_ref = b'W' if lon < 0 else b'E'
    tiff = _gps_exif_tiff(abs(lat), abs(lon), lat_ref, lon_ref)
    app1 = b'Exif\0\0' + tiff
    jpeg = image_bytes()
    return (
        jpeg[:2]
        + b'\xff\xe1'
        + (len(app1) + 2).to_bytes(2, 'big')
        + app1
        + jpeg[2:]
    )


def _gps_exif_tiff(lat, lon, lat_ref, lon_ref):
    gps_ifd_offset = 8 + 2 + 12 + 4
    gps_value_offset = gps_ifd_offset + 2 + 4 * 12 + 4
    lat_values = _tiff_rationals(_dms_rationals(lat))
    lon_values = _tiff_rationals(_dms_rationals(lon))
    return b''.join([
        struct.pack('<2sHI', b'II', 42, 8),
        struct.pack('<H', 1),
        _tiff_entry(0x8825, 4, 1, struct.pack('<I', gps_ifd_offset)),
        struct.pack('<I', 0),
        struct.pack('<H', 4),
        _tiff_entry(1, 2, 2, lat_ref + b'\0'),
        _tiff_entry(2, 5, 3, struct.pack('<I', gps_value_offset)),
        _tiff_entry(3, 2, 2, lon_ref + b'\0'),
        _tiff_entry(4, 5, 3, struct.pack('<I', gps_value_offset + len(lat_values))),
        struct.pack('<I', 0),
        lat_values,
        lon_values,
    ])


def _tiff_entry(tag, value_type, count, value):
    return struct.pack('<HHI', tag, value_type, count) + value.ljust(4, b'\0')


def _dms_rationals(value):
    degrees = int(value)
    minutes_float = (value - degrees) * 60
    minutes = int(minutes_float)
    seconds = round((minutes_float - minutes) * 60 * 1_000_000)
    return [(degrees, 1), (minutes, 1), (seconds, 1_000_000)]


def _tiff_rationals(values):
    return b''.join(struct.pack('<II', numerator, denominator)
                    for numerator, denominator in values)


@pytest.fixture
def csv_locale(request):
    """Exercise canonical CSV exports/restores in both supported decimal locales."""
    from django.utils import translation

    with translation.override(request.param):
        yield request.param
