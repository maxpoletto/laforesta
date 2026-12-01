"""Binary-format and API checks independent of the Shapefile reader/writer."""
import struct
from base64 import b64encode
from pathlib import Path

import pytest
from rasterio.crs import CRS

from apps.base.models import MapDrawing
from config import strings as S
from test.test_cartography import import_file


FIXTURES = Path(__file__).with_name('fixtures') / 'shapefile'


def point_record(x, y, kind=1):
    raw = struct.pack('<i2d', kind, x, y)
    if kind == 11:
        raw += struct.pack('<2d', 100, -1e39)
    return raw, [(x, y)]


def path_record(kind, paths):
    points = [p for path in paths for p in path]
    bounds = (min(p[0] for p in points), min(p[1] for p in points),
              max(p[0] for p in points), max(p[1] for p in points))
    offsets, offset = [], 0
    for path in paths:
        offsets.append(offset)
        offset += len(path)
    raw = struct.pack('<i4d2i', kind, *bounds, len(paths), len(points))
    raw += struct.pack(f'<{len(offsets)}i', *offsets)
    raw += b''.join(struct.pack('<2d', *p) for p in points)
    return raw, points


def shape_bytes(kind, records):
    points = [p for _, coordinates in records for p in coordinates] or [(0, 0)]
    bounds = (min(p[0] for p in points), min(p[1] for p in points),
              max(p[0] for p in points), max(p[1] for p in points))
    body = b''.join(struct.pack('>2i', i, len(raw) // 2) + raw
                    for i, (raw, _) in enumerate(records, 1))
    header = struct.pack('>7i', 9994, 0, 0, 0, 0, 0, (100 + len(body)) // 2)
    return header + struct.pack('<2i8d', 1000, kind, *bounds, 0, 0, 0, 0) + body


def projection(epsg):
    return b64encode(CRS.from_epsg(epsg).to_wkt().encode()).decode()


def test_shape_points_use_prj_before_batch_epsg_and_replay_warnings(client, writer_user, regions):
    client.force_login(writer_user)
    data = shape_bytes(1, [point_record(16, 38), (struct.pack('<i', 0), []), point_record(17, 39)])
    response = import_file(client, regions[0], 'shp', data, prj=projection(4326), epsg='3857', nonce='shape-replay')
    assert response.status_code == 200, response.content
    assert MapDrawing.objects.get().parts == [
        {'type': 'Point', 'coordinates': [16, 38]}, {'type': 'Point', 'coordinates': [17, 39]},
    ]
    assert response.json()['warnings'] == [S.CARTOGRAPHY_SHAPE_NULL_RECORDS.format(1)]
    replay = import_file(client, regions[0], 'shp', data, prj=projection(4326), epsg='3857', nonce='shape-replay')
    assert replay.json() == response.json()
    conflict = import_file(client, regions[0], 'shp', data, prj=projection(3857), epsg='3857', nonce='shape-replay')
    assert conflict.status_code == 409
    assert MapDrawing.objects.count() == 1


@pytest.mark.parametrize('with_prj', [False, True])
def test_shape_imports_scottish_positions(client, writer_user, regions, with_prj):
    client.force_login(writer_user)
    data = (FIXTURES / 'scotland-point.shp').read_bytes()
    values = {'epsg': '32630'}
    if with_prj:
        values = {'prj': b64encode((FIXTURES / 'scotland-point.prj').read_bytes()).decode(), 'epsg': '3857'}
    response = import_file(client, regions[0], 'shp', data, **values)
    assert response.status_code == 200, response.content
    assert MapDrawing.objects.get().parts[0]['coordinates'] == pytest.approx([-4.32, 57.48], abs=1e-8)


def test_shape_preserves_polygon_holes_and_disconnected_pieces(client, writer_user, regions):
    client.force_login(writer_user)
    # Shapefile exteriors are clockwise and holes counterclockwise.
    outer = [[16, 38], [16, 39], [17, 39], [17, 38], [16, 38]]
    hole = [[16.2, 38.2], [16.8, 38.2], [16.8, 38.8], [16.2, 38.8], [16.2, 38.2]]
    island = [[18, 38], [18, 39], [19, 39], [19, 38], [18, 38]]
    data = shape_bytes(5, [path_record(5, [outer, hole, island])])
    response = import_file(client, regions[0], 'shp', data, prj=projection(4326))
    assert response.status_code == 200, response.content
    assert MapDrawing.objects.get().parts == [
        {'type': 'Polygon', 'coordinates': [outer, hole]}, {'type': 'Polygon', 'coordinates': [island]},
    ]


def test_shape_preserves_separate_lines_and_ignores_elevation_with_warning(client, writer_user, regions):
    client.force_login(writer_user)
    lines = [[[16, 38], [17, 39]], [[18, 38], [19, 39]]]
    response = import_file(client, regions[0], 'shp', shape_bytes(3, [path_record(3, lines)]), prj=projection(4326))
    assert response.status_code == 200, response.content
    assert MapDrawing.objects.get().parts == [{'type': 'LineString', 'coordinates': line} for line in lines]
    data = shape_bytes(11, [point_record(16, 38, kind=11)])
    response = import_file(client, regions[0], 'shp', data, prj=projection(4326))
    assert response.status_code == 200, response.content
    assert MapDrawing.objects.get(pk=response.json()['drawing_id']).parts == [{'type': 'Point', 'coordinates': [16, 38]}]
    assert response.json()['warnings'] == [S.CARTOGRAPHY_SHAPE_EXTRA_DIMENSIONS]


def test_shape_multipoints_and_null_only_datasets(client, writer_user, regions):
    client.force_login(writer_user)
    points = [[16, 38], [17, 39]]
    raw = struct.pack('<i4di', 8, 16, 38, 17, 39, 2)
    raw += b''.join(struct.pack('<2d', *point) for point in points)
    response = import_file(client, regions[0], 'shp', shape_bytes(8, [(raw, points)]), prj=projection(4326))
    assert response.status_code == 200, response.content
    assert MapDrawing.objects.get().parts == [{'type': 'Point', 'coordinates': point} for point in points]
    response = import_file(client, regions[0], 'shp', shape_bytes(0, [(struct.pack('<i', 0), [])]), prj=projection(4326))
    assert response.status_code == 400
    assert MapDrawing.objects.count() == 1


def test_shape_reports_recovered_ring_orientation(client, writer_user, regions):
    client.force_login(writer_user)
    ring = [[16, 38], [17, 38], [17, 39], [16, 39], [16, 38]]
    response = import_file(client, regions[0], 'shp', shape_bytes(5, [path_record(5, [ring])]), prj=projection(4326))
    assert response.status_code == 200, response.content
    assert MapDrawing.objects.get().parts == [{'type': 'Polygon', 'coordinates': [ring]}]
    assert response.json()['warnings'] == [S.CARTOGRAPHY_SHAPE_RING_REVIEW.format(1)]


@pytest.mark.parametrize('bad_offsets', [[1, 2], [0, 0], [0, 1000], [0, -1]])
def test_shape_rejects_part_offsets_that_could_drop_vertices(client, writer_user, regions, bad_offsets):
    client.force_login(writer_user)
    raw, points = path_record(3, [[[16, 38], [17, 39]], [[18, 38], [19, 39]]])
    raw = bytearray(raw)
    struct.pack_into('<2i', raw, 44, *bad_offsets)
    response = import_file(client, regions[0], 'shp', shape_bytes(3, [(bytes(raw), points)]), prj=projection(4326))
    assert response.status_code == 400
    assert not MapDrawing.objects.exists()


@pytest.mark.parametrize('values', [
    {}, {'prj': b64encode(b'not a projection').decode()}, {'epsg': '4978'}, {'epsg': '999999'},
    {'prj': {'path': '/tmp/untrusted.prj'}},
])
def test_shape_requires_a_valid_horizontal_crs(client, writer_user, regions, values):
    client.force_login(writer_user)
    response = import_file(client, regions[0], 'shp', shape_bytes(1, [point_record(16, 38)]), **values)
    assert response.status_code == 400
    assert not MapDrawing.objects.exists()


@pytest.mark.parametrize('damage', [
    'truncated', 'signature', 'version', 'length', 'negative-record', 'short-record',
    'wrong-type', 'header-type', 'nonfinite', 'trailing-bytes', 'unsupported',
])
def test_bad_shape_records_do_not_partially_import(client, writer_user, regions, damage):
    client.force_login(writer_user)
    data = bytearray(shape_bytes(1, [point_record(16, 38), point_record(17, 39)]))
    if damage == 'truncated':
        data = data[:-1]
    elif damage == 'signature':
        struct.pack_into('>i', data, 0, 1)
    elif damage == 'version':
        struct.pack_into('<i', data, 28, 1)
    elif damage == 'length':
        struct.pack_into('>i', data, 24, 50)
    elif damage == 'negative-record':
        struct.pack_into('>i', data, 132, -1)
    elif damage == 'short-record':
        struct.pack_into('>i', data, 132, 2)
    elif damage == 'wrong-type':
        struct.pack_into('<i', data, 136, 3)
    elif damage == 'header-type':
        struct.pack_into('<i', data, 32, 3)
    elif damage == 'nonfinite':
        struct.pack_into('<d', data, 140, float('inf'))
    elif damage == 'trailing-bytes':
        data += b'BAD!'
    else:
        struct.pack_into('<i', data, 32, 31)
        struct.pack_into('<i', data, 108, 31)
    response = import_file(client, regions[0], 'shp', bytes(data), prj=projection(4326))
    assert response.status_code == 400
    assert not MapDrawing.objects.exists()
