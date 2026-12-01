"""Read drawing files and locate the measured positions of a tree survey."""

import json
import re
from base64 import b64decode
from collections import Counter, defaultdict
from io import BytesIO
from math import isfinite
from struct import error as StructError, unpack_from
from xml.etree import ElementTree

import shapefile
from django.db.models import Count
from rasterio._err import CPLE_BaseError
from rasterio.crs import CRS
from rasterio.errors import RasterioError
from rasterio.warp import transform

from apps.base.models import Sample, TreeSample
from apps.impostazioni.drawing_geometry import checked_parts
from config import strings as S


_DXF_TEXT_TYPES = {'TEXT', 'MTEXT', 'ATTRIB', 'ATTDEF'}
_DXF_ANNOTATIONS = _DXF_TEXT_TYPES | {'CIRCLE', 'DIMENSION'}


def _xy(values, depth):
    if not isinstance(values, (list, tuple)):
        raise ValueError
    if depth == 0:
        if len(values) < 2:
            raise ValueError
        return list(values[:2])
    return [_xy(value, depth - 1) for value in values]


def _geojson_parts(value):
    if not isinstance(value, dict):
        raise ValueError
    kind = value.get('type')
    crs = value.get('crs')
    wgs84_names = ('CRS84', 'urn:ogc:def:crs:OGC:1.3:CRS84', 'EPSG:4326', 'urn:ogc:def:crs:EPSG::4326')
    if crs is not None and not any(crs == {'type': 'name', 'properties': {'name': name}} for name in wgs84_names):
        raise ValueError
    if kind == 'Feature':
        if value.get('geometry') is not None:
            yield from _geojson_parts(value['geometry'])
    elif kind in ('FeatureCollection', 'GeometryCollection'):
        collection = value.get('features' if kind == 'FeatureCollection' else 'geometries')
        if not isinstance(collection, list):
            raise ValueError
        for member in collection:
            yield from _geojson_parts(member)
    elif kind in ('Point', 'LineString', 'Polygon', 'MultiPoint', 'MultiLineString', 'MultiPolygon'):
        single = kind.removeprefix('Multi')
        depth = ('Point', 'LineString', 'Polygon').index(single)
        coordinates = value.get('coordinates')
        if single == kind:
            coordinates = [coordinates]
        if not isinstance(coordinates, list):
            raise ValueError
        for component in coordinates:
            yield {'type': single, 'coordinates': _xy(component, depth)}
    else:
        raise ValueError


def _gpx_position(node):
    return [float(node.attrib['lon']), float(node.attrib['lat'])]


def _gpx_path(nodes):
    points = [_gpx_position(node) for node in nodes]
    if len(points) == 1:
        yield {'type': 'Point', 'coordinates': points[0]}
    elif points:
        yield {'type': 'LineString', 'coordinates': points}


def _gpx_parts(text):
    if '<!DOCTYPE' in text.upper():
        raise ValueError
    root = ElementTree.fromstring(text)
    if root.tag.rsplit('}', 1)[-1] != 'gpx':
        raise ValueError
    for node in root:
        kind = node.tag.rsplit('}', 1)[-1]
        if kind == 'wpt':
            yield {'type': 'Point', 'coordinates': _gpx_position(node)}
        elif kind == 'rte':
            yield from _gpx_path(node.findall('{*}rtept'))
        elif kind == 'trk':
            for segment in node.findall('{*}trkseg'):
                yield from _gpx_path(segment.findall('{*}trkpt'))


def _dxf_entities(text, section='ENTITIES'):
    lines = iter(text.splitlines())
    pairs = ((int(code), value.strip()) for code, value in zip(lines, lines, strict=True))
    for pair in pairs:
        if pair == (0, 'SECTION') and next(pairs, None) == (2, section):
            break
    else:
        if section == 'ENTITIES':
            raise ValueError
        return
    kind = None
    fields = defaultdict(list)
    for code, value in pairs:
        if code:
            fields[code].append(value)
            continue
        if kind:
            yield kind, fields
        if value == 'ENDSEC':
            return
        kind, fields = value, defaultdict(list)
    raise ValueError


def _dxf_annotation_blocks(text):
    """Count ignored entity types in blocks containing only annotations."""
    blocks, name = {}, None
    for kind, fields in _dxf_entities(text, 'BLOCKS'):
        if kind == 'BLOCK':
            if name is not None:
                raise ValueError
            name = fields[2][0].casefold()
            if not name or name in blocks:
                raise ValueError
            blocks[name] = []
        elif name is None:
            raise ValueError
        elif kind == 'ENDBLK':
            name = None
        else:
            blocks[name].append(kind)
    if name is not None:
        raise ValueError
    return {name: Counter(kinds) for name, kinds in blocks.items()
            if kinds and set(kinds) <= _DXF_ANNOTATIONS}


def _dxf_flag(fields):
    return int(fields.get(70, [0])[0])


def _dxf_xy(fields):
    return [float(fields[10][0]), float(fields[20][0])]


def _dxf_planar(fields):
    if any(float(fields.get(code, [default])[0]) != default
           for code, default in ((210, 0), (220, 0), (230, 1))):
        raise ValueError(S.CARTOGRAPHY_DXF_UNSUPPORTED)
    if any(float(value) for value in fields.get(42, ())):
        raise ValueError(S.CARTOGRAPHY_DXF_UNSUPPORTED)


def _dxf_skip_attributes(entities):
    count = 0
    for kind, _ in entities:
        if kind == 'SEQEND':
            return count
        if kind != 'ATTRIB':
            break
        count += 1
    raise ValueError


def _dxf_path(points, closed):
    if len(points) < 2:
        raise ValueError
    if not closed:
        return {'type': 'LineString', 'coordinates': points}
    if points[0] != points[-1]:
        points.append(points[0].copy())
    return {'type': 'Polygon', 'coordinates': [points]}


def _epsg_crs(epsg, message):
    if not isinstance(epsg, str) or not re.fullmatch(r'[0-9]{1,6}', epsg.strip()):
        raise ValueError(message)
    try:
        crs = CRS.from_epsg(int(epsg))
    except (ValueError, RasterioError):
        raise ValueError(message) from None
    if not (crs.is_geographic or crs.is_projected):
        raise ValueError(message)
    return crs


def _project_positions(positions, crs):
    if not positions:
        return
    # PROJ wraps some longitudes by subtracting full turns. Keep the
    # coordinates within terrestrial scales before passing them to PROJ.
    limit = 1e9 / crs.linear_units_factor[1] if crs.is_projected else 400
    if not all(isfinite(value) and abs(value) <= limit for point in positions for value in point):
        raise ValueError
    xs, ys = zip(*positions, strict=True)
    lons, lats = transform(crs, 'EPSG:4326', xs, ys)
    for point, lon, lat in zip(positions, lons, lats, strict=True):
        point[:] = [lon, lat]


def _dxf_parts(text, epsg):
    crs = _epsg_crs(epsg, S.CARTOGRAPHY_DXF_CRS_REQUIRED)
    parts, positions = [], []
    ignored = Counter()
    annotation_blocks = _dxf_annotation_blocks(text)
    entities = _dxf_entities(text)
    for kind, fields in entities:
        if fields.get(67) == ['1']:
            continue
        if kind in _DXF_ANNOTATIONS:
            ignored[kind] += 1
            continue
        if kind == 'INSERT':
            annotations = annotation_blocks.get(fields.get(2, [''])[0].casefold())
            if annotations is None:
                ignored['INSERT'] += 1
            else:
                ignored.update(annotations)
            if int(fields.get(66, [0])[0]) == 1:
                ignored['ATTRIB'] += _dxf_skip_attributes(entities)
            continue
        _dxf_planar(fields)
        if kind == 'POINT':
            point = _dxf_xy(fields)
            parts.append({'type': 'Point', 'coordinates': point})
            positions.append(point)
            continue
        if kind == 'LINE':
            points = [_dxf_xy(fields), [float(fields[11][0]), float(fields[21][0])]]
        elif kind == 'LWPOLYLINE':
            points = [[float(x), float(y)] for x, y in zip(fields[10], fields[20], strict=True)]
            if len(points) != int(fields[90][0]):
                raise ValueError
        elif kind == 'POLYLINE':
            if _dxf_flag(fields) & ~129:
                raise ValueError(S.CARTOGRAPHY_DXF_UNSUPPORTED)
            points = []
            for item, vertex in entities:
                if item == 'SEQEND':
                    break
                if item != 'VERTEX' or _dxf_flag(vertex):
                    raise ValueError(S.CARTOGRAPHY_DXF_UNSUPPORTED)
                _dxf_planar(vertex)
                points.append(_dxf_xy(vertex))
            else:
                raise ValueError
        else:
            raise ValueError(S.CARTOGRAPHY_DXF_UNSUPPORTED)
        closed = kind != 'LINE' and (bool(_dxf_flag(fields) & 1) or points[0] == points[-1])
        part = _dxf_path(points, closed)
        parts.append(part)
        positions.extend(points)
    _project_positions(positions, crs)
    counts = (
        (sum(ignored[kind] for kind in _DXF_TEXT_TYPES), S.CARTOGRAPHY_DXF_IGNORED_TEXT),
        (ignored['CIRCLE'], S.CARTOGRAPHY_DXF_IGNORED_CIRCLES),
        (ignored['DIMENSION'], S.CARTOGRAPHY_DXF_IGNORED_DIMENSIONS),
        (ignored['INSERT'], S.CARTOGRAPHY_DXF_IGNORED_BLOCKS),
    )
    return parts, [label.format(count) for count, label in counts if count]


def _shape_parts(data, body):
    prj = b64decode(body.get('prj') or '', validate=True).decode('utf-8-sig').strip()
    if prj:
        try:
            if len(prj) > 65536:
                raise ValueError
            crs = CRS.from_wkt(prj)
            if not (crs.is_geographic or crs.is_projected):
                raise ValueError
        except (ValueError, RasterioError):
            raise ValueError(S.CARTOGRAPHY_SHAPE_CRS_INVALID) from None
    else:
        crs = _epsg_crs(body.get('epsg'), S.CARTOGRAPHY_SHAPE_CRS_REQUIRED)
    # Bound every record before passing it to the reader; reject truncation
    # and bogus lengths rather than accepting a partially read dataset.
    if (len(data) < 100 or unpack_from('>i', data)[0] != 9994
            or unpack_from('<i', data, 28)[0] != 1000
            or unpack_from('>i', data, 24)[0] * 2 != len(data)):
        raise ValueError
    offset = 100
    while offset < len(data):
        number, words = unpack_from('>2i', data, offset)
        if number <= 0 or words < 2 or offset + 8 + 2 * words > len(data):
            raise ValueError
        offset += 8 + 2 * words
    parts, nulls, rings = [], 0, 0
    with shapefile.Reader(shp=BytesIO(data)) as reader:
        # Point, polyline, polygon and multipoint, including their Z/M variants.
        if reader.shapeType not in {0, 1, 3, 5, 8, 11, 13, 15, 18, 21, 23, 25, 28}:
            raise ValueError(S.CARTOGRAPHY_SHAPE_UNSUPPORTED)
        for item in reader.iterShapes():
            if item.shapeType == shapefile.NULL:
                nulls += 1
                continue
            if item.shapeType % 10 in (3, 5):
                offsets = list(item.parts)
                if (not offsets or offsets[0] != 0 or offsets != sorted(set(offsets))
                        or offsets[-1] >= len(item.points)):
                    raise ValueError
            parts.extend(_geojson_parts(item.__geo_interface__))
            rings += bool(getattr(item, '_errors', None))
        extra_dimensions = reader.shapeType > 8
    positions = []
    for part in parts:
        coords = part['coordinates']
        positions.extend([coords] if part['type'] == 'Point' else coords if part['type'] == 'LineString'
                         else [point for ring in coords for point in ring])
    _project_positions(positions, crs)
    warnings = []
    if nulls:
        warnings.append(S.CARTOGRAPHY_SHAPE_NULL_RECORDS.format(nulls))
    if extra_dimensions:
        warnings.append(S.CARTOGRAPHY_SHAPE_EXTRA_DIMENSIONS)
    if rings:
        warnings.append(S.CARTOGRAPHY_SHAPE_RING_REVIEW.format(rings))
    return parts, warnings


def file_parts(body):
    fmt = body.get('format')
    if fmt not in ('geojson', 'gpx', 'dxf', 'shp'):
        raise ValueError(S.CARTOGRAPHY_FILE_INVALID)
    try:
        data = b64decode(body.get('file', ''), validate=True)
        warnings = []
        if fmt == 'shp':
            parts, warnings = _shape_parts(data, body)
        elif fmt == 'geojson':
            text = data.decode('utf-8-sig')
            parts = list(_geojson_parts(json.loads(text)))
        elif fmt == 'gpx':
            parts = list(_gpx_parts(data.decode('utf-8-sig')))
        else:
            parts, warnings = _dxf_parts(data.decode('utf-8-sig'), body.get('epsg'))
        return checked_parts(parts), warnings
    except (ElementTree.ParseError, KeyError, IndexError, TypeError, ValueError,
            OverflowError, RecursionError, RasterioError, CPLE_BaseError, StructError,
            shapefile.ShapefileException, shapefile.GeoJSON_Error, shapefile.RingSamplingError) as exc:
        if str(exc) in (S.CARTOGRAPHY_DXF_CRS_REQUIRED, S.CARTOGRAPHY_DXF_UNSUPPORTED,
                        S.CARTOGRAPHY_SHAPE_CRS_REQUIRED, S.CARTOGRAPHY_SHAPE_CRS_INVALID,
                        S.CARTOGRAPHY_SHAPE_UNSUPPORTED):
            raise
        raise ValueError(S.CARTOGRAPHY_FILE_INVALID) from None


def _trees(region_id):
    return TreeSample.objects.filter(sample__survey__sample_grid__isnull=True, parcel__region_id=region_id,
                                     lon__range=(-180, 180), lat__range=(-90, 90))


def _plots(region_id):
    return Sample.objects.filter(survey__sample_grid__isnull=False, sample_area__parcel__region_id=region_id,
                                 sample_area__lon__range=(-180, 180), sample_area__lat__range=(-90, 90))


def surveys_with_positions(region_id):
    trees = _trees(region_id).values('sample__survey_id', 'sample__survey__name').annotate(
        count=Count('tree_id', distinct=True))
    plots = _plots(region_id).values('survey_id', 'survey__name').annotate(count=Count('id'))
    return sorted([
        *({'id': row['sample__survey_id'], 'name': row['sample__survey__name'],
           'structured': False, 'count': row['count']} for row in trees),
        *({'id': row['survey_id'], 'name': row['survey__name'],
           'structured': True, 'count': row['count']} for row in plots),
    ], key=lambda row: row['name'].casefold())


def survey_parts(survey, region_id):
    if survey.sample_grid_id:
        rows = _plots(region_id).filter(survey=survey).order_by('sample_area_id').values_list(
            'sample_area__lon', 'sample_area__lat', 'sample_area__note')
        parts = [{'type': 'Point', 'coordinates': [lon, lat], 'fixes': [[None, note]]}
                 for lon, lat, note in rows.iterator()]
    else:
        rows = _trees(region_id).filter(sample__survey=survey).order_by('pk').values_list(
            'tree_id', 'lon', 'lat', 'acc_m', 'note')
        parts, seen = [], set()
        for tree_id, lon, lat, accuracy, note in rows.iterator():
            if tree_id in seen:
                continue
            seen.add(tree_id)
            accuracy = accuracy if accuracy is not None and accuracy >= 0 else None
            parts.append({'type': 'Point', 'coordinates': [lon, lat], 'fixes': [[accuracy, note]]})
    if not parts:
        raise ValueError(S.CARTOGRAPHY_SURVEY_NO_POINTS)
    return checked_parts(parts)
