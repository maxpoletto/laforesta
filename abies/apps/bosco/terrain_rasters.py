"""One windowed numerical DTM, hillshade and tile pipeline for all sources."""
import hashlib
import json
import math
from contextlib import ExitStack

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.shutil import copy as copy_raster
from rasterio.transform import from_bounds, rowcol, xy
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform, transform_bounds, transform_geom
from rasterio.windows import Window, bounds as window_bounds, get_data_window, union

from apps.base.geodesy import distance_m
from apps.bosco import terrain_storage as storage
from config.constants import TERRAIN_PIPELINE_VERSION

WEB_HALF = math.pi * 6378137
PIPELINE = TERRAIN_PIPELINE_VERSION
BLOCK = 512


def describe(path, crs=None):
    with rasterio.open(path) as src:
        if (src.driver != 'GTiff' or src.count != 1 or min(src.shape) < 3 or src.width * src.height > 500_000_000
                or any(height * width > 16_000_000 for height, width in src.block_shapes)):
            raise ValueError('Expected a bounded single-band GeoTIFF DTM')
        system = crs or src.crs
        if not system:
            raise ValueError('Raster CRS is missing')
        bounds = transform_bounds(system, 'EPSG:4326', *src.bounds)
        if not all(math.isfinite(value) for value in bounds) or not (-180 <= bounds[0] < bounds[2] <= 180
                and -85 < bounds[1] < bounds[3] < 85):
            raise ValueError('Invalid raster extent')
        col, row = src.width / 2, src.height / 2
        x, y = xy(src.transform, [row, row, row + 1], [col, col + 1, col], offset='ul')
        lon, lat = transform(system, 'EPSG:4326', x, y)
        spacing = [distance_m(lat[0], lon[0], lat[i], lon[i]) for i in (1, 2)]
        resolution = math.sqrt(spacing[0] * spacing[1])
        if not .05 <= resolution <= 1000:
            raise ValueError('Invalid DTM pixel spacing')
        valid = total = 0
        for row in range(0, src.height, BLOCK):
            for col in range(0, src.width, BLOCK):
                window = Window(col, row, min(BLOCK, src.width - col), min(BLOCK, src.height - row))
                values = src.read(1, window=window, masked=True).astype('float32').filled(np.nan)
                valid += int(np.isfinite(values).sum())
                total += values.size
        if not valid:
            raise ValueError('DTM contains no valid elevations')
        return {'crs': str(system), 'bounds': list(bounds), 'spacing': spacing,
                'resolution': resolution, 'nodata': src.nodata if src.nodata is not None and math.isfinite(src.nodata) else None,
                'coverage': valid / total}


def cache_key(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def prepare(item):
    from django.conf import settings
    key = cache_key([item['source'], item.get('crs'), item.get('nodata'), PIPELINE])
    path = settings.TERRAIN_DIR / 'prepared' / f'{key}.tif'
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with storage.staging() as stage:
        candidate = stage / 'prepared.tif'
        copy_raster(storage.source_path(item['source']), candidate, driver='GTiff',
                    tiled=True, blockxsize=256, blockysize=256, compress='deflate')
        with rasterio.open(candidate, 'r+') as dst:
            if item.get('crs'):
                dst.crs = item['crs']
            if item.get('nodata') is not None:
                dst.nodata = item['nodata']
            factors = [value for value in (2, 4, 8, 16, 32) if min(dst.shape) // value >= 1]
            dst.build_overviews(factors, Resampling.average)
        storage.sync_tree(stage)
        candidate.replace(path)
        storage.sync_parents(path.parent)
    return path


def metric_crs(bounds):
    longitude, latitude = (bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2
    zone = min(60, max(1, int((longitude + 180) / 6) + 1))
    return f'EPSG:{(32600 if latitude >= 0 else 32700) + zone}'


def mosaic_path(items, bounds):
    from django.conf import settings
    key = cache_key(['mosaic', numerical_sources(items), bounds, PIPELINE])
    return settings.TERRAIN_DIR / 'prepared' / f'{key}.tif'


def numerical_sources(items):
    """Retain source interpretation and priority, excluding presentation metadata."""
    return [{**{key: item.get(key) for key in ('source', 'crs', 'nodata', 'bounds', 'resolution', 'spacing')},
             'metadata': {'priority': item.get('metadata', {}).get('priority', 0)}}
            for item in sorted(items, key=lambda item: item.get('metadata', {}).get('priority', 0), reverse=True)]


def source_credits(items):
    return {'source': ', '.join(sorted({item.get('metadata', {}).get('provider', '') for item in items})),
            'attribution': ', '.join(sorted({' · '.join(filter(None, (
                item.get('metadata', {}).get('provider'), item.get('metadata', {}).get('reference')))) for item in items}))}


def sample_elevations(items, bounds, positions):
    """Bounded local reads; never build a raster or fetch data in a web request."""
    path = mosaic_path(items, bounds)
    sources = ([{'path': path}] if path.is_file() else
               [{**item, 'path': storage.source_path(item['source'])} for item in sorted(
                   items, key=lambda item: item.get('metadata', {}).get('priority', 0), reverse=True)])
    values = np.full(len(positions), np.nan)
    for item in sources:
        missing = np.flatnonzero(~np.isfinite(values))
        if not missing.size:
            break
        with rasterio.open(item['path']) as source:
            lon, lat = zip(*(positions[index] for index in missing))
            x, y = transform('EPSG:4326', item.get('crs') or source.crs, lon, lat)
            rows, cols = (np.asarray(axis) for axis in rowcol(source.transform, x, y))
            inside = (rows >= 0) & (rows < source.height) & (cols >= 0) & (cols < source.width)
            if not inside.any():
                continue
            samples = np.ma.concatenate(list(source.sample(zip(np.asarray(x)[inside], np.asarray(y)[inside]),
                                                          indexes=1, masked=True)))
            incoming = samples.astype('float64').filled(np.nan)
            if item.get('nodata') is not None:
                incoming[incoming == item['nodata']] = np.nan
            values[missing[inside]] = incoming
    return values


def mosaic(items, bounds):
    path = mosaic_path(items, bounds)
    spacing = min(min(item['spacing']) for item in items)
    if path.is_file():
        return path, spacing
    path.parent.mkdir(parents=True, exist_ok=True)
    crs = metric_crs(bounds)
    west, south, east, north = transform_bounds('EPSG:4326', crs, *bounds)
    halo = 3 * spacing
    extent = (math.floor((west - halo) / spacing) * spacing,
              math.floor((south - halo) / spacing) * spacing,
              math.ceil((east + halo) / spacing) * spacing,
              math.ceil((north + halo) / spacing) * spacing)
    if (extent[2] - extent[0]) * (extent[3] - extent[1]) / spacing ** 2 > 500_000_000:
        raise ValueError('Terrain processing area exceeds 500 million cells')
    width = round((extent[2] - extent[0]) / spacing)
    height = round((extent[3] - extent[1]) / spacing)
    grid = from_bounds(*extent, width, height)
    with storage.staging() as stage, ExitStack() as stack:
        sources = []
        # Explicit source priority is captured by the immutable dataset metadata.
        ordered = sorted(items, key=lambda item: item.get('metadata', {}).get('priority', 0), reverse=True)
        for item in ordered:
            src = stack.enter_context(rasterio.open(prepare(item)))
            # Warp directly onto the shared grid. Independently aligned source
            # grids can leave a one-cell NoData seam when merged a second time.
            warped = stack.enter_context(WarpedVRT(src, crs=crs, transform=grid, width=width, height=height,
                                                   dtype='float32', nodata=float('nan'),
                                                   resampling=Resampling.bilinear))
            sources.append((warped, transform_bounds(src.crs, crs, *src.bounds)))
        destination = stage / 'mosaic.tif'
        with rasterio.open(destination, 'w', driver='GTiff', width=width, height=height, count=1,
                           crs=crs, transform=grid, nodata=float('nan'), dtype='float32',
                           tiled=True, blockxsize=256, blockysize=256, compress='deflate') as output:
            for row in range(0, height, BLOCK):
                for col in range(0, width, BLOCK):
                    window = Window(col, row, min(BLOCK, width - col), min(BLOCK, height - row))
                    left, bottom, right, top = window_bounds(window, grid)
                    values = np.full((int(window.height), int(window.width)), np.nan, dtype='float32')
                    for warped, (west, south, east, north) in sources:
                        if left >= east or right <= west or bottom >= north or top <= south:
                            continue
                        incoming = warped.read(1, window=window)
                        np.copyto(values, incoming, where=~np.isfinite(values) & np.isfinite(incoming))
                        if np.isfinite(values).all():
                            break
                    output.write(values, 1, window=window)
        storage.sync_tree(stage)
        destination.replace(path)
        storage.sync_parents(path.parent)
    return path, spacing


def shade(elevation, spacing):
    north, east = np.gradient(elevation, -spacing, spacing)
    altitude, azimuth = math.radians(45), math.radians(315)
    light = (math.sin(altitude) - math.cos(altitude) * (
        math.sin(azimuth) * east + math.cos(azimuth) * north
    )) / np.sqrt(1 + east ** 2 + north ** 2)
    valid = np.isfinite(elevation) & np.isfinite(light)
    pixels = np.zeros(elevation.shape, dtype='uint8')
    pixels[valid] = 1 + np.rint(254 * np.clip(light[valid], 0, 1)).astype('uint8')
    return pixels


def native_zoom(resolution, latitude):
    if resolution <= 2:
        return 20
    return max(0, min(20, math.ceil(math.log2(156543.033928 * math.cos(math.radians(latitude)) / resolution))))


def tile_range(bounds, zoom):
    west, south, east, north = transform_bounds('EPSG:4326', 'EPSG:3857', *bounds)
    unit = 2 * WEB_HALF / 2 ** zoom
    return (range(max(0, int((west + WEB_HALF) // unit)), min(2 ** zoom, math.ceil((east + WEB_HALF) / unit))),
            range(max(0, int((WEB_HALF - north) // unit)), min(2 ** zoom, math.ceil((WEB_HALF - south) / unit))))


def write_thumbnail(source, destination):
    extent = None
    for _, window in source.block_windows(1):
        valid = get_data_window(source.read(1, window=window, masked=True))
        if valid.width and valid.height:
            valid = Window(window.col_off + valid.col_off, window.row_off + valid.row_off,
                           valid.width, valid.height)
            extent = union(extent, valid) if extent is not None else valid
    preview = source.read(1, window=extent, out_shape=(64, 64), resampling=Resampling.average)
    Image.fromarray(np.dstack((preview, np.where(preview > 0, 255, 0).astype('uint8')))).save(destination)


def build_layer(items, bounds, stage, key, progress=lambda: None):
    mosaic_path, spacing = mosaic(items, bounds)
    work = stage / f'.shade-{key}.tif'
    valid = total = 0
    with rasterio.open(mosaic_path) as source:
        west, south, east, north = bounds
        footprint = transform_geom('EPSG:4326', source.crs, {'type': 'Polygon', 'coordinates': [[
            [west, south], [east, south], [east, north], [west, north], [west, south],
        ]]})
        profile = {**source.profile, 'dtype': 'uint8', 'nodata': 0, 'count': 1}
        with rasterio.open(work, 'w', **profile) as output:
            for row in range(0, source.height, BLOCK):
                for col in range(0, source.width, BLOCK):
                    width, height = min(BLOCK, source.width - col), min(BLOCK, source.height - row)
                    values = source.read(1, window=Window(col - 1, row - 1, width + 2, height + 2),
                                         boundless=True, fill_value=float('nan'))
                    pixels = shade(values, spacing)[1:-1, 1:-1]
                    core = Window(col, row, width, height)
                    output.write(pixels, 1, window=core)
                    inside = geometry_mask([footprint], (height, width), source.window_transform(core), invert=True)
                    valid += int((np.isfinite(values[1:-1, 1:-1]) & inside).sum())
                    total += int(inside.sum())
                progress()
    resolution = float(np.mean([item['resolution'] for item in items]))
    zoom = native_zoom(resolution, (bounds[1] + bounds[3]) / 2)
    web_bounds = transform_bounds('EPSG:4326', 'EPSG:3857', *bounds)
    with rasterio.open(work) as shaded:
        for level in range(zoom + 1):
            xs, ys = tile_range(bounds, level)
            size = 2 * WEB_HALF / 2 ** level
            width, height = len(xs) * 256, len(ys) * 256
            grid = (xs.start * size - WEB_HALF, WEB_HALF - ys.stop * size,
                    xs.stop * size - WEB_HALF, WEB_HALF - ys.start * size)
            with WarpedVRT(shaded, crs='EPSG:3857', width=width, height=height,
                           transform=from_bounds(*grid, width, height), nodata=0,
                           resampling=Resampling.bilinear) as web:
                for x in xs:
                    for y in ys:
                        extent = (x * size - WEB_HALF, WEB_HALF - (y + 1) * size,
                                  (x + 1) * size - WEB_HALF, WEB_HALF - y * size)
                        # Every level has its own output grid. Reads stay
                        # bounded even when the virtual grid is very large.
                        pixels = web.read(1, window=Window((x - xs.start) * 256, (y - ys.start) * 256, 256, 256))
                        px = extent[0] + (np.arange(256) + .5) * size / 256
                        py = extent[3] - (np.arange(256) + .5) * size / 256
                        inside = ((py[:, None] >= web_bounds[1]) & (py[:, None] <= web_bounds[3])
                                  & (px[None, :] >= web_bounds[0]) & (px[None, :] <= web_bounds[2]))
                        pixels[~inside] = 0
                        gray_alpha = np.dstack((pixels, np.where(pixels > 0, 255, 0).astype('uint8')))
                        path = stage / 'hillshade' / key / str(level) / str(x) / f'{y}.png'
                        path.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(gray_alpha).save(path)
                    progress()
        write_thumbnail(shaded, stage / f'thumbnail-{key}.png')
    work.unlink()
    return {'key': key, 'resolution': resolution, 'nativeZoom': zoom, 'bounds': bounds,
            'coverage': valid / total if total else 0, **source_credits(items)}
