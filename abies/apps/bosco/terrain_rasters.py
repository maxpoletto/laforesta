"""One windowed numerical DTM, hillshade and tile pipeline for all sources."""
import hashlib
import json
import math
from contextlib import ExitStack

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.shutil import copy as copy_raster
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform, transform_bounds
from rasterio.windows import Window

from apps.base.geodesy import distance_m
from apps.bosco import terrain_storage as storage

WEB_HALF = math.pi * 6378137
PIPELINE = 1
BLOCK = 512


def describe(path, crs=None):
    with rasterio.open(path) as src:
        if src.driver != 'GTiff' or src.count != 1 or min(src.shape) < 3 or src.width * src.height > 500_000_000:
            raise ValueError('Expected a bounded single-band GeoTIFF DTM')
        system = crs or src.crs
        if not system:
            raise ValueError('Raster CRS is missing')
        bounds = transform_bounds(system, 'EPSG:4326', *src.bounds)
        if not all(math.isfinite(value) for value in bounds) or not (-180 <= bounds[0] < bounds[2] <= 180
                and -85 < bounds[1] < bounds[3] < 85):
            raise ValueError('Invalid raster extent')
        col, row = src.width / 2, src.height / 2
        xy = [src.transform * (col, row), src.transform * (col + 1, row), src.transform * (col, row + 1)]
        lon, lat = transform(system, 'EPSG:4326', [p[0] for p in xy], [p[1] for p in xy])
        spacing = [distance_m(lat[0], lon[0], lat[i], lon[i]) for i in (1, 2)]
        resolution = math.sqrt(spacing[0] * spacing[1])
        if not .05 <= resolution <= 1000:
            raise ValueError('Invalid DTM pixel spacing')
        valid = total = 0
        for _, window in src.block_windows(1):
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


def mosaic(items, bounds):
    from django.conf import settings
    key = cache_key(['mosaic', items, bounds, PIPELINE])
    path = settings.TERRAIN_DIR / 'prepared' / f'{key}.tif'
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
    with storage.staging() as stage, ExitStack() as stack:
        sources = []
        # Explicit source priority is captured by the immutable dataset metadata.
        ordered = sorted(items, key=lambda item: item.get('metadata', {}).get('priority', 0), reverse=True)
        for item in ordered:
            src = stack.enter_context(rasterio.open(prepare(item)))
            sources.append(stack.enter_context(WarpedVRT(src, crs=crs, dtype='float32', nodata=float('nan'),
                                                        resampling=Resampling.bilinear)))
        destination = stage / 'mosaic.tif'
        merge(sources, bounds=extent, res=spacing, nodata=float('nan'), dtype='float32',
              mem_limit=64, resampling=Resampling.bilinear, dst_path=destination,
              dst_kwds={'driver': 'GTiff', 'tiled': True, 'blockxsize': 256, 'blockysize': 256, 'compress': 'deflate'})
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


def build_layer(items, bounds, stage, key, progress=lambda: None):
    mosaic_path, spacing = mosaic(items, bounds)
    work = stage / f'.shade-{key}.tif'
    valid = total = 0
    with rasterio.open(mosaic_path) as source:
        profile = {**source.profile, 'dtype': 'uint8', 'nodata': 0, 'count': 1}
        with rasterio.open(work, 'w', **profile) as output:
            for row in range(0, source.height, BLOCK):
                for col in range(0, source.width, BLOCK):
                    width, height = min(BLOCK, source.width - col), min(BLOCK, source.height - row)
                    values = source.read(1, window=Window(col - 1, row - 1, width + 2, height + 2),
                                         boundless=True, fill_value=float('nan'))
                    pixels = shade(values, spacing)[1:-1, 1:-1]
                    output.write(pixels, 1, window=Window(col, row, width, height))
                    valid += int((pixels > 0).sum())
                    total += pixels.size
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
                        if pixels.any():
                            rgba = np.dstack((pixels, pixels, pixels, np.where(pixels > 0, 255, 0).astype('uint8')))
                            path = stage / 'hillshade' / key / str(level) / str(x) / f'{y}.png'
                            path.parent.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(rgba).save(path)
                    progress()
        preview = shaded.read(1, out_shape=(64, 64), resampling=Resampling.bilinear)
        image = Image.fromarray(np.dstack((preview, preview, preview,
                                           np.where(preview > 0, 255, 0).astype('uint8'))))
        image.save(stage / f'thumbnail-{key}.png')
    work.unlink()
    return {'key': key, 'resolution': resolution, 'nativeZoom': zoom, 'bounds': bounds,
            'coverage': valid / total, 'source': ', '.join(sorted({
                item.get('metadata', {}).get('provider', '') for item in items})),
            'attribution': ', '.join(sorted({item.get('metadata', {}).get('license', '') for item in items}))}
