"""Numerical terrain processing uses physical spacing and bounded windows."""
from io import BytesIO

import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from apps.bosco import terrain_rasters as rasters, terrain_storage as storage


pytestmark = pytest.mark.django_db


def source(data, transform, crs, *, point_grid=False):
    with MemoryFile() as file:
        with file.open(driver='GTiff', width=data.shape[1], height=data.shape[0], count=1,
                       dtype='float32', crs=crs, transform=transform, nodata=-9999) as output:
            output.write(data.astype('float32'), 1)
            if point_grid:
                output.update_tags(AREA_OR_POINT='Point')
        raw = file.read()
    accepted = storage.store_source(BytesIO(raw))
    return {'source': accepted.pk, 'filename': 'test.tif',
            **rasters.describe(storage.source_path(accepted.pk))}


def test_native_zoom_and_physical_slopes():
    assert rasters.native_zoom(1, 38.5) == 20
    assert rasters.native_zoom(10, 57.5) < 20
    east = np.tile(np.arange(20, dtype='float32') * 2, (20, 1))
    assert np.allclose(rasters.shade(east, 2), rasters.shade(east * 5, 10))


@pytest.mark.parametrize('latitude', [38.5, 57.5])
def test_geographic_source_and_cache_interpretation(latitude):
    data = np.tile(np.arange(32), (32, 1))
    item = source(data, from_origin(16, latitude, .00001, .00001), 'EPSG:4326', point_grid=True)
    assert .5 < item['resolution'] < 1.5
    path = rasters.prepare(item)
    with rasterio.open(path) as prepared:
        assert np.array_equal(prepared.read(1), data)
        assert prepared.transform == from_origin(16, latitude, .00001, .00001)
        assert prepared.tags()['AREA_OR_POINT'] == 'Point'
    assert rasters.prepare({**item, 'nodata': -8888}) != path


def test_tiles_preserve_a_narrow_feature_and_transparent_gaps(tmp_path):
    data = np.zeros((32, 32))
    data[:, 15:17] = 10
    data[:8, :] = -9999
    item = source(data, from_origin(650000, 4250000, 1, 1), 'EPSG:32633')
    item['metadata'] = {'provider': 'MASE', 'reference': 'https://example.test/dtm', 'license': 'obsolete'}
    stage = tmp_path / 'products'
    stage.mkdir()
    layer = rasters.build_layer([item], item['bounds'], stage, '1m')
    assert layer['nativeZoom'] == 20
    assert layer['attribution'] == 'MASE · https://example.test/dtm'
    assert 0 < layer['coverage'] < 1
    tiles = list((stage / 'hillshade' / '1m' / '20').glob('*/*.png'))
    assert tiles
    pixels = np.concatenate([np.asarray(Image.open(path).convert('RGBA')).reshape(-1, 4) for path in tiles])
    assert pixels[:, 3].min() == 0
    assert len(set(pixels[pixels[:, 3] > 0, 0])) > 5
    west, south, east, north = item['bounds']
    inner = [west + .4 * (east - west), south + .4 * (north - south),
             west + .7 * (east - west), south + .7 * (north - south)]
    complete = tmp_path / 'complete'
    complete.mkdir()
    assert rasters.build_layer([item], inner, complete, '1m')['coverage'] == 1


@pytest.mark.parametrize('patches', [[(997, 1019)], [(4, 6), (997, 1019)]])
def test_thumbnail_retains_sparse_coverage_across_raster_blocks(tmp_path, patches):
    data = np.zeros((1536, 1536), dtype='uint8')
    for row, col in patches:
        data[row:row + 3, col:col + 3] = 180
    path = tmp_path / 'thumbnail.png'
    with MemoryFile() as file:
        with file.open(driver='GTiff', width=1536, height=1536, count=1,
                       dtype='uint8', nodata=0, tiled=True, blockxsize=512, blockysize=512,
                       transform=from_origin(650000, 4250000, 1, 1)) as output:
            output.write(data, 1)
        with file.open() as source:
            rasters.write_thumbnail(source, path)
    image = np.asarray(Image.open(path).convert('RGBA'))
    assert image.shape == (64, 64, 4)
    assert image[:, :, 3].max() == 255
    assert (image[:, :, 0][image[:, :, 3] > 0] == 180).all()
    if len(patches) == 1:
        assert image[:, :, 3].min() == 255, 'Use available terrain rather than an empty surrounding rectangle'


def test_adjacent_sources_share_one_slope_grid(tmp_path):
    first = source(np.tile(np.arange(16), (16, 1)), from_origin(650000, 4250000, 1, 1), 'EPSG:32633')
    second = source(np.tile(np.arange(16, 32), (16, 1)), from_origin(650016, 4250000, 1, 1), 'EPSG:32633')
    bounds = [first['bounds'][0], second['bounds'][1], second['bounds'][2], first['bounds'][3]]
    path, spacing = rasters.mosaic([first, second], bounds)
    with rasterio.open(path) as merged:
        values = merged.read(1)
    shaded = rasters.shade(values, spacing)
    valid = shaded[shaded > 0]
    assert np.percentile(valid, 90) - np.percentile(valid, 10) < 4


@pytest.mark.parametrize('size', [32, 1000])
def test_adjacent_geographic_tiles_have_no_internal_nodata_seam(size):
    first = source(np.tile(np.arange(size), (size, 1)), from_origin(16, 38.5, .00001, .00001), 'EPSG:4326')
    second = source(np.tile(np.arange(size, size * 2), (size, 1)), from_origin(16 + size * .00001, 38.5, .00001, .00001), 'EPSG:4326')
    bounds = [first['bounds'][0], first['bounds'][1], second['bounds'][2], first['bounds'][3]]
    path, _ = rasters.mosaic([first, second], bounds)
    with rasterio.open(path) as merged:
        values = merged.read(1)
    inset = max(6, size // 10)
    assert np.isfinite(values[inset:-inset, inset:-inset]).all()


def test_source_priority_fills_nodata_from_the_next_compatible_source():
    grid = from_origin(650000, 4250000, 1, 1)
    old = source(np.full((32, 32), 100), grid, 'EPSG:32633')
    new_data = np.full((32, 32), 200)
    new_data[10:20, 10:20] = -9999
    new = source(new_data, grid, 'EPSG:32633')
    new['metadata'] = {'priority': 10}
    path, _ = rasters.mosaic([old, new], old['bounds'])
    with rasterio.open(path) as merged:
        x, y = rasterio.transform.xy(grid, 15, 15)
        assert next(merged.sample([(x, y)]))[0] == 100
        x, y = rasterio.transform.xy(grid, 5, 5)
        assert next(merged.sample([(x, y)]))[0] == 200
