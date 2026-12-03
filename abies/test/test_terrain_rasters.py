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


def source(data, transform, crs):
    with MemoryFile() as file:
        with file.open(driver='GTiff', width=data.shape[1], height=data.shape[0], count=1,
                       dtype='float32', crs=crs, transform=transform, nodata=-9999) as output:
            output.write(data.astype('float32'), 1)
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
    item = source(data, from_origin(16, latitude, .00001, .00001), 'EPSG:4326')
    assert .5 < item['resolution'] < 1.5
    path = rasters.prepare(item)
    with rasterio.open(path) as prepared:
        assert np.array_equal(prepared.read(1), data)
        assert prepared.transform == from_origin(16, latitude, .00001, .00001)
    assert rasters.prepare({**item, 'nodata': -8888}) != path


def test_tiles_preserve_a_narrow_feature_and_transparent_gaps(tmp_path):
    data = np.zeros((32, 32))
    data[:, 15:17] = 10
    data[:8, :] = -9999
    item = source(data, from_origin(650000, 4250000, 1, 1), 'EPSG:32633')
    stage = tmp_path / 'products'
    stage.mkdir()
    layer = rasters.build_layer([item], item['bounds'], stage, '1m')
    assert layer['nativeZoom'] == 20
    assert 0 < layer['coverage'] < 1
    tiles = list((stage / 'hillshade' / '1m' / '20').glob('*/*.png'))
    assert tiles
    pixels = np.concatenate([np.asarray(Image.open(path)).reshape(-1, 4) for path in tiles])
    assert pixels[:, 3].min() == 0
    assert len(set(pixels[pixels[:, 3] > 0, 0])) > 5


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
