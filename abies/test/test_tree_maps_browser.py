"""Tree tables and map framing agree across marks and both survey types."""
import json
import os
import subprocess
from datetime import date
from pathlib import Path

import pytest

from test.test_cartography_browser import live_server  # noqa: F401


@pytest.mark.skipif(not os.environ.get('ABIES_PLAYWRIGHT_MODULE'), reason='requires Playwright and Chromium')
@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize('width', [1280, 390])
def test_tree_maps_frame_listed_rows(live_server, client, writer_user, parcels, species, settings, width):
    from apps.base.models import (HarvestPlan, HarvestPlanItem, MapFeature, Sample, SampleArea,
                                 SampleGrid, Species, Survey, Tree, TreeMark, TreeSample, VolumeEquation)
    from apps.base import hypsometry

    parcel = parcels[0]
    MapFeature.objects.create(parcel=parcel, geometry={'type': 'Polygon',
        'coordinates': [[[16,38],[16.5,38],[16.5,38.5],[16,38.5],[16,38]]]}, members={'type':'Feature'})
    plan = HarvestPlan.objects.create(name='Map framing', year_start=2026, year_end=2027)
    item = HarvestPlanItem.objects.create(harvest_plan=plan, parcel=parcel, year_planned=2026, state=1)
    grid = SampleGrid.objects.create(name='Framing grid')
    areas = [SampleArea.objects.create(sample_grid=grid, parcel=parcel, number=str(i), lat=lat, lon=lon)
             for i, (lat, lon) in enumerate([(38.2,16.2),(38.21,16.21),(38.4,16.4)], 1)]
    free = Survey.objects.create(name='Free framing')
    structured = Survey.objects.create(name='Structured framing', sample_grid=grid)
    free_sample = Sample.objects.create(survey=free, date=date(2026,12,1))
    samples = [Sample.objects.create(survey=structured, sample_area=area, date=date(2026,12,1))
               for area in areas[:2]]
    beech = Species.objects.create(common_name='Faggio')
    coordinates = []
    for number in range(1,26):
        tree = Tree.objects.create(species=species[0] if number % 2 else beech)
        lat, lon = (38.2 + number*.0004, 16.2 + number*.0004) if number < 25 else (None,None)
        if lat is not None:
            coordinates.append([lat,lon])
        values = dict(tree=tree, parcel=parcel, number=number, d_cm=30, h_m=20, volume_m3=1, mass_q=9)
        TreeMark.objects.create(harvest_plan_item=item, date=date(2026,12,1), lat=lat, lon=lon, **values)
        TreeSample.objects.create(sample=free_sample, lat=lat, lon=lon, h_measured=number == 1, **values)
        TreeSample.objects.create(sample=samples[number > 13], lat=39, lon=17, h_measured=number == 1, **values)
    hypsometry.replace_active_set([
        hypsometry.ParamRow(parcel.region, tree_species, 0, 25, None, None)
        for tree_species in (species[0], beech)
    ], source='manual', min_n=None, survey_ids=[])
    for tree_species in (species[0], beech):
        VolumeEquation.objects.update_or_create(species=tree_species,
            defaults={'proxy_species':None, 'b0':0, 'b1':.05, 'b2':None})
    client.force_login(writer_user)
    result = subprocess.run(['node', str(Path(__file__).with_name('js') / 'tree-maps.cjs')],
        env={**os.environ, 'TEST_URL': live_server.url, 'TEST_WIDTH': str(width),
             'TEST_PLAN':str(plan.pk), 'TEST_ITEM':str(item.pk), 'TEST_FREE':str(free.pk),
             'TEST_STRUCTURED':str(structured.pk), 'TEST_COORDINATES':json.dumps(coordinates),
             'TEST_SESSION':client.cookies[settings.SESSION_COOKIE_NAME].value},
        capture_output=True, text=True, timeout=100)
    assert result.returncode == 0, result.stdout + result.stderr
