"""Categorical tree colors agree between tables, maps, modes and permissions."""
import os
import subprocess
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from test.test_cartography_browser import live_server  # noqa: F401


@pytest.mark.skipif(not os.environ.get('ABIES_PLAYWRIGHT_MODULE'), reason='requires Playwright and Chromium')
@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize('width', [1280, 390])
@pytest.mark.parametrize('reader', [False, True])
def test_tree_colors(live_server, client, writer_user, reader_user, parcels, species, width, reader):
    from apps.base.models import (
        HarvestPlan, HarvestPlanItem, MapFeature, Sample, SampleArea, SampleGrid,
        Species, Survey, Tree, TreeMark, TreeSample,
    )

    parcel = parcels[0]
    MapFeature.objects.create(parcel=parcel, members={'type': 'Feature'}, geometry={
        'type': 'Polygon', 'coordinates': [[[16.3, 38.6], [16.31, 38.6],
            [16.31, 38.61], [16.3, 38.61], [16.3, 38.6]]],
    })
    beech = Species.objects.create(common_name='Faggio', latin_name='Fagus sylvatica')
    Species.objects.create(common_name='Specie ritirata', active=False)
    plan = HarvestPlan.objects.create(name='Colors', year_start=2026, year_end=2027)
    item = HarvestPlanItem.objects.create(harvest_plan=plan, parcel=parcel, year_planned=2026, state=1)
    for number, tree_species, group in [(1, species[0], 'A'), (2, beech, 'B'), (3, species[0], ''), (4, beech, 'C')]:
        TreeMark.objects.create(harvest_plan_item=item, parcel=parcel,
            tree=Tree.objects.create(species=tree_species), number=number, group=group,
            date=date(2026, 12, 1), operator='Colors', d_cm=30, h_m=20,
            volume_m3=Decimal('1'), mass_q=Decimal('9'),
            lat=38.601 + number * .001 if number != 4 else None,
            lon=16.301 + number * .001 if number != 4 else None)
    grid = SampleGrid.objects.create(name='Colors grid')
    area = SampleArea.objects.create(sample_grid=grid, parcel=parcel, number='1', lat=38.603, lon=16.303, r_m=15)
    free = Survey.objects.create(name='Free colors')
    structured = Survey.objects.create(name='Structured colors', sample_grid=grid)
    for survey in (free, structured):
        sample = Sample.objects.create(survey=survey, sample_area=area if survey == structured else None,
                                       date=date(2026, 12, 1))
        for number, tree_species in [(1, species[0]), (2, beech)]:
            TreeSample.objects.create(sample=sample, parcel=parcel,
                tree=Tree.objects.create(species=tree_species), number=number, d_cm=30,
                h_m=20, volume_m3=1, mass_q=9, lat=38.602 + number * .001, lon=16.302 + number * .001)
    client.force_login(reader_user if reader else writer_user)
    result = subprocess.run(['node', str(Path(__file__).with_name('js') / 'tree-colors.cjs')],
        env={**os.environ, 'TEST_URL': live_server.url, 'TEST_WIDTH': str(width),
             'TEST_ITEM': str(item.pk), 'TEST_PLAN': str(plan.pk), 'TEST_FREE': str(free.pk),
             'TEST_STRUCTURED': str(structured.pk), 'TEST_READER': str(int(reader)),
             'TEST_SESSION': client.cookies['sessionid'].value},
        capture_output=True, text=True, timeout=150)
    assert result.returncode == 0, result.stdout + result.stderr
