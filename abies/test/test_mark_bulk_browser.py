"""Selected marked-tree corrections work across pages on desktop and mobile."""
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
def test_selected_mark_edit(live_server, client, writer_user, parcels, species, settings, width):
    from apps.base import hypsometry
    from apps.base.models import HarvestPlan, HarvestPlanItem, Tree, TreeMark, VolumeEquation

    plan = HarvestPlan.objects.create(name='Plan', year_start=2026, year_end=2027)
    item = HarvestPlanItem.objects.create(harvest_plan=plan, parcel=parcels[0], year_planned=2026, state=1)
    for i in range(1, 33):
        TreeMark.objects.create(harvest_plan_item=item, parcel=parcels[0],
                                tree=Tree.objects.create(species=species[0]), number=i,
                                date=date(2026, 12, 1), operator='Prima', group='A', d_cm=30,
                                h_m=Decimal('20') if i != 32 else None, h_measured=i == 1,
                                volume_m3=Decimal('3.1234') if i != 32 else None,
                                mass_q=Decimal('9.123') if i != 32 else None)
    hypsometry.replace_active_set([
        hypsometry.ParamRow(parcels[0].region, species[0], 0, 25, None, None),
    ], source='manual', min_n=None, survey_ids=[])
    species[0].density = Decimal('8.25')
    species[0].save()
    VolumeEquation.objects.filter(species=species[0]).update(b0=0, b1=Decimal('.05'), b2=None)
    histories = item.history.count()
    client.force_login(writer_user)
    result = subprocess.run(['node', str(Path(__file__).with_name('js') / 'mark-bulk-edit.cjs')],
                            env={**os.environ, 'TEST_URL': live_server.url, 'TEST_WIDTH': str(width),
                                 'TEST_PLAN': str(plan.pk), 'TEST_ITEM': str(item.pk),
                                 'TEST_SESSION': client.cookies[settings.SESSION_COOKIE_NAME].value},
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    assert item.history.count() == histories + 5
    for tm in TreeMark.objects.filter(harvest_plan_item=item):
        assert tm.group == ('' if tm.number in (21, 22) else 'B' if tm.number == 1 else 'A')
        assert tm.operator == ('Corretto' if tm.number in (1, 21) else 'Prima')
        assert tm.h_m == (Decimal('20') if tm.number == 1 else Decimal('25'))
        assert tm.h_measured == (tm.number == 1)
        assert tm.volume_m3 == (Decimal('.9000') if tm.number == 1 else Decimal('1.1250'))
        assert tm.mass_q == (Decimal('7.425') if tm.number == 1 else Decimal('9.281'))
    item.refresh_from_db()
    assert item.volume_marked_m3 == Decimal('35.7750')
