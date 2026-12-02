"""One cached plan source supplies forecasts and the complete parcel calendar."""

import gzip
import importlib
import json
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

from django.apps import apps
from django.db import connection
from django.test import Client

from apps.base.digests import generate_future_production
from apps.base.models import DigestStatus, HarvestPlan, HarvestPlanItem, HarvestPlanItemState, Parcel
from config import strings as S


def read_digest(settings):
    generate_future_production()
    with gzip.open(settings.DIGEST_DIR / 'future_production.json.gz', 'rt') as stream:
        return json.load(stream)


def test_upgrade_refreshes_tracked_and_untracked_forecasts(db):
    migration = importlib.import_module('apps.base.migrations.0049_browsable_harvest_plans')
    editor = SimpleNamespace(connection=connection)
    migration.refresh_forecast(apps, editor)
    assert not DigestStatus.objects.filter(name='future_production').exists()
    HarvestPlan.objects.create(name='Existing installation', year_start=2026, year_end=2030)
    migration.refresh_forecast(apps, editor)
    status = DigestStatus.objects.get(name='future_production')
    assert status.stale and status.dirty_seq == 1
    status.stale = False
    status.save()
    migration.refresh_forecast(apps, editor)
    status.refresh_from_db()
    assert status.stale and status.dirty_seq == 2


def test_plan_calendar_includes_all_parcel_items_without_changing_forecast(
        parcels, eclasses, settings,
):
    plan = HarvestPlan.objects.create(name='Selected', year_start=2026, year_end=2040, active=True)
    other = HarvestPlan.objects.create(name='Other', year_start=2041, year_end=2055)
    highforest = parcels[0]
    coppice = Parcel.objects.create(
        name='C1', region=highforest.region, eclass=eclasses[2],
        area_ha=Decimal('3'), intervention_interval=18, standards_per_ha=75,
    )
    item = HarvestPlanItem.objects.create(
        harvest_plan=plan, parcel=highforest, year_planned=2030,
        volume_planned_m3=Decimal('12.5'),
    )
    HarvestPlanItem.objects.create(
        harvest_plan=plan, parcel=highforest, year_planned=2028,
        state=HarvestPlanItemState.CLOSED,
    )
    HarvestPlanItem.objects.create(harvest_plan=plan, parcel=highforest, year_planned=2030)
    HarvestPlanItem.objects.create(harvest_plan=plan, parcel=coppice, year_planned=2027)
    HarvestPlanItem.objects.create(
        harvest_plan=plan, region=highforest.region, year_planned=2026, damaged=True,
    )
    HarvestPlanItem.objects.create(harvest_plan=other, parcel=highforest, year_planned=2042)

    data = read_digest(settings)

    assert set(data) == {'columns', 'default_plan_id', 'plans'}
    assert data['default_plan_id'] == plan.id
    selected = next(source for source in data['plans'] if source['selected_plan']['id'] == plan.id)
    assert selected['selected_plan'] == {
        'id': plan.id, 'name': 'Selected', 'year_start': 2026, 'year_end': 2040,
    }
    calendar = {row['parcel_id']: row['years'] for row in selected['calendar']}
    assert calendar == {highforest.id: [2028, 2030], coppice.id: [2027]}
    assert [row[0] for row in selected['rows']] == [item.id]
    historic = next(source for source in data['plans'] if source['selected_plan']['id'] == other.id)
    assert historic['calendar'] == [{'parcel_id': highforest.id, 'years': [2042]}]
    assert HarvestPlan.objects.get(pk=plan.pk).active
    assert selected['rows'][0][data['columns'].index(S.COL_VOLUME_PLANNED)] == 12.5


def test_empty_selected_plan_still_identifies_its_source(db, settings):
    plan = HarvestPlan.objects.create(name='Empty plan', year_start=2026, year_end=2040, active=True)
    data = read_digest(settings)
    assert data['default_plan_id'] == plan.id
    assert data['plans'][0]['selected_plan']['id'] == plan.id
    assert data['plans'][0]['calendar'] == []
    assert data['plans'][0]['rows'] == []


def test_no_plans_has_explicit_empty_source(db, settings):
    data = read_digest(settings)
    assert set(data) == {'columns', 'default_plan_id', 'plans'}
    assert data['default_plan_id'] is None
    assert data['plans'] == []


def test_default_plan_uses_current_year_without_explicit_activation(db, settings, monkeypatch):
    monkeypatch.setattr('apps.base.selectors.timezone.localdate', lambda: date(2026, 12, 2))
    historical = HarvestPlan.objects.create(name='Old', year_start=2000, year_end=2020)
    current = HarvestPlan.objects.create(name='Current', year_start=2026, year_end=2030)
    longest = HarvestPlan.objects.create(name='Longest', year_start=2020, year_end=2040)
    future = HarvestPlan.objects.create(name='Future', year_start=2041, year_end=2050)
    data = read_digest(settings)
    assert data['default_plan_id'] == longest.id
    assert len(data['plans']) == 4
    current.delete()
    longest.delete()
    data = read_digest(settings)
    assert data['default_plan_id'] is None
    assert {source['selected_plan']['id'] for source in data['plans']} == {historical.id, future.id}


def test_switching_plan_refreshes_both_calendar_and_volume(parcels, writer_user):
    first = HarvestPlan.objects.create(name='First', year_start=2026, year_end=2040, active=True)
    second = HarvestPlan.objects.create(name='Second', year_start=2041, year_end=2055)
    for plan, year, volume in ((first, 2028, '10'), (second, 2042, '20')):
        HarvestPlanItem.objects.create(
            harvest_plan=plan, parcel=parcels[0], year_planned=year,
            volume_planned_m3=Decimal(volume),
        )
    client = Client()
    client.force_login(writer_user)

    def get():
        response = client.get('/api/bosco/future-production/data/')
        assert response.status_code == 200
        return json.loads(gzip.decompress(b''.join(response.streaming_content)))

    assert get()['default_plan_id'] == first.id
    response = client.post('/api/piano-di-taglio/plan/save/',
        data=json.dumps({'row_id': second.id, 'version': second.version, 'name': second.name,
                         'year_start': second.year_start, 'year_end': second.year_end,
                         'active': True, 'nonce': 'switch-cached-plan'}),
        content_type='application/json')
    assert response.status_code == 200
    updated = get()
    assert updated['default_plan_id'] == second.id
    selected = next(source for source in updated['plans'] if source['selected_plan']['id'] == second.id)
    assert selected['calendar'] == [{'parcel_id': parcels[0].id, 'years': [2042]}]
    assert selected['rows'][0][-1] == 20
