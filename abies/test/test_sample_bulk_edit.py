"""Survey recalculation shares mark rules and atomically checks every selection."""
from datetime import date
from decimal import Decimal
from uuid import uuid4

import pytest

from apps.base.models import (
    DigestStatus, Sample, SampleArea, SampleGrid, Survey, Tree, TreeSample, UsedNonce,
)
from test.test_mark_recalculation import equations

pytestmark = pytest.mark.django_db
URL = '/api/campionamenti/tree/bulk-edit/'


@pytest.fixture(params=[False, True], ids=['free', 'structured'])
def measurements(request, parcels, species):
    grid = SampleGrid.objects.create(name='Bulk grid') if request.param else None
    survey = Survey.objects.create(name='Bulk survey', sample_grid=grid)
    area = SampleArea.objects.create(sample_grid=grid, parcel=parcels[0], number='1', lat=38, lon=16) if grid else None
    sample = Sample.objects.create(survey=survey, sample_area=area, date=date(2026,12,1))
    rows = [TreeSample.objects.create(
        sample=sample, tree=Tree.objects.create(species=species[0], coppice=i == 3),
        parcel=parcels[0], number=i, shoot=1 if i == 3 else 0,
        h_m=20, d_cm=30, h_measured=i == 1,
        volume_m3=None if i == 3 else Decimal('7.1234'),
        mass_q=None if i == 3 else Decimal('45.678'),
        preserved_number=2 if i == 2 else None, operator='Alice', note='Source note',
        import_fingerprint=f'source-{i}',
    ) for i in range(1,4)]
    equations(rows[0])
    return rows


def body(rows, **changes):
    return {'survey_id':rows[0].sample.survey_id,
            'rows':[{'row_id':row.pk, 'version':row.version} for row in rows],
            'changes':changes, 'nonce':str(uuid4())}


def post(client, payload):
    return client.post(URL, payload, content_type='application/json')


def test_recalculation_preserves_measured_heights_coppice_and_identity(client, writer_user, measurements):
    from apps.base.digests import build_tree_sample_record
    client.force_login(writer_user)
    survey = measurements[0].sample.survey
    parent = Survey.objects.values().get(pk=survey.pk)
    history_count = survey.history.count()
    before = list(TreeSample.objects.order_by('pk').values())
    response = post(client, body(measurements, recalculate_heights=True, recalculate_volumes=True))
    assert response.status_code == 200, response.content
    for i, row in enumerate(measurements):
        row.refresh_from_db()
        assert row.h_m == (20 if i == 0 else 25)
        assert row.volume_m3 == (None if i == 2 else Decimal('.9000') if i == 0 else Decimal('1.1250'))
        assert row.mass_q == (None if i == 2 else Decimal('8.100') if i == 0 else Decimal('10.125'))
        after = TreeSample.objects.values().get(pk=row.pk)
        assert row.version == before[i]['version'] + 1
        for key in ('h_m', 'volume_m3', 'mass_q', 'version', 'modified_at'):
            after.pop(key)
            before[i].pop(key)
        assert after == before[i]
    result = response.json()
    data_id = f'sampled_trees_{survey.pk}'
    patches = {patch['row_id']:patch['record'] for patch in result['patches'] if patch['data_id'] == data_id}
    assert patches == {row.pk:build_tree_sample_record(row) for row in measurements}
    assert any(patch['data_id'] == 'preserved_trees' for patch in result['patches'])
    assert Survey.objects.values().get(pk=survey.pk) == parent
    assert survey.history.count() == history_count + 1
    assert survey.history.first().history_user_id == writer_user.pk
    assert len(survey.history.first().sample_changes) == 3
    assert DigestStatus.objects.get(name=data_id).stale
    assert DigestStatus.objects.get(name='parcel_dendrometry').stale


@pytest.mark.parametrize('changes', [
    {}, {'recalculate_mass':False}, {'recalculate_mass':'true'},
    {'recalculate_heights':1}, {'mass_q':12}, {'operator':'Alice'},
])
def test_invalid_changes_do_not_write(client, writer_user, measurements, changes):
    client.force_login(writer_user)
    before = list(TreeSample.objects.values())
    assert post(client, body(measurements, **changes)).status_code == 400
    assert list(TreeSample.objects.values()) == before


@pytest.mark.parametrize('problem', ['stale', 'foreign', 'missing', 'duplicate', 'versionless'])
def test_every_row_must_belong_to_survey_and_have_current_version(client, writer_user, measurements, problem):
    client.force_login(writer_user)
    payload = body(measurements, recalculate_mass=True)
    if problem == 'stale':
        payload['rows'][-1]['version'] += 1
    elif problem == 'foreign':
        payload['survey_id'] = Survey.objects.create(name='Other').pk
    elif problem == 'missing':
        payload['rows'][-1]['row_id'] = 999999
    elif problem == 'duplicate':
        payload['rows'].append(payload['rows'][0])
    else:
        payload['rows'][-1].pop('version')
    before = list(TreeSample.objects.values())
    assert post(client, payload).status_code in (400,404)
    assert list(TreeSample.objects.values()) == before
    assert not UsedNonce.objects.filter(nonce=payload['nonce']).exists()


def test_permission_and_noop_replay(client, reader_user, writer_user, measurements):
    payload = body(measurements, recalculate_mass=True)
    client.force_login(reader_user)
    assert post(client, payload).status_code == 403
    client.force_login(writer_user)
    first = post(client, payload)
    assert first.status_code == 200
    assert post(client, payload).json() == first.json()
    measurements[0].refresh_from_db()
    history_count = measurements[0].sample.survey.history.count()
    noop = post(client, body(measurements[:1], recalculate_heights=True))
    assert noop.status_code == 200
    assert noop.json().get('patches', []) == []
    assert measurements[0].sample.survey.history.count() == history_count


@pytest.mark.parametrize('failure', ['second_row', 'audit', 'dirty_flags', 'response'])
@pytest.mark.parametrize('with_nonce', [False, True])
def test_failure_rolls_back_rows_audit_and_receipt(client, writer_user, measurements, monkeypatch, failure, with_nonce):
    from apps.campionamenti import sample_bulk_edit
    from simple_history.manager import HistoryManager
    client.force_login(writer_user)
    payload = body(measurements, recalculate_heights=True, recalculate_volumes=True)
    if not with_nonce:
        payload.pop('nonce')
    before = list(TreeSample.objects.values())
    survey = measurements[0].sample.survey
    history_count = survey.history.count()
    dirty_flags = list(DigestStatus.objects.order_by('pk').values())
    original = TreeSample.save
    def fail(*args, **kwargs):
        raise RuntimeError('Injected failure')
    def fail_second(row, *args, **kwargs):
        if row.pk == measurements[1].pk:
            fail()
        return original(row, *args, **kwargs)
    with monkeypatch.context() as patch:
        if failure == 'second_row':
            patch.setattr(TreeSample, 'save', fail_second)
        elif failure == 'audit':
            patch.setattr(HistoryManager, 'bulk_history_create', fail)
        elif failure == 'dirty_flags':
            patch.setattr(sample_bulk_edit, 'mark_stale', fail)
        else:
            patch.setattr(sample_bulk_edit, 'success_response', fail)
        with pytest.raises(RuntimeError, match='Injected failure'):
            post(client, payload)
    assert list(TreeSample.objects.values()) == before
    assert survey.history.count() == history_count
    assert list(DigestStatus.objects.order_by('pk').values()) == dirty_flags
    if with_nonce:
        assert not UsedNonce.objects.filter(nonce=payload['nonce']).exists()
    assert post(client, payload).status_code == 200


def test_mass_only_does_not_change_heights_volumes_or_coppice_versions(client, writer_user, measurements):
    client.force_login(writer_user)
    before = list(TreeSample.objects.order_by('pk').values())
    assert post(client, body(measurements, recalculate_mass=True)).status_code == 200
    for row, original in zip(measurements, before):
        row.refresh_from_db()
        assert row.h_m == original['h_m']
        assert row.volume_m3 == original['volume_m3']
        if row.tree.coppice:
            assert row.mass_q is None and row.version == original['version']
        else:
            assert row.mass_q == Decimal('64.111')


def test_audit_records_context_and_survives_deleted_measurements(client, writer_user, measurements, settings):
    from config import strings as S
    from test.test_audit_ordering import audit
    client.force_login(writer_user)
    row = measurements[1]
    assert post(client, body([row], recalculate_heights=True)).status_code == 200
    history = row.sample.survey.history.first()
    identity = f'base.survey:{history.history_id}'
    event = next(item for item in audit(settings) if item['row_id'] == identity)
    assert S.AUDIT_SAMPLE_MEASUREMENTS in event[S.COL_NEW_VALUE]
    assert row.parcel.region.name in event[S.COL_NEW_VALUE]
    assert row.parcel.name in event[S.COL_NEW_VALUE]
    assert row.sample.date.isoformat() in event[S.COL_NEW_VALUE]
    row.delete()
    assert next(item for item in audit(settings) if item['row_id'] == identity) == event


def test_schema_upgrade_invalidates_only_sampled_tree_digests():
    import importlib
    from types import SimpleNamespace
    from django.apps import apps
    from django.db import connection
    for name in ('sampled_trees_1', 'sampled_trees_2', 'parcels'):
        DigestStatus.objects.update_or_create(name=name, defaults={'stale':False, 'dirty_seq':7})
    migration = importlib.import_module('apps.base.migrations.0058_sample_bulk_edit_history')
    migration.refresh_sampled_trees(apps, SimpleNamespace(connection=connection))
    for name in ('sampled_trees_1', 'sampled_trees_2'):
        status = DigestStatus.objects.get(name=name)
        assert status.stale and status.dirty_seq == 8
    status = DigestStatus.objects.get(name='parcels')
    assert not status.stale and status.dirty_seq == 7
