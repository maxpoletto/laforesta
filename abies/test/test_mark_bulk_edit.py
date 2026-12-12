"""A selected metadata correction is atomic, versioned and audited once."""
from datetime import date
from decimal import Decimal
from uuid import uuid4

import pytest

from apps.base.models import DigestStatus, HarvestPlan, HarvestPlanItem, Tree, TreeMark, UsedNonce
from test.test_audit_ordering import audit
from config import strings as S

pytestmark = pytest.mark.django_db
URL = '/api/piano-di-taglio/mark/bulk-edit/'


@pytest.fixture
def marks(parcels, species):
    plan = HarvestPlan.objects.create(name='Plan', year_start=2026, year_end=2027)
    item = HarvestPlanItem.objects.create(harvest_plan=plan, parcel=parcels[0], year_planned=2026)
    return [TreeMark.objects.create(
        harvest_plan_item=item, tree=Tree.objects.create(species=species[0]), parcel=parcels[0],
        date=date(2026, 12, 1), number=i, group=group, operator=operator, d_cm=30,
        h_m=Decimal('20') if i != 3 else None, h_measured=i == 1,
        volume_m3=Decimal('7.1234') if i != 3 else None,
        mass_q=Decimal('45.678') if i != 3 else None,
        import_fingerprint=f'source-{i}',
    ) for i, group, operator in [(1, 'A', 'Alice'), (2, 'B', 'Bob'), (3, 'A', 'Alice')]]


def payload(marks, changes):
    return {'harvest_plan_item_id': marks[0].harvest_plan_item_id,
            'rows': [{'row_id': tm.pk, 'version': tm.version} for tm in marks], 'changes': changes}


def post(client, body):
    return client.post(URL, body, content_type='application/json')


def test_edit_preserves_measurements_and_parent_and_creates_one_audit(client, writer_user, marks, settings):
    client.force_login(writer_user)
    item = marks[0].harvest_plan_item
    before_parent = HarvestPlanItem.objects.values().get(pk=item.pk)
    before_rows = list(TreeMark.objects.order_by('pk').values())
    histories = item.history.count()
    response = post(client, payload([marks[0], marks[2]], {'group': ' b ', 'operator': ' Corrected '}))
    assert response.status_code == 200
    for before in before_rows:
        after = TreeMark.objects.values().get(pk=before['id'])
        if before['id'] in {marks[0].pk, marks[2].pk}:
            assert after['group'] == 'B' and after['operator'] == 'Corrected'
            assert after['version'] == before['version'] + 1
            for key in ('group', 'operator', 'version', 'modified_at'):
                before.pop(key)
                after.pop(key)
        assert after == before
    assert HarvestPlanItem.objects.values().get(pk=item.pk) == before_parent
    assert item.history.count() == histories + 1
    history = item.history.first()
    assert history.history_user_id == writer_user.pk
    assert [row['row_id'] for row in history.mark_changes] == [marks[0].pk, marks[2].pk]
    assert history.mark_changes[0]['before'] == {'group': 'A', 'operator': 'Alice'}
    assert history.mark_changes[0]['after'] == {'group': 'B', 'operator': 'Corrected'}
    assert history.mark_changes[0]['number'] == marks[0].number
    event = next(row for row in audit(settings) if row['row_id'] == f'base.harvestplanitem:{history.history_id}')
    assert event[S.COL_ACTION] == S.AUDIT_UPDATE
    assert 'Alice' in event[S.COL_OLD_VALUE] and 'Corrected' in event[S.COL_NEW_VALUE]
    assert S.COL_GROUP in event[S.COL_NEW_VALUE] and S.COL_OPERATOR in event[S.COL_NEW_VALUE]
    assert S.COL_NUMBER in event[S.COL_NEW_VALUE]
    assert len(response.json()['patches']) == 2
    assert response.json()['invalidates'] == {'data_ids': ['audit']}
    assert DigestStatus.objects.get(name=f'mark_trees_{item.pk}').stale
    assert DigestStatus.objects.get(name='audit').stale


def test_group_can_be_cleared_without_changing_operator(client, writer_user, marks):
    client.force_login(writer_user)
    assert post(client, payload(marks[:2], {'group': ''})).status_code == 200
    for tm in marks[:2]:
        tm.refresh_from_db()
        assert tm.group == ''
    assert [tm.operator for tm in marks[:2]] == ['Alice', 'Bob']


def test_operator_only_edit_preserves_distinct_groups(client, writer_user, marks):
    client.force_login(writer_user)
    response = post(client, payload(marks, {'operator': 'Corrected'}))
    assert response.status_code == 200
    assert list(TreeMark.objects.order_by('pk').values_list('group', flat=True)) == ['A', 'B', 'A']
    assert all(set(row['before']) == set(row['after']) == {'operator'}
               for row in marks[0].harvest_plan_item.history.first().mark_changes)


def test_mixed_noops_preserve_versions_and_only_audit_changed_rows(client, writer_user, marks):
    client.force_login(writer_user)
    unchanged = TreeMark.objects.values().get(pk=marks[1].pk)
    response = post(client, payload(list(reversed(marks)), {'group': 'B'}))
    assert response.status_code == 200
    assert TreeMark.objects.values().get(pk=marks[1].pk) == unchanged
    assert {patch['row_id'] for patch in response.json()['patches']} == {marks[0].pk, marks[2].pk}
    assert [row['row_id'] for row in marks[0].harvest_plan_item.history.first().mark_changes] == [marks[0].pk, marks[2].pk]


@pytest.mark.parametrize(('changes', 'error_name'), [
    ({}, 'ERR_MARK_BULK_FIELDS'), ({'number': 42}, 'ERR_MARK_BULK_FIELDS'),
    ({'operator': ''}, 'ERR_MARK_BULK_OPERATOR'), ({'operator': 'x' * 101}, 'ERR_MARK_BULK_OPERATOR'),
])
def test_bulk_errors_use_localized_catalog_messages(client, writer_user, marks, changes, error_name):
    client.force_login(writer_user)
    result = post(client, payload(marks, changes))
    assert result.status_code == 400
    assert result.json()['errors'] == [getattr(S, error_name)]


@pytest.mark.parametrize('rows', [None, [], {}, [{'row_id': 1, 'version': True}]])
def test_selection_errors_use_localized_catalog_message(client, writer_user, marks, rows):
    client.force_login(writer_user)
    body = payload(marks, {'group': 'B'})
    body['rows'] = rows
    result = post(client, body)
    assert result.status_code == 400
    assert result.json()['errors'] == [S.ERR_TREE_BULK_SELECTION]


def test_missing_scope_or_selection_cannot_apply_to_all_rows(client, writer_user, marks):
    client.force_login(writer_user)
    for field in ('rows', 'harvest_plan_item_id'):
        body = payload(marks, {'operator': 'Corrected'})
        del body[field]
        assert post(client, body).status_code == 400
    assert post(client, {**payload(marks, {'group': 'C'}), 'harvest_plan_item_id': 999999}).status_code == 404
    assert list(TreeMark.objects.order_by('pk').values_list('group', flat=True)) == ['A', 'B', 'A']


@pytest.mark.parametrize('raw', ['{broken', '[]', 'null', 'false'])
def test_malformed_json_uses_standard_validation_and_cannot_write(client, writer_user, marks, raw):
    client.force_login(writer_user)
    before = list(TreeMark.objects.values())
    result = client.post(URL, raw, content_type='application/json')
    assert result.status_code == 400 and result.json()['status'] == 'validation_error'
    assert list(TreeMark.objects.values()) == before


@pytest.mark.parametrize('changes', [None, [], False, {}, {'group': 'AA'}, {'group': None}, {'group': True}, {'operator': ''},
                                  {'operator': ' '}, {'operator': 'x' * 101}, {'operator': []},
                                  {'group': 'A', 'd_cm': 40}, {'date': '2026-12-02'}])
def test_invalid_changes_do_not_write_anything(client, writer_user, marks, changes):
    client.force_login(writer_user)
    before = list(TreeMark.objects.values())
    assert post(client, payload(marks, changes)).status_code == 400
    assert list(TreeMark.objects.values()) == before


@pytest.mark.parametrize('selection', [None, [], [{'row_id': True, 'version': 1}],
                                      [{'row_id': 1.5, 'version': 1}]])
def test_invalid_selection_is_rejected(client, writer_user, marks, selection):
    client.force_login(writer_user)
    body = payload(marks, {'operator': 'Corrected'})
    body['rows'] = selection
    assert post(client, body).status_code == 400


def test_stale_or_out_of_scope_row_blocks_whole_batch(client, writer_user, marks):
    client.force_login(writer_user)
    body = payload(marks[:2], {'operator': 'Corrected'})
    marks[1].version += 1
    marks[1].save(update_fields=['version'])
    response = post(client, body)
    assert response.status_code == 400 and response.json()['status'] == 'conflict'
    assert response.json()['row_id'] == marks[1].pk
    marks[0].refresh_from_db()
    assert marks[0].operator == 'Alice'
    body['rows'][1] = {'row_id': 999999, 'version': 1}
    assert post(client, body).status_code == 404
    other = HarvestPlanItem.objects.create(harvest_plan=marks[0].harvest_plan_item.harvest_plan,
                                          parcel=marks[0].parcel, year_planned=2027)
    marks[1].harvest_plan_item = other
    marks[1].save(update_fields=['harvest_plan_item'])
    assert post(client, payload(marks, {'operator': 'Corrected'})).status_code == 404
    assert post(client, payload([marks[0], marks[0]], {'group': 'B'})).status_code == 400


def test_permissions_and_closed_worksites(client, reader_user, writer_user, marks):
    body = payload(marks, {'group': 'B'})
    assert post(client, body).status_code == 302
    client.force_login(reader_user)
    assert post(client, body).status_code == 403
    client.force_login(writer_user)
    HarvestPlanItem.objects.filter(pk=marks[0].harvest_plan_item_id).update(state=4)
    assert post(client, body).status_code == 400
    assert TreeMark.objects.get(pk=marks[0].pk).group == 'A'


def test_noops_and_nonce_replays_do_not_duplicate_audit(client, writer_user, marks):
    client.force_login(writer_user)
    item = marks[0].harvest_plan_item
    count = item.history.count()
    assert post(client, payload([marks[0]], {'group': 'A'})).status_code == 200
    assert item.history.count() == count
    body = {**payload(marks, {'operator': 'Corrected'}), 'nonce': str(uuid4())}
    first = post(client, body)
    assert first.status_code == 200
    assert post(client, body).json() == first.json()
    assert item.history.count() == count + 1


def test_audit_snapshot_survives_tree_removal(client, writer_user, marks, settings):
    client.force_login(writer_user)
    item = marks[0].harvest_plan_item
    assert post(client, payload(marks[:2], {'operator': 'Corrected'})).status_code == 200
    history = item.history.first()
    identity = f'base.harvestplanitem:{history.history_id}'
    before = next(row for row in audit(settings) if row['row_id'] == identity)
    TreeMark.objects.filter(harvest_plan_item=item).delete()
    assert next(row for row in audit(settings) if row['row_id'] == identity) == before


def test_audit_displays_recorded_numbers_and_marks_unnumbered_trees(client, writer_user, marks, settings):
    client.force_login(writer_user)
    marks[0].number = 731
    marks[0].save(update_fields=['number'])
    marks[2].number = None
    marks[2].save(update_fields=['number'])
    assert post(client, payload([marks[0], marks[2]], {'operator': 'Corrected'})).status_code == 200
    history = marks[0].harvest_plan_item.history.first()
    identity = f'base.harvestplanitem:{history.history_id}'
    event = next(row for row in audit(settings) if row['row_id'] == identity)
    for field in (S.COL_OLD_VALUE, S.COL_NEW_VALUE):
        assert f'{S.COL_NUMBER} 731' in event[field]
        assert '(senza numero)' in event[field]
        assert f'(#{marks[0].pk})' not in event[field]
        assert f'#{marks[2].pk}:' not in event[field]
    TreeMark.objects.filter(pk=marks[0].pk).update(number=999)
    assert next(row for row in audit(settings) if row['row_id'] == identity) == event


@pytest.mark.parametrize('tracked_digest', [True, False])
def test_upgrade_backfills_missing_numbers_and_refreshes_cached_audit(client, writer_user, marks, tracked_digest):
    import importlib
    from types import SimpleNamespace
    from django.db import connection
    from django.db.migrations.executor import MigrationExecutor

    client.force_login(writer_user)
    assert post(client, payload(marks, {'operator': 'Corrected'})).status_code == 200
    item = marks[0].harvest_plan_item
    history = item.history.first()
    changes = history.mark_changes
    changes[0].pop('number')
    changes[1]['number'] = None
    changes[2]['number'] = 731
    changes.append({'row_id': 999999, 'before': {'operator': 'Old'}, 'after': {'operator': 'Corrected'}})
    history.mark_changes = changes
    history.save(update_fields=['mark_changes'])
    count, timestamp = item.history.count(), history.history_date
    if tracked_digest:
        DigestStatus.objects.update_or_create(name='audit', defaults={'stale': False, 'dirty_seq': 7})
    else:
        DigestStatus.objects.filter(name='audit').delete()
    unrelated, _ = DigestStatus.objects.update_or_create(name='parcels', defaults={'stale': False})
    state = MigrationExecutor(connection).loader.project_state([('base', '0054_mark_bulk_edit_history')]).apps
    migration = importlib.import_module('apps.base.migrations.0055_mark_audit_numbers')
    migration.refresh_audit(state, SimpleNamespace(connection=connection))
    history.refresh_from_db()
    assert [change['number'] for change in history.mark_changes] == [marks[0].number, None, 731, None]
    assert item.history.count() == count and history.history_date == timestamp
    assert history.history_user_id == writer_user.pk
    status = DigestStatus.objects.get(name='audit')
    assert status.stale and status.dirty_seq == (8 if tracked_digest else 1)
    unrelated.refresh_from_db()
    assert not unrelated.stale


@pytest.mark.parametrize('failure', ['second_row', 'audit', 'dirty_flags', 'receipt'])
@pytest.mark.parametrize('recalculate', [False, True])
def test_failures_roll_back_entire_batch_and_allow_same_nonce_retry(client, writer_user, marks, monkeypatch, failure, recalculate):
    from apps.base import responses
    from apps.piano_di_taglio import mark_bulk_edit
    from simple_history.manager import HistoryManager

    client.force_login(writer_user)
    changes = {'operator': 'Corrected', **({'recalculate_volumes': True} if recalculate else {})}
    body = {**payload(marks, changes), 'nonce': str(uuid4())}
    before = list(TreeMark.objects.values())
    item = marks[0].harvest_plan_item
    parent = HarvestPlanItem.objects.values().get(pk=item.pk)
    history_count = item.history.count()
    for name in ('audit', f'mark_trees_{item.pk}'):
        DigestStatus.objects.update_or_create(name=name, defaults={'stale': False, 'dirty_seq': 7})
    dirty_flags = list(DigestStatus.objects.order_by('pk').values())

    def fail(*args, **kwargs):
        raise RuntimeError('Injected batch failure')

    original_save = TreeMark.save
    def fail_second_row(tm, *args, **kwargs):
        if tm.pk == marks[1].pk:
            fail()
        return original_save(tm, *args, **kwargs)

    with monkeypatch.context() as broken:
        if failure == 'second_row':
            broken.setattr(TreeMark, 'save', fail_second_row)
        elif failure == 'audit':
            broken.setattr(HistoryManager, 'bulk_history_create', fail)
        elif failure == 'dirty_flags':
            broken.setattr(mark_bulk_edit, 'mark_stale', fail)
        else:
            broken.setattr(responses, 'save_nonce', fail)
        with pytest.raises(RuntimeError, match='Injected batch failure'):
            post(client, body)
    assert list(TreeMark.objects.values()) == before
    assert HarvestPlanItem.objects.values().get(pk=item.pk) == parent
    assert item.history.count() == history_count
    assert list(DigestStatus.objects.order_by('pk').values()) == dirty_flags
    assert not UsedNonce.objects.filter(nonce=body['nonce']).exists()
    assert post(client, body).status_code == 200
    assert item.history.count() == history_count + 1
    assert TreeMark.objects.filter(operator='Corrected', version=2).count() == len(marks)
