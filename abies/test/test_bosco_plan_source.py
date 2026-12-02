"""Independent Bosco browsing and explicit harvest-plan activation."""

import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pytest
from django.db import connection, connections
from django.test import Client

from apps.base.models import HarvestPlan, Role, User


@pytest.fixture
def writer_client(writer_user):
    client = Client()
    client.force_login(writer_user)
    return client


@pytest.fixture
def reader_client(reader_user):
    client = Client()
    client.force_login(reader_user)
    return client


def _post(client, url, data):
    return client.post(url, data=json.dumps(data), content_type='application/json')


class TestBoscoPlanSource:
    DATA_URL = '/api/bosco/plan-source/data/'
    SAVE_URL = '/api/bosco/plan-source/save/'

    def test_data_defaults_to_current_plan_with_greatest_end_year(
            self, writer_client, monkeypatch,
    ):
        monkeypatch.setattr(
            'apps.base.selectors.timezone.localdate',
            lambda: date(2026, 6, 10),
        )
        HarvestPlan.objects.create(name='Old', year_start=2010, year_end=2020)
        short = HarvestPlan.objects.create(
            name='Current short', year_start=2020, year_end=2030,
        )
        long = HarvestPlan.objects.create(
            name='Current long', year_start=2020, year_end=2035,
        )

        resp = writer_client.get(self.DATA_URL)

        assert resp.status_code == 200
        data = resp.json()
        assert data['active_id'] == long.id
        active_by_id = {p['id']: p['active'] for p in data['plans']}
        assert active_by_id[long.id] is False
        assert active_by_id[short.id] is False

    def test_data_prefers_runtime_active_plan(self, writer_client, monkeypatch):
        monkeypatch.setattr(
            'apps.base.selectors.timezone.localdate',
            lambda: date(2026, 6, 10),
        )
        manual = HarvestPlan.objects.create(
            name='Manual', year_start=2010, year_end=2020, active=True,
        )
        current = HarvestPlan.objects.create(
            name='Current', year_start=2020, year_end=2035,
        )

        resp = writer_client.get(self.DATA_URL)

        assert resp.status_code == 200
        data = resp.json()
        assert data['active_id'] == manual.id
        active_by_id = {p['id']: p['active'] for p in data['plans']}
        assert active_by_id[manual.id] is True
        assert active_by_id[current.id] is False

    def test_data_empty_is_robust(self, writer_client, db):
        resp = writer_client.get(self.DATA_URL)

        assert resp.status_code == 200
        assert resp.json() == {'active_id': None, 'plans': []}

    def test_browsing_cannot_activate_a_plan(self, writer_client, reader_client):
        plan = HarvestPlan.objects.create(name='Active', year_start=2026, year_end=2040, active=True)
        for client in (writer_client, reader_client):
            assert client.get(self.DATA_URL).status_code == 200
            assert _post(client, self.SAVE_URL, {'harvest_plan_id': plan.id}).status_code == 404
        plan.refresh_from_db()
        assert plan.active and plan.version == 1 and plan.history.count() == 1

    def test_bosco_control_replaces_settings_section(self, writer_client):
        html = writer_client.get('/bosco').content.decode()
        assert 'data-role="plan-source"' in html
        assert html.index('data-role="plan-source"') < html.index('data-role="cadastral-toggle"')
        assert 'data-settings-section="future-production"' not in html

    def test_print_preview_is_available_to_readers(self, reader_client):
        html = reader_client.get('/bosco').content.decode()
        assert '<option value="10">Calendario di taglio</option>' in html
        assert 'data-action="print-map"' in html
        assert 'id="tmpl-bosco-map-print"' in html
        assert 'data-action="download-map"' in html


def _save_plan(client, plan, **overrides):
    return _post(client, '/api/piano-di-taglio/plan/save/', {
        'row_id': plan.id, 'version': plan.version, 'name': plan.name,
        'description': plan.description, 'year_start': plan.year_start, 'year_end': plan.year_end,
        **overrides,
    })


def test_edit_checkbox_switches_activation_atomically(writer_client):
    old = HarvestPlan.objects.create(name='Old', year_start=2020, year_end=2030, active=True)
    selected = HarvestPlan.objects.create(name='Selected', year_start=2026, year_end=2040)
    response = _save_plan(writer_client, selected, active=True, nonce='activate')
    assert response.status_code == 200, response.content
    old.refresh_from_db()
    selected.refresh_from_db()
    assert not old.active and selected.active
    assert old.version == selected.version == 2
    assert old.history.count() == selected.history.count() == 2
    patches = {patch['row_id']: patch['record'] for patch in response.json()['patches']}
    assert patches[old.id][-1] is False and patches[selected.id][-1] is True
    assert response.json()['invalidates']['data_ids'] == ['future_production']
    replay = _post(writer_client, '/api/piano-di-taglio/plan/save/', {
        'row_id': selected.id, 'version': 1, 'name': selected.name, 'description': '',
        'year_start': 2026, 'year_end': 2040, 'active': True, 'nonce': 'activate',
    })
    assert replay.status_code == 200 and replay.json() == response.json()
    selected.refresh_from_db()
    assert selected.version == 2


def test_stale_plan_cannot_deactivate_the_current_one(writer_client):
    active = HarvestPlan.objects.create(name='Active', year_start=2020, year_end=2030, active=True)
    selected = HarvestPlan.objects.create(name='Selected', year_start=2026, year_end=2040)
    response = _save_plan(writer_client, selected, active=True, version=999)
    assert response.status_code == 400 and response.json()['status'] == 'conflict'
    active.refresh_from_db()
    assert active.active and active.version == 1


def test_uncheck_and_legacy_metadata_updates(writer_client):
    plan = HarvestPlan.objects.create(name='Active', year_start=2026, year_end=2040, active=True)
    assert _save_plan(writer_client, plan, description='Metadata only').status_code == 200
    plan.refresh_from_db()
    assert plan.active
    assert _save_plan(writer_client, plan, active=False).status_code == 200
    assert not HarvestPlan.objects.filter(active=True).exists()


def test_failed_activation_rolls_back_peer_changes(writer_client, monkeypatch):
    old = HarvestPlan.objects.create(name='Old', year_start=2020, year_end=2030, active=True)
    selected = HarvestPlan.objects.create(name='Selected', year_start=2026, year_end=2040)
    save = HarvestPlan.save
    def fail_selected(self, *args, **kwargs):
        if self.pk == selected.pk:
            raise RuntimeError('failed activation')
        return save(self, *args, **kwargs)
    monkeypatch.setattr(HarvestPlan, 'save', fail_selected)
    with pytest.raises(RuntimeError, match='failed activation'):
        _save_plan(writer_client, selected, active=True)
    old.refresh_from_db()
    assert old.active and old.version == 1 and old.history.count() == 1


def test_readers_cannot_activate(reader_client):
    plan = HarvestPlan.objects.create(name='Plan', year_start=2026, year_end=2040)
    assert _save_plan(reader_client, plan, active=True).status_code == 403


@pytest.mark.django_db(transaction=True)
@pytest.mark.parametrize('initial_active', [False, True])
@pytest.mark.parametrize('use_nonce', [False, True])
def test_competing_plan_activations_are_serialized(
        writer_user, tmp_path, monkeypatch, initial_active, use_nonce):
    """Overlapping requests from separate operators must both save coherently."""
    if connection.vendor != 'sqlite':
        pytest.skip('This fixture snapshots SQLite for independent connections')
    from apps.piano_di_taglio import views

    old = (HarvestPlan.objects.create(name='Old', year_start=2020, year_end=2030, active=True)
           if initial_active else None)
    plans = [HarvestPlan.objects.create(name=name, year_start=2026, year_end=2040)
             for name in ('First', 'Second')]
    other_writer = User.objects.create_user(username='other-planner', role=Role.WRITER)
    clients = [Client(raise_request_exception=False) for _ in plans]
    for client, actor in zip(clients, [writer_user, other_writer]):
        client.force_login(actor)
    database = tmp_path / 'plan-concurrency.sqlite3'
    connection.ensure_connection()
    with sqlite3.connect(database) as snapshot:
        connection.connection.backup(snapshot)
    # New thread-local connections use the file-backed snapshot; pytest keeps
    # its original connection for fixture cleanup.
    monkeypatch.setitem(connections.databases, 'default', {
        **connection.settings_dict, 'NAME': str(database),
    })
    first_before_commit = threading.Event()
    release_first = threading.Event()
    second_at_write = threading.Event()
    original_mark_stale = views.mark_stale

    def pause_first(*args, **kwargs):
        if threading.current_thread().name.startswith('first'):
            first_before_commit.set()
            assert release_first.wait(10)
        return original_mark_stale(*args, **kwargs)

    monkeypatch.setattr(views, 'mark_stale', pause_first)

    def submit(index):
        def observe(execute, sql, params, many, context):
            if index == 1 and sql.lstrip().upper().startswith((
                'UPDATE "BASE_HARVESTPLAN"', 'INSERT INTO "BASE_USEDNONCE"',
            )):
                second_at_write.set()
            return execute(sql, params, many, context)
        try:
            with connections['default'].execute_wrapper(observe):
                nonce = {'nonce': f'activate-{index}'} if use_nonce else {}
                return _save_plan(clients[index], plans[index], active=True, **nonce)
        finally:
            connections.close_all()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='first') as first_pool, \
            ThreadPoolExecutor(max_workers=1, thread_name_prefix='second') as second_pool:
        first = first_pool.submit(submit, 0)
        try:
            assert first_before_commit.wait(10)
            second = second_pool.submit(submit, 1)
            assert second_at_write.wait(10)
        finally:
            release_first.set()
        responses = [first.result(10), second.result(10)]

    for response in responses:
        assert response.status_code == 200, response.content
    with sqlite3.connect(database) as snapshot:
        rows = {pk: (active, version) for pk, active, version in snapshot.execute(
            'SELECT id, active, version FROM base_harvestplan',
        )}
        assert rows[plans[0].pk] == (False, 3)
        assert rows[plans[1].pk] == (True, 2)
        assert sum(active for active, _ in rows.values()) == 1
        if old:
            assert rows[old.pk] == (False, 2)
        history = snapshot.execute(
            'SELECT active, version, history_user_id FROM base_historicalharvestplan '
            'WHERE id = ? ORDER BY version', [plans[0].pk],
        ).fetchall()
        assert history == [(False, 1, None), (True, 2, writer_user.pk), (False, 3, other_writer.pk)]
        assert snapshot.execute('SELECT COUNT(*) FROM base_usednonce').fetchone()[0] == (2 if use_nonce else 0)
