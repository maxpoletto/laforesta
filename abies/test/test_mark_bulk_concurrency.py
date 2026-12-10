"""Overlapping bulk edits serialize on the same SQLite WAL database."""
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest
from django.db import connection, connections
from django.test import Client

from apps.piano_di_taglio import mark_bulk_edit
from test.test_mark_bulk_edit import marks, payload, post  # noqa: F401 — shared fixture

pytestmark = pytest.mark.django_db(transaction=True)


@pytest.mark.parametrize('nonce_mode', ['none', 'distinct', 'shared'])
@pytest.mark.parametrize('recalculate', [False, True])
def test_overlapping_requests_commit_one_batch(writer_user, marks, tmp_path, monkeypatch, nonce_mode, recalculate):
    if connection.vendor != 'sqlite':
        pytest.skip('This fixture snapshots SQLite for independent connections')
    clients = [Client(raise_request_exception=False), Client(raise_request_exception=False)]
    for client in clients:
        client.force_login(writer_user)
    bodies = [payload(marks[:2], {'group': 'C'}), payload(list(reversed(marks[1:])), {'operator': 'Second'})]
    if recalculate:
        bodies[0]['changes']['recalculate_volumes'] = True
        bodies[1]['changes']['recalculate_mass'] = True
    if nonce_mode == 'shared':
        bodies = [{**bodies[0], 'nonce': 'same-batch'} for _ in range(2)]
    elif nonce_mode == 'distinct':
        bodies = [{**body, 'nonce': f'batch-{i}'} for i, body in enumerate(bodies)]
    database = tmp_path / 'mark-bulk-concurrency.sqlite3'
    connection.ensure_connection()
    with closing(sqlite3.connect(database)) as snapshot:
        connection.connection.backup(snapshot)
        assert snapshot.execute('PRAGMA journal_mode=WAL').fetchone()[0] == 'wal'
    monkeypatch.setitem(connections.databases, 'default', {**connection.settings_dict, 'NAME': str(database)})
    first_before_commit, release_first, second_at_write = (threading.Event() for _ in range(3))
    original_mark_stale = mark_bulk_edit.mark_stale

    def pause_first(*args):
        if threading.current_thread().name.startswith('first'):
            first_before_commit.set()
            assert release_first.wait(10)
        return original_mark_stale(*args)

    monkeypatch.setattr(mark_bulk_edit, 'mark_stale', pause_first)

    def submit(index):
        def observe(execute, sql, params, many, context):
            if index == 1 and sql.lstrip().upper().startswith(('UPDATE', 'INSERT')):
                second_at_write.set()
            return execute(sql, params, many, context)
        try:
            with connections['default'].execute_wrapper(observe):
                return post(clients[index], bodies[index])
        finally:
            connections.close_all()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='first') as first_pool, \
            ThreadPoolExecutor(max_workers=1, thread_name_prefix='second') as second_pool:
        first = first_pool.submit(submit, 0)
        try:
            assert first_before_commit.wait(10)
            second = second_pool.submit(submit, 1)
            assert second_at_write.wait(10)
            assert not second.done(), 'The second request overlaps the uncommitted first request'
        finally:
            release_first.set()
        first_response, second_response = first.result(10), second.result(10)
    assert first_response.status_code == 200, first_response.content
    assert second_response.status_code == (200 if nonce_mode == 'shared' else 400), second_response.content
    if nonce_mode == 'shared':
        assert second_response.json() == first_response.json()
    else:
        assert second_response.json()['status'] == 'conflict'
    with closing(sqlite3.connect(database)) as snapshot:
        snapshot.row_factory = sqlite3.Row
        rows = list(snapshot.execute('SELECT id, "group", operator, version FROM base_treemark ORDER BY id'))
        assert [(row['group'], row['operator'], row['version']) for row in rows] == [
            ('C', 'Alice', 2), ('C', 'Bob', 2), ('A', 'Alice', 1)]
        history = list(snapshot.execute('SELECT mark_changes FROM base_historicalharvestplanitem WHERE mark_changes IS NOT NULL'))
        assert len(history) == 1
        assert [row['row_id'] for row in json.loads(history[0]['mark_changes'])] == [marks[0].pk, marks[1].pk]
        assert snapshot.execute('SELECT COUNT(*) FROM base_usednonce').fetchone()[0] == (nonce_mode != 'none')
