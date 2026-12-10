"""Short terrain retention does not require repeated expensive hourly scans."""
import pytest

from apps.bosco.management.commands import run_terrain_worker as worker


@pytest.mark.django_db
def test_cleanup_runs_independently_of_hourly_consistency_checks(monkeypatch):
    elapsed = [0]
    calls = {'cleanup': [], 'schedule': [], 'satellite': []}
    class Stop(Exception):
        pass
    def advance(_):
        elapsed[0] += 60
        if elapsed[0] > 660:
            raise Stop
    monkeypatch.setattr(worker.time, 'monotonic', lambda: elapsed[0])
    monkeypatch.setattr(worker.time, 'sleep', advance)
    monkeypatch.setattr(worker, 'close_old_connections', lambda: None)
    monkeypatch.setattr(worker.satellite_refresh, 'discard_interrupted_staging', lambda: None)
    monkeypatch.setattr(worker.terrain_products, 'recover', lambda: None)
    monkeypatch.setattr(worker.terrain_products, 'prune', lambda _: calls['cleanup'].append(elapsed[0]))
    monkeypatch.setattr(worker.terrain_queue, 'schedule', lambda _: calls['schedule'].append(elapsed[0]))
    monkeypatch.setattr(worker.satellite_refresh, 'prune', lambda _: calls['satellite'].append(elapsed[0]))
    monkeypatch.setattr(worker.terrain_queue, 'claim', lambda: None)
    monkeypatch.setattr(worker.terrain_imports, 'process_pending', lambda: False)
    with pytest.raises(Stop):
        worker.Command().run(once=False)
    assert calls == {'cleanup': [0, 300, 600], 'schedule': [0], 'satellite': [0]}
