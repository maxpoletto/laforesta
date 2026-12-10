"""Run the SQLite-backed terrain coordinator in its own process."""
import fcntl
import time

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import close_old_connections
from django.utils import timezone

from apps.base.models import TerrainImport, TerrainRefresh
from apps.bosco import satellite_refresh, terrain_imports, terrain_products, terrain_queue


class Command(BaseCommand):
    help = 'Process satellite, hillshade and print context refreshes queued in Cartografia or by the schedule.'

    def add_arguments(self, parser):
        parser.add_argument('--once', action='store_true', help='Check the schedule and process one queued job.')

    def handle(self, *args, **options):
        settings.SATELLITE_DIR.mkdir(parents=True, exist_ok=True)
        with (settings.SATELLITE_DIR / '.worker.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise CommandError('A terrain worker is already running for this instance.') from exc
            self.run(once=options['once'])

    def run(self, *, once):
        satellite_refresh.discard_interrupted_staging()
        terrain_products.recover()
        TerrainImport.objects.filter(state='inspecting').update(state='inspect')
        TerrainImport.objects.filter(state='accepting').update(state='accept')
        TerrainRefresh.objects.filter(state=TerrainRefresh.State.RUNNING).update(
            state=TerrainRefresh.State.QUEUED,
        )
        next_check = next_cleanup = 0

        def check_schedule():
            nonlocal next_check, next_cleanup
            if time.monotonic() >= next_cleanup:
                terrain_products.prune(timezone.now())
                next_cleanup = time.monotonic() + 5 * 60
            if time.monotonic() < next_check:
                return
            now = timezone.now()
            terrain_queue.schedule(now)
            satellite_refresh.prune(now)
            next_check = time.monotonic() + 60 * 60

        while True:
            close_old_connections()
            check_schedule()
            imported = terrain_imports.process_pending()
            job = terrain_queue.claim()
            if job:
                satellite_refresh.refresh(job, timezone.now(), check_schedule)
            if once:
                return
            if not job and not imported:
                time.sleep(2)
