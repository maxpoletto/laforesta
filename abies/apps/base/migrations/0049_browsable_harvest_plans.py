"""Refresh forecasts so Bosco can browse plans without activating them."""
from django.db import migrations
from django.db.models import F


def refresh_forecast(apps, schema_editor):
    statuses = apps.get_model('base', 'DigestStatus').objects.using(schema_editor.connection.alias)
    updated = statuses.filter(name='future_production').update(stale=True, dirty_seq=F('dirty_seq') + 1)
    alias = schema_editor.connection.alias
    if not updated and (apps.get_model('base', 'HarvestPlan').objects.using(alias).exists()
                        or apps.get_model('base', 'User').objects.using(alias).exists()):
        statuses.create(name='future_production', stale=True, dirty_seq=1)


class Migration(migrations.Migration):
    dependencies = [('base', '0048_terrain_progress_labels')]
    operations = [migrations.RunPython(refresh_forecast, migrations.RunPython.noop)]
