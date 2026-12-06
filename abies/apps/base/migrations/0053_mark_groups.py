"""Retain operational groups on marked trees and refresh their cached tables."""
from django.db import migrations, models
from django.db.models import F


def refresh_marks(apps, schema_editor):
    apps.get_model('base', 'DigestStatus').objects.using(schema_editor.connection.alias).filter(
        name__startswith='mark_trees_',
    ).update(stale=True, dirty_seq=F('dirty_seq') + 1)


class Migration(migrations.Migration):
    dependencies = [('base', '0052_terrain_only_refresh')]
    operations = [
        migrations.AddField(model_name='treemark', name='group',
            field=models.CharField(max_length=1, blank=True, default='')),
        migrations.RunPython(refresh_marks, migrations.RunPython.noop),
    ]
