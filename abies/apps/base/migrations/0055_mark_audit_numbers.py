"""Freeze missing tree numbers and refresh their audit presentation."""
from django.db import migrations
from django.db.models import F


def refresh_audit(apps, schema_editor):
    alias = schema_editor.connection.alias
    history = apps.get_model('base', 'HistoricalHarvestPlanItem').objects.using(alias)
    marks = apps.get_model('base', 'TreeMark').objects.using(alias)
    for entry in history.filter(mark_changes__isnull=False).iterator():
        missing = {change['row_id'] for change in entry.mark_changes if 'number' not in change}
        if missing:
            numbers = dict(marks.filter(pk__in=missing).values_list('pk', 'number'))
            for change in entry.mark_changes:
                if 'number' not in change:
                    change['number'] = numbers.get(change['row_id'])
            history.filter(history_id=entry.history_id).update(mark_changes=entry.mark_changes)
    statuses = apps.get_model('base', 'DigestStatus').objects.using(alias)
    updated = statuses.filter(name='audit').update(stale=True, dirty_seq=F('dirty_seq') + 1)
    if not updated and history.filter(mark_changes__isnull=False).exists():
        statuses.create(name='audit', stale=True, dirty_seq=1)


class Migration(migrations.Migration):
    dependencies = [('base', '0054_mark_bulk_edit_history')]
    operations = [migrations.RunPython(refresh_audit, migrations.RunPython.noop)]
