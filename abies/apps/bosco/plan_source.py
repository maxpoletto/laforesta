"""Shared harvest-plan source for Bosco's planned-harvest maps."""

from django.contrib.auth.decorators import login_required
from django.http import JsonResponse

from apps.base.models import HarvestPlan
from apps.base.selectors import active_or_default_harvest_plan
from config.constants import (
    FIELD_ACTIVE, FIELD_ACTIVE_ID, FIELD_ID, FIELD_NAME, FIELD_PLANS,
    FIELD_YEAR_START, FIELD_YEAR_END,
)


@login_required
def data_view(request):
    default = active_or_default_harvest_plan()
    return JsonResponse({
        FIELD_ACTIVE_ID: default.id if default else None,
        FIELD_PLANS: [
            {
                FIELD_ID: p.id,
                FIELD_NAME: p.name,
                FIELD_YEAR_START: p.year_start,
                FIELD_YEAR_END: p.year_end,
                FIELD_ACTIVE: p.active,
            }
            for p in HarvestPlan.objects.order_by('-year_start', 'name')
        ],
    })
