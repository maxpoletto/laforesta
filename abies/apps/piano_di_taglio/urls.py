"""Piano di taglio URL patterns."""

from django.urls import path

from apps.piano_di_taglio import mark_bulk_edit, views

urlpatterns = [
    # Read endpoints (digests).
    path('plans/data/', views.plans_data_view,
         name='piano-di-taglio-plans-data'),
    path('items/data/', views.items_data_view,
         name='piano-di-taglio-items-data'),
    path('mark-trees/<int:item_id>/', views.mark_trees_data_view,
         name='piano-di-taglio-mark-trees-data'),

    # Plan CRUD.
    path('plan/save/', views.plan_save_view,
         name='piano-di-taglio-plan-save'),
    path('plan/delete/<int:plan_id>/', views.plan_delete_view,
         name='piano-di-taglio-plan-delete'),

    # Plan CSV import / plan-level Esporta.
    path('plan/import-csv/', views.plan_csv_import_view,
         name='piano-di-taglio-plan-import-csv'),
    path('plan/export/<int:plan_id>/', views.plan_export_view,
         name='piano-di-taglio-plan-export'),
    path('plan/export/<int:plan_id>/<str:section>/',
         views.plan_section_export_view,
         name='piano-di-taglio-plan-section-export'),

    # Plan-item CRUD.
    path('item/data/<int:item_id>/', views.item_data_view,
         name='piano-di-taglio-item-data'),
    path('item/form/', views.item_form_view,
         name='piano-di-taglio-item-form-add'),
    path('item/form/<int:item_id>/', views.item_form_view,
         name='piano-di-taglio-item-form-edit'),
    path('item/save/', views.item_save_view,
         name='piano-di-taglio-item-save'),
    path('item/delete/', views.item_delete_view,
         name='piano-di-taglio-items-delete'),
    path('item/delete/<int:item_id>/', views.item_delete_view,
         name='piano-di-taglio-item-delete'),

    # Per-item Esporta (martellate + prelievi zip).
    path('item/export/<int:item_id>/', views.item_export_view,
         name='piano-di-taglio-item-export'),

    # Apri / Chiudi / Riapri cantiere.
    path('transition/save/', views.transition_save_view,
         name='piano-di-taglio-transition-save'),

    # Tree-mark form + CRUD + CSV import.
    path('mark/form/', views.mark_form_view,
         name='piano-di-taglio-mark-form-add'),
    path('mark/form/<int:mark_id>/', views.mark_form_view,
         name='piano-di-taglio-mark-form-edit'),
    path('mark/save/', views.mark_save_view,
         name='piano-di-taglio-mark-save'),
    path('mark/bulk-edit/', mark_bulk_edit.save,
         name='piano-di-taglio-mark-bulk-edit'),
    path('mark/delete/', views.mark_delete_view,
         name='piano-di-taglio-mark-delete'),
    path('mark/import-csv/', views.mark_csv_import_view,
         name='piano-di-taglio-mark-import-csv'),
    path('mark/export-csv/<int:item_id>/', views.mark_csv_export_view,
         name='piano-di-taglio-mark-export-csv'),
    path('mark/dendrometry/export/<int:item_id>/',
         views.mark_dendrometry_export_view,
         name='piano-di-taglio-mark-dendrometry-export'),
]
