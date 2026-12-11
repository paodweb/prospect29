from django.contrib import admin

from .models import CandidateProfile, Company, Match
from .tasks import enrich_company_task


@admin.register(Company)
class CompanyAdmin(admin.ModelAdmin):
    list_display = ("name", "commune", "naf", "effectif_tranche", "website", "website_reliability", "has_embedding", "enriched_at")
    list_filter = ("website_reliability", "naf", "effectif_tranche", "website_checked")
    search_fields = ("name", "siren", "commune", "site_text")
    list_editable = ("website",)  # corriger un site mal détecté directement dans la liste
    readonly_fields = ("tech_keywords", "enriched_at", "created_at", "updated_at")
    exclude = ("embedding",)
    actions = ["enrich", "re_embed"]

    def save_model(self, request, obj, form, change):
        # Un site saisi ou corrigé à la main a été vérifié par l'utilisateur : il est fiable.
        if "website" in form.changed_data:
            obj.website_reliability = Company.Reliability.FIABLE if obj.website else ""
        super().save_model(request, obj, form, change)

    @admin.display(boolean=True, description="embedding")
    def has_embedding(self, obj):
        return obj.embedding is not None

    @admin.action(description="Relire le site web + recalculer l'embedding")
    def enrich(self, request, queryset):
        for company in queryset:
            enrich_company_task.delay(company.id)
        self.message_user(request, f"{queryset.count()} entreprise(s) en cours d'enrichissement.")

    @admin.action(description="Recalculer l'embedding seulement")
    def re_embed(self, request, queryset):
        for company in queryset:
            enrich_company_task.delay(company.id, skip_web=True)
        self.message_user(request, f"{queryset.count()} embedding(s) en cours de calcul.")


@admin.register(CandidateProfile)
class CandidateProfileAdmin(admin.ModelAdmin):
    list_display = ("title", "departement", "status", "progress_done", "progress_total", "created_at")
    exclude = ("embedding",)


@admin.register(Match)
class MatchAdmin(admin.ModelAdmin):
    list_display = ("company", "profile", "score", "distance", "scored_at")
    list_filter = ("profile",)
    search_fields = ("company__name",)
