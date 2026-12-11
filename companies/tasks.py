"""Tâches Celery : tout ce qui est lent (réseau, modèle d'embeddings, LLM) tourne ici."""

import logging

from celery import shared_task
from django.db.models import F, Q
from django.utils import timezone
from pgvector.django import CosineDistance

from .models import CandidateProfile, Company, Match
from .services import embeddings, enrichment, llm, scoring

log = logging.getLogger(__name__)


@shared_task
def enrich_company_task(company_id, skip_web=False, web_search=False):
    """Lit le site de l'entreprise puis calcule son embedding."""
    company = Company.objects.get(pk=company_id)
    if not skip_web:
        enrichment.enrich_company(company, web_search=web_search)
    company.embedding = embeddings.embed_passage(company.profile_text())
    company.save(update_fields=["embedding", "updated_at"])


@shared_task
def run_matching(profile_id):
    """Étages 1 et 2 : filtre SQL puis présélection par embeddings. Lance ensuite l'étage 3."""
    profile = CandidateProfile.objects.get(pk=profile_id)
    try:
        profile.status = CandidateProfile.Status.RUNNING
        profile.error = ""
        profile.embedding = embeddings.embed_query(profile.cv_text)
        profile.save()

        # --- Étage 1 : filtre SQL classique ---
        qs = Company.objects.filter(embedding__isnull=False, departement=profile.departement)
        if profile.effectif_min:
            qs = qs.filter(effectif_min__gte=profile.effectif_min)
        if profile.naf_prefix_list:
            naf_q = Q()
            for prefix in profile.naf_prefix_list:
                naf_q |= Q(naf__startswith=prefix)
            qs = qs.filter(naf_q)

        # --- Étage 2 : les N plus proches du CV au sens des embeddings ---
        closest = list(
            qs.annotate(distance=CosineDistance("embedding", profile.embedding)).order_by("distance")[
                : profile.top_n
            ]
        )
        if not closest:
            raise RuntimeError(
                "Aucune entreprise avec embedding ne correspond aux filtres. "
                "As-tu lancé import_companies puis enrich_companies ?"
            )

        profile.matches.exclude(company__in=closest).delete()
        match_ids = []
        for company in closest:
            match, _ = Match.objects.update_or_create(
                profile=profile, company=company, defaults={"distance": company.distance}
            )
            match_ids.append(match.id)

        profile.progress_total = len(match_ids)
        profile.progress_done = 0
        profile.save(update_fields=["progress_total", "progress_done"])

        # --- Étage 3 : une tâche LLM par entreprise, en parallèle ---
        for match_id in match_ids:
            score_match_task.delay(match_id)

    except Exception as exc:
        log.exception("Échec du matching")
        profile.status = CandidateProfile.Status.ERROR
        profile.error = str(exc)
        profile.save(update_fields=["status", "error"])


@shared_task(
    rate_limit="30/m",  # limite les appels au LLM par worker
    autoretry_for=(ConnectionError, TimeoutError),
    retry_backoff=True,
    max_retries=3,
)
def score_match_task(match_id):
    """Étage 3 : le LLM note une entreprise pour un profil."""
    match = Match.objects.select_related("profile", "company").get(pk=match_id)
    try:
        result = scoring.score_company(match.profile.cv_text, match.company)
        match.score_stack = result.stack
        match.score_secteur = result.secteur
        match.score_capacite = result.capacite
        match.score = result.total
        match.points_communs = result.points_communs
        match.reserves = result.reserves
        match.angle = result.angle_candidature
        match.scored_at = timezone.now()
        match.error = ""
    except llm.LLMError as exc:
        match.error = str(exc)
    except Exception as exc:  # erreur réseau ou d'API : on note et on continue
        log.exception("Erreur LLM")
        match.error = f"{type(exc).__name__} : {exc}"
    match.save()

    # Avancement : incrément atomique, sans risque de collision entre workers
    CandidateProfile.objects.filter(pk=match.profile_id).update(progress_done=F("progress_done") + 1)
    CandidateProfile.objects.filter(
        pk=match.profile_id, progress_done__gte=F("progress_total")
    ).update(status=CandidateProfile.Status.DONE)


@shared_task
def generate_message_task(match_id):
    """RAG : CV + fiche entreprise + analyse du LLM -> e-mail personnalisé."""
    match = Match.objects.select_related("profile", "company").get(pk=match_id)
    try:
        match.message = scoring.generate_message(match.profile.cv_text, match.company, match)
        match.error = ""
    except Exception as exc:
        log.exception("Erreur génération du message")
        match.error = f"{type(exc).__name__} : {exc}"
    match.message_pending = False
    match.save(update_fields=["message", "message_pending", "error"])
