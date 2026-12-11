from django.core.management.base import BaseCommand

from companies.models import Company
from companies.tasks import enrich_company_task


class Command(BaseCommand):
    help = "Lit le site web des entreprises et calcule leurs embeddings."

    def add_arguments(self, parser):
        parser.add_argument("--all", action="store_true", help="Retraiter aussi les entreprises déjà enrichies.")
        parser.add_argument("--skip-web", action="store_true", help="Ne pas lire les sites, recalculer les embeddings seulement.")
        parser.add_argument("--sync", action="store_true", help="Exécuter ici, sans passer par le worker Celery.")
        parser.add_argument("--limit", type=int, default=None)
        parser.add_argument(
            "--retry-websites",
            action="store_true",
            help="Relancer la recherche du site pour les entreprises qui n'en ont pas (après un nouvel import).",
        )
        parser.add_argument(
            "--web-search",
            action="store_true",
            help="Si la devinette échoue, chercher le site avec le LLM et la recherche web (payant).",
        )

    def handle(self, *args, **opts):
        """
        Elle trouve le site web.
        Elle lit le site et les réduit à du texte brut.
        Elle repère les technologies citées sur le site : Python, Django, Java, Docker…
        Elle calcule l'embedding, c'est-à-dire un vecteur qui représente le « sens » de la fiche (identité, technologies et texte du site).
        C'est lui qui permet ensuite de trouver les entreprises les plus proches de ton CV.

        Usage:
        docker compose exec web python manage.py enrich_companies
        docker compose exec web python manage.py enrich_companies --retry-websites
        docker compose exec web python manage.py enrich_companies --retry-websites --web-search
        """
        qs = Company.objects.all()
        if opts["retry_websites"]:
            qs = qs.filter(website="")
            qs.update(website_checked=False)
        elif not opts["all"]:
            qs = qs.filter(embedding__isnull=True)
        ids = list(qs.values_list("id", flat=True)[: opts["limit"]])

        task_kwargs = {"skip_web": opts["skip_web"], "web_search": opts["web_search"]}
        for i, company_id in enumerate(ids, 1):
            if opts["sync"]:
                enrich_company_task(company_id, **task_kwargs)
                self.stdout.write(f"  {i}/{len(ids)}")
            else:
                enrich_company_task.delay(company_id, **task_kwargs)

        verb = "traitées" if opts["sync"] else "envoyées au worker Celery"
        self.stdout.write(self.style.SUCCESS(f"{len(ids)} entreprises {verb}."))
