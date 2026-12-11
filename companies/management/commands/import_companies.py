from django.core.management.base import BaseCommand

from companies.models import Company
from companies.services.sirene import NAF_NUMERIQUE, iter_companies


class Command(BaseCommand):
    help = "Importe les entreprises actives d'un département depuis l'API Recherche d'entreprises."

    def add_arguments(self, parser):
        parser.add_argument("--departement", default="29")
        parser.add_argument(
            "--naf",
            nargs="*",
            default=list(NAF_NUMERIQUE),
            help="Codes NAF (format 62.01Z). Par défaut : les codes du numérique.",
        )
        parser.add_argument("--effectif-min", type=int, default=10)
        parser.add_argument("--max-pages", type=int, default=None, help="Pour tester sur un petit volume.")

    def handle(self, *args, **opts):
        """
        Cette commande ne lit aucun site web : elle ne fournit que l'identité administrative de l'entreprise.

        Usage:
        docker compose exec web python manage.py import_companies --departement 29 --effectif-min 10
        docker compose exec web python manage.py import_companies --naf 10.13A 10.51A --effectif-min 100
        """
        created = updated = 0
        for data in iter_companies(
            opts["naf"], opts["departement"], opts["effectif_min"], max_pages=opts["max_pages"]
        ):
            _, is_new = Company.objects.update_or_create(siren=data.pop("siren"), defaults=data)
            created += is_new
            updated += not is_new
            if (created + updated) % 25 == 0:
                self.stdout.write(f"  {created + updated} entreprises traitées...")
        self.stdout.write(self.style.SUCCESS(f"{created} créées, {updated} mises à jour."))
