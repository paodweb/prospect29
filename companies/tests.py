"""Tests sans réseau : l'API Sirene, les sites web, le modèle d'embeddings et le LLM sont simulés.

Lancer : python manage.py test companies
(Les tests de matching vectoriel nécessitent PostgreSQL + pgvector et sont ignorés sous SQLite.)
"""

import json
import unittest
from unittest import mock

from django.db import connection
from django.test import SimpleTestCase, TestCase

from .models import CandidateProfile, Company, Match
from .services import enrichment, llm, scoring, sirene

API_SAMPLE = {
    "siren": "123456789",
    "nom_complet": "BREIZH SOFT",
    "activite_principale": "62.01Z",
    "tranche_effectif_salarie": "12",
    "siege": {"siret": "12345678900011", "code_postal": "35000", "libelle_commune": "RENNES"},
    "matching_etablissements": [
        {"siret": "12345678900029", "code_postal": "29200", "libelle_commune": "BREST", "adresse": "1 RUE X 29200 BREST"}
    ],
}


class SireneTests(SimpleTestCase):
    def test_tranches_from(self):
        self.assertEqual(sirene.tranches_from(50)[:2], ["21", "22"])
        self.assertNotIn("03", sirene.tranches_from(10))

    def test_parse_prefers_local_etablissement(self):
        data = sirene.parse_result(API_SAMPLE, "29")
        self.assertEqual(data["commune"], "BREST")
        self.assertEqual(data["siret"], "12345678900029")
        self.assertEqual(data["effectif_min"], 20)
        self.assertEqual(data["naf_label"], "Programmation informatique")

    def test_pagination(self):
        pages = [
            {"results": [API_SAMPLE], "total_pages": 2},
            {"results": [dict(API_SAMPLE, siren="987654321")], "total_pages": 2},
        ]
        session = mock.Mock()
        session.get.side_effect = [
            mock.Mock(status_code=200, json=mock.Mock(return_value=p), raise_for_status=mock.Mock())
            for p in pages
        ]
        result = list(sirene.iter_companies(["62.01Z"], "29", 10, delay=0, session=session))
        self.assertEqual([r["siren"] for r in result], ["123456789", "987654321"])
        params = session.get.call_args_list[0].kwargs["params"]
        self.assertEqual(params["departement"], "29")
        self.assertIn("11", params["tranche_effectif_salarie"])


class EnrichmentTests(SimpleTestCase):
    def test_detect_tech(self):
        text = "Nous développons en Python/Django et Vue.js, déployé avec Docker sur PostgreSQL. Point de vue client."
        self.assertEqual(
            enrichment.detect_tech(text), ["Python", "Django", "Vue.js", "Docker", "PostgreSQL"]
        )
        self.assertEqual(enrichment.detect_tech("Nous codons en JavaScript"), ["JavaScript"])

    def test_html_to_text_strips_noise(self):
        html = "<html><nav>Menu</nav><script>x=1</script><p>Éditeur   de logiciels</p><footer>©</footer></html>"
        self.assertEqual(enrichment.html_to_text(html), "Éditeur de logiciels")

    def test_guess_candidates(self):
        urls = enrichment.guess_website_candidates("Océan Numérique SAS")
        self.assertIn("https://www.oceannumerique.fr/", urls)
        self.assertIn("https://www.ocean-numerique.bzh/", urls)


class LLMParsingTests(SimpleTestCase):
    def test_extract_json_with_fences(self):
        self.assertEqual(llm.extract_json('Voici :\n```json\n{"a": 1}\n```'), {"a": 1})

    def test_extract_json_error(self):
        with self.assertRaises(llm.LLMError):
            llm.extract_json("pas de json")


VALID_SCORE = {
    "stack": 35,
    "secteur": 20,
    "capacite": 25,
    "points_communs": ["Django"],
    "reserves": [],
    "angle_candidature": "Mettre en avant Django.",
}


class ScoringTests(TestCase):
    def setUp(self):
        self.company = Company.objects.create(siren="1", name="Breizh Soft", naf="62.01Z", site_text="Python Django")

    @mock.patch("companies.services.llm.complete", return_value=json.dumps(VALID_SCORE))
    def test_score_total_is_sum(self, _):
        result = scoring.score_company("Développeur Django", self.company)
        self.assertEqual(result.total, 80)

    @mock.patch("companies.services.llm.complete")
    def test_retry_on_invalid_answer(self, complete):
        complete.side_effect = [json.dumps(dict(VALID_SCORE, stack=99)), json.dumps(VALID_SCORE)]
        result = scoring.score_company("CV", self.company)
        self.assertEqual(result.stack, 35)
        self.assertIn("invalide", complete.call_args_list[1].args[0])

    @mock.patch("companies.services.llm.complete", return_value="je ne sais pas")
    def test_gives_up_after_attempts(self, _):
        with self.assertRaises(llm.LLMError):
            scoring.score_company("CV", self.company)

    @mock.patch(
        "companies.services.llm.complete",
        return_value=json.dumps({"objet": "Candidature", "corps": "Bonjour"}),
    )
    def test_generate_message(self, _):
        profile = CandidateProfile.objects.create(title="t", cv_text="CV")
        match = Match.objects.create(profile=profile, company=self.company, points_communs=["Django"])
        self.assertEqual(scoring.generate_message("CV", self.company, match), "Objet : Candidature\n\nBonjour")


@unittest.skipUnless(connection.vendor == "postgresql", "nécessite PostgreSQL + pgvector")
class MatchingPipelineTests(TestCase):
    """Pipeline complet : filtre SQL -> distance cosinus pgvector -> notation LLM."""

    def test_pipeline(self):
        from . import tasks

        def vec(*head):
            v = [0.0] * 384
            v[: len(head)] = head
            return v

        Company.objects.create(siren="1", name="Django Shop", departement="29", effectif_min=20, naf="62.01Z", embedding=vec(1, 0))
        Company.objects.create(siren="2", name="Java Corp", departement="29", effectif_min=20, naf="62.01Z", embedding=vec(0, 1))
        Company.objects.create(siren="3", name="Trop petite", departement="29", effectif_min=3, naf="62.01Z", embedding=vec(1, 0))
        Company.objects.create(siren="4", name="Autre dept", departement="56", effectif_min=20, naf="62.01Z", embedding=vec(1, 0))

        profile = CandidateProfile.objects.create(title="t", cv_text="Django", top_n=10)
        with mock.patch("companies.services.embeddings.embed_query", return_value=vec(0.9, 0.1)), \
             mock.patch("companies.services.llm.complete", return_value=json.dumps(VALID_SCORE)):
            tasks.run_matching(profile.id)

        profile.refresh_from_db()
        names = list(profile.matches.order_by("distance").values_list("company__name", flat=True))
        self.assertEqual(names, ["Django Shop", "Java Corp"])
        self.assertEqual(profile.status, CandidateProfile.Status.DONE)
        self.assertEqual(profile.matches.first().score, 80)
