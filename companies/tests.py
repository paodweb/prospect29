"""Tests sans réseau : l'API Sirene, les sites web, le modèle d'embeddings et le LLM sont simulés.

Lancer : python manage.py test companies
(Les tests de matching vectoriel nécessitent PostgreSQL + pgvector et sont ignorés sous SQLite.)
"""

import json
import unittest
from unittest import mock

import requests

from django.core.management import call_command
from django.db import connection
from django.test import SimpleTestCase, TestCase

from config import celery_app

from .models import CandidateProfile, Company, Match
from .services import enrichment, llm, scoring, sirene, websearch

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


class TestSettingsTests(SimpleTestCase):
    def test_celery_is_eager_during_tests(self):
        # Garde-fou : aucune tâche ne doit partir vers le vrai Redis / le vrai worker.
        self.assertTrue(celery_app.conf.task_always_eager)
        self.assertTrue(celery_app.conf.task_eager_propagates)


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

    def test_parse_without_alt_names(self):
        self.assertEqual(sirene.parse_result(API_SAMPLE, "29")["alt_names"], [])

    def test_parse_collects_alt_names(self):
        result = dict(
            API_SAMPLE,
            nom_complet="INGENIERIE ET DEVELOPPEMENTS INFORMATIQUE (ID3I)",
            sigle="ID3I",
            siege=dict(API_SAMPLE["siege"], liste_enseignes=["BREIZH WEB", "id3i"]),
            matching_etablissements=[
                dict(API_SAMPLE["matching_etablissements"][0], nom_commercial="Id3i", liste_enseignes=None)
            ],
        )
        # Sigle, nom commercial et enseignes, sans doublon (casse ignorée)
        self.assertEqual(sirene.parse_result(result, "29")["alt_names"], ["ID3I", "BREIZH WEB"])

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

    def test_guess_candidates_uses_alt_names(self):
        name = "INGENIERIE ET DEVELOPPEMENTS INFORMATIQUE INDUSTRIELLE ET INTERNET (ID3I) (ID3I)"
        urls = enrichment.guess_website_candidates(name, ["ID3I"])
        self.assertIn("https://www.id3i.fr/", urls)
        # Aucun label DNS de plus de 63 caractères
        for url in urls:
            self.assertLessEqual(len(url.split("//www.")[1].rsplit(".", 1)[0]), 63)

    def test_guess_candidates_ignores_parentheses(self):
        urls = enrichment.guess_website_candidates("BREIZH SOFT (BSO)")
        self.assertIn("https://www.breizhsoft.fr/", urls)
        self.assertFalse(any("bso" in url for url in urls))

    def test_guess_candidates_no_duplicates_nor_tiny_domains(self):
        urls = enrichment.guess_website_candidates("Breizh Soft", ["BREIZH SOFT", "AB"])
        self.assertEqual(len(urls), len(set(urls)))
        self.assertNotIn("https://www.ab.fr/", urls)

    def _fake_session(self, pages):
        """Session simulée : `pages` associe une URL à son HTML, les autres URL renvoient 404."""

        def get(url, **kwargs):
            if url in pages:
                return mock.Mock(status_code=200, headers={"Content-Type": "text/html"}, text=pages[url], url=url)
            return mock.Mock(status_code=404, headers={}, text="", url=url)

        return mock.Mock(get=mock.Mock(side_effect=get))

    def test_find_website_with_alt_name(self):
        session = self._fake_session({"https://www.id3i.fr/": "<p>ID3I, développement logiciel à Brest</p>"})
        url = enrichment.find_website("INGENIERIE ET DEVELOPPEMENTS (ID3I)", session, alt_names=["ID3I"])
        self.assertEqual(url, "https://www.id3i.fr/")

    def test_find_website_rejects_page_naming_only_its_domain(self):
        # Page d'hébergeur par défaut ou domaine parqué : elle ne cite que son propre domaine.
        session = self._fake_session({"https://www.sst.fr/": "<p>sst.fr sst.fr : welcome to the home of sst.fr</p>"})
        self.assertEqual(enrichment.find_website("SEASIDETECH (SST)", session, alt_names=["SST"]), "")

    def test_find_website_matches_whole_words_only(self):
        # Le sigle « ate » ne doit pas être trouvé dans « date ».
        session = self._fake_session({"https://www.ate.fr/": "<p>Mise à jour : date inconnue</p>"})
        self.assertEqual(enrichment.find_website("ACME TECHNOLOGIES (ATE)", session, alt_names=["ATE"]), "")

    def test_find_website_rejects_unrelated_page(self):
        session = self._fake_session({"https://www.id3i.fr/": "<p>Domaine à vendre</p>"})
        self.assertEqual(enrichment.find_website("INGENIERIE ET DEVELOPPEMENTS", session, alt_names=["ID3I"]), "")


class TolerantSessionTests(SimpleTestCase):
    """Certains sites ont un certificat mal configuré (chaîne incomplète, mauvais domaine) :
    les navigateurs s'en accommodent, Python non. On relit alors la page sans vérification."""

    def test_retries_without_verification_on_ssl_error(self):
        ok = mock.Mock(status_code=200)
        with mock.patch.object(requests.Session, "request", side_effect=[requests.exceptions.SSLError("chaîne"), ok]) as req:
            resp = enrichment._session().get("https://www.horoquartz.fr/", timeout=5)
        self.assertIs(resp, ok)
        self.assertEqual(req.call_count, 2)
        self.assertNotIn("verify", req.call_args_list[0].kwargs)
        self.assertIs(req.call_args_list[1].kwargs["verify"], False)

    def test_verifies_certificates_by_default(self):
        with mock.patch.object(requests.Session, "request", return_value=mock.Mock(status_code=200)) as req:
            enrichment._session().get("https://www.exemple.fr/", timeout=5)
        self.assertEqual(req.call_count, 1)
        self.assertNotIn("verify", req.call_args.kwargs)

    def test_other_errors_are_not_retried(self):
        error = requests.exceptions.ConnectionError("DNS")
        with mock.patch.object(requests.Session, "request", side_effect=error) as req:
            with self.assertRaises(requests.exceptions.ConnectionError):
                enrichment._session().get("https://www.inexistant.fr/", timeout=5)
        self.assertEqual(req.call_count, 1)


def _llm_response(text, stop_reason="end_turn"):
    """Réponse simulée de l'API Claude : un bloc texte final."""
    return mock.Mock(stop_reason=stop_reason, content=[mock.Mock(type="text", text=text)])


@mock.patch("companies.services.websearch.settings.ANTHROPIC_API_KEY", "test-key")
class WebSearchTests(SimpleTestCase):
    """Recherche du site par le LLM avec l'outil de recherche web (API simulée, aucun appel réel)."""

    def setUp(self):
        self.company = Company(siren="384392001", name="INGENIERIE ET DEVELOPPEMENTS (ID3I)", alt_names=["ID3I"], commune="BREST")
        self.client = mock.Mock()
        patcher = mock.patch("companies.services.websearch._client", return_value=self.client)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _session(self, pages):
        return EnrichmentTests._fake_session(self, pages)

    def test_returns_verified_url(self):
        self.client.beta.messages.create.return_value = _llm_response('{"url": "https://www.id3i.fr/"}')
        session = self._session({"https://www.id3i.fr/": "<p>ID3I, développement logiciel à Brest</p>"})
        self.assertEqual(websearch.search_website(self.company, session), "https://www.id3i.fr/")

    def test_request_uses_web_search_tool_localized(self):
        self.client.beta.messages.create.return_value = _llm_response('{"url": null}')
        websearch.search_website(self.company, self._session({}))
        kwargs = self.client.beta.messages.create.call_args.kwargs
        tool = kwargs["tools"][0]
        self.assertEqual(tool["type"], "web_search_20260318")
        self.assertEqual(tool["max_uses"], 3)
        self.assertEqual(tool["user_location"]["city"], "BREST")
        self.assertEqual(tool["user_location"]["country"], "FR")
        prompt = kwargs["messages"][0]["content"]
        self.assertIn("384392001", prompt)
        self.assertIn("ID3I", prompt)

    def test_no_url_found(self):
        self.client.beta.messages.create.return_value = _llm_response('{"url": null}')
        self.assertEqual(websearch.search_website(self.company, self._session({})), "")

    def test_rejects_page_without_company_name(self):
        self.client.beta.messages.create.return_value = _llm_response('{"url": "https://www.autre.fr/"}')
        session = self._session({"https://www.autre.fr/": "<p>Une autre entreprise</p>"})
        self.assertEqual(websearch.search_website(self.company, session), "")

    def test_describe_company_returns_summary(self):
        summary = "Thales Services Numériques développe des logiciels en Java et Kubernetes à Brest."
        self.client.beta.messages.create.return_value = _llm_response(summary)
        self.assertEqual(websearch.describe_company(self.company), summary)
        kwargs = self.client.beta.messages.create.call_args.kwargs
        self.assertEqual(kwargs["tools"][0]["type"], "web_search_20260318")
        self.assertIn("384392001", kwargs["messages"][0]["content"])
        # Effort « low » : Haiku abandonnait trop vite (INCONNU une fois sur deux sur Thales).
        self.assertEqual(kwargs["output_config"]["effort"], "medium")

    def test_no_empty_city_sent(self):
        # L'API refuse une ville vide (erreur 400) : sans commune, on n'envoie pas de ville.
        self.company.commune = ""
        self.client.beta.messages.create.return_value = _llm_response('{"url": null}')
        websearch.search_website(self.company, self._session({}))
        location = self.client.beta.messages.create.call_args.kwargs["tools"][0]["user_location"]
        self.assertNotIn("city", location)
        self.assertEqual(location["country"], "FR")

    def test_describe_company_unknown_or_refused(self):
        for response in (_llm_response("INCONNU"), _llm_response("", stop_reason="refusal")):
            self.client.beta.messages.create.return_value = response
            self.assertEqual(websearch.describe_company(self.company), "")

    def _check(self, company, url, html):
        self.client.beta.messages.create.return_value = _llm_response(json.dumps({"url": url}))
        return websearch.search_website(company, self._session({url: html}))

    def test_accepts_domain_with_distinctive_word(self):
        # capgemini.com ne cite pas « CAPGEMINI TECHNOLOGY SERVICES » tel quel, mais c'est bien son site.
        company = Company(siren="1", name="CAPGEMINI TECHNOLOGY SERVICES", commune="BREST")
        url = "https://www.capgemini.com/fr-fr/"
        self.assertEqual(self._check(company, url, "<p>Get the future you want</p>"), url)

    def test_distinctive_word_skips_generic_words(self):
        # « COMPAGNIE » est générique : le mot distinctif est « IBM ».
        company = Company(siren="1", name="COMPAGNIE IBM FRANCE (CIE IBM FRANCE)", alt_names=["CIE IBM FRANCE"], commune="BREST")
        url = "https://www.ibm.com/fr-fr"
        self.assertEqual(self._check(company, url, "<p>Welcome</p>"), url)

    def test_generic_words_in_domain_are_not_enough(self):
        company = Company(siren="1", name="INFORMATIQUE SERVICES", commune="BREST")
        self.assertEqual(self._check(company, "https://www.informatique-services.fr/", "<p>Autre</p>"), "")

    def test_short_word_must_be_a_whole_domain_part(self):
        # « abc » ne doit pas être trouvé dans « abcdef ».
        company = Company(siren="1", name="ABC CONSEIL", commune="BREST")
        self.assertEqual(self._check(company, "https://www.abcdef.fr/", "<p>Autre</p>"), "")

    def test_rejects_company_directories(self):
        self.client.beta.messages.create.return_value = _llm_response('{"url": "https://www.societe.com/societe/id3i-384392001.html"}')
        session = self._session({"https://www.societe.com/societe/id3i-384392001.html": "<p>ID3I à Brest</p>"})
        self.assertEqual(websearch.search_website(self.company, session), "")
        session.get.assert_not_called()

    def test_resumes_paused_turn(self):
        paused = _llm_response("", stop_reason="pause_turn")
        self.client.beta.messages.create.side_effect = [paused, _llm_response('{"url": "https://www.id3i.fr/"}')]
        session = self._session({"https://www.id3i.fr/": "<p>ID3I</p>"})
        self.assertEqual(websearch.search_website(self.company, session), "https://www.id3i.fr/")
        second = self.client.beta.messages.create.call_args_list[1].kwargs["messages"]
        self.assertEqual(second[-1], {"role": "assistant", "content": paused.content})

    def test_refusal_or_invalid_answer_gives_empty(self):
        for response in (_llm_response("", stop_reason="refusal"), _llm_response("je ne sais pas")):
            self.client.beta.messages.create.return_value = response
            self.assertEqual(websearch.search_website(self.company, self._session({})), "")


class WebsiteReliabilityTests(SimpleTestCase):
    """Fiabilité d'un site : fiable (nom sur la page) / probable (marque dans le domaine) / à vérifier."""

    def _level(self, url, pages, name="CAPGEMINI TECHNOLOGY SERVICES", alt_names=()):
        session = EnrichmentTests._fake_session(self, pages)
        return enrichment.website_reliability(url, [name, *alt_names], session)

    def test_page_names_company(self):
        url = "https://www.capgemini.com/"
        self.assertEqual(self._level(url, {url: "<p>Capgemini Technology Services à Brest</p>"}), Company.Reliability.FIABLE)

    def test_brand_in_domain(self):
        url = "https://www.capgemini.com/"
        self.assertEqual(self._level(url, {url: "<p>Get the future you want</p>"}), Company.Reliability.PROBABLE)

    def test_unrelated_page(self):
        url = "https://www.boutique-en-ligne.fr/"
        level = self._level(url, {url: "<p>Shopping en ligne</p>"}, name="WISH (BOONDMANAGER)", alt_names=["BOONDMANAGER"])
        self.assertEqual(level, Company.Reliability.A_VERIFIER)

    def test_unreadable_site(self):
        self.assertEqual(self._level("https://www.alten.fr/", {}), Company.Reliability.A_VERIFIER)


class EnrichCompanyTests(TestCase):
    @mock.patch("companies.services.enrichment.find_website", return_value="")
    def test_passes_alt_names_to_find_website(self, find_website):
        company = Company.objects.create(siren="1", name="Ingenierie et developpements", alt_names=["ID3I"])
        enrichment.enrich_company(company)
        self.assertEqual(find_website.call_args.kwargs["alt_names"], ["ID3I"])

    @mock.patch("companies.services.enrichment.website_reliability", return_value="probable")
    @mock.patch("companies.services.enrichment.fetch_site_text", return_value="")
    @mock.patch("companies.services.enrichment.find_website", return_value="https://www.trouve.fr/")
    def test_reliability_of_found_website(self, _find, _fetch, reliability):
        company = Company.objects.create(siren="1", name="Trouve")
        enrichment.enrich_company(company)
        company.refresh_from_db()
        self.assertEqual(company.website_reliability, "probable")

    @mock.patch("companies.services.enrichment.website_reliability", return_value="a_verifier")
    @mock.patch("companies.services.enrichment.fetch_site_text", return_value="")
    def test_reliability_filled_for_existing_site_without_level(self, _fetch, reliability):
        # Fiches enregistrées avant ce champ : enrich_companies --all remplit leur fiabilité.
        company = Company.objects.create(siren="1", name="A", website="https://a.fr/", website_checked=True)
        enrichment.enrich_company(company)
        self.assertEqual(company.website_reliability, "a_verifier")

    @mock.patch("companies.services.enrichment.website_reliability")
    @mock.patch("companies.services.enrichment.fetch_site_text", return_value="")
    def test_keeps_existing_level(self, _fetch, reliability):
        # Site saisi à la main (fiable) : une relecture ne le déclasse pas.
        company = Company.objects.create(
            siren="1", name="A", website="https://a.fr/", website_checked=True, website_reliability="fiable"
        )
        enrichment.enrich_company(company)
        reliability.assert_not_called()
        self.assertEqual(company.website_reliability, "fiable")

    @mock.patch("companies.services.websearch.describe_company", return_value="Développement Java et Kubernetes.")
    @mock.patch("companies.services.enrichment.fetch_site_text", return_value="")
    def test_web_summary_when_site_unreadable(self, _fetch, describe):
        # Site protégé contre les robots (Thales) : rien à lire, on demande un résumé à la recherche web.
        company = Company.objects.create(
            siren="1", name="Thales", website="https://www.thalesgroup.com/", website_checked=True, website_reliability="probable"
        )
        enrichment.enrich_company(company, web_search=True)
        company.refresh_from_db()
        self.assertEqual(company.web_summary, "Développement Java et Kubernetes.")
        self.assertEqual(company.tech_keywords, ["Java", "Kubernetes"])

    @mock.patch("companies.services.websearch.describe_company")
    @mock.patch("companies.services.enrichment.fetch_site_text", return_value="Texte du site")
    def test_no_web_summary_when_site_readable_not_asked_or_already_done(self, fetch, describe):
        kwargs = {"website": "https://a.fr/", "website_checked": True, "website_reliability": "fiable"}
        enrichment.enrich_company(Company.objects.create(siren="1", name="A", **kwargs), web_search=True)
        fetch.return_value = ""
        enrichment.enrich_company(Company.objects.create(siren="2", name="B", **kwargs))
        enrichment.enrich_company(Company.objects.create(siren="3", name="C", web_summary="Déjà fait", **kwargs), web_search=True)
        describe.assert_not_called()

    @mock.patch("companies.services.websearch.describe_company", return_value="")
    @mock.patch("companies.services.enrichment.website_reliability", return_value="fiable")
    @mock.patch("companies.services.websearch.search_website", return_value="https://www.id3i.fr/")
    @mock.patch("companies.services.enrichment.fetch_site_text", return_value="")
    @mock.patch("companies.services.enrichment.find_website", return_value="")
    def test_web_search_when_guessing_fails(self, _find, _fetch, search, _reliability, _describe):
        company = Company.objects.create(siren="1", name="Ingenierie et developpements")
        enrichment.enrich_company(company, web_search=True)
        search.assert_called_once()
        self.assertEqual(company.website, "https://www.id3i.fr/")

    @mock.patch("companies.services.websearch.describe_company", return_value="")
    @mock.patch("companies.services.enrichment.website_reliability", return_value="fiable")
    @mock.patch("companies.services.websearch.search_website")
    @mock.patch("companies.services.enrichment.fetch_site_text", return_value="")
    @mock.patch("companies.services.enrichment.find_website", return_value="https://www.trouve.fr/")
    def test_no_web_search_when_guessing_works_or_not_asked(self, find, _fetch, search, _reliability, _describe):
        enrichment.enrich_company(Company.objects.create(siren="1", name="A"), web_search=True)
        find.return_value = ""
        enrichment.enrich_company(Company.objects.create(siren="2", name="B"))
        search.assert_not_called()


class CompanyAdminTests(TestCase):
    def _save(self, company, changed):
        from django.contrib.admin.sites import site

        model_admin = site._registry[Company]
        model_admin.save_model(mock.Mock(), company, mock.Mock(changed_data=changed), change=True)
        company.refresh_from_db()

    def test_manual_website_is_reliable(self):
        company = Company.objects.create(siren="1", name="A", website_reliability="a_verifier")
        company.website = "https://www.boondmanager.com/"
        self._save(company, ["website"])
        self.assertEqual(company.website_reliability, "fiable")

    def test_cleared_website_has_no_level(self):
        company = Company.objects.create(siren="1", name="A", website="https://a.fr/", website_reliability="probable")
        company.website = ""
        self._save(company, ["website"])
        self.assertEqual(company.website_reliability, "")

    def test_other_changes_keep_level(self):
        company = Company.objects.create(siren="1", name="A", website="https://a.fr/", website_reliability="probable")
        company.commune = "BREST"
        self._save(company, ["commune"])
        self.assertEqual(company.website_reliability, "probable")


class ProfileTextTests(SimpleTestCase):
    def test_web_summary_is_labelled(self):
        company = Company(name="Thales", web_summary="Logiciels de défense.", tech_keywords=["Java"])
        text = company.profile_text()
        self.assertIn("Résumé issu d'une recherche web", text)
        self.assertIn("Logiciels de défense.", text)
        self.assertNotIn("Aucun site web analysé", text)

    def test_site_text_preferred(self):
        company = Company(name="A", site_text="Texte du site", web_summary="Résumé")
        self.assertIn("Extrait du site web", company.profile_text())
        self.assertNotIn("Résumé issu", company.profile_text())


class EnrichCommandTests(TestCase):
    @mock.patch("companies.management.commands.enrich_companies.enrich_company_task")
    def test_retry_websites(self, task):
        missing = Company.objects.create(siren="1", name="Sans site", website_checked=True)
        Company.objects.create(siren="2", name="Avec site", website="https://a.fr/", website_checked=True)
        call_command("enrich_companies", "--retry-websites", stdout=mock.Mock())
        self.assertEqual([c.args[0] for c in task.delay.call_args_list], [missing.id])
        missing.refresh_from_db()
        self.assertFalse(missing.website_checked)

    @mock.patch("companies.management.commands.enrich_companies.enrich_company_task")
    def test_web_search_option(self, task):
        Company.objects.create(siren="1", name="Sans site", website_checked=True)
        call_command("enrich_companies", "--retry-websites", "--web-search", stdout=mock.Mock())
        self.assertTrue(task.delay.call_args.kwargs["web_search"])


class LLMParsingTests(SimpleTestCase):
    def test_extract_json_with_fences(self):
        self.assertEqual(llm.extract_json('Voici :\n```json\n{"a": 1}\n```'), {"a": 1})

    def test_extract_json_error(self):
        with self.assertRaises(llm.LLMError):
            llm.extract_json("pas de json")


class LLMCompleteTests(SimpleTestCase):
    """Appel au LLM : API simulée, aucun appel réel."""

    @mock.patch("companies.services.llm.settings", LLM_PROVIDER="anthropic", LLM_MODEL="claude-haiku-5-5", ANTHROPIC_API_KEY="k")
    @mock.patch("anthropic.Anthropic")
    def test_anthropic_without_temperature(self, client_cls, _settings):
        # Le SDK anthropic récent ne connaît plus `temperature` : l'appel échouait avant même de partir.
        create = client_cls.return_value.messages.create
        create.return_value = mock.Mock(content=[mock.Mock(type="text", text="OK")])
        self.assertEqual(llm.complete("Bonjour", system="sys"), "OK")
        self.assertNotIn("temperature", create.call_args.kwargs)
        self.assertEqual(create.call_args.kwargs["system"], "sys")

    @mock.patch("companies.services.llm.settings", LLM_PROVIDER="anthropic", LLM_MODEL="claude-haiku-5-5", ANTHROPIC_API_KEY="k")
    @mock.patch("anthropic.Anthropic")
    def test_anthropic_truncated_answer_is_explicit(self, client_cls, _settings):
        # La réflexion du modèle a épuisé max_tokens : pas de texte, on le dit clairement.
        client_cls.return_value.messages.create.return_value = mock.Mock(
            stop_reason="max_tokens", content=[mock.Mock(type="thinking")]
        )
        with self.assertRaisesRegex(llm.LLMError, "coupée"):
            llm.complete("Bonjour")

    @mock.patch("companies.services.llm.settings", LLM_PROVIDER="mistral", LLM_MODEL="mistral-small-latest", MISTRAL_API_KEY="k")
    @mock.patch("mistralai.client.Mistral")
    def test_mistral_keeps_temperature(self, client_cls, _settings):
        complete = client_cls.return_value.chat.complete
        complete.return_value = mock.Mock(choices=[mock.Mock(message=mock.Mock(content="OK"))])
        self.assertEqual(llm.complete("Bonjour", temperature=0.2), "OK")
        self.assertEqual(complete.call_args.kwargs["temperature"], 0.2)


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
    def test_leaves_room_for_model_thinking(self, complete):
        # Haiku 5.5 réfléchit avant de répondre, et sa réflexion compte dans max_tokens.
        scoring.score_company("CV", self.company)
        self.assertGreaterEqual(complete.call_args.kwargs["max_tokens"], 4000)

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
