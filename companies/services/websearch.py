"""Recherche du site officiel d'une entreprise par le LLM, avec l'outil de recherche web de Claude.

Dernier recours quand la devinette du domaine (enrichment.find_website) échoue.
Payant : 10 $ pour 1 000 recherches + les tokens. D'où max_uses et l'option
explicite --web-search de enrich_companies.

L'URL proposée par le LLM n'est pas crue sur parole : la page doit citer le nom de
l'entreprise (même vérification que la devinette), ou son domaine doit porter le mot
distinctif du nom (capgemini.com pour CAPGEMINI TECHNOLOGY SERVICES).
"""

import logging
from urllib.parse import urlparse

import anthropic
import requests
from django.conf import settings
from urllib3.exceptions import LocationParseError

from . import enrichment, llm

log = logging.getLogger(__name__)

MAX_SEARCHES = 3  # recherches web au plus par entreprise
MAX_RESUMES = 3  # reprises d'un tour mis en pause par le serveur (pause_turn)

# Annuaires et réseaux sociaux : ils parlent de l'entreprise, mais ce n'est pas son site.
DIRECTORY_DOMAINS = [
    "societe.com",
    "pappers.fr",
    "infogreffe.fr",
    "annuaire-entreprises.data.gouv.fr",
    "verif.com",
    "manageo.fr",
    "pagesjaunes.fr",
    "kompass.com",
    "linkedin.com",
    "facebook.com",
    "indeed.com",
    "welcometothejungle.com",
]

SYSTEM = (
    "Tu trouves le site web officiel d'entreprises françaises. "
    "Le site officiel est celui que l'entreprise publie elle-même : jamais un annuaire, "
    "un registre, un réseau social ou une offre d'emploi. "
    "Si le site appartient au groupe dont l'entreprise fait partie, donne la page du groupe "
    "qui la concerne. Si tu n'es pas sûr, réponds null plutôt que de deviner. "
    'Termine par une seule ligne JSON : {"url": "https://..."} ou {"url": null}.'
)


def _client():
    return anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)


def _prompt(company):
    lines = [f"Entreprise : {company.name}"]
    if company.alt_names:
        lines.append("Autres noms (sigle, enseignes) : " + ", ".join(company.alt_names))
    lines.append(f"Commune : {company.commune} ({company.code_postal})")
    lines.append(f"SIREN : {company.siren}")
    if company.naf_label or company.naf:
        lines.append(f"Activité : {company.naf_label or company.naf}")
    return "\n".join(lines) + "\n\nQuel est le site web officiel de cette entreprise ?"


def _ask_llm(company):
    """Interroge Claude avec la recherche web ; renvoie le texte de sa réponse finale ('' si refus)."""
    tool = {
        "type": "web_search_20260318",
        "name": "web_search",
        "max_uses": MAX_SEARCHES,
        "blocked_domains": DIRECTORY_DOMAINS,
        "user_location": {
            "type": "approximate",
            "city": company.commune,
            "country": "FR",
            "timezone": "Europe/Paris",
        },
    }
    messages = [{"role": "user", "content": _prompt(company)}]
    client = _client()
    for _ in range(MAX_RESUMES + 1):
        response = client.beta.messages.create(
            model=settings.WEBSEARCH_MODEL,
            max_tokens=4000,
            system=SYSTEM,
            output_config={"effort": "low"},  # tâche simple : peu de réflexion suffit
            # En cas de refus du modèle, l'API relance la requête sur un modèle de repli.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            tools=[tool],
            messages=messages,
        )
        if response.stop_reason != "pause_turn":
            break
        # Le serveur a mis le tour en pause : on renvoie sa réponse telle quelle pour qu'il continue.
        messages = [*messages, {"role": "assistant", "content": response.content}]
    else:
        log.warning("Recherche web toujours en pause pour %s : abandon", company.name)
        return ""

    if response.stop_reason == "refusal":
        log.warning("Recherche web refusée pour %s", company.name)
        return ""
    return "".join(block.text for block in response.content if block.type == "text")


def _is_directory(url):
    host = urlparse(url).netloc.lower().removeprefix("www.")
    return any(host == d or host.endswith("." + d) for d in DIRECTORY_DOMAINS)


def search_website(company, session=None):
    """Renvoie l'URL du site officiel trouvée par le LLM et vérifiée, ou ''."""
    if not settings.ANTHROPIC_API_KEY:
        raise llm.LLMError("ANTHROPIC_API_KEY manquante dans .env : recherche web impossible")

    try:
        url = llm.extract_json(_ask_llm(company)).get("url")
    except llm.LLMError as exc:
        log.warning("Réponse inexploitable de la recherche web pour %s : %s", company.name, exc)
        return ""
    if not url or not isinstance(url, str) or not url.startswith(("http://", "https://")) or _is_directory(url):
        return ""

    # Même vérification que pour la devinette : la page doit citer l'entreprise.
    session = session or enrichment._session()
    try:
        resp = session.get(url, timeout=enrichment.TIMEOUT, allow_redirects=True)
    except (requests.RequestException, LocationParseError):
        return ""
    if resp.status_code != 200 or "html" not in resp.headers.get("Content-Type", ""):
        return ""
    names = [company.name, *company.alt_names]
    page = enrichment._page_text_without_domain(resp.text, resp.url)
    if not (enrichment._page_mentions(page, names) or enrichment._domain_matches(resp.url, names)):
        log.info("Site proposé par le LLM rejeté (nom absent de la page) : %s", url)
        return ""
    return resp.url
