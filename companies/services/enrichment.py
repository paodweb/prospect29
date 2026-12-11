"""Enrichissement : trouver le site de l'entreprise et en extraire du texte utile.

C'est le "Retrieval" du RAG : sans texte riche sur l'entreprise, ni les
embeddings ni le LLM ne peuvent faire de bon travail.
"""

import logging
import re
import time
import unicodedata
import warnings
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from urllib3.exceptions import InsecureRequestWarning, LocationParseError
from bs4 import BeautifulSoup
from django.conf import settings
from django.utils import timezone

log = logging.getLogger(__name__)

TIMEOUT = 8

# Pages internes intéressantes à lire en plus de l'accueil
INTERESTING_LINK = re.compile(
    r"(a-propos|apropos|about|qui-sommes|societe|entreprise|equipe|team|carriere|career|"
    r"recrut|jobs|emploi|rejoindre|join|expertise|savoir-faire|services|technolog|realisations|projets)",
    re.I,
)

# Mots-clés techniques détectés sur les sites (regex insensibles à la casse)
TECH_KEYWORDS = {
    "Python": r"\bpython\b",
    "Django": r"\bdjango\b",
    "Flask": r"\bflask\b",
    "FastAPI": r"\bfastapi\b",
    "PHP": r"\bphp\b",
    "Symfony": r"\bsymfony\b",
    "Laravel": r"\blaravel\b",
    "JavaScript": r"\bjavascript\b",
    "TypeScript": r"\btypescript\b",
    "Vue.js": r"\bvue\.?js\b|\bnuxt",  # pas "vue" seul : mot courant en français
    "React": r"\breact(\.?js)?\b",
    "Angular": r"\bangular\b",
    "Node.js": r"\bnode\.?js\b",
    "Java": r"\bjava\b(?!script)",
    "Spring": r"\bspring\s?boot\b",
    ".NET / C#": r"\.net\b|\bc#",
    "Go": r"\bgolang\b",
    "Docker": r"\bdocker\b",
    "Kubernetes": r"\bkubernetes\b|\bk8s\b",
    "PostgreSQL": r"\bpostgre(s|sql)\b",
    "MySQL": r"\bmysql\b|\bmariadb\b",
    "AWS": r"\baws\b|amazon web services",
    "Azure": r"\bazure\b",
    "Linux": r"\blinux\b",
    "DevOps": r"\bdevops\b",
    "Odoo": r"\bodoo\b",
    "WordPress": r"\bwordpress\b",
    "Drupal": r"\bdrupal\b",
    "Data / IA": r"\bmachine learning\b|\bintelligence artificielle\b|\bdata scien",
}
_TECH_RE = {name: re.compile(pattern, re.I) for name, pattern in TECH_KEYWORDS.items()}

LEGAL_FORMS = re.compile(r"\b(sas|sasu|sarl|eurl|sa|sci|scop|sca|snc|selarl|groupe|group|france)\b", re.I)


class TolerantSession(requests.Session):
    """Session qui relit une page sans vérifier le certificat si celui-ci est invalide.

    Certains sites ont un certificat mal configuré (chaîne incomplète, émis pour un autre
    domaine) : les navigateurs s'en accommodent, Python non. On ne fait que lire des pages
    publiques, sans rien envoyer de sensible : le risque est acceptable.
    """

    def request(self, method, url, *args, **kwargs):
        try:
            return super().request(method, url, *args, **kwargs)
        except requests.exceptions.SSLError as exc:
            log.warning("Certificat invalide pour %s (%s) : lecture sans vérification", url, exc)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", InsecureRequestWarning)
                return super().request(method, url, *args, **{**kwargs, "verify": False})


def _session():
    s = TolerantSession()
    s.headers["User-Agent"] = settings.SCRAPER_USER_AGENT
    s.headers["Accept-Language"] = "fr-FR,fr;q=0.9"
    return s


def detect_tech(text):
    return [name for name, rx in _TECH_RE.items() if rx.search(text or "")]


def html_to_text(html):
    """HTML -> texte lisible, sans menus, scripts ni pied de page."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "form", "iframe"]):
        tag.decompose()
    text = soup.get_text(" ", strip=True)
    return re.sub(r"\s+", " ", text)


def _ascii_slug(name, sep=""):
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    name = LEGAL_FORMS.sub(" ", name.lower())
    words = re.findall(r"[a-z0-9]+", name)
    return sep.join(words)


def _without_parentheses(name):
    """`nom_complet` répète souvent le sigle entre parenthèses : « NOM LONG (ID3I) (ID3I) »."""
    return re.sub(r"\([^)]*\)", " ", name)


def guess_website_candidates(name, alt_names=()):
    """Devine des domaines plausibles à partir du nom et des autres noms (sigle, enseignes).

    Imparfait : corrige à la main dans l'admin.
    """
    urls = []
    seen = set()
    for candidate in [name, *alt_names]:
        candidate = _without_parentheses(candidate)
        for slug in (_ascii_slug(candidate), _ascii_slug(candidate, "-")):
            # Un label DNS fait 63 caractères max ; en dessous de 3, trop ambigu.
            if slug in seen or not 3 <= len(slug) <= 63:
                continue
            seen.add(slug)
            for tld in ("fr", "com", "bzh"):
                urls.append(f"https://www.{slug}.{tld}/")
    return urls


def _name_tokens(name):
    return [w for w in _ascii_slug(_without_parentheses(name), " ").split() if len(w) >= 3]


def _page_mentions(page, names):
    """Vrai si la page cite l'un des noms (ses deux premiers mots significatifs, en mots entiers)."""
    words = set(page.split())
    for name in names:
        tokens = _name_tokens(name)
        if tokens and all(tok in words for tok in tokens[:2]):
            return True
    return False


def _page_text_without_domain(html, url):
    """Texte de la page, sans son propre nom de domaine.

    Une page d'hébergeur par défaut ou un domaine parqué ne cite que son domaine
    (« welcome to sst.fr ») : ça ne prouve pas que c'est le site de l'entreprise.
    """
    page = _ascii_slug(BeautifulSoup(html[:200_000], "html.parser").get_text(" "), " ")
    domain = _ascii_slug(urlparse(url).netloc.removeprefix("www."), " ")
    return re.sub(rf"(?<!\S){re.escape(domain)}(?!\S)", " ", page)


# Mots trop courants pour identifier une entreprise à eux seuls (après passage en minuscules sans accents).
GENERIC_WORDS = {
    "compagnie", "cie", "societe", "ste", "entreprise", "groupe", "group", "france", "francaise",
    "services", "service", "technologies", "technology", "technologie", "solutions", "solution",
    "informatique", "informatiques", "conseil", "conseils", "consulting", "digital", "numerique",
    "systemes", "systems", "ingenierie", "engineering", "international", "industrie", "industries",
    "management", "integration", "innovation", "data", "cloud", "web", "net", "online", "the", "les",
    "des", "et", "de", "du", "and", "bretagne", "ouest", "brest", "quimper",
}


def _distinctive_word(name):
    """Premier mot du nom qui identifie l'entreprise (« IBM » dans « COMPAGNIE IBM FRANCE »)."""
    for word in _ascii_slug(_without_parentheses(name), " ").split():
        if len(word) >= 3 and word not in GENERIC_WORDS:
            return word
    return None


def _domain_matches(url, names):
    """Vrai si le nom de domaine contient le mot distinctif de l'un des noms.

    Les grands groupes ne citent pas leur nom légal exact (« CAPGEMINI TECHNOLOGY SERVICES »)
    sur leur site, mais leur domaine porte leur marque (capgemini.com).
    """
    host = urlparse(url).netloc.lower().removeprefix("www.")
    parts = [part for label in host.split(".")[:-1] for part in label.split("-")]  # sans l'extension
    for name in names:
        word = _distinctive_word(name)
        if not word:
            continue
        # Mot court : il doit former une partie entière du domaine (« abc » ≠ « abcdef »).
        if any(part == word or (len(word) >= 5 and word in part) for part in parts):
            return True
    return False


def find_website(name, session=None, alt_names=()):
    """Teste les domaines devinés ; valide si la page mentionne le nom ou un autre nom de l'entreprise."""
    session = session or _session()
    names = [name, *alt_names]
    for url in guess_website_candidates(name, alt_names):
        try:
            resp = session.get(url, timeout=TIMEOUT, allow_redirects=True)
        except (requests.RequestException, LocationParseError):
            continue
        if resp.status_code != 200 or "html" not in resp.headers.get("Content-Type", ""):
            continue
        if _page_mentions(_page_text_without_domain(resp.text, resp.url), names):
            return resp.url
    return ""


def _robots_allows(url, session):
    parsed = urlparse(url)
    robots = RobotFileParser()
    try:
        resp = session.get(f"{parsed.scheme}://{parsed.netloc}/robots.txt", timeout=TIMEOUT)
        if resp.status_code != 200:
            return True
        robots.parse(resp.text.splitlines())
    except requests.RequestException:
        return True
    return robots.can_fetch(settings.SCRAPER_USER_AGENT, url)


def fetch_site_text(url, session=None, max_pages=4, max_chars=8000, delay=1.0):
    """Lit l'accueil + quelques pages internes pertinentes (à propos, carrières...)."""
    session = session or _session()
    if not _robots_allows(url, session):
        log.info("robots.txt interdit %s", url)
        return ""

    resp = session.get(url, timeout=TIMEOUT)
    resp.raise_for_status()
    texts = [html_to_text(resp.text)]

    host = urlparse(resp.url).netloc
    soup = BeautifulSoup(resp.text, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        link = urljoin(resp.url, a["href"]).split("#")[0]
        if urlparse(link).netloc == host and INTERESTING_LINK.search(link) and link not in links:
            links.append(link)

    for link in links[: max_pages - 1]:
        time.sleep(delay)  # politesse envers le serveur
        try:
            r = session.get(link, timeout=TIMEOUT)
            if r.status_code == 200 and "html" in r.headers.get("Content-Type", ""):
                texts.append(html_to_text(r.text))
        except requests.RequestException:
            continue

    return "\n\n".join(texts)[:max_chars]


def website_reliability(url, names, session):
    """Fiabilité d'un site : fiable (la page cite le nom), probable (le domaine porte la marque), à vérifier."""
    from ..models import Company

    try:
        resp = session.get(url, timeout=TIMEOUT, allow_redirects=True)
    except (requests.RequestException, LocationParseError):
        return Company.Reliability.A_VERIFIER
    if resp.status_code != 200 or "html" not in resp.headers.get("Content-Type", ""):
        return Company.Reliability.A_VERIFIER
    if _page_mentions(_page_text_without_domain(resp.text, resp.url), names):
        return Company.Reliability.FIABLE
    if _domain_matches(resp.url, names):
        return Company.Reliability.PROBABLE
    return Company.Reliability.A_VERIFIER


def enrich_company(company, web_search=False):
    """Trouve le site (si besoin), lit son contenu, détecte les technologies.

    web_search=True (payant) : si la devinette échoue, le LLM cherche le site sur le web ;
    si le site est illisible ou absent, il rédige un résumé de l'activité à partir du web.
    """
    session = _session()
    found_now = False
    if not company.website and not company.website_checked:
        company.website = find_website(company.name, session, alt_names=company.alt_names)
        if not company.website and web_search:
            from . import websearch  # import local : websearch importe déjà ce module

            company.website = websearch.search_website(company, session)
        company.website_checked = True
        found_now = bool(company.website)

    # Fiabilité : calculée pour un site qui vient d'être trouvé, ou pour une fiche qui n'en a pas
    # encore. Un niveau déjà connu (dont « fiable » pour un site saisi à la main) est conservé.
    if not company.website:
        company.website_reliability = ""
    elif found_now or not company.website_reliability:
        company.website_reliability = website_reliability(
            company.website, [company.name, *company.alt_names], session
        )

    if company.website:
        try:
            company.site_text = fetch_site_text(company.website, session)
        except requests.RequestException as exc:
            log.warning("Échec lecture %s : %s", company.website, exc)

    # Site illisible (protection anti-robots) ou absent : résumé par la recherche web (payant).
    if web_search and not company.site_text and not company.web_summary:
        from . import websearch

        company.web_summary = websearch.describe_company(company)

    company.tech_keywords = detect_tech(company.site_text or company.web_summary)
    company.enriched_at = timezone.now()
    company.save()
    return company
