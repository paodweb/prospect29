"""Étage 0 : constituer la base d'entreprises.

Source : API Recherche d'entreprises (https://recherche-entreprises.api.gouv.fr),
gratuite, sans clé, alimentée par la base Sirene de l'INSEE.
Limite : ~7 requêtes/seconde, 25 résultats par page.
"""

import logging
import time

import requests

log = logging.getLogger(__name__)

API_URL = "https://recherche-entreprises.api.gouv.fr/search"

# Codes "tranche d'effectif salarié" de l'INSEE -> (effectif minimum, libellé)
TRANCHES = {
    "00": (0, "0"),
    "01": (1, "1 à 2"),
    "02": (3, "3 à 5"),
    "03": (6, "6 à 9"),
    "11": (10, "10 à 19"),
    "12": (20, "20 à 49"),
    "21": (50, "50 à 99"),
    "22": (100, "100 à 199"),
    "31": (200, "200 à 249"),
    "32": (250, "250 à 499"),
    "41": (500, "500 à 999"),
    "42": (1000, "1 000 à 1 999"),
    "51": (2000, "2 000 à 4 999"),
    "52": (5000, "5 000 à 9 999"),
    "53": (10000, "10 000 et plus"),
}

# Codes NAF du numérique, avec leur libellé (l'API ne renvoie que le code)
NAF_NUMERIQUE = {
    "62.01Z": "Programmation informatique",
    "62.02A": "Conseil en systèmes et logiciels informatiques",
    "62.02B": "Tierce maintenance de systèmes et d'applications informatiques",
    "62.03Z": "Gestion d'installations informatiques",
    "62.09Z": "Autres activités informatiques",
    "63.11Z": "Traitement de données, hébergement et activités connexes",
    "63.12Z": "Portails Internet",
    "58.21Z": "Édition de jeux électroniques",
    "58.29A": "Édition de logiciels système et de réseau",
    "58.29B": "Édition de logiciels outils de développement et de langages",
    "58.29C": "Édition de logiciels applicatifs",
}


def tranches_from(min_effectif):
    """Codes de tranche dont l'effectif minimum est >= min_effectif."""
    return [code for code, (mini, _) in TRANCHES.items() if mini >= min_effectif]


def _pick_etablissement(result, departement):
    """L'entreprise peut avoir son siège ailleurs : on préfère l'établissement situé dans le département."""
    for etab in result.get("matching_etablissements") or []:
        cp = etab.get("code_postal") or ""
        if cp.startswith(departement):
            return etab
    return result.get("siege") or {}


def _alt_names(result, etab, name):
    """Sigle, noms commerciaux et enseignes, sans doublon ni répétition du nom principal."""
    candidates = [result.get("sigle")]
    for e in (etab, result.get("siege") or {}):
        candidates.append(e.get("nom_commercial"))
        candidates.extend(e.get("liste_enseignes") or [])
    seen = {name.lower()}
    names = []
    for candidate in candidates:
        candidate = (candidate or "").strip()
        if candidate and candidate.lower() not in seen:
            seen.add(candidate.lower())
            names.append(candidate)
    return names


def parse_result(result, departement):
    """Transforme un résultat JSON de l'API en dict prêt pour Company."""
    etab = _pick_etablissement(result, departement)
    naf = result.get("activite_principale") or etab.get("activite_principale") or ""
    tranche = result.get("tranche_effectif_salarie") or etab.get("tranche_effectif_salarie") or ""
    name = (result.get("nom_complet") or result.get("nom_raison_sociale") or "").strip()[:255]
    return {
        "siren": result["siren"],
        "siret": etab.get("siret") or "",
        "name": name,
        "alt_names": _alt_names(result, etab, name),
        "naf": naf,
        "naf_label": NAF_NUMERIQUE.get(naf, ""),
        "effectif_tranche": tranche,
        "effectif_min": TRANCHES.get(tranche, (None,))[0],
        "departement": departement,
        "code_postal": etab.get("code_postal") or "",
        "commune": etab.get("libelle_commune") or "",
        "adresse": (etab.get("adresse") or "")[:500],
    }


def iter_companies(naf_codes, departement, min_effectif=0, max_pages=None, delay=0.25, session=None):
    """Itère sur toutes les entreprises actives correspondant aux filtres (gère la pagination)."""
    session = session or requests.Session()
    params = {
        "activite_principale": ",".join(naf_codes),
        "departement": departement,
        "etat_administratif": "A",  # A = active
        "per_page": 25,
        "page": 1,
    }
    if min_effectif > 0:
        params["tranche_effectif_salarie"] = ",".join(tranches_from(min_effectif))

    while True:
        for attempt in range(5):
            resp = session.get(API_URL, params=params, timeout=20)
            if resp.status_code == 429:  # trop de requêtes : on patiente
                wait = 2 ** attempt
                log.warning("API limitée (429), nouvel essai dans %ss", wait)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            break
        else:
            raise RuntimeError("API Recherche d'entreprises : trop de refus 429")

        data = resp.json()
        for result in data.get("results", []):
            yield parse_result(result, departement)

        total_pages = data.get("total_pages") or 1
        if params["page"] >= total_pages or (max_pages and params["page"] >= max_pages):
            return
        params["page"] += 1
        time.sleep(delay)
