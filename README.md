# Prospect29

Outil personnel pour cibler des candidatures spontanées : il importe les entreprises du numérique d'un département, lit leurs sites web, puis classe les entreprises par adéquation avec un CV grâce aux **embeddings** et à un **LLM**. Il rédige aussi un e-mail personnalisé pour chaque cible.

L'outil **n'envoie rien** : tu restes maître de chaque envoi.

## Architecture : 3 étages, du moins cher au plus cher

```
Import (API Sirene) ─► Enrichissement (sites web) ─► Embedding de chaque entreprise
                                                              │
CV ─► embedding du CV ─────────────────────────────────────────┤
                                                              ▼
[1] Filtre SQL        département, effectif, codes NAF      gratuit
[2] Embeddings        les N plus proches (pgvector)         gratuit (modèle local)
[3] LLM               note /100 détaillée + angle           quelques centimes
[4] LLM (RAG)         e-mail personnalisé, à la demande     ~1 centime
```

| Fichier | Rôle |
|---|---|
| `companies/services/sirene.py` | Import depuis l'API Recherche d'entreprises (gratuite, sans clé) |
| `companies/services/enrichment.py` | Recherche du site, lecture des pages utiles, détection des technologies |
| `companies/services/embeddings.py` | Texte → vecteur (modèle local `multilingual-e5-small`) |
| `companies/services/llm.py` | Appel au LLM (Anthropic ou Mistral), extraction du JSON |
| `companies/services/scoring.py` | **Les prompts** de notation et de rédaction, validation Pydantic |
| `companies/tasks.py` | Le pipeline en tâches Celery |

Le cœur de ta question (« comment le LLM note-t-il ? ») se trouve dans `scoring.py`. Le prompt donne une grille explicite (stack /40, secteur /30, capacité à recruter /30), exige du JSON, puis le code valide les bornes avec Pydantic et additionne lui-même les sous-notes. Si la réponse est invalide, l'erreur est renvoyée au LLM pour un second essai.

## Installation

Prérequis : Docker et Docker Compose. Il te faut aussi une clé API, [Anthropic](https://console.anthropic.com) ou [Mistral](https://console.mistral.ai).

```bash
cp .env.example .env          # puis renseigne ta clé API et ton e-mail dans SCRAPER_USER_AGENT
docker compose up -d --build  # le premier build est long (torch CPU)
docker compose exec web python manage.py createsuperuser
```

## Utilisation

```bash
# 1. Importer les entreprises du numérique du Finistère d'au moins 10 salariés
docker compose exec web python manage.py import_companies --departement 29 --effectif-min 10

#    Autres secteurs (ex : DSI de l'agroalimentaire), codes NAF au choix :
docker compose exec web python manage.py import_companies --naf 10.13A 10.51A --effectif-min 100

# 2. Lire les sites et calculer les embeddings (par le worker, compter ~5 s par entreprise)
docker compose exec web python manage.py enrich_companies
docker compose logs -f worker   # pour suivre l'avancement
```

3. Ouvre http://localhost:8000 et crée une analyse (CV en PDF ou en texte, filtres).
4. Les résultats arrivent au fil de l'eau, triés par note. Clique sur « Générer le message » pour les cibles qui t'intéressent.

**Corriger les sites mal détectés.** La détection du site devine le domaine à partir du nom (`nomentreprise.fr/.com/.bzh`), et elle échoue souvent. Dans l'admin (`/admin/companies/company/`), la colonne « site web » se modifie directement dans la liste. Ensuite, utilise l'action « Relire le site web + recalculer l'embedding ». Plus le texte d'une entreprise est riche, meilleures sont ses notes : c'est l'étape qui améliore le plus les résultats.

**Sans Celery**, pour déboguer : mets `CELERY_TASK_ALWAYS_EAGER=1` dans `.env`, et utilise `enrich_companies --sync`.

## Tests

```bash
docker compose exec web python manage.py test companies
```

Ils tournent sans réseau : l'API, les sites, le modèle et le LLM sont simulés. Le test du pipeline complet (pgvector) nécessite PostgreSQL.

## Coûts et limites

- **LLM** : noter 40 entreprises avec un petit modèle (Haiku, Mistral Small) coûte de l'ordre de quelques centimes. Les tarifs évoluent : vérifie-les sur la console du fournisseur.
- **Embeddings** : gratuits. Le modèle (~470 Mo) est téléchargé au premier usage, puis mis en cache dans un volume Docker. Si tu changes de modèle et donc de `EMBEDDING_DIM`, il faut une nouvelle migration et recalculer tous les embeddings.
- **Notes du LLM** : elles servent à **classer** et ne sont pas des mesures précises. La même entreprise peut obtenir 78 puis 83. La colonne « réserves » signale quand l'information est maigre.
- **Messages générés** : le prompt interdit d'inventer, mais relis toujours avant d'envoyer.

## Cadre légal (à vérifier, je ne suis pas juriste)

- **Scraping** : le code respecte `robots.txt`, s'identifie par un User-Agent avec contact, limite à 4 pages par site et attend 1 s entre chaque page.
- **RGPD** : les données Sirene sont publiques. Une adresse e-mail nominative est une donnée personnelle : pour une candidature, envoie un message individuel et pertinent, pas un envoi de masse. Voir les fiches de la CNIL sur la prospection B2B.

## Pistes d'amélioration (bons sujets d'entretien)

- Trouver les sites via une API de recherche (Google Programmable Search, Brave Search) plutôt que deviner les domaines
- Index HNSW pgvector pour accélérer quand la base dépasse quelques dizaines de milliers d'entreprises
- Mettre en cache les notes LLM tant que le CV et la fiche n'ont pas changé (hash du prompt)
- Suivi des candidatures : envoyée, relancée, réponse, entretien
