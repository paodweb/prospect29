"""Étage 2 : embeddings (texte -> vecteur de 384 nombres).

Modèle local, gratuit, multilingue : intfloat/multilingual-e5-small.
Particularité des modèles E5 : on préfixe le texte par "query: " (ce qu'on
cherche, ici le CV) ou "passage: " (ce dans quoi on cherche, ici les entreprises).
"""

from functools import lru_cache

from django.conf import settings


@lru_cache(maxsize=1)
def get_model():
    # Import tardif : sentence-transformers charge torch, c'est lourd
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.EMBEDDING_MODEL)


def _encode(text):
    # normalize_embeddings=True : vecteurs de longueur 1, la distance cosinus devient fiable
    return get_model().encode(text, normalize_embeddings=True).tolist()


def embed_query(text):
    return _encode("query: " + text)


def embed_passage(text):
    return _encode("passage: " + text)
