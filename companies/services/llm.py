"""Appel au LLM : une fonction texte -> texte, quel que soit le fournisseur.

Changer de fournisseur = changer LLM_PROVIDER dans .env. Le reste du code
n'appelle que complete() et extract_json().
"""

import json
import re

from django.conf import settings


class LLMError(Exception):
    pass


def complete(prompt, system=None, max_tokens=800, temperature=0.2):
    """Envoie le prompt au LLM et renvoie sa réponse en texte brut.

    `temperature` (créativité : basse = réponses stables) n'est utilisée que par Mistral.
    """
    provider = settings.LLM_PROVIDER

    if provider == "anthropic":
        import anthropic

        if not settings.ANTHROPIC_API_KEY:
            raise LLMError("ANTHROPIC_API_KEY manquante dans .env")
        client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
        kwargs = {"system": system} if system else {}
        # Pas de `temperature` : les modèles Claude récents la règlent eux-mêmes
        # et le SDK anthropic ne l'accepte plus.
        msg = client.messages.create(
            model=settings.LLM_MODEL,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        if msg.stop_reason == "max_tokens":
            raise LLMError(f"Réponse coupée : la limite de {max_tokens} tokens est atteinte (réflexion du modèle comprise)")
        return "".join(block.text for block in msg.content if block.type == "text")

    if provider == "mistral":
        try:
            from mistralai.client import Mistral  # mistralai >= 3
        except ImportError:
            from mistralai import Mistral  # versions antérieures

        if not settings.MISTRAL_API_KEY:
            raise LLMError("MISTRAL_API_KEY manquante dans .env")
        client = Mistral(api_key=settings.MISTRAL_API_KEY)
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        resp = client.chat.complete(
            model=settings.LLM_MODEL,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        return resp.choices[0].message.content

    raise LLMError(f"LLM_PROVIDER inconnu : {provider}")


def extract_json(text):
    """Récupère l'objet JSON de la réponse, même entouré de ```json ... ``` ou de phrases."""
    text = re.sub(r"```(?:json)?", "", text or "")
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise LLMError(f"Pas de JSON dans la réponse : {text[:200]!r}")
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMError(f"JSON invalide : {exc}") from exc
