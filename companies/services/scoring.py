"""Étage 3 : le LLM note l'adéquation CV <-> entreprise, puis rédige le message.

Points clés :
- une grille de notation EXPLICITE (sinon les notes sont arbitraires) ;
- des sous-notes que l'on additionne nous-mêmes (plus stable qu'une note globale) ;
- une réponse JSON validée par Pydantic, avec un nouvel essai en cas d'erreur ;
- l'interdiction d'inventer : le LLM ne doit utiliser que le contexte fourni.
"""

from pydantic import BaseModel, Field, ValidationError

from . import llm

SYSTEM = (
    "Tu es un recruteur tech expérimenté du Finistère. Tu évalues avec réalisme "
    "si une entreprise est une bonne cible de candidature spontanée pour un candidat. "
    "Tu n'utilises que les informations fournies et tu n'inventes jamais de fait."
)

SCORE_PROMPT = """<cv>
{cv}
</cv>

<entreprise>
{company}
</entreprise>

Évalue l'adéquation entre ce candidat et cette entreprise pour une candidature spontanée en CDI.

Barème :
- "stack" (0 à 40) : technologies du candidat utilisées par l'entreprise. Si aucune technologie n'est mentionnée, ne dépasse pas 15.
- "secteur" (0 à 30) : proximité entre les projets, clients ou métiers de l'entreprise et l'expérience du candidat.
- "capacite" (0 à 30) : probabilité que l'entreprise recrute ce profil (taille, développement en interne ou non, page carrières, croissance...).

Si les informations sont limitées, sois prudent et indique-le dans "reserves".

Réponds UNIQUEMENT avec un objet JSON de cette forme :
{{"stack": 0, "secteur": 0, "capacite": 0,
  "points_communs": ["au plus 4 éléments courts"],
  "reserves": ["au plus 3 éléments courts"],
  "angle_candidature": "une phrase : l'argument principal à mettre en avant pour cette entreprise"}}"""

MESSAGE_PROMPT = """<cv>
{cv}
</cv>

<entreprise>
{company}
</entreprise>

<analyse>
Points communs : {points}
Angle conseillé : {angle}
</analyse>

Rédige un e-mail de candidature spontanée en français, du candidat vers cette entreprise.
Contraintes :
- 150 mots maximum, ton professionnel et direct, vouvoiement ;
- relie 2 ou 3 expériences précises du CV à ce que fait l'entreprise ;
- n'utilise QUE des faits présents dans le CV et dans la fiche entreprise : n'invente ni projet, ni client, ni chiffre ;
- pas de formule creuse ("dynamique", "passionné", "n'hésitez pas") ;
- termine par une demande d'échange, sans signature.

Réponds UNIQUEMENT avec un objet JSON : {{"objet": "...", "corps": "..."}}"""


class ScoreResult(BaseModel):
    stack: int = Field(ge=0, le=40)
    secteur: int = Field(ge=0, le=30)
    capacite: int = Field(ge=0, le=30)
    points_communs: list[str] = Field(default_factory=list, max_length=6)
    reserves: list[str] = Field(default_factory=list, max_length=5)
    angle_candidature: str = ""

    @property
    def total(self):
        return self.stack + self.secteur + self.capacite


class MessageResult(BaseModel):
    objet: str
    corps: str


# Plafond de longueur de réponse. Les modèles Claude récents (Haiku 5.5) réfléchissent avant
# de répondre, et cette réflexion compte dans le plafond : trop bas, il ne reste rien pour
# la réponse. C'est un plafond, pas une dépense : seuls les tokens produits sont facturés.
MAX_TOKENS = 4000


def _ask_json(prompt, model_cls, max_tokens, attempts=2):
    """Appelle le LLM et valide sa réponse. En cas d'échec, renvoie l'erreur au LLM pour qu'il corrige."""
    last_error = None
    current_prompt = prompt
    for _ in range(attempts):
        raw = llm.complete(current_prompt, system=SYSTEM, max_tokens=max_tokens)
        try:
            return model_cls.model_validate(llm.extract_json(raw))
        except (llm.LLMError, ValidationError) as exc:
            last_error = exc
            current_prompt = (
                f"{prompt}\n\nTa réponse précédente était invalide ({exc}). "
                "Réponds uniquement avec le JSON demandé, en respectant les bornes."
            )
    raise llm.LLMError(f"Réponse inexploitable après {attempts} essais : {last_error}")


def score_company(cv_text, company):
    prompt = SCORE_PROMPT.format(cv=cv_text[:6000], company=company.profile_text())
    return _ask_json(prompt, ScoreResult, max_tokens=MAX_TOKENS)


def generate_message(cv_text, company, match):
    prompt = MESSAGE_PROMPT.format(
        cv=cv_text[:6000],
        company=company.profile_text(),
        points=", ".join(match.points_communs) or "non précisés",
        angle=match.angle or "non précisé",
    )
    result = _ask_json(prompt, MessageResult, max_tokens=MAX_TOKENS)
    return f"Objet : {result.objet}\n\n{result.corps}"
