from django.conf import settings
from django.db import models
from pgvector.django import VectorField

from .services.sirene import TRANCHES


class Company(models.Model):
    """Une entreprise importée depuis l'API Recherche d'entreprises (base Sirene)."""

    siren = models.CharField(max_length=9, unique=True)
    siret = models.CharField(max_length=14, blank=True)
    name = models.CharField("nom", max_length=255)
    naf = models.CharField("code NAF", max_length=10, blank=True, db_index=True)
    naf_label = models.CharField("activité", max_length=255, blank=True)
    effectif_tranche = models.CharField(max_length=2, blank=True)
    effectif_min = models.IntegerField(null=True, blank=True, db_index=True)
    departement = models.CharField(max_length=3, blank=True, db_index=True)
    code_postal = models.CharField(max_length=5, blank=True)
    commune = models.CharField(max_length=255, blank=True)
    adresse = models.CharField(max_length=500, blank=True)
    alt_names = models.JSONField(
        "autres noms", default=list, blank=True, help_text="Sigle, nom commercial, enseignes : aident à deviner le site."
    )

    class Reliability(models.TextChoices):
        FIABLE = "fiable", "Fiable"  # la page cite le nom, ou site saisi à la main
        PROBABLE = "probable", "Probable"  # le domaine porte la marque, mais la page ne cite pas le nom
        A_VERIFIER = "a_verifier", "À vérifier"  # ni l'un ni l'autre, ou site illisible

    # --- Enrichissement web ---
    website = models.URLField("site web", blank=True, help_text="Modifiable à la main si la détection automatique échoue.")
    website_reliability = models.CharField(
        "fiabilité du site",
        max_length=10,
        choices=Reliability.choices,
        blank=True,
        db_index=True,
        help_text="Calculée à la lecture du site. Un site saisi à la main est considéré comme fiable.",
    )
    website_checked = models.BooleanField(default=False, help_text="Recherche automatique du site déjà tentée.")
    site_text = models.TextField("texte du site", blank=True)
    web_summary = models.TextField(
        "résumé issu de la recherche web",
        blank=True,
        help_text="Quand le site est illisible ou absent : résumé de l'activité rédigé par le LLM "
        "à partir des résultats de recherche web (non vérifié sur le site). Modifiable à la main.",
    )
    tech_keywords = models.JSONField("technologies détectées", default=list, blank=True)
    enriched_at = models.DateTimeField(null=True, blank=True)

    # --- Embedding (vecteur qui représente le "sens" de la fiche) ---
    embedding = VectorField(dimensions=settings.EMBEDDING_DIM, null=True, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["name"]
        verbose_name = "entreprise"

    def __str__(self):
        return f"{self.name} ({self.commune})"

    @property
    def effectif_label(self):
        return TRANCHES.get(self.effectif_tranche, (None, "inconnu"))[1]

    def profile_text(self, max_chars=4000):
        """Texte décrivant l'entreprise : sert à l'embedding ET au contexte du LLM (le "R" de RAG)."""
        parts = [
            f"Entreprise : {self.name}",
            f"Activité : {self.naf_label or self.naf}",
            f"Localisation : {self.commune} ({self.code_postal})",
            f"Effectif : {self.effectif_label} salariés",
        ]
        if self.tech_keywords:
            parts.append("Technologies mentionnées : " + ", ".join(self.tech_keywords))
        if self.site_text:
            parts.append("Extrait du site web :\n" + self.site_text[:max_chars])
        elif self.web_summary:
            parts.append(
                "Résumé issu d'une recherche web (non vérifié sur le site de l'entreprise) :\n"
                + self.web_summary[:max_chars]
            )
        else:
            parts.append("(Aucun site web analysé : informations limitées.)")
        return "\n".join(parts)


class CandidateProfile(models.Model):
    """Un CV + des critères de recherche. On peut en avoir plusieurs (ex : CV 'back-end' et CV 'fullstack')."""

    class Status(models.TextChoices):
        DRAFT = "draft", "Brouillon"
        RUNNING = "running", "En cours"
        DONE = "done", "Terminé"
        ERROR = "error", "Erreur"

    title = models.CharField("titre", max_length=200)
    cv_text = models.TextField("texte du CV")
    departement = models.CharField("département", max_length=3, default="29")
    effectif_min = models.IntegerField("effectif minimum", default=10)
    naf_prefixes = models.CharField(
        "préfixes NAF",
        max_length=200,
        blank=True,
        default="",
        help_text="Ex : 62,63.11,58.29. Vide = tous les secteurs importés.",
    )
    top_n = models.PositiveIntegerField(
        "entreprises à noter par le LLM",
        default=40,
        help_text="Les N plus proches selon les embeddings sont ensuite notées par le LLM.",
    )
    embedding = VectorField(dimensions=settings.EMBEDDING_DIM, null=True, blank=True)

    status = models.CharField(max_length=10, choices=Status.choices, default=Status.DRAFT)
    progress_done = models.PositiveIntegerField(default=0)
    progress_total = models.PositiveIntegerField(default=0)
    error = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "profil candidat"

    def __str__(self):
        return self.title

    @property
    def naf_prefix_list(self):
        return [p.strip() for p in self.naf_prefixes.split(",") if p.strip()]


class Match(models.Model):
    """Le résultat 'profil x entreprise' : distance d'embedding puis note du LLM."""

    profile = models.ForeignKey(CandidateProfile, on_delete=models.CASCADE, related_name="matches")
    company = models.ForeignKey(Company, on_delete=models.CASCADE, related_name="matches")

    distance = models.FloatField(null=True, help_text="Distance cosinus (0 = identique, 2 = opposé).")

    # Notes détaillées renvoyées par le LLM
    score_stack = models.IntegerField(null=True)
    score_secteur = models.IntegerField(null=True)
    score_capacite = models.IntegerField(null=True)
    score = models.IntegerField(null=True, db_index=True)
    points_communs = models.JSONField(default=list, blank=True)
    reserves = models.JSONField(default=list, blank=True)
    angle = models.TextField("angle de candidature", blank=True)
    scored_at = models.DateTimeField(null=True, blank=True)

    message = models.TextField("message généré", blank=True)
    message_pending = models.BooleanField(default=False)
    error = models.TextField(blank=True)

    class Meta:
        unique_together = [("profile", "company")]
        ordering = ["-score", "distance"]

    def __str__(self):
        return f"{self.profile} × {self.company} : {self.score}"
