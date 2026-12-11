from django import forms

from .models import CandidateProfile
from .services.cv import pdf_to_text


class ProfileForm(forms.ModelForm):
    cv_pdf = forms.FileField(
        label="CV en PDF",
        required=False,
        help_text="Ou colle directement le texte ci-dessous.",
        widget=forms.ClearableFileInput(attrs={"accept": "application/pdf"}),
    )

    class Meta:
        model = CandidateProfile
        fields = ["title", "cv_pdf", "cv_text", "departement", "effectif_min", "naf_prefixes", "top_n"]
        widgets = {"cv_text": forms.Textarea(attrs={"rows": 10})}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["cv_text"].required = False

    def clean(self):
        data = super().clean()
        pdf = data.get("cv_pdf")
        if pdf:
            text = pdf_to_text(pdf)
            if not text:
                raise forms.ValidationError("Impossible de lire ce PDF (scanné ?). Colle le texte du CV.")
            data["cv_text"] = text
        if not data.get("cv_text"):
            raise forms.ValidationError("Fournis un CV en PDF ou colle son texte.")
        return data
