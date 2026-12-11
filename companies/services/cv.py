from pypdf import PdfReader


def pdf_to_text(file_obj):
    """Extrait le texte d'un CV PDF (ne marche pas sur un PDF scanné en image)."""
    reader = PdfReader(file_obj)
    return "\n".join((page.extract_text() or "") for page in reader.pages).strip()
