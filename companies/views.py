from django.contrib import messages
from django.db.models import F
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.http import require_POST

from .forms import ProfileForm
from .models import CandidateProfile, Company, Match
from .tasks import generate_message_task, run_matching


def index(request):
    if request.method == "POST":
        form = ProfileForm(request.POST, request.FILES)
        if form.is_valid():
            profile = form.save(commit=False)
            profile.cv_text = form.cleaned_data["cv_text"]
            profile.save()
            run_matching.delay(profile.id)
            return redirect("profile_detail", pk=profile.pk)
    else:
        form = ProfileForm()

    stats = {
        "total": Company.objects.count(),
        "with_site": Company.objects.exclude(website="").count(),
        "with_embedding": Company.objects.filter(embedding__isnull=False).count(),
    }
    return render(
        request,
        "companies/index.html",
        {"form": form, "profiles": CandidateProfile.objects.all(), "stats": stats},
    )


def profile_detail(request, pk):
    profile = get_object_or_404(CandidateProfile, pk=pk)
    matches = (
        profile.matches.select_related("company")
        .order_by(F("score").desc(nulls_last=True), "distance")
    )
    any_pending = profile.matches.filter(message_pending=True).exists()
    return render(
        request,
        "companies/profile_detail.html",
        {"profile": profile, "matches": matches, "any_pending": any_pending},
    )


@require_POST
def rerun(request, pk):
    profile = get_object_or_404(CandidateProfile, pk=pk)
    run_matching.delay(profile.id)
    messages.info(request, "Analyse relancée.")
    return redirect("profile_detail", pk=pk)


@require_POST
def generate_message(request, match_id):
    match = get_object_or_404(Match, pk=match_id)
    match.message_pending = True
    match.save(update_fields=["message_pending"])
    generate_message_task.delay(match.id)
    return redirect(reverse("profile_detail", args=[match.profile_id]) + f"#m{match.id}")
