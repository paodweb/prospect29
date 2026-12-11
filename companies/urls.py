from django.urls import path

from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("profil/<int:pk>/", views.profile_detail, name="profile_detail"),
    path("profil/<int:pk>/relancer/", views.rerun, name="rerun"),
    path("match/<int:match_id>/message/", views.generate_message, name="generate_message"),
]
