# backend/chatbot/urls.py
from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('ask/', views.ask, name='ask'),
    path('chat/', views.chatbot_response, name='chatbot_response'),
    path('preload/', views.preload, name='preload'),
    path('health/', views.health_check, name='health_check'),  # NEW
]