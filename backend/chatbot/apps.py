from django.apps import AppConfig
from .rag.chain import initialize_rag

class ChatbotConfig(AppConfig):
    name = 'chatbot'
    default_auto_field = 'django.db.models.BigAutoField'

    def ready(self):
        from .views import load_model_once
        load_model_once()
        
        # ✅ Initialize RAG once when the server starts
        print("🚀 Initializing RAG system on server startup...")
        initialize_rag()
