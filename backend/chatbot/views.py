# backend/chatbot/views.py
import json
from django.http import JsonResponse, HttpResponse
from django.views.decorators.csrf import csrf_exempt

from .rag.chain import ask_question, initialize_rag

# Initialize RAG system on server startup
try:
    print("🚀 Initializing RAG system on server startup...")
    initialize_rag()
except Exception as exc:
    print(f"⚠️ [views] Failed to initialize RAG on startup: {exc}")

def index(request):
    """Simple health check endpoint"""
    return HttpResponse("✅ FastBot Backend API is running!")

@csrf_exempt
def preload(request):
    """Manually reload/refresh the RAG system."""
    try:
        print("🔄 Manual RAG reload triggered...")
        initialize_rag(force_reload=True)
        return JsonResponse({
            "status": "success",
            "message": "✅ RAG system reloaded successfully!"
        })
    except Exception as exc:
        return JsonResponse({
            "status": "error",
            "message": f"Failed to reload RAG: {str(exc)}"
        }, status=500)

@csrf_exempt
def ask(request):
    """Main endpoint for asking questions."""
    if request.method != "POST":
        return JsonResponse({
            "error": "Method not allowed. Use POST."
        }, status=405)

    try:
        data = json.loads(request.body)
    except json.JSONDecodeError:
        return JsonResponse({
            "error": "Invalid JSON in request body"
        }, status=400)

    query = data.get("question", "").strip()
    if not query:
        return JsonResponse({
            "error": "No question provided"
        }, status=400)

    print(f"\n📥 Question received: {query}")

    try:
        answer = ask_question(query)
        
        response = {
            "answer": answer,
            "status": "success"
        }
        
        print(f"📤 Answer sent: {answer[:100]}...")
        return JsonResponse(response)
        
    except Exception as exc:
        print(f"❌ Error processing question: {exc}")
        import traceback
        traceback.print_exc()
        
        return JsonResponse({
            "error": "Failed to process question",
            "details": str(exc),
            "status": "error"
        }, status=500)

@csrf_exempt
def chatbot_response(request):
    """Legacy GET endpoint for quick testing."""
    query = request.GET.get("q", "").strip()
    
    if not query:
        return JsonResponse({
            "error": "No question provided. Use ?q=your_question"
        }, status=400)

    try:
        print(f"\n📥 [Legacy endpoint] Question: {query}")
        answer = ask_question(query)
        
        return JsonResponse({
            "answer": answer,
            "status": "success"
        })
        
    except Exception as exc:
        print(f"❌ [Legacy endpoint] Error: {exc}")
        return JsonResponse({
            "error": "Failed to process question",
            "details": str(exc),
            "status": "error"
        }, status=500)

@csrf_exempt
def health_check(request):
    """Health check endpoint to verify system status."""
    try:
        from .rag.chain import _vectordb, _gemini_model, _embedding_model, _questions
        
        status = {
            "status": "healthy",
            "components": {
                "vectordb": _vectordb is not None,
                "gemini_api": _gemini_model is not None,
                "embedding_model": _embedding_model is not None,
                "faq_loaded": len(_questions) > 0
            },
            "faq_count": len(_questions) if _questions else 0
        }
        
        all_loaded = all(status["components"].values())
        
        if not all_loaded:
            status["status"] = "degraded"
            status["warning"] = "Some components failed to load"
            
        return JsonResponse(status)
        
    except Exception as exc:
        return JsonResponse({
            "status": "unhealthy",
            "error": str(exc)
        }, status=500)