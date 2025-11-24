# backend/chatbot/rag/chain.py - DEBUG VERSION
import os
import json
import numpy as np

# Check if google.generativeai is installed
try:
    import google.generativeai as genai
    print("✅ google.generativeai imported successfully")
except ImportError as e:
    print(f"❌ Failed to import google.generativeai: {e}")
    print("   Run: pip install google-generativeai")
    genai = None

from .data_loader import load_and_split_docs
from .embeddings import get_embeddings_model
from .retriever import create_or_load_db
from .config import DATA_PATH, VECTOR_DB_PATH, EMBEDDING_MODEL
from .website_loader import fetch_fast_content

# Globals
_vectordb = None
_gemini_model = None
_embedding_model = None
_questions = []
_answers = []
_question_embeddings = None

def initialize_rag(force_reload=False):
    global _vectordb, _gemini_model, _embedding_model, _questions, _answers, _question_embeddings
    
    print("\n" + "="*60)
    print("🚀 STARTING RAG INITIALIZATION")
    print("="*60)
    
    if not force_reload and _gemini_model and _vectordb and _embedding_model:
        print("✅ Already initialized, skipping...")
        return

    # 1️⃣ Embedding model
    print("\n🔹 Step 1: Loading embedding model...")
    try:
        _embedding_model = get_embeddings_model(EMBEDDING_MODEL)
        print(f"   ✅ Embedding model loaded: {EMBEDDING_MODEL}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")

    # 2️⃣ Vector DB from PDFs
    print("\n🔹 Step 2: Building/Loading vector DB...")
    try:
        splits = load_and_split_docs(DATA_PATH)
        _vectordb = create_or_load_db(splits, _embedding_model, VECTOR_DB_PATH)
        print(f"   ✅ Vector DB loaded successfully")
    except Exception as e:
        print(f"   ❌ Vector DB failed: {e}")
        _vectordb = None

    # 3️⃣ Initialize Gemini API
    print("\n🔹 Step 3: Initializing Gemini API...")
    
    if genai is None:
        print("   ❌ google.generativeai not installed!")
        _gemini_model = None
    else:
        try:
            # Check for API key
            api_key = os.getenv("GEMINI_API_KEY")
            print(f"   📌 Checking environment variable GEMINI_API_KEY...")
            
            if not api_key:
                print(f"   ❌ GEMINI_API_KEY not found!")
                print(f"   📂 Current working directory: {os.getcwd()}")
                print(f"   🔍 Checking for .env file...")
                
                # Check if .env exists
                env_path = os.path.join(os.getcwd(), '.env')
                if os.path.exists(env_path):
                    print(f"   ✅ .env file found at: {env_path}")
                    with open(env_path, 'r') as f:
                        content = f.read()
                        if 'GEMINI_API_KEY' in content:
                            print(f"   ✅ GEMINI_API_KEY found in .env")
                            print(f"   ⚠️  But not loaded into environment!")
                            print(f"   💡 Make sure you have 'from dotenv import load_dotenv' and 'load_dotenv()' in settings.py")
                        else:
                            print(f"   ❌ GEMINI_API_KEY not in .env file")
                else:
                    print(f"   ❌ .env file not found at: {env_path}")
                    print(f"   💡 Create .env file in backend folder with:")
                    print(f"      GEMINI_API_KEY=your_api_key_here")
                
                _gemini_model = None
            else:
                # API key found, try to initialize
                print(f"   ✅ API key found (first 20 chars): {api_key[:20]}...")
                print(f"   🔧 Configuring Gemini...")
                
                genai.configure(api_key=api_key)
                
                # Use Gemini 2.5 Flash (fast, high quality, cost-effective)
                model_name = 'models/gemini-2.5-flash'
                print(f"   🔧 Using model: {model_name}")
                _gemini_model = genai.GenerativeModel(model_name)
                
                # Test it
                print(f"   🧪 Testing model...")
                test_response = _gemini_model.generate_content("Say hello")
                print(f"   ✅ Model test successful!")
                print(f"   ✅ Gemini API initialized with: {model_name}")
                print(f"   ✅ Gemini test successful! Response: {test_response.text[:50]}")
                print(f"   ✅ Gemini API initialized successfully")
                
        except Exception as e:
            print(f"   ❌ Gemini initialization failed: {e}")
            import traceback
            traceback.print_exc()
            _gemini_model = None

    # 4️⃣ Load QA.json
    print("\n🔹 Step 4: Loading QA.json...")
    try:
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        json_path = os.path.join(base_dir, "docs", "QA.json")
        if not os.path.exists(json_path):
            json_path = os.path.abspath(os.path.join(base_dir, "..", "docs", "QA.json"))

        if os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                qa_pairs = json.load(f)
            _questions = [p.get("question", "").strip() for p in qa_pairs]
            _answers = [p.get("answer", "").strip() for p in qa_pairs]
            print(f"   ✅ Loaded {len(_questions)} FAQ pairs from: {json_path}")

            if _embedding_model and len(_questions) > 0:
                print(f"   🔧 Embedding FAQ questions...")
                raw = _embedding_model.embed_documents(_questions)
                arr = np.array(raw, dtype=float)
                norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
                _question_embeddings = arr / norms
                print(f"   ✅ FAQ embeddings created")
            else:
                _question_embeddings = None
        else:
            print(f"   ⚠️  QA.json not found at: {json_path}")
            _questions = []
            _answers = []
            _question_embeddings = None
    except Exception as e:
        print(f"   ❌ Failed to load QA.json: {e}")
        _questions = []
        _answers = []
        _question_embeddings = None

    print("\n" + "="*60)
    print("🎯 RAG INITIALIZATION SUMMARY")
    print("="*60)
    print(f"   Embedding Model: {'✅' if _embedding_model else '❌'}")
    print(f"   Vector Database: {'✅' if _vectordb else '❌'}")
    print(f"   Gemini API:      {'✅' if _gemini_model else '❌'}")
    print(f"   FAQ Loaded:      {'✅' if _questions else '❌'} ({len(_questions)} pairs)")
    print("="*60 + "\n")

def _search_predefined(question, threshold=0.75):
    """Search predefined FAQ answers."""
    global _question_embeddings, _questions, _answers, _embedding_model
    if _question_embeddings is None or _embedding_model is None or not _questions:
        print("[FAQ] ⚠️ FAQ search skipped (not initialized)")
        return None
    try:
        q_emb = np.array(_embedding_model.embed_query(question), dtype=float)
        q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-12)
        scores = np.dot(_question_embeddings, q_emb)
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        print(f"[FAQ] score={best_score:.4f}, matched='{_questions[best_idx]}'")
        if best_score >= threshold:
            print(f"[FAQ] ✅ Match found!")
            return _answers[best_idx]
        else:
            print(f"[FAQ] ❌ Score too low (threshold={threshold})")
    except Exception as e:
        print(f"[FAQ] ❌ Error: {e}")
    return None

def _generate_answer_with_gemini(query, context, max_retries=2):
    """Use Gemini API to generate answer."""
    global _gemini_model
    
    print(f"[Gemini] 🤖 Generating answer...")
    
    if _gemini_model is None:
        print("[Gemini] ❌ Model not initialized!")
        return None
    
    try:
        max_context_length = 3000
        if len(context) > max_context_length:
            context = context[:max_context_length] + "..."
            print(f"[Gemini] ✂️ Context truncated to {max_context_length} chars")
        
        prompt = f"""You are a helpful FAST-NUCES (National University of Computer and Emerging Sciences) admission assistant. 

Based on the following information from university documents, answer the student's question clearly, concisely, and helpfully.

IMPORTANT INSTRUCTIONS:
- Give a direct, complete answer in 2-4 sentences
- Use bullet points for lists (schedules, requirements, facilities)
- Be specific with dates, numbers, and requirements
- If the context doesn't contain the answer, say so politely
- Keep the tone friendly and professional
- Format your response to be easy to read

CONTEXT FROM UNIVERSITY DOCUMENTS:
{context}

STUDENT'S QUESTION: {query}

YOUR ANSWER:"""

        print(f"[Gemini] 📤 Sending prompt to Gemini API...")
        
        for attempt in range(max_retries):
            try:
                response = _gemini_model.generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.7,
                        top_p=0.9,
                        top_k=40,
                        max_output_tokens=300,
                    )
                )
                
                answer = response.text.strip()
                
                print(f"[Gemini] 📥 Received response ({len(answer)} chars)")
                
                if answer and len(answer) > 20:
                    print(f"[Gemini] ✅ Valid answer generated")
                    print(f"[Gemini] Preview: {answer[:100]}...")
                    return answer
                else:
                    print(f"[Gemini] ⚠️ Response too short or invalid")
                
            except Exception as e:
                print(f"[Gemini] ❌ Attempt {attempt + 1}/{max_retries} failed: {e}")
                if attempt < max_retries - 1:
                    continue
                else:
                    raise
        
        return None
        
    except Exception as e:
        print(f"[Gemini] ❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        return None

def _search_pdf_rag(query, k=4):
    """Search PDF documents and generate answer."""
    global _vectordb, _gemini_model
    
    print(f"\n[PDF RAG] 📄 Searching PDFs...")
    
    if _vectordb is None:
        print("[PDF RAG] ❌ Vector DB not initialized")
        return None
    
    if _gemini_model is None:
        print("[PDF RAG] ❌ Gemini not initialized")
        return None
    
    try:
        docs = _vectordb.similarity_search(query, k=k)
        if not docs:
            print("[PDF RAG] ❌ No relevant documents found")
            return None
        
        print(f"[PDF RAG] ✅ Found {len(docs)} relevant documents")
        
        contexts = [doc.page_content for doc in docs]
        combined_context = "\n\n---\n\n".join(contexts[:3])
        
        print(f"[PDF RAG] 📋 Context length: {len(combined_context)} chars")
        
        answer = _generate_answer_with_gemini(query, combined_context)
        
        return answer
        
    except Exception as e:
        print(f"[PDF RAG] ❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None

def _split_text_into_chunks(text, chunk_size=1000, chunk_overlap=200):
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - chunk_overlap
    return chunks

def _search_website(query, k=4):
    """Search website content."""
    global _embedding_model, _gemini_model
    
    print(f"\n[Website] 🌐 Searching website...")
    
    if _embedding_model is None:
        print("[Website] ❌ Embedding model not initialized")
        return None
    
    if _gemini_model is None:
        print("[Website] ❌ Gemini not initialized")
        return None
    
    try:
        web_text = fetch_fast_content(max_chars=20000)
        if not web_text:
            print("[Website] ❌ No content retrieved")
            return None

        print(f"[Website] ✅ Retrieved {len(web_text)} chars")

        chunks = _split_text_into_chunks(web_text, chunk_size=1000, chunk_overlap=200)
        print(f"[Website] ✂️ Split into {len(chunks)} chunks")

        chunk_vecs = _embedding_model.embed_documents(chunks)
        arr = np.array(chunk_vecs, dtype=float)
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        arr_norm = arr / norms

        q_emb = np.array(_embedding_model.embed_query(query), dtype=float)
        q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-12)

        scores = np.dot(arr_norm, q_emb)
        top_idx = np.argsort(scores)[-k:][::-1]
        top_chunks = [chunks[i] for i in top_idx if scores[i] > 0.1]

        if not top_chunks:
            print("[Website] ❌ No relevant chunks found")
            return None

        print(f"[Website] ✅ Found {len(top_chunks)} relevant chunks")

        combined_context = "\n\n---\n\n".join(top_chunks[:3])
        
        answer = _generate_answer_with_gemini(query, combined_context)
        
        return answer
        
    except Exception as e:
        print(f"[Website] ❌ Error: {e}")
        return None

def ask_question(query, faq_threshold=0.75, pdf_k=4, web_k=4):
    """Main question answering function."""
    initialize_rag()
    
    print(f"\n{'='*60}")
    print(f"❓ QUESTION: {query}")
    print(f"{'='*60}")
    
    query = query.strip()
    if not query:
        return "Please ask a question."

    # 1️⃣ FAQ
    print(f"\n🔍 Tier 1: Searching FAQ...")
    faq_answer = _search_predefined(query, threshold=faq_threshold)
    if faq_answer:
        print(f"✅ Answer source: FAQ")
        return faq_answer

    # 2️⃣ PDF RAG
    print(f"\n🔍 Tier 2: Searching PDFs with Gemini...")
    pdf_answer = _search_pdf_rag(query, k=pdf_k)
    if pdf_answer:
        print(f"✅ Answer source: PDF + Gemini")
        return pdf_answer

    # 3️⃣ Website
    print(f"\n🔍 Tier 3: Searching Website with Gemini...")
    web_answer = _search_website(query, k=web_k)
    if web_answer:
        print(f"✅ Answer source: Website + Gemini")
        return web_answer

    # 4️⃣ Fallback
    print(f"\n❌ No answer found in any source")
    return (
        "I couldn't find specific information about that in our knowledge base. "
        "Please visit the FAST-NUCES website at https://nu.edu.pk or contact "
        "the admissions office at admissions@nu.edu.pk for assistance."
    )