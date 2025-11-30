# backend/chatbot/rag/chain.py
import os
import json
import numpy as np
from .utils import split_text_into_chunks as _split_text_into_chunks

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
from .website_retriever import create_website_vector_db

# Globals
_vectordb = None
_gemini_model = None
_embedding_model = None
_questions = []
_answers = []
_question_embeddings = None
_website_vectordb = None   # cached website vector DB


def initialize_rag(force_reload=False):
    global _vectordb, _gemini_model, _embedding_model, _questions, _answers, _question_embeddings, _website_vectordb

    print("\n" + "=" * 60)
    print("🚀 STARTING RAG INITIALIZATION")
    print("=" * 60)

    if not force_reload and _gemini_model and _vectordb and _embedding_model:
        print("✅ Already initialized, skipping...")
        return

    # 1️⃣ Embedding model
    print("\n🔹 Step 1: Loading embedding model to convert text to vectors(embeddings)...")
    try:
        _embedding_model = get_embeddings_model(EMBEDDING_MODEL)
        print(f"   ✅ Embedding model loaded: {EMBEDDING_MODEL}")
    except Exception as e:
        print(f"   ❌ Failed to load embedding model: {e}")
        _embedding_model = None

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
            api_key = os.getenv("GEMINI_API_KEY")
            print(f"   📌 Checking environment variable GEMINI_API_KEY...")
            if not api_key:
                print("   ❌ GEMINI_API_KEY not found! Gemini disabled.")
                _gemini_model = None
            else:
                genai.configure(api_key=api_key)
                model_name = 'models/gemini-2.5-flash'
                print(f"   🔧 Using model: {model_name}")
                _gemini_model = genai.GenerativeModel(model_name)
                # basic test
                resp = _gemini_model.generate_content("Say hello")
                print(f"   ✅ Gemini test successful! Preview: {getattr(resp, 'text', str(resp))[:80]}")
        except Exception as e:
            print(f"   ❌ Gemini initialization failed: {e}")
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

    # Reset website vectordb cache when re-initializing
    _website_vectordb = None

    print("\n" + "=" * 60)
    print("🎯 RAG INITIALIZATION SUMMARY")
    print("=" * 60)
    print(f"   Embedding Model: {'✅' if _embedding_model else '❌'}")
    print(f"   Vector Database: {'✅' if _vectordb else '❌'}")
    print(f"   Gemini API:      {'✅' if _gemini_model else '❌'}")
    print(f"   FAQ Loaded:      {'✅' if _questions else '❌'} ({len(_questions)} pairs)")
    print("=" * 60 + "\n")


def _search_predefined(question, threshold=0.7):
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
    """Use Gemini API to generate answer safely and complete answers fully."""
    global _gemini_model

    print("[Gemini] 🤖 Generating answer...")

    if _gemini_model is None:
        print("[Gemini] ❌ Model not initialized!")
        return None

    try:
        # Split context into logical sections to avoid cutting sentences
        sections = context.split("\n\n")
        max_sections = 5  # adjust based on token limits
        context_to_send = "\n\n".join(sections[:max_sections])
        print(f"[Gemini] 📋 Context length: {len(context_to_send)} chars, using {len(sections[:max_sections])} sections")

        # Build strict prompt with explicit instruction to complete answers
        prompt = f"""
You are a FAST-NUCES admissions assistant. Answer using ONLY the CONTEXT provided below.
Answer COMPLETELY and finish all points. Do NOT stop mid-sentence.
Return the answer in Markdown. Use headings, bullet lists, and keep percentages and numbers intact.
Maintain clarity and readability.

CONTEXT:
{context_to_send}

STUDENT QUESTION:
{query}

ANSWER:
"""

        print("[Gemini] 📤 Sending prompt to Gemini...")

        for attempt in range(1, max_retries + 1):
            try:
                response = _gemini_model.generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.0,   # factual and precise
                        top_p=0.95,
                        top_k=40,
                        max_output_tokens=1200,  # higher to allow full completion
                    )
                )

                answer = None
                # extract text from response
                try:
                    if getattr(response, "candidates", None):
                        parts = response.candidates[0].content.parts
                        if parts:
                            answer = parts[0].text.strip()
                except Exception as ex:
                    print(f"[Gemini] ⚠️ Text extraction failed: {ex}")

                if not answer:
                    print(f"[Gemini] ⚠️ Attempt {attempt}/{max_retries}: No content returned")
                    continue

                print(f"[Gemini] ✅ Received answer ({len(answer)} chars)")
                print("Preview:", answer[:200], "...")
                return answer

            except Exception as e:
                print(f"[Gemini] ❌ Error on attempt {attempt}/{max_retries}: {e}")

                if attempt == max_retries:
                    print("[Gemini] ❌ All attempts failed.")
                    return None

        return None

    except Exception as e:
        print("[Gemini] ❌ Fatal error:", e)
        return None

# def _search_pdf_rag(query, k=4):
#     """Search PDF documents and generate answer."""
#     global _vectordb, _gemini_model

#     print(f"\n[PDF RAG] 📄 Searching PDFs...")

#     if _vectordb is None:
#         print("[PDF RAG] ❌ Vector DB not initialized")
#         return None

#     if _gemini_model is None:
#         print("[PDF RAG] ❌ Gemini not initialized")
#         return None

#     try:
#         # Run Chroma similarity search
#         docs = _vectordb.similarity_search(query, k=k)
#         if not docs:
#             print("[PDF RAG] ❌ No relevant documents found")
#             return None

#         print(f"[PDF RAG] ✅ Found {len(docs)} relevant documents")

#         # -----------------------------------------
#         # ⭐ Similarity score threshold check
#         # -----------------------------------------
#         scores = [doc.metadata.get("score") for doc in docs]
#         print("[PDF RAG] 🔍 Scores from Chroma:", scores)

#         # If scores exist and are valid, check threshold
#         if scores and all(s is not None for s in scores):
#             best = scores[0]  # top match is first

#             if best < 0.40:  # adjust if needed
#                 print(f"[PDF RAG] ⚠️ Score {best:.4f} too low → ignoring PDF match")
#                 return None
#         # -----------------------------------------

#         # Prepare context for Gemini
#         contexts = [doc.page_content for doc in docs]
#         combined_context = "\n\n---\n\n".join(contexts[:3])

#         print(f"[PDF RAG] 📋 Context length: {len(combined_context)} chars")

#         # Ask Gemini
#         answer = _generate_answer_with_gemini(query, combined_context)
#         return answer

#     except Exception as e:
#         print(f"[PDF RAG] ❌ Error: {e}")
#         return None

def _search_website_rag(query, vectordb, k=4):
    """
    vectordb is expected to be a dict with:
      - embeddings: np.array (n_chunks, dim)
      - texts: list of strings
      - urls: list of strings
    """
    global _embedding_model

    if vectordb is None:
        print("[Website RAG] ❌ Website vector DB not provided")
        return None

    if _embedding_model is None:
        print("[Website RAG] ❌ Embedding model not initialized")
        return None

    try:
        # embed query
        q_emb = np.array(_embedding_model.embed_query(query), dtype=float)
        q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-12)

        # compute scores
        emb_matrix = vectordb["embeddings"]
        scores = emb_matrix.dot(q_emb)  # shape (n_chunks,)
        # get top-k indices (descending)
        top_idx = np.argsort(scores)[-k:][::-1]

        # Debug log top scores
        print("[Website RAG] Top chunk scores:")
        selected = []
        for idx in top_idx:
            print(f"  idx={idx} score={scores[idx]:.4f} url={vectordb['urls'][idx]}")
            selected.append((idx, float(scores[idx])))

        # Build context blocks including source URLs and text; keep only positive-scoring chunks (or top k regardless)
        context_blocks = []
        for idx, score in selected:
            # optional threshold: include even low-scoring top chunks, but log if score small
            text = vectordb["texts"][idx]
            url = vectordb["urls"][idx]
            header = f"Source: {url}\nScore: {score:.4f}\n"
            context_blocks.append(header + text)

        if not context_blocks:
            print("[Website RAG] ❌ No candidate chunks selected")
            return None

        combined_context = "\n\n---\n\n".join(context_blocks[:5])
        print(f"[Website RAG] 📋 Combined context length: {len(combined_context)} chars")

        # send to Gemini with strict instruction
        answer = _generate_answer_with_gemini(query, combined_context)
        return answer

    except Exception as e:
        print(f"[Website RAG] ❌ Error: {e}")
        return None
def _is_answer_relevant(answer, query, threshold=0.6):
    global _embedding_model
    if not answer or _embedding_model is None:
        return False
    q_emb = np.array(_embedding_model.embed_query(query), dtype=float)
    a_emb = np.array(_embedding_model.embed_query(answer), dtype=float)
    q_emb /= (np.linalg.norm(q_emb) + 1e-12)
    a_emb /= (np.linalg.norm(a_emb) + 1e-12)
    score = float(np.dot(q_emb, a_emb))
    return score >= threshold


def _search_pdf_rag(query, k=4):
    """Search PDF documents and generate answer if relevant."""
    global _vectordb, _gemini_model

    print(f"\n[PDF RAG] 📄 Searching PDFs...")

    if _vectordb is None:
        print("[PDF RAG] ❌ Vector DB not initialized")
        return None

    if _gemini_model is None:
        print("[PDF RAG] ❌ Gemini not initialized")
        return None

    try:
        # Run Chroma similarity search
        docs = _vectordb.similarity_search(query, k=k)
        if not docs:
            print("[PDF RAG] ❌ No relevant documents found")
            return None

        print(f"[PDF RAG] ✅ Found {len(docs)} relevant documents")

        # Prepare context for Gemini
        contexts = [doc.page_content for doc in docs]
        combined_context = "\n\n---\n\n".join(contexts[:3])
        print(f"[PDF RAG] 📋 Context length: {len(combined_context)} chars")

        # Ask Gemini
        answer = _generate_answer_with_gemini(query, combined_context)

        # Check relevance
        if not _is_answer_relevant(answer, query):
            print("[PDF RAG] ⚠️ Answer not relevant → skipping PDF tier")
            return None

        return answer

    except Exception as e:
        print(f"[PDF RAG] ❌ Error: {e}")
        return None


def ask_question(query, faq_threshold=0.75, pdf_k=4, web_k=4):
    """Main question answering function with tiered approach."""
    global _website_vectordb, _embedding_model
def ask_question(query, faq_threshold=0.75, pdf_k=4, web_k=4):
    """Main question answering function with tiered approach."""
    global _website_vectordb, _embedding_model

    # Load website vector DB once and cache it
    if _website_vectordb is None:
        print("\n🔹 Loading/creating website vector DB...")
        try:
            _website_vectordb = create_website_vector_db(_embedding_model)
        except Exception as e:
            print(f"❌ Failed to create website vector DB: {e}")
            _website_vectordb = None
    else:
        print("🔹 Using cached website vector DB")

    print(f"\n{'=' * 60}")
    print(f"❓ QUESTION: {query}")
    print(f"{'=' * 60}")

    query = query.strip()
    if not query:
        return "Please ask a question."

    # 1️⃣ Tier 1: FAQ
    print(f"\n🔍 Tier 1: Searching FAQ...")
    faq_answer = _search_predefined(query, threshold=faq_threshold)
    if faq_answer:
        print(f"✅ Answer source: FAQ")
        return faq_answer

    # 2️⃣ Tier 2: PDF
    print(f"\n🔍 Tier 2: Searching PDFs with Gemini...")
    pdf_answer = _search_pdf_rag(query, k=pdf_k)
    if pdf_answer:
        print(f"✅ Answer source: PDF + Gemini")
        return pdf_answer

    # 3️⃣ Tier 3: Website
    print(f"\n🔍 Tier 3: Searching Website with Gemini...")
    web_answer = _search_website_rag(query, _website_vectordb, k=web_k)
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
