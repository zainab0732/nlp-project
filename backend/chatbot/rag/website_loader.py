# backend/chatbot/rag/website_loader.py
import os, json
from .utils import split_text_into_chunks as _split_text_into_chunks

SAVE_PATH = os.path.join(os.path.dirname(__file__), "..", "docs", "website_text.json")


def load_website_chunks():
    if not os.path.exists(SAVE_PATH):
        print(f"⚠️ {SAVE_PATH} not found. Run crawler first.")
        return []

    with open(SAVE_PATH, "r", encoding="utf-8") as f:
        pages = json.load(f)

    chunks = []
    for page in pages:
        text_chunks = _split_text_into_chunks(page["text"], chunk_size=1000, chunk_overlap=200)
        for chunk in text_chunks:
            chunks.append({"url": page["url"], "text": chunk})

    print(f"✅ Loaded {len(chunks)} chunks from website pages")
    return chunks
