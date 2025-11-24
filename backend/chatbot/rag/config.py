# backend/chatbot/rag/config.py
import os

# Base directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Data folder containing all PDFs
DATA_PATH = os.path.join(BASE_DIR, "..", "docs")

# Vector database path
VECTOR_DB_PATH = os.path.join(BASE_DIR, "chroma_db")

# Embedding model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# QA model (not used anymore with Gemini)
QA_MODEL = "deepset/roberta-base-squad2"

# Print for debugging
if __name__ == "__main__":
    print("Configuration:")
    print(f"  DATA_PATH: {DATA_PATH}")
    print(f"  VECTOR_DB_PATH: {VECTOR_DB_PATH}")
    print(f"  Exists: {os.path.exists(DATA_PATH)}")
    if os.path.exists(DATA_PATH):
        print(f"  Files: {os.listdir(DATA_PATH)}")