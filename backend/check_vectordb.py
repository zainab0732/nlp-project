# Save as: check_vectordb.py in backend folder
# Run: python check_vectordb.py

import os
import sys

# Add the project to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chatbot.rag.embeddings import get_embeddings_model
from chatbot.rag.config import EMBEDDING_MODEL, VECTOR_DB_PATH, DATA_PATH
from langchain_community.vectorstores import Chroma

print("="*70)
print("🔍 CHECKING VECTOR DATABASE CONTENTS")
print("="*70)

# Check data folder
print(f"\n📁 Data folder: {DATA_PATH}")
if os.path.exists(DATA_PATH):
    files = os.listdir(DATA_PATH)
    print(f"✅ Found {len(files)} files:")
    for f in files:
        file_path = os.path.join(DATA_PATH, f)
        size = os.path.getsize(file_path) / 1024  # KB
        print(f"   • {f} ({size:.1f} KB)")
else:
    print(f"❌ Data folder not found!")

# Check vector DB
print(f"\n📚 Vector DB: {VECTOR_DB_PATH}")
if os.path.exists(VECTOR_DB_PATH):
    print(f"✅ Vector DB exists")
    
    # Load embedding model
    embedding_model = get_embeddings_model(EMBEDDING_MODEL)
    
    # Load vector DB
    vectordb = Chroma(
        persist_directory=VECTOR_DB_PATH,
        embedding_function=embedding_model
    )
    
    # Get collection info
    collection = vectordb._collection
    print(f"📊 Total documents in DB: {collection.count()}")
    
    # Test search for "code of conduct"
    print(f"\n🔍 Testing search: 'code of conduct'")
    results = vectordb.similarity_search("code of conduct", k=5)
    
    print(f"✅ Found {len(results)} results:")
    for i, doc in enumerate(results, 1):
        preview = doc.page_content[:150].replace('\n', ' ')
        print(f"\n   [{i}] Preview: {preview}...")
        if hasattr(doc, 'metadata'):
            print(f"       Source: {doc.metadata}")
    
    # Test search for "dress code"
    print(f"\n🔍 Testing search: 'dress code'")
    results = vectordb.similarity_search("dress code", k=3)
    print(f"✅ Found {len(results)} results:")
    for i, doc in enumerate(results, 1):
        preview = doc.page_content[:150].replace('\n', ' ')
        print(f"\n   [{i}] Preview: {preview}...")
    
    # Test search for "disciplinary"
    print(f"\n🔍 Testing search: 'disciplinary actions'")
    results = vectordb.similarity_search("disciplinary actions", k=3)
    print(f"✅ Found {len(results)} results:")
    for i, doc in enumerate(results, 1):
        preview = doc.page_content[:150].replace('\n', ' ')
        print(f"\n   [{i}] Preview: {preview}...")
        
else:
    print(f"❌ Vector DB not found!")

print("\n" + "="*70)
print("✅ CHECK COMPLETE")
print("="*70)