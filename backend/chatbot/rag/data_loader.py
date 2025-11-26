
import os
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_and_split_docs(data_path, chunk_size=1000, chunk_overlap=200):
    """
    Load all PDF files from a directory and split them into chunks.
    
    Args:
        data_path: Path to directory containing PDF files
        chunk_size: Size of each text chunk
        chunk_overlap: Overlap between chunks
    
    Returns:
        List of document chunks
    """
    print(f"📂 Loading documents from: {data_path}")
    
    # Check if path exists
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data path does not exist: {data_path}")
    
    # Check if it's a directory
    if not os.path.isdir(data_path):
        raise ValueError(f"Data path is not a directory: {data_path}")
    
    # List PDF files
    pdf_files = [f for f in os.listdir(data_path) if f.lower().endswith('.pdf')]
    print(f"📄 Found {len(pdf_files)} PDF files:")
    for pdf in pdf_files:
        print(f"   • {pdf}")
    
    if not pdf_files:
        raise ValueError(f"No PDF files found in: {data_path}")
    
    # Load all PDFs from directory
    print(f"📖 Loading PDFs...")
    loader = DirectoryLoader(
        data_path,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
        use_multithreading=True
    )
    
    documents = loader.load()
    print(f"✅ Loaded {len(documents)} pages from PDFs")
    
    # Split documents into chunks
    print(f"✂️ Splitting into chunks (size={chunk_size}, overlap={chunk_overlap})...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    
    splits = text_splitter.split_documents(documents)
    print(f"✅ Created {len(splits)} document chunks")
    
    return splits

if __name__ == "__main__":
    # Test the loader
    import sys
    from .config import DATA_PATH
    
    print("Testing data loader...")
    print(f"DATA_PATH: {DATA_PATH}")
    
    try:
        splits = load_and_split_docs(DATA_PATH)
        print(f"\n✅ Successfully loaded {len(splits)} chunks")
        print(f"\nFirst chunk preview:")
        print(splits[0].page_content[:200])
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()