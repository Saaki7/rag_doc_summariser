"""
Ingest documents into ChromaDB vector store.

Usage:
    python scripts/ingest.py                        # ingest all docs in data/docs/
    python scripts/ingest.py --path data/docs/file.pdf
    python scripts/ingest.py --reset               # clear DB and re-ingest
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.document_loader import load_document, load_directory, split_documents
from src.vector_store import get_embeddings, get_vector_store
from src.config import CHROMA_PERSIST_DIR


def ingest(path: str, reset: bool = False):
    source = Path(path)
    print(f"Loading documents from: {source}")

    if source.is_dir():
        docs = load_directory(source)
    else:
        docs = load_document(source)

    if not docs:
        print("No documents found.")
        return

    print(f"Loaded {len(docs)} document(s). Splitting into chunks...")
    chunks = split_documents(docs)
    print(f"Created {len(chunks)} chunks.")

    embeddings = get_embeddings()
    vector_store = get_vector_store(embeddings)

    if reset:
        print("Resetting vector store...")
        vector_store.delete_collection()
        vector_store = get_vector_store(embeddings)

    print("Embedding and storing chunks (this may take a moment)...")
    vector_store.add_documents(chunks)
    print(f"Done. Vector store persisted at: {CHROMA_PERSIST_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into ChromaDB")
    parser.add_argument("--path", default="data/docs", help="File or directory to ingest")
    parser.add_argument("--reset", action="store_true", help="Clear existing DB before ingesting")
    args = parser.parse_args()
    ingest(args.path, args.reset)
