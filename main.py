"""
CLI entry point for interactive RAG querying.

Usage:
    python main.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.rag_pipeline import query_with_sources
from src.vector_store import get_embeddings, get_vector_store


def main():
    print("RAG Knowledge Base — type 'exit' to quit\n")
    embeddings = get_embeddings()
    vector_store = get_vector_store(embeddings)

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        result = query_with_sources(question, vector_store)
        print(f"\nAssistant: {result['answer']}")
        if result["sources"]:
            print(f"Sources: {', '.join(result['sources'])}")
        print()


if __name__ == "__main__":
    main()
