from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from src.config import EMBEDDING_MODEL, CHROMA_PERSIST_DIR, CHROMA_COLLECTION


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def get_vector_store(embeddings: HuggingFaceEmbeddings | None = None) -> Chroma:
    if embeddings is None:
        embeddings = get_embeddings()
    return Chroma(
        collection_name=CHROMA_COLLECTION,
        embedding_function=embeddings,
        persist_directory=CHROMA_PERSIST_DIR,
    )
