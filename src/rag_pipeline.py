from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_chroma import Chroma
from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL, RETRIEVER_K
from src.vector_store import get_vector_store, get_embeddings

RAG_PROMPT = ChatPromptTemplate.from_template("""
You are a helpful assistant. Answer the question using ONLY the context provided below.
If the answer is not found in the context, say "I don't have enough information in the knowledge base to answer that."

Context:
{context}

Question: {question}

Answer:""")


def _format_docs(docs) -> str:
    return "\n\n---\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc in docs
    )


def build_rag_chain(vector_store: Chroma | None = None):
    if vector_store is None:
        vector_store = get_vector_store(get_embeddings())

    retriever = vector_store.as_retriever(search_kwargs={"k": RETRIEVER_K})
    llm = OllamaLLM(base_url=OLLAMA_BASE_URL, model=OLLAMA_MODEL)

    chain = (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )
    return chain, retriever


def query_with_sources(question: str, vector_store: Chroma | None = None) -> dict:
    if vector_store is None:
        vector_store = get_vector_store(get_embeddings())

    retriever = vector_store.as_retriever(search_kwargs={"k": RETRIEVER_K})
    llm = OllamaLLM(base_url=OLLAMA_BASE_URL, model=OLLAMA_MODEL)

    docs = retriever.invoke(question)
    context = _format_docs(docs)

    prompt = RAG_PROMPT.format(context=context, question=question)
    answer = llm.invoke(prompt)

    sources = list({doc.metadata.get("source", "unknown") for doc in docs})
    return {"answer": answer, "sources": sources, "num_chunks": len(docs)}
