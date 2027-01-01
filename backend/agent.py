import sys
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from dotenv import load_dotenv
load_dotenv(os.path.join(BASE_DIR, ".env"))

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever

from knowledge_manager import add_topics_to_db

DB_DIR = os.path.join(BASE_DIR, "cricket_db")

# ════════════════════════════════════════════════════════════
# STARTUP — Load Everything Once
# ════════════════════════════════════════════════════════════

print("Loading embedding model...")
# all-MiniLM-L6-v2 converts text into 384-dimensional vectors.
# Similar meaning = similar vectors = semantic search works.
# First run downloads ~90MB, subsequent runs load from cache.
_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

print("Connecting to ChromaDB...")
_vectorstore = Chroma(
    persist_directory=DB_DIR,
    embedding_function=_embeddings
)

print("Loading LLM (Groq - Qwen 3.8 27B)...")
# Replaces qwen/qwen3.6-27b, which Groq shut down on 2026-09-14.
# Model retirements: https://console.groq.com/docs/deprecations
# reasoning_effort="none" — answers come straight from retrieved text, so
# thinking tokens would only use up the quota.
# max_tokens=700 — the free tier allows 1000 output tokens per minute and
# rejects requests that ask for more. plan_query() uses 150 of them.
_llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0.1,
    max_tokens=700,
    reasoning_effort="none",
)

print("Building BM25 index...")


# ════════════════════════════════════════════════════════════
# INTERNAL HELPERS
# ════════════════════════════════════════════════════════════

def _build_bm25() -> BM25Retriever:
    """
    Build BM25 keyword search index from all ChromaDB documents.

    BM25 finds documents containing exact keywords from the query.
    Complements vector search which finds semantic similarity.

    Why both:
    - Vector: "little master" → Sachin Tendulkar (understands meaning)
    - BM25: "Muralitharan 800 wickets" → exact keyword match
    """
    raw = _vectorstore.get()
    all_docs = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(raw["documents"], raw["metadatas"])
        if text and len(text.strip()) > 10
    ]
    retriever = BM25Retriever.from_documents(all_docs)
    retriever.k = 10
    return retriever


def _refresh_bm25() -> None:
    """
    Rebuild BM25 index after new documents are added to ChromaDB.
    Vector search updates automatically — BM25 requires manual rebuild.
    Called only when ensure_knowledge() adds new articles.
    """
    global _bm25_retriever
    print("Refreshing BM25 index with new documents...")
    _bm25_retriever = _build_bm25()
    print("BM25 index updated.")


# Build initial BM25 index at startup
_bm25_retriever = _build_bm25()

print("All components ready. Server is accepting requests.")


# ════════════════════════════════════════════════════════════
# PUBLIC API — Functions used by main.py
# ════════════════════════════════════════════════════════════

def get_llm() -> ChatGroq:
    """Return the cached Groq LLM instance."""
    return _llm


def get_vectorstore() -> Chroma:
    """Return the cached ChromaDB vector store."""
    return _vectorstore


def format_docs(docs: list) -> str:
    """
    Deduplicate and format retrieved chunks into a single context string.

    Deduplication matters because hybrid search (vector + BM25) often
    returns the same chunk from both retrievers.
    """
    seen = set()
    unique = []
    for doc in docs:
        content = doc.page_content.strip()
        if content not in seen and content:
            seen.add(content)
            unique.append(content)
    return "\n\n---\n\n".join(unique)


def hybrid_retrieve(search_query: str, top_k: int = 8) -> list:
    """
    Retrieve relevant chunks using vector search + BM25.

    Vector search: semantic similarity (finds meaning)
    BM25: keyword matching (finds exact terms)

    The two lists are merged by rank (reciprocal rank fusion): a chunk scores
    higher the nearer it is to the top of either list. Listing all vector
    results first would push the best keyword matches past the cut-off.
    """
    vector_docs = _vectorstore.similarity_search(search_query, k=10)
    bm25_docs = _bm25_retriever.invoke(search_query)

    scores = {}
    by_content = {}
    for docs in (vector_docs, bm25_docs):
        for rank, doc in enumerate(docs):
            content = doc.page_content.strip()
            scores[content] = scores.get(content, 0) + 1 / (60 + rank)
            by_content[content] = doc

    best = sorted(scores, key=scores.get, reverse=True)[:top_k]
    print(f"Retrieved {len(best)} of {len(scores)} unique chunks")
    return [by_content[content] for content in best]


def ensure_knowledge(topics: list) -> None:
    """
    Fetch Wikipedia articles for any topics not in the knowledge base yet.

    - First time a topic comes up → fetched and stored permanently
    - Already in DB → skipped instantly
    - BM25 rebuilt only when new docs are actually added
    """
    if not topics:
        print("No new topics to fetch")
        return

    result = add_topics_to_db(topics, _vectorstore)

    if result["added"]:
        print(f"Newly added to DB: {result['added']}")
        _refresh_bm25()

    if result["skipped"]:
        print(f"Already in DB: {result['skipped']}")

    if result["failed"]:
        print(f"Failed to fetch (will retry next time): {result['failed']}")
