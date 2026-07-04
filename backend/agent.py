import sys
import os
import json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from dotenv import load_dotenv
load_dotenv(os.path.join(BASE_DIR, ".env"))

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever

from knowledge_manager import extract_topics_from_question, add_topics_to_db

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

print("Loading LLM (Groq - Qwen 3.6 27B)...")
# qwen/qwen3.6-27b — replacement for llama-3.3-70b-versatile (deprecated Aug 2026).
# max_tokens=4096 — Qwen's <think> blocks are large, 1024 cut them off mid-thought
# causing JSON parse failures in rerank_docs and validate_context.
_llm = ChatGroq(
    model="qwen/qwen3.6-27b",
    temperature=0.1,
    max_tokens=4096,
)

print("Building BM25 index...")


# ════════════════════════════════════════════════════════════
# INTERNAL HELPERS
# ════════════════════════════════════════════════════════════

def _strip_think(response: str) -> str:
    """
    Strip Qwen 3.6 reasoning blocks from LLM responses.

    Qwen wraps internal reasoning in <think>...</think> before answering.
    Must be removed before JSON parsing — the think block contains
    natural language that breaks json.loads().

    Called in rerank_docs, validate_context, and _expand_query.
    The streaming filter in main.py handles the answer stream separately.
    """
    if "</think>" in response:
        return response.split("</think>", 1)[-1].strip()
    return response.strip()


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
        Document(page_content=text)
        for text in raw["documents"]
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


def _expand_query(question: str, history_text: str = "") -> str:
    """
    Expand abbreviations and resolve vague references in the search query.

    Problem this solves:
    The embedding model (all-MiniLM-L6-v2) doesn't know that "NPL" means
    "Nepal Premier League". It sees "NPL" and returns IPL chunks because
    "premier league" and "first season" match more strongly than the acronym.

    Solution: Ask the LLM to expand the query before retrieval.
    "who won NPL first season" → "Nepal Premier League first season winner"

    Also resolves follow-up pronouns:
    "who won it?" (after NPL discussion) → "Nepal Premier League winner"

    Falls back to original question if LLM call fails — always safe.
    """
    history_section = f"Recent conversation:\n{history_text}\n" if history_text else ""

    prompt = f"""Convert this cricket question into a better search query for a vector database.
Expand abbreviations and resolve pronouns using conversation history.

Common expansions:
- NPL → Nepal Premier League
- IPL → Indian Premier League
- PSL → Pakistan Super League
- BBL → Big Bash League
- CPL → Caribbean Premier League
- T20 WC → ICC T20 World Cup
- WTC → World Test Championship

Rules:
- Keep it under 15 words
- Add relevant keywords (winner, champion, record, etc.)
- Resolve "it", "they", "him", "this league" using conversation history
- Return ONLY the expanded query, nothing else, no punctuation at end

{history_section}Question: {question}
Expanded query:"""

    try:
        raw = _llm.invoke(prompt)
        response = _strip_think(raw.content if hasattr(raw, "content") else str(raw))
        # Take first line only — ignore any extra output
        expanded = response.strip().split("\n")[0].strip()
        if expanded and len(expanded) < 200:
            print(f"Expanded query: {expanded}")
            return expanded
    except Exception as e:
        print(f"Query expansion failed, using original: {e}")

    return question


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


def rerank_docs(question: str, docs: list) -> list:
    """
    Use LLM to rerank retrieved chunks by relevance.

    Two-stage retrieval:
    Stage 1 — fast retrieval (embedding model, imperfect)
    Stage 2 — accurate reranking (LLM reads chunks, picks best 8)

    Fixes cases where embedding model retrieves wrong chunks —
    e.g. Terry Alderman chunks when asking about most Test wickets.
    """
    if not docs:
        return docs

    chunks_text = ""
    for i, doc in enumerate(docs):
        chunks_text += f"\nChunk {i+1}:\n{doc.page_content[:300]}\n"

    rerank_prompt = f"""You are evaluating which text chunks are most relevant to answer a cricket question.

Question: {question}

Chunks:
{chunks_text}

Return ONLY a JSON array of chunk numbers ordered by relevance (most relevant first).
Only include chunks that actually help answer the question.
Exclude chunks about unrelated topics.
Example format: [3, 1, 7, 2]

JSON array:"""

    try:
        raw = _llm.invoke(rerank_prompt)
        response = _strip_think(raw.content if hasattr(raw, "content") else str(raw))

        start = response.find("[")
        end = response.rfind("]") + 1

        if start != -1 and end > start:
            indices = json.loads(response[start:end])

            reranked = []
            seen_indices = set()
            for idx in indices:
                if isinstance(idx, int) and 1 <= idx <= len(docs):
                    if idx not in seen_indices:
                        reranked.append(docs[idx - 1])
                        seen_indices.add(idx)

            # Safety net — append anything LLM didn't rank
            for i, doc in enumerate(docs):
                if (i + 1) not in seen_indices:
                    reranked.append(doc)

            print(f"Reranked: {len(reranked)} chunks returned")
            return reranked[:8]

    except Exception as e:
        print(f"Reranking failed, using original order: {e}")

    return docs


def hybrid_retrieve(question: str, history_text: str = "") -> list:
    """
    Retrieve relevant chunks using vector search + BM25.

    Uses _expand_query to resolve abbreviations and pronouns before
    searching — fixes cases like "NPL" returning IPL chunks because
    the embedding model doesn't know the acronym.

    Vector search: semantic similarity (finds meaning)
    BM25: keyword matching (finds exact terms)
    Combined: best of both approaches.
    """
    # Expand query — resolves abbreviations and follow-up references
    # before the embedding model converts it to a vector.
    # "who won NPL?" → "Nepal Premier League season winner"
    search_query = _expand_query(question, history_text)

    print(f"Retrieval query: {search_query[:100]}")

    # Vector search
    vector_retriever = _vectorstore.as_retriever(
        search_kwargs={"k": 10}
    )
    vector_docs = vector_retriever.invoke(search_query)

    # BM25 keyword search
    bm25_docs = _bm25_retriever.invoke(search_query)

    # Combine and deduplicate — vector results first (higher quality)
    seen = set()
    combined = []
    for doc in vector_docs + bm25_docs:
        content = doc.page_content.strip()
        if content not in seen:
            seen.add(content)
            combined.append(doc)

    print(f"Retrieved {len(combined)} unique chunks before reranking")
    return combined[:12]


def ensure_knowledge(question: str, history_text: str = "") -> None:
    """
    Dynamically fetch Wikipedia knowledge for topics in the question.

    Self-maintaining knowledge base:
    - First time asking about a topic → fetches Wikipedia → stores permanently
    - Subsequent asks → already in DB → skips instantly
    - BM25 rebuilt only when new docs actually added

    Fault-tolerant — if Wikipedia is slow or down, answers from existing DB.
    """
    global _bm25_retriever

    topics = extract_topics_from_question(question, _llm, history_text)

    if not topics:
        print("No new topics to fetch")
        return

    print(f"Topics to fetch: {topics}")
    result = add_topics_to_db(topics, _vectorstore)

    if result["added"]:
        print(f"Newly added to DB: {result['added']}")
        _refresh_bm25()

    if result["skipped"]:
        print(f"Already in DB: {result['skipped']}")

    if result["failed"]:
        print(f"Failed to fetch (will retry next time): {result['failed']}")


def validate_context(question: str, context: str) -> dict:
    """
    Check if retrieved context is sufficient to answer the question.

    Hallucination prevention — catches weak context before the LLM
    tries to answer from irrelevant chunks.

    HIGH / MEDIUM → proceed to answer
    LOW → return honest "I don't know"
    """
    validation_prompt = f"""You are a fact-checking assistant.
Determine if the provided context contains enough information 
to answer the question accurately.

Question: {question}

Context (first 800 chars):
{context[:800]}

Evaluate strictly:
- HIGH: Context directly answers the question with specific facts
- MEDIUM: Context has related information but not a complete answer  
- LOW: Context is unrelated or too vague to answer the question

Respond in this exact JSON format only, nothing else:
{{"confidence": "HIGH", "reason": "one sentence explanation"}}

JSON:"""

    try:
        raw = _llm.invoke(validation_prompt)
        response = _strip_think(raw.content if hasattr(raw, "content") else str(raw))

        start = response.find("{")
        end = response.rfind("}") + 1

        if start != -1 and end > start:
            result = json.loads(response[start:end])
            confidence = result.get("confidence", "LOW").upper()
            reason = result.get("reason", "no reason given")

            print(f"Validation: {confidence} — {reason}")

            return {
                "is_sufficient": confidence in ["HIGH", "MEDIUM"],
                "confidence": confidence,
                "reason": reason
            }

    except Exception as e:
        print(f"Validation error (defaulting to proceed): {e}")

    return {
        "is_sufficient": True,
        "confidence": "UNKNOWN",
        "reason": "validation error — defaulting to proceed"
    }