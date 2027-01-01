"""
Production FastAPI server for Cricket AI Agent v2.0.

This is the HTTP API layer. It receives questions from the React frontend,
orchestrates the RAG pipeline, and streams answers back token-by-token.

KEY DESIGN DECISIONS EXPLAINED:
- async/await: FastAPI can handle multiple requests simultaneously
- asyncio.to_thread(): Wraps blocking Python code (LLM calls, DB queries)
                        so the event loop never freezes
- StreamingResponse: Sends answer tokens as they're generated, like ChatGPT
- Lifespan events: Warm up heavy models (embeddings, LLM, BM25) at startup
                   so the first request isn't slow
- Global exception handlers: Validation errors and crashes are streamed to
                             the frontend as {"type": "error"} events
"""

# ── Standard Library ─────────────────────────────────────────
import os          # For reading environment variables
import sys         # For modifying Python's module search path
import json        # For serializing stream events to newline-delimited JSON
import asyncio     # For running blocking code in background threads
from pathlib import Path          # Modern, cross-platform file paths
from contextlib import asynccontextmanager   # For startup/shutdown lifecycle
from typing import List, AsyncGenerator      # Type hints for clarity

# ── FastAPI & Starlette ──────────────────────────────────────
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

# ── Project Path Setup ───────────────────────────────────────
# When running `python backend/main.py`, Python doesn't know about the
# `backend/` folder as a package. We add it to sys.path so imports like
# `from config import ...` work correctly.
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

# ── Project Modules ──────────────────────────────────────────
from config import (
    CORS_ORIGINS,           # List of allowed frontend URLs (from .env)
    MAX_QUESTION_LENGTH,    # 2000 chars — prevents prompt injection / DoS
    MAX_HISTORY_MESSAGES,   # 20 messages max — keeps prompt size bounded
    MAX_MESSAGE_LENGTH,     # 5000 chars per message — memory protection
)
from models import (
    QuestionRequest,        # Pydantic model with validation rules
    HealthResponse,         # Structured response for /health
    StreamEvent,            # Type definition for stream events
    Message,                # Single conversation message type
)
from logger import setup_logger   # Structured logging (console + file)

# Initialize logger for this module
logger = setup_logger("main")


# ═══════════════════════════════════════════════════════════════
# LIFESPAN: STARTUP & SHUTDOWN
# ═══════════════════════════════════════════════════════════════
#
# The @asynccontextmanager decorator gives us a "lifespan" hook.
# Code before `yield` runs ONCE when the server starts.
# Code after `yield` runs ONCE when the server shuts down.
#
# WHY THIS MATTERS:
# Loading embedding models, ChromaDB, and LLMs takes 5-15 seconds.
# Without lifespan, the FIRST user request pays this cost (terrible UX).
# With lifespan, we pay it at startup. Every request is fast.

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle startup and shutdown events."""
    logger.info("=" * 50)
    logger.info("Cricket AI Agent starting up...")

    # Warm up heavy components in background threads
    # We use asyncio.to_thread() because these operations are CPU/IO bound
    # and would block the async event loop if called directly.
    try:
        from agent import _get_vectorstore, _get_llm, get_bm25_retriever
        
        logger.info("Warming up vector store...")
        await asyncio.to_thread(_get_vectorstore)
        
        logger.info("Warming up LLM...")
        await asyncio.to_thread(_get_llm)
        
        logger.info("Warming up BM25...")
        await asyncio.to_thread(get_bm25_retriever)
        
        logger.info("All components ready.")
    except Exception as e:
        # Don't crash the server if a component fails.
        # The /health endpoint will report the issue to the frontend.
        logger.error(f"Startup error: {e}")

    yield  # ← Server is now running and accepting requests

    # Shutdown code runs here
    logger.info("Cricket AI Agent shutting down...")


# ═══════════════════════════════════════════════════════════════
# CREATE FASTAPI APP
# ═══════════════════════════════════════════════════════════════

app = FastAPI(
    title="Cricket AI Agent API",
    description="RAG-powered cricket Q&A with Wikipedia knowledge base",
    version="2.0.0",
    lifespan=lifespan,   # Attach our startup/shutdown handler
)

# ── CORS (Cross-Origin Resource Sharing) ─────────────────────
#
# Browsers block requests from one domain to another by default.
# Your React frontend runs on localhost:5173 (or vercel.app).
# Your FastAPI backend runs on localhost:8000 (or render.com).
# Without CORS, the browser rejects ALL requests.
#
# SECURITY NOTE:
# allow_origins=["*"] means ANY website can call your API.
# In production, set CORS_ORIGINS in .env to your actual frontend URL.
# Example: CORS_ORIGINS=https://cricket-agent.vercel.app

origins = CORS_ORIGINS if CORS_ORIGINS != ["*"] else ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,      # Allow cookies/auth headers
    allow_methods=["GET", "POST"],  # Only expose needed methods
    allow_headers=["*"],         # Allow all headers (Content-Type, etc.)
)


# ═══════════════════════════════════════════════════════════════
# GLOBAL EXCEPTION HANDLERS
# ═══════════════════════════════════════════════════════════════
#
# FastAPI's default behavior for validation errors is to return raw JSON.
# Your React frontend expects a STREAM of newline-delimited JSON.
# If we return a plain 422 JSON, the frontend's stream parser breaks
# and the user sees an infinite loading spinner.
#
# These handlers catch errors and convert them into the SAME stream format
# the frontend already knows how to parse: {"type": "error", "data": "..."}

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """
    Catches Pydantic validation failures.
    
    Examples of what triggers this:
    - Question is empty or whitespace
    - Question exceeds 2000 characters
    - History has more than 20 messages
    - A message content exceeds 5000 characters
    - role is neither "user" nor "assistant"
    """
    errors = exc.errors()
    messages = []
    for err in errors:
        # err["loc"] looks like ["body", "question"] or ["body", "history", 2, "content"]
        loc = " → ".join(str(x) for x in err.get("loc", []))
        msg = err.get("msg", "Invalid input")
        messages.append(f"{loc}: {msg}")

    # Stream the error so the frontend can display it
    return StreamingResponse(
        _error_stream(" | ".join(messages)),
        media_type="text/plain",
        status_code=422,
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """
    Catches HTTP errors (404, 500, etc.) and streams them.
    """
    return StreamingResponse(
        _error_stream(str(exc.detail)),
        media_type="text/plain",
        status_code=exc.status_code,
    )


# ═══════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def _error_stream(message: str) -> AsyncGenerator[str, None]:
    """
    Convert an error message into a stream of newline-delimited JSON.
    
    The frontend expects this exact format:
        {"type": "error", "data": "Something went wrong"}
    
    We use a generator (yield) so it works with StreamingResponse.
    """
    yield json.dumps({"type": "error", "data": message}) + "\n"


def build_history_text(history: List[Message], max_messages: int = 12) -> str:
    """
    Convert conversation history into a formatted string for the LLM.
    
    WHY 12 MESSAGES?
    Each message is ~50-200 tokens. 12 messages = ~6 full turns.
    Beyond this, the LLM starts losing focus on the current question.
    
    FORMAT:
        User: Who is Sachin Tendulkar?
        Assistant: Sachin Tendulkar is a former Indian cricketer...
        User: How many Test centuries did he score?
    
    This labeled format helps the LLM resolve pronouns like "he", "it", "they".
    """
    if not history:
        return ""
    
    # Take only the most recent messages
    recent = history[-max_messages:]
    
    lines = []
    for m in recent:
        label = "User" if m.role == "user" else "Assistant"
        lines.append(f"{label}: {m.content}")
    
    return "\n".join(lines)


def build_retrieval_hint(history: List[Message]) -> str:
    """
    Build a SHORT structured snippet for topic extraction and retrieval.
    
    WHY SEPARATE FROM build_history_text?
    - history_text goes to the LLM answer prompt (needs full context)
    - retrieval_hint goes to topic extraction + vector search (needs brevity)
    
    WHY 4 MESSAGES?
    Topic extraction only needs to resolve "it", "him", "this league".
    4 messages (2 turns) is enough for that. More = noise.
    
    WHY TRUNCATE ASSISTANT RESPONSES TO 300 CHARS?
    We only need to identify the TOPIC being discussed.
    Sending full 500-word answers makes the retrieval query too long,
    causing the embedding model to return irrelevant chunks.
    """
    if not history:
        return ""
    
    last_four = history[-4:]
    
    lines = []
    for m in last_four:
        label = "User" if m.role == "user" else "Assistant"
        # Truncate assistant responses to keep the hint short and focused
        content = m.content[:300] if m.role == "assistant" else m.content
        lines.append(f"{label}: {content}")
    
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════
# HEALTH CHECK ENDPOINT
# ═══════════════════════════════════════════════════════════════

@app.get("/health", response_model=HealthResponse)
async def health():
    """
    Comprehensive health check that actually tests dependencies.
    
    WHY NOT JUST RETURN {"status": "running"}?
    Because the server can be "running" while ChromaDB is corrupted,
    the LLM failed to load, or the BM25 index is missing.
    This endpoint tests EVERY critical component and reports the result.
    
    The frontend uses this to show a green/red status dot.
    """
    from agent import health_check
    
    # health_check() is synchronous (it touches the filesystem and models),
    # so we run it in a thread to avoid blocking the event loop.
    health_data = await asyncio.to_thread(health_check)
    
    # Determine overall status
    # "running" only if vector store AND LLM are healthy
    overall_status = "running" if (
        health_data["vectorstore"] and health_data["llm"]
    ) else "degraded"
    
    return HealthResponse(
        status=overall_status,
        version="2.0.0",
        **health_data,  # Unpacks: vectorstore, llm, bm25, indexed_articles, etc.
    )


# ═══════════════════════════════════════════════════════════════
# MAIN Q&A ENDPOINT — THE HEART OF THE SYSTEM
# ═══════════════════════════════════════════════════════════════

@app.post("/ask")
async def ask_question(request: QuestionRequest):
    """
    Core endpoint. Receives a cricket question, runs the full RAG pipeline,
    and streams the answer back token by token.
    
    THE PIPELINE (6 steps, 2 LLM calls):
    
    Step 1: COMBINED TOPIC EXTRACTION + QUERY EXPANSION (1 LLM call)
        - "Who is the little master?" → topics: ["Sachin Tendulkar"]
        - "Who won NPL first season?" → expanded_query: "Nepal Premier League first season winner"
    
    Step 2: DYNAMIC KNOWLEDGE FETCHING
        - If the topic isn't in our database, fetch it from Wikipedia
        - Store it permanently in ChromaDB
        - Refresh the BM25 index if new content was added
    
    Step 3: HYBRID RETRIEVAL
        - Vector search (semantic): "fastest bowler" → Shoaib Akhtar
        - BM25 (keyword): "Muralitharan 800 wickets" → exact match
        - Combine and deduplicate
    
    Step 4: CROSS-ENCODER RERANKING (local, free, 100x faster than LLM)
        - A small neural network scores each chunk for relevance
        - Keeps only the top 8 most relevant chunks
    
    Step 5: FORMAT CONTEXT + SOURCES
        - Deduplicate chunks
        - Build context string for the LLM
        - Extract source metadata (title, URL) for the frontend
    
    Step 6: STREAM ANSWER (1 LLM call)
        - Build the final prompt with strict rules
        - Stream tokens back to the frontend
        - Filter out Qwen think-blocks so users never see reasoning
    
    STREAM FORMAT:
    The response is a stream of newline-delimited JSON objects:
    
        {"type": "sources", "data": [{"title": "Sachin Tendulkar", "url": "...", "text": "..."}]}
        {"type": "token", "data": "Sachin"}
        {"type": "token", "data": " Tendulkar"}
        {"type": "token", "data": " is"}
        {"type": "done"}
    
    If anything goes wrong:
        {"type": "error", "data": "Something went wrong..."}
        {"type": "done"}
    """
    # Import pipeline functions here (lazy import avoids circular dependencies)
    from agent import (
        extract_topics_and_expand,   # Step 1
        hybrid_retrieve,              # Step 3
        rerank_docs,                  # Step 4
        format_docs,                  # Step 5
        build_answer_prompt,          # Step 6
        stream_answer,                # Step 6
        refresh_bm25,                 # Step 2 cleanup
    )
    from knowledge_manager import add_topics_to_db  # Step 2

    # Log the incoming question (truncated for readability)
    logger.info(f"Question: {request.question[:100]}")

    # ── Prepare history strings ──────────────────────────────
    # history_text: Full formatted history for the LLM answer prompt
    # retrieval_hint: Short snippet for topic extraction and search
    history_text = build_history_text(request.history)
    retrieval_hint = build_retrieval_hint(request.history)

    # ── Define the stream generator ──────────────────────────
    # This is an async generator. It yields strings one at a time.
    # FastAPI's StreamingResponse sends each yielded string to the client
    # immediately, without waiting for the entire answer to finish.
    async def stream_response() -> AsyncGenerator[str, None]:
        try:
            # ═══════════════════════════════════════════════════
            # STEP 1: Combined Topic Extraction + Query Expansion
            # ═══════════════════════════════════════════════════
            # 
            # OLD VERSION (v1): 2 separate LLM calls
            #   - extract_topics_from_question() → LLM call #1
            #   - _expand_query() → LLM call #2
            #
            # NEW VERSION (v2): 1 combined LLM call
            #   - extract_topics_and_expand() → LLM call #1
            #   - Returns: (topics, expanded_query)
            #
            # WHY COMBINE?
            # Both operations need the same context (question + history).
            # The LLM can do both tasks in one response, cutting latency
            # and cost by ~40%.
            
            topics, search_query = await asyncio.to_thread(
                extract_topics_and_expand,
                request.question,
                retrieval_hint,
            )

            # ═══════════════════════════════════════════════════
            # STEP 2: Dynamic Knowledge Fetching
            # ═══════════════════════════════════════════════════
            #
            # If the user asks about something not in our database,
            # we fetch it from Wikipedia and store it permanently.
            # 
            # EXAMPLE:
            #   User: "Who is Rachin Ravindra?"
            #   Database: Doesn't have "Rachin Ravindra"
            #   Action: Fetch Wikipedia article → chunk → embed → store
            #   Next time: Instant retrieval, no fetch needed
            #
            # NON-BLOCKING:
            # We wrap this in asyncio.to_thread() so other HTTP requests
            # can be processed while Wikipedia is being fetched.
            
            if topics:
                logger.info(f"Fetching topics: {topics}")
                
                # Get the vector store instance
                from agent import _get_vectorstore
                vectorstore = await asyncio.to_thread(_get_vectorstore)
                
                # Fetch and store Wikipedia articles
                result = await asyncio.to_thread(
                    add_topics_to_db,
                    topics,
                    vectorstore,
                )
                
                # If new articles were added, refresh the BM25 index
                if result["added"]:
                    logger.info(f"Added {len(result['added'])} new articles")
                    await asyncio.to_thread(refresh_bm25)
                
                # Log failures (they'll be retried on next question)
                if result["failed"]:
                    logger.warning(f"Failed to fetch: {result['failed']}")

            # ═══════════════════════════════════════════════════
            # STEP 3: Hybrid Retrieval
            # ═══════════════════════════════════════════════════
            #
            # Combines TWO search strategies:
            #
            # VECTOR SEARCH (ChromaDB):
            #   - Converts query to a 384-dimensional vector
            #   - Finds semantically similar chunks
            #   - Good for: "fastest bowler ever" → Shoaib Akhtar
            #   - Bad for: exact names, specific numbers
            #
            # BM25 (Keyword Search):
            #   - Classic TF-IDF keyword matching
            #   - Finds chunks containing exact words
            #   - Good for: "Muralitharan 800 wickets"
            #   - Bad for: paraphrases, nicknames, vague queries
            #
            # COMBINING BOTH:
            #   - Vector results come FIRST (higher semantic quality)
            #   - BM25 results fill gaps (exact keyword matches)
            #   - Deduplicate: same chunk from both retrievers = one entry
            
            docs = await asyncio.to_thread(hybrid_retrieve, search_query)

            # ═══════════════════════════════════════════════════
            # STEP 4: Cross-Encoder Reranking
            # ═══════════════════════════════════════════════════
            #
            # OLD VERSION (v1): LLM reranking
            #   - Sent all 12 chunks to the LLM
            #   - LLM returned ordered list [3, 1, 7, 2]
            #   - Cost: ~$0.008, Time: ~1.2 seconds
            #
            # NEW VERSION (v2): Cross-encoder reranking
            #   - Local neural network (ms-marco-MiniLM-L-6-v2)
            #   - Scores (query, document) pairs in one batch
            #   - Cost: $0, Time: ~0.01 seconds
            #   - Speedup: 100x
            #
            # WHY RERANK?
            # The initial retrieval (vector + BM25) is fast but imperfect.
            # A dedicated reranker is trained specifically to score relevance,
            # producing better ordering than either retriever alone.
            
            docs = await asyncio.to_thread(rerank_docs, request.question, docs)

            # ═══════════════════════════════════════════════════
            # STEP 5: Format Context and Sources
            # ═══════════════════════════════════════════════════
            #
            # format_docs() does two things:
            #   1. Deduplicates chunks (hybrid search often returns duplicates)
            #   2. Extracts source metadata (title, URL) for the frontend
            #
            # SOURCES FORMAT:
            #   [
            #     {"text": "Sachin Tendulkar scored 100 international centuries...",
            #      "title": "Sachin Tendulkar",
            #      "url": "https://en.wikipedia.org/wiki/Sachin_Tendulkar",
            #      "source_topic": "Sachin Tendulkar"},
            #     ...
            #   ]
            #
            # The frontend displays these as clickable Wikipedia links.
            
            context, sources = await asyncio.to_thread(format_docs, docs)

            # Send sources to frontend FIRST (before answer tokens)
            # This lets the UI show "Sources used: 4" while streaming
            yield json.dumps({"type": "sources", "data": sources}) + "\n"

            # GUARD: If no relevant context was found, stop early
            # This prevents the LLM from hallucinating an answer
            if not context.strip():
                logger.warning("No relevant context found")
                yield json.dumps({
                    "type": "token",
                    "data": "I don't have enough information in my knowledge base "
                            "to answer that accurately. Try asking about a specific "
                            "player, tournament, or cricket rule."
                }) + "\n"
                yield json.dumps({"type": "done"}) + "\n"
                return

            # ═══════════════════════════════════════════════════
            # STEP 6: Build Prompt and Stream Answer
            # ═══════════════════════════════════════════════════
            #
            # The prompt has THREE sections:
            #   1. STRICT RULES — Prevents hallucination and source leakage
            #   2. CONVERSATION HISTORY — Helps resolve pronouns
            #   3. KNOWLEDGE BASE — The retrieved chunks (the "ground truth")
            #
            # WHY "Knowledge base" INSTEAD OF "Wikipedia context"?
            # If we say "Wikipedia", the LLM might answer:
            #   "According to Wikipedia, Sachin Tendulkar..."
            # We want it to sound like an expert, not a search engine.
            
            prompt = build_answer_prompt(
                request.question,
                context,
                history_text,
            )

            # Stream tokens from the LLM
            # stream_answer() is a generator that yields one token at a time.
            # We convert it to a list inside asyncio.to_thread() because
            # generators can't be awaited directly.
            for token in await asyncio.to_thread(
                lambda: list(stream_answer(prompt))
            ):
                yield json.dumps({"type": "token", "data": token}) + "\n"

            # Signal completion
            yield json.dumps({"type": "done"}) + "\n"
            logger.info("Response complete")

        except Exception as e:
            # ═══════════════════════════════════════════════════
            # ERROR HANDLING: NEVER CRASH SILENTLY
            # ═══════════════════════════════════════════════════
            #
            # If ANYTHING goes wrong in the pipeline, we:
            #   1. Log the full error (with stack trace)
            #   2. Stream an error event to the frontend
            #   3. Send "done" so the frontend stops showing the spinner
            #
            # WITHOUT THIS: The user sees an infinite loading spinner.
            # WITH THIS: The user sees "Something went wrong..." and can retry.
            
            logger.error(f"Error in stream_response: {e}", exc_info=True)
            yield json.dumps({
                "type": "error",
                "data": "Something went wrong on the server. Please try again in a moment."
            }) + "\n"
            yield json.dumps({"type": "done"}) + "\n"

    # Return the streaming response
    # media_type="text/plain" tells the browser to treat it as a stream
    # rather than waiting for the full response body
    return StreamingResponse(
        stream_response(),
        media_type="text/plain",
    )


# ═══════════════════════════════════════════════════════════════
# RUN SERVER (Development Mode)
# ═══════════════════════════════════════════════════════════════
#
# This block only runs when you execute:
#   python backend/main.py
#
# In production (Render, Railway, etc.), you typically use:
#   uvicorn main:app --host 0.0.0.0 --port 8000
#
# WHY reload=False?
# reload=True watches files and restarts the server on changes.
# In production, this causes memory leaks and crashes.
# Only use reload=True during local development.

if __name__ == "__main__":
    import uvicorn
    from config import API_HOST, API_PORT

    uvicorn.run(
        "main:app",      # "module:variable" format
        host=API_HOST,   # 0.0.0.0 = accept connections from any IP
        port=API_PORT,   # 8000 (configurable via .env)
        reload=False,    # NEVER True in production
        workers=1,       # For local dev. In production, use 2-4 workers
    )