import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List
from agent import get_llm, hybrid_retrieve, ensure_knowledge, format_docs
from knowledge_manager import plan_query
import json

# ── Create FastAPI app ───────────────────────────────────────
app = FastAPI(
    title="Cricket AI Agent API",
    description="RAG-powered cricket Q&A with Wikipedia knowledge base",
    version="1.0.0"
)

# ── CORS Middleware ──────────────────────────────────────────
# Without this, browsers block requests from React (port 5173)
# to FastAPI (port 8000) — same-origin policy blocks cross-port requests.
# allow_origins=["*"] is fine for development.
# In production, replace * with your actual frontend URL.
# Example: allow_origins=["https://cricket-agent.vercel.app"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Data Models ──────────────────────────────────────────────
# Pydantic validates incoming JSON automatically.
# Wrong type = 422 error returned to client.
# These models also generate the schema visible at /docs.

class Message(BaseModel):
    """A single message in the conversation history."""
    role: str       # "user" or "assistant"
    content: str    # the actual message text

class QuestionRequest(BaseModel):
    """Request body for the /ask endpoint."""
    question: str                   # current question from user
    history: List[Message] = []     # full conversation so far


# ── Helper: Full History for LLM Prompt ─────────────────────
def build_history_text(history: List[Message], max_messages: int = 12) -> str:
    """
    Convert conversation history into a formatted string for the LLM answer prompt.

    Limited to last 12 messages (6 full turns) to keep the prompt
    from getting too long. Beyond that, context gets noisy and the
    LLM loses focus on the current question.

    Format:
        User: what is the Nepal Premier League?
        Assistant: The Nepal Premier League is a T20 league...
        User: who won the first season?
    """
    if not history:
        return ""
    recent = history[-max_messages:]
    lines = []
    for m in recent:
        label = "User" if m.role == "user" else "Assistant"
        lines.append(f"{label}: {m.content}")
    return "\n".join(lines)


# ── Helper: Short Context for Retrieval ─────────────────────
def build_retrieval_hint(history: List[Message]) -> str:
    """
    Build a short structured context hint for retrieval and topic extraction.

    Uses last 4 messages with proper User/Assistant labels so the LLM
    can resolve follow-up references correctly.

    Why 4 messages and not 2:
        Old version joined last 2 messages as a raw string with no labels.
        The LLM couldn't tell what was asked vs what was answered, so
        follow-ups like "who won the first season of it?" failed to resolve
        "it" back to "Nepal Premier League".

    Why truncate assistant responses to 300 chars:
        We only need enough to identify the topic being discussed.
        Sending the full assistant response makes the retrieval query
        too long and noisy, returning irrelevant chunks.

    Example — what the LLM sees as retrieval_hint:
        User: what is NPL?
        Assistant: The Nepal Premier League (NPL) is a T20 league...
        User: who won the first season of it?

    With this structure, "it" clearly resolves to "Nepal Premier League".
    """
    if not history:
        return ""
    last_four = history[-4:]
    lines = []
    for m in last_four:
        label = "User" if m.role == "user" else "Assistant"
        content = m.content[:300] if m.role == "assistant" else m.content
        lines.append(f"{label}: {content}")
    return "\n".join(lines)


# ── Helper: Answer Prompt ────────────────────────────────────
def build_prompt(question: str, context: str, history_text: str = "") -> str:
    """
    Build the answer prompt: rules + conversation + retrieved text + question.

    Rule 7 is what handles missing information. The LLM sees all of the
    retrieved text here, so it is the best judge of whether it can answer.
    """
    return f"""You are a cricket expert assistant.

STRICT RULES:
1. Answer ONLY using facts from your knowledge base below
2. NEVER mention "context", "Wikipedia", "sources" or "provided information"
3. NEVER explain where your information comes from or does not come from
4. NEVER say things like "based on the context" or "the context shows"
5. NEVER invent statistics, names, dates, or facts not in the knowledge base
6. Use conversation history to understand references like "this league", "him", "they", "it"
7. If asked about something not in the knowledge base, say:
   "I don't have information about that in my knowledge base."

Previous conversation:
{history_text}

Knowledge base:
{context}

Current Question: {question}

Answer:"""


# ── Health Check ─────────────────────────────────────────────
@app.get("/health")
def health():
    """
    Simple health check endpoint.
    Visit http://localhost:8000/health to verify the server is running.
    """
    return {"status": "running", "version": "1.0.0"}


# ── Main Q&A Endpoint ────────────────────────────────────────
@app.post("/ask")
def ask_question(request: QuestionRequest):
    """
    Core endpoint. Receives a cricket question + conversation history,
    runs the full RAG pipeline, and streams the answer token by token.

    Pipeline (2 LLM calls):
        1. Build history strings (full for LLM prompt, short for retrieval)
        2. Plan the search — standalone query + Wikipedia topics (LLM call 1)
        3. Fetch missing Wikipedia articles
        4. Hybrid retrieval — vector search + BM25 keyword search
        5. Stream the answer token by token (LLM call 2)

    Stream events (newline-delimited JSON):
        {"type": "sources", "data": [...]}   — retrieved chunks
        {"type": "token",   "data": "word"}  — each answer token
        {"type": "done"}                     — stream complete
    """
    llm = get_llm()

    def stream_response():
        try:
            print(f"\n{'='*50}")
            print(f"Question: {request.question}")
            print(f"History : {len(request.history)} messages")

            # ── Step 1: Build history strings ────────────────
            # Two different history formats for two different purposes:
            #
            # history_text — full formatted history for the LLM answer prompt.
            # Lets the LLM resolve references like "this league", "him", "they".
            #
            # retrieval_hint — short structured snippet for retrieval.
            # Used by plan_query() to resolve
            # follow-up questions like "who won the first season of it?"
            # back to the correct topic (e.g. Nepal Premier League).
            history_text = build_history_text(request.history)
            retrieval_hint = build_retrieval_hint(request.history)

            # ── Step 2: Plan the search ───────────────────────
            # "who won it?" → "Nepal Premier League winner"
            search_query, topics = plan_query(request.question, llm, retrieval_hint)

            # ── Step 3: Dynamic knowledge fetching ───────────
            # Fetches and permanently stores articles we don't have yet.
            # If this fails we still answer from existing knowledge.
            try:
                ensure_knowledge(topics)
            except Exception as e:
                print(f"Knowledge fetch failed, using existing DB: {e}")

            # ── Step 4: Hybrid retrieval ──────────────────────
            docs = hybrid_retrieve(search_query)
            context = format_docs(docs)

            # Send sources to frontend so user can inspect retrieved chunks.
            sources = [
                {
                    "title": doc.metadata.get("title"),
                    "url": doc.metadata.get("url"),
                    "text": doc.page_content,
                }
                for doc in docs
            ]
            yield json.dumps({"type": "sources", "data": sources}) + "\n"

            # ── Step 5: Stream answer ─────────────────────────
            for chunk in llm.stream(build_prompt(request.question, context, history_text)):
                if chunk.content:
                    yield json.dumps({"type": "token", "data": chunk.content}) + "\n"

            # Signal to frontend that streaming is complete.
            yield json.dumps({"type": "done"}) + "\n"
            print("Response complete")

        except Exception as e:
            # Never crash silently — always send an error to the frontend
            # so the user sees something instead of a frozen spinner.
            print(f"Error in stream_response: {e}")
            message = "Something went wrong on the server. Please try again."
            if getattr(e, "status_code", None) == 429:
                message = "The AI service's usage limit has been reached. Please wait a while and try again."
            yield json.dumps({
                "type": "token",
                "data": message
            }) + "\n"
            yield json.dumps({"type": "done"}) + "\n"

    # StreamingResponse sends generator output incrementally.
    # React reads this with response.body.getReader().
    # media_type="text/plain" tells the browser to treat it as a stream.
    return StreamingResponse(stream_response(), media_type="text/plain")


# ── Long Conversation Summarization ─────────────────────────
def summarize_old_history(history: List[Message], llm) -> str:
    """
    For very long conversations, summarize older messages instead of
    dropping them. Keeps full context without blowing up the prompt size.

    Strategy:
    - Short history (≤12 messages): use directly, no summary needed
    - Long history (>12 messages): summarize old + keep last 6 verbatim

    NOT YET WIRED INTO THE MAIN FLOW.
    To enable: in stream_response(), replace:
        history_text = build_history_text(request.history)
    with:
        history_text = summarize_old_history(request.history, llm)

    Example output this produces:
        [Earlier in conversation: User asked about Nepal Premier League.
        Agent explained it's a T20 franchise league with 8 teams.]

        User: who won the first season?
        Assistant: Janakpur Bolts won the first season.
        User: what about the second season?
    """
    if len(history) <= 12:
        return build_history_text(history)

    # Split into old (to summarize) and recent (to keep verbatim)
    old_messages = history[:-6]
    recent_messages = history[-6:]

    old_text = "\n".join([
        f"{'User' if m.role == 'user' else 'Assistant'}: {m.content}"
        for m in old_messages
    ])

    summary_prompt = f"""Summarize this cricket conversation in 2-3 sentences.
Focus on the cricket topics discussed and key facts mentioned.
Be specific — include names, tournaments, and statistics if mentioned.

{old_text}

Summary:"""

    try:
        raw = llm.invoke(summary_prompt)
        summary = raw.content if hasattr(raw, "content") else str(raw)
        # Strip any <think> blocks from Qwen reasoning model
        if "</think>" in summary:
            summary = summary.split("</think>", 1)[-1]
        summary = summary.strip()
    except Exception:
        summary = ""

    recent_text = build_history_text(recent_messages)

    if summary:
        return f"[Earlier in conversation: {summary}]\n\n{recent_text}"
    return recent_text