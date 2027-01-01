"""
Checks the /ask flow with a fake LLM and search — no API key or database needed.

Run: python -m unittest discover tests
"""
import json
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from knowledge_manager import plan_query

PLAN = '{"query": "Nepal Premier League first season winner", "topics": ["Nepal Premier League"]}'


class FakeLLM:
    def __init__(self, plan=PLAN, answer=()):
        self.plan, self.answer, self.calls = plan, answer, 0

    def invoke(self, prompt, **kwargs):
        self.calls += 1
        return types.SimpleNamespace(content=self.plan)

    def stream(self, prompt):
        self.calls += 1
        for token in self.answer:
            if isinstance(token, Exception):
                raise token
            yield types.SimpleNamespace(content=token)


# agent.py loads models and the database on import, so replace it before main.
agent = types.ModuleType("agent")
agent.get_llm = lambda: agent.llm
agent.ensure_knowledge = lambda topics: agent.seen.append(topics)
agent.format_docs = lambda docs: "\n".join(d.page_content for d in docs)


def fake_retrieve(query):
    agent.seen.append(query)
    return [Document(page_content="text", metadata={"title": "T", "url": "U"})]


agent.hybrid_retrieve = fake_retrieve
_real_agent = sys.modules.get("agent")
sys.modules["agent"] = agent
import main
if _real_agent:
    sys.modules["agent"] = _real_agent
else:
    del sys.modules["agent"]


class AskTest(unittest.TestCase):
    def ask(self, **llm):
        agent.llm, agent.seen = FakeLLM(**llm), []
        reply = TestClient(main.app).post("/ask", json={"question": "who won the first season of it?"})
        events = [json.loads(line) for line in reply.text.splitlines()]
        self.assertEqual(events[-1]["type"], "done")
        return events, "".join(e["data"] for e in events if e["type"] == "token")

    def test_short_answer_is_shown(self):
        _, text = self.ask(answer=["Muttiah ", "Muralitharan, 800."])
        self.assertEqual(text, "Muttiah Muralitharan, 800.")

    def test_two_llm_calls_per_question(self):
        self.ask(answer=["ok"])
        self.assertEqual(agent.llm.calls, 2)

    def test_search_uses_resolved_question(self):
        self.ask(answer=["ok"])
        self.assertEqual(agent.seen, [["Nepal Premier League"], "Nepal Premier League first season winner"])

    def test_sources_have_title_and_url(self):
        events, _ = self.ask(answer=["ok"])
        self.assertEqual(events[0]["data"], [{"title": "T", "url": "U", "text": "text"}])

    def test_rate_limit_is_explained(self):
        error = Exception("too many requests")
        error.status_code = 429
        _, text = self.ask(answer=[error])
        self.assertIn("usage limit", text)


class PlanQueryTest(unittest.TestCase):
    def test_unusable_replies_fall_back_to_question(self):
        for bad in ("", "sorry", "{not json}", '{"query": 5, "topics": "x"}'):
            self.assertEqual(plan_query("q", FakeLLM(plan=bad)), ("q", []), bad)

    def test_reads_json_inside_a_code_block(self):
        query, topics = plan_query("q", FakeLLM(plan=f"```json\n{PLAN}\n```"))
        self.assertEqual((query, topics), ("Nepal Premier League first season winner", ["Nepal Premier League"]))


if __name__ == "__main__":
    unittest.main()
