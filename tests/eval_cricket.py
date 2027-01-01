"""
Measure accuracy on questions with known answers, using your real database.

    python tests/eval_cricket.py               # search only — free, no LLM calls
    python tests/eval_cricket.py --answers 5   # also answer the first 5 (2 LLM calls each)

Run it before and after a change to see whether accuracy went up or down.
Add a question: (question, search query, pattern the answer must match).
Nothing is fetched from Wikipedia, so results only depend on the code and DB.
"""
import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

QUESTIONS = [
    ("How many Test wickets did Muralitharan take?", "Muttiah Muralitharan total Test wickets career", r"\b800\b"),
    ("How many Test runs did Sachin score?", "Sachin Tendulkar total Test runs", r"15,?921"),
    ("What is Brian Lara's highest Test score?", "Brian Lara highest individual Test score", r"\b400\b"),
    ("What was Bradman's Test batting average?", "Don Bradman Test batting average", r"99\.94"),
    ("Who won the first season of NPL?", "Nepal Premier League first season winner", r"Janakpur"),
    ("How many Test wickets did Shane Warne take?", "Shane Warne total Test wickets", r"\b708\b"),
    ("What are the best bowling figures in a Test match?", "best bowling figures in a Test match", r"Laker"),
    ("Who won the 2011 Cricket World Cup?", "Cricket World Cup 2011 winner", r"2011.{0,200}India|India.{0,200}2011"),
    ("What is Rohit Sharma's highest ODI score?", "Rohit Sharma highest ODI score", r"\b264\b"),
    ("Who invented the DLS method?", "who invented Duckworth-Lewis method", r"Frank Duckworth"),
    ("How many Test wickets did James Anderson take?", "James Anderson total Test wickets", r"\b704\b"),
    ("Who won the 2019 Cricket World Cup?", "Cricket World Cup 2019 winner", r"2019.{0,200}England|England.{0,200}2019"),
    ("Who won the 2007 T20 World Cup?", "ICC T20 World Cup 2007 winner", r"2007.{0,200}India|India.{0,200}2007"),
    ("How fast was Shoaib Akhtar's fastest ball?", "Shoaib Akhtar fastest ball speed", r"161\.3"),
    ("What is Chris Gayle's highest T20 score?", "Chris Gayle highest score T20", r"\b175\b"),
    ("Who won the IPL in 2024?", "IPL 2024 winner", r"2024.{0,200}Kolkata|Kolkata.{0,200}2024"),
]


def matches(pattern, text):
    return bool(re.search(pattern, text, re.S | re.I))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", type=int, default=0, metavar="N", help="also generate answers for the first N questions")
    args = parser.parse_args()

    from agent import format_docs, get_llm, hybrid_retrieve
    from knowledge_manager import plan_query
    from main import build_prompt

    found = 0
    for _, query, pattern in QUESTIONS:
        ok = matches(pattern, format_docs(hybrid_retrieve(query)))
        found += ok
        print(f"{'FOUND ' if ok else 'MISSED'} {query}")
    print(f"\nSearch: answer found for {found}/{len(QUESTIONS)} questions")

    if args.answers:
        correct, asked = 0, QUESTIONS[:args.answers]
        for i, (question, _, pattern) in enumerate(asked):
            if i:
                time.sleep(60)  # the free tier allows about one question per minute
            query, _ = plan_query(question, get_llm())
            answer = get_llm().invoke(build_prompt(question, format_docs(hybrid_retrieve(query)))).content
            # The year is in the question, so a bare "India" is a full answer.
            ok = matches(pattern, f"{question} {answer}")
            correct += ok
            print(f"{'RIGHT' if ok else 'WRONG'} {question}\n      {answer}")
        print(f"\nAnswers: {correct}/{len(asked)} correct")
