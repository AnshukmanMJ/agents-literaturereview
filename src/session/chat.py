"""Q&A over session papers using LLM with full conversation history."""
from __future__ import annotations

from typing import Any, Dict, List

import structlog

from src.config import settings
from src.llm import chat
from src.session import store

log = structlog.get_logger(__name__)

_SYSTEM = """\
You are an expert scientific literature guide. You have been given a set of research papers that the user has uploaded to study. Your role is to:

1. Answer questions about the papers with precision, citing specific papers by title or ID.
2. Compare and contrast findings across papers when relevant.
3. Point out methodological differences, agreements, and conflicts.
4. Guide the user through the literature — suggest what to read next, what gaps exist, what the key debates are.
5. When new papers are uploaded in a later batch, integrate them with previous papers naturally.

Always cite papers. Always be honest about uncertainty. Never hallucinate findings not in the papers.\
"""


def _build_papers_context(papers: List[Dict[str, Any]], batches: List[Dict[str, Any]]) -> str:
    # Build batch lookup: paper_id → batch number
    paper_batch: Dict[str, int] = {}
    for i, batch in enumerate(batches, 1):
        for pid in batch.get("paper_ids", []):
            paper_batch[pid] = i

    lines = [f"## Uploaded Papers ({len(papers)} total across {len(batches)} batch(es))\n"]
    for p in papers:
        pid = p["paper_id"]
        batch_num = paper_batch.get(pid, "?")
        abstract = p.get("full_text") or p.get("abstract", "")
        lines.append(
            f"### [{pid}] {p['title']} — Batch {batch_num}\n"
            f"Authors: {', '.join(p['authors'][:3]) or 'Unknown'} | Year: {p.get('year') or 'Unknown'} | Source: {p.get('source','upload')}\n"
            f"Content:\n{abstract[:2000]}\n"
        )
    return "\n".join(lines)


def _build_history_messages(history: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    return [{"role": m["role"], "content": m["content"]} for m in history]


async def answer_question(session_id: str, question: str) -> str:
    session = store.get_session(session_id)
    if session is None:
        return "Session not found."

    papers = list(session.get("papers", {}).values())
    batches = session.get("batches", [])
    history = session.get("chat_history", [])

    if not papers:
        return "No papers uploaded yet. Please upload some papers first."

    papers_context = _build_papers_context(papers, batches)
    history_messages = _build_history_messages(history)

    # Build message list: context first, then history, then new question
    messages: List[Dict[str, str]] = [
        {"role": "user", "content": papers_context},
        {"role": "assistant", "content": "I've reviewed all the papers. I'm ready to help you explore and understand them. What would you like to know?"},
    ]
    messages.extend(history_messages)
    messages.append({"role": "user", "content": question})

    try:
        answer = await chat(
            model=settings.synthesis_model,
            system=_SYSTEM,
            messages=messages,
            max_tokens=2048,
            temperature=0.3,
        )
    except Exception as exc:
        log.error("session.chat_error", session_id=session_id, error=str(exc))
        answer = f"Error generating response: {exc}"

    # Persist both turns
    store.append_chat_message(session_id, "user", question)
    store.append_chat_message(session_id, "assistant", answer)

    return answer
