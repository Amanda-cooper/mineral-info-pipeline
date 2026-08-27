"""Claude-based faithfulness judge: 0-1 score + rationale."""
from __future__ import annotations

import json

DEFAULT_MODEL = "claude-sonnet-5"

_JUDGE_SYSTEM = (
    "You are an evaluator. Judge whether an answer is faithful to the provided evidence. "
    "Faithful = every factual claim is supported by the evidence and nothing is invented. "
    "Return JSON only: {\"score\": <0.0 to 1.0>, \"rationale\": \"<one sentence>\"}."
)


def judge_faithfulness(question: str, answer: str, evidence: str, client,
                       model: str = DEFAULT_MODEL) -> dict:
    msg = client.messages.create(
        model=model, max_tokens=256, system=_JUDGE_SYSTEM,
        messages=[{"role": "user",
                   "content": f"Question: {question}\nAnswer: {answer}\nEvidence: {evidence}"}],
    )
    text = msg.content[0].text.strip()
    text = text.strip("`")
    if text.startswith("json"):
        text = text[4:]
    try:
        data = json.loads(text)
        return {"score": float(data["score"]), "rationale": str(data.get("rationale", ""))}
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return {"score": 0.0, "rationale": f"unparseable judge output: {text[:120]}"}
