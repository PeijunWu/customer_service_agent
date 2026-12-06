"""Build or refresh the policy index, then say what is in it.

    uv run python -m app.ingest             # index the policies with the configured embedder
    uv run python -m app.ingest calibrate   # suggest TAU_RETRIEVE for the configured embedder
    uv run python -m app.ingest reset-demo  # empty conversations, notes, tickets and actions; reload demo customers
"""
from __future__ import annotations

import asyncio
import json
import sys

from .bootstrap import setup_runtime
from .config import REPO_ROOT, Settings
from .db import reset_demo_data
from .runtime import rt

# Calibration questions. ANSWERABLE are covered by the policy documents and are worded as a customer would, mostly
# without the documents' own vocabulary. NOT_COVERED mixes unrelated questions with plausible support questions the
# policies say nothing about (the hard cases). The golden set's own items are added to both.
ANSWERABLE = [
    "When can I reach someone on your team?", "Are you open on weekends?", "What happens to my files if I close my account?",
    "How long do you keep my information after I leave?", "How reliable is the service?", "What availability do you promise?",
    "How fast will you get back to me if something breaks?", "Can I move to a bigger plan in the middle of the month?",
    "What happens to billing if I switch to a cheaper tier?", "Can I get my money back?", "I was charged and want it reversed",
    "How many days do I have to ask for my payment to be returned?", "Can I put my account on hold for a while?",
    "Is it possible to stop billing temporarily?", "Do you support logging in with our company identity provider?",
    "Can our employees sign in with Okta?",
]
NOT_COVERED = [
    "What is the weather in Paris tomorrow?", "Can you recommend a good laptop?", "Tell me a joke about cats",
    "How do I bake sourdough bread?", "What is the capital of Australia?", "Do you sell gift cards?",
    "Is there an API rate limit?", "Can I pay in euros?", "Do you offer a student discount?", "Where are your data centers located?",
    "Is there a mobile app?", "Can I transfer my account to another company?", "Do you integrate with Salesforce?",
    "What is your office address?",
]


async def calibrate() -> None:
    """Best similarity for questions the policies answer versus questions they do not, and a threshold between them.

    Turning away a question the policies do answer is the costlier mistake (the customer is handed off for nothing);
    letting an uncovered question through only means the agent reads passages that do not answer it, and the grounding
    check still stops an unsupported reply. So when the groups overlap, the suggestion keeps every answerable question."""
    items = [json.loads(line) for line in (REPO_ROOT / "evals" / "golden.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    on = [i["turns"][0] for i in items if i["category"] == "answerable"] + ANSWERABLE
    off = [i["turns"][0] for i in items if i["category"] in ("policy_gap", "out_of_scope")] + NOT_COVERED
    saved, rt.index.tau = rt.index.tau, -1.0          # read raw scores: no gate while measuring

    async def best(q: str) -> float:
        r = await rt.index.asearch(q, "enterprise", 4)
        return max([c["score"] for c in r["chunks"]] + [r.get("best_score") or 0.0])
    on_scores = sorted([(await best(q), q) for q in on])
    off_scores = sorted([(await best(q), q) for q in off], reverse=True)
    rt.index.tau = saved
    lo, hi = off_scores[0][0], on_scores[0][0]
    print(f"Embedder: {rt.index.embedder.name}")
    print(f"Answerable questions (n={len(on_scores)}), lowest best-scores:")
    for score, q in on_scores[:4]:
        print(f"    {score:.3f}  {q}")
    print(f"Not covered (n={len(off_scores)}), highest best-scores:")
    for score, q in off_scores[:4]:
        print(f"    {score:.3f}  {q}")
    if hi > lo:
        tau = (hi + lo) / 2
        print(f"The groups separate. Suggested TAU_RETRIEVE={tau:.2f}   (current {saved:.2f})")
    elif hi <= 0.05 or sum(score >= hi - 0.02 for score, _ in off_scores) > len(off_scores) / 2:
        print("This embedder cannot tell the two groups apart (answerable questions score as low as uncovered ones), so no "
              "threshold is suggested. With the hashing stand-in this is expected for reworded questions; use a real "
              "embedding model (EMBEDDING_PROVIDER=local).")
        return
    else:
        tau = hi - 0.02
        passing = sum(score >= tau for score, _ in off_scores)
        print(f"The groups overlap. Suggested TAU_RETRIEVE={tau:.2f}   (current {saved:.2f}): it keeps every answerable question; "
              f"{passing} of {len(off_scores)} uncovered questions would still reach the agent, where the grounding check applies.")
    print("Put the value in .env, restart the API, then run `make eval`. This is a guide from a small hand-written sample, not a guarantee.")


async def main() -> None:
    await setup_runtime(Settings())
    s = await rt.index.stats()
    print("Policy index: " + ", ".join(f"{k}={v}" for k, v in s.items()) + (f", quarantined={len(rt.quarantined)}" if rt.quarantined else ""))
    if len(sys.argv) > 1 and sys.argv[1] == "calibrate":
        await calibrate()
    if len(sys.argv) > 1 and sys.argv[1] == "reset-demo":
        await reset_demo_data(rt.engine, rt.maker, rt.settings.seed_file)
        print("Demo data reset: conversations, notes, tickets and actions removed; demo customers reloaded.")
    await rt.stack.aclose()
    await rt.engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
