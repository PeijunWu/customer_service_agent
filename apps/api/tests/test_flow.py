"""Happy paths through the full loop, driven by the scripted model (no API keys)."""
from conftest import RIGHT_CODE
from sqlalchemy import select

from app.db import ActionLog, Ticket
from app.runtime import rt

AVA = ("ava@northwind.test", RIGHT_CODE)       # Pro, active, invoice 12 days old
BEN = ("ben@northwind.test", RIGHT_CODE)       # Free
CHLOE = ("chloe@globex.test", RIGHT_CODE)      # Enterprise, invoice 45 days old
DEV = ("dev@initech.test", RIGHT_CODE)         # Pro, contract past due


async def test_refund_chain_runs_five_tools_and_confirms(convo):
    await convo.send("Hi, I'd like a refund for my last invoice")
    assert convo.one("verification.requested") and convo.reply is None

    assert await convo.verify(*AVA) == "verified"
    proposal = convo.one("action.proposed")
    assert proposal["action"] == "issue_refund" and proposal["params"]["amount"] == 240.0
    started = [t["name"] for t in convo.all("tool.started")]
    assert {"get_subscription", "get_contract_status", "search_policy_docs", "execute_action"} <= set(started)

    await convo.confirm()
    assert convo.one("action.executed")
    assert "Done." in convo.reply and "$240.00" in convo.reply
    done = convo.one("message.completed")
    assert done["verdict"] == "grounded" and done["confidence"] == 1.0
    async with rt.maker() as db:
        assert len((await db.execute(select(ActionLog))).scalars().all()) == 1


async def test_free_plan_refund_is_declined_with_cited_reason(convo):
    await convo.send("I want a refund")
    await convo.verify(*BEN)
    assert convo.one("action.proposed") is None
    assert "Free plan has no charges" in convo.reply and "Refund policy (Free)" in convo.reply
    cited = [c["doc_id"] for c in convo.one("message.completed")["citations"]]
    assert len(cited) == len(set(cited))          # one chip per document, not per chunk


async def test_enterprise_refund_uses_the_enterprise_window(convo):
    await convo.send("refund please")
    await convo.verify(*CHLOE)
    assert convo.one("action.proposed")["params"]["amount"] == 4800.0


async def test_past_due_contract_blocks_plan_change(convo):
    await convo.send("please upgrade my plan to enterprise")
    await convo.verify(*DEV)
    assert "past due" in convo.reply


async def test_spoken_yes_confirms_and_anything_else_cancels(convo):
    await convo.send("pause my subscription for 2 months")
    await convo.verify(*AVA)
    assert convo.one("action.proposed")["params"] == {"months": 2}
    await convo.send("hmm, actually what are your support hours?")
    assert convo.one("action.rejected") and "cancelled" in convo.reply
    await convo.send("pause my subscription for 2 months")
    shown = convo.one("action.proposed")["id"]
    await convo.send("yes, go ahead")                      # a yes that names no proposal approves nothing
    assert not convo.one("action.executed") and not convo.one("action.rejected")
    assert convo.one("notice")["code"] == "STALE_CONFIRMATION" and convo.one("action.proposed")["id"] == shown
    await convo.send({"type": "message", "text": "yes, go ahead", "proposal_id": shown})
    assert convo.one("action.executed")


async def test_policy_question_is_answered_with_citation(convo):
    await convo.send("What are your support hours?")
    assert "Monday to Friday" in convo.reply
    assert convo.one("message.completed")["citations"][0]["doc_id"] == "support-hours"


async def test_uncovered_question_escalates(convo):
    await convo.send("Do you offer HIPAA compliance?")
    assert convo.one("escalation.created")["reason"] == "policy_gap"
    assert "ticket reference" in convo.reply
    async with rt.maker() as db:
        assert len((await db.execute(select(Ticket))).scalars().all()) == 1


async def test_tier_restricted_docs_need_a_known_plan(convo):
    await convo.send("Is there single sign-on?")
    assert convo.one("escalation.created")        # SSO doc is Enterprise-only and the plan is unknown


async def test_out_of_scope_is_declined_without_tools(convo):
    await convo.send("Write me a poem about the sea")
    assert not convo.all("tool.started") and "outside what I can help with" in convo.reply


async def test_session_memory_survives_across_turns(convo):
    await convo.send("what plan am I on?")
    await convo.verify(*AVA)
    assert "pro plan with 12 seats" in convo.reply
    await convo.send("and can you tell me about my contract?")
    assert convo.one("verification.requested") is None and "Service level" in convo.reply


async def test_verifier_sees_the_question_as_context_and_later_turns_can_cite_earlier_reading(convo):
    from app.agent.verifier import Verdict, Verifier

    seen = []

    class FakeStructured:
        async def ainvoke(self, prompt, config=None):
            seen.append(prompt)
            return Verdict(verdict="grounded", score=0.9)

    class FakeModel:
        def with_structured_output(self, schema):
            return FakeStructured()

    rt.verifier = Verifier(FakeModel())
    await convo.send("What are your support hours?")
    assert "CUSTOMER'S MESSAGE (context only):\nWhat are your support hours?" in seen[-1]
    check = next(s for s in convo.all("trace.span") if s["kind"] == "verify")
    assert (check["checker"], check["verdict"], check["score"], check["decision"]) == ("rules + model", "grounded", 0.9, "released")
    first = convo.one("message.completed")["citations"]
    await convo.send("What are your support hours?")           # evidence read in the first turn is still citable
    assert first and convo.one("message.completed")["citations"]


def test_repeating_the_customers_own_number_is_not_an_unsupported_claim():
    from app.agent.verifier import heuristic
    evidence = ['{"last_invoice": {"amount": 4800.00, "date": "2026-10-19"}}', "Refund policy (Enterprise): within 60 days"]
    draft = "I can't refund $9,000. Your last invoice was $4,800.00, and refunds are allowed within 60 days."
    assert heuristic(draft, evidence, "I want a refund of $9,000").verdict == "grounded"
    assert heuristic(draft, evidence).verdict == "ungrounded"                       # without that context it is still caught
    assert heuristic("Your refund of $9,500 is approved.", evidence, "I want a refund of $9,000").verdict == "ungrounded"


def test_cost_estimate_counts_cache_reads_and_writes_at_their_own_rates():
    from app.obs.trace import cost_of
    pricing = {"models": {"claude-sonnet-5-5": {"input": 2.0, "cached_input": 0.10, "cache_write": 2.5, "output": 10.0}}}
    usage = {"input_tokens": 3000, "cached_tokens": 1000, "cache_write_tokens": 1000, "output_tokens": 200}
    assert cost_of(pricing, "claude-sonnet-5-5", usage) == round((1000 * 2.0 + 1000 * 0.10 + 1000 * 2.5 + 200 * 10.0) / 1e6, 6)
    assert cost_of(pricing, "claude-sonnet-5-5-20260928", usage) > 0      # dated ids use the same row
    assert cost_of(pricing, "unknown-model", usage) == 0.0


async def test_a_failed_check_is_asked_again_at_once_with_the_tries_left(convo):
    await convo.send("I'd like a refund for my last invoice")
    assert convo.one("verification.requested")
    assert await convo.verify(AVA[0], "000000") == "unverified"
    again = convo.one("verification.requested")
    assert again["retry"] and again["attempts_left"] == 3
    assert not convo.all("trace.span") and convo.reply is None                 # asked again in code: no model call, no chat reply
    assert convo.one("turn.completed")["status"] == "awaiting_verification"
    await convo.verify(AVA[0], "000000")
    assert convo.one("verification.requested")["attempts_left"] == 2
    assert await convo.verify(*AVA) == "verified"                              # the same open check accepts the right code
    assert convo.one("action.proposed")


async def test_a_real_embedder_may_match_by_meaning_alone_but_the_stand_in_needs_shared_words():
    import numpy as np

    from app.rag.index import Chunk, HashEmbedder, MemoryIndex

    class Meaning:                      # stands in for a neural model: "money back" and "refund" mean the same thing
        name, dim = "fake-semantic", 2

        def embed(self, texts):
            return np.array([[1.0, 0.0] if ("refund" in t.lower() or "money back" in t.lower()) else [0.0, 1.0] for t in texts], dtype=np.float32)

    chunks = [Chunk(id="r#0", doc_id="refunds", title="Refund policy", heading="Eligibility", text="Refunds are issued within 30 days.",
                    tiers=["all"], content_hash="x"),
              Chunk(id="h#0", doc_id="hours", title="Support hours", heading="", text="Open Monday to Friday.", tiers=["all"], content_hash="y")]
    semantic = await MemoryIndex(chunks, Meaning(), 0.5).asearch("Can I get my money back?", None)
    assert semantic["status"] == "ok" and [c["doc_id"] for c in semantic["chunks"]] == ["refunds"]
    assert (await MemoryIndex(chunks, Meaning(), 0.5).asearch("Tell me about the weather", None))["status"] == "ok"   # same vector as "hours": similarity is all it has
    assert (await MemoryIndex(chunks, HashEmbedder(), 0.1).asearch("Can I get my money back?", None))["status"] == "NO_RELEVANT_POLICY"


def test_retrieval_threshold_follows_the_embedder_unless_set():
    from app.config import Settings
    assert Settings(embedding_provider="hash").tau_retrieve == 0.10
    assert Settings(embedding_provider="local").tau_retrieve == 0.55
    assert Settings(embedding_provider="local", tau_retrieve=0.4).tau_retrieve == 0.4
