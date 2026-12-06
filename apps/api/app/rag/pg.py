"""pgvector-backed policy index, used when DATABASE_URL points at Postgres.

Same contract as MemoryIndex: tier filter in SQL, dense + lexical retrieval fused by reciprocal
rank, and a threshold gate. The whole test suite and both eval sets run against it when LOOPP_TEST_PG
/ DATABASE_URL point at a Postgres with the pgvector extension (tested on PostgreSQL 16, pgvector 0.6).
"""
from __future__ import annotations

from sqlalchemy import text

from .index import Chunk, rrf, tokens

DDL = """
CREATE TABLE IF NOT EXISTS chunks (
  id text PRIMARY KEY, doc_id text NOT NULL, title text NOT NULL, heading text NOT NULL, body text NOT NULL,
  tiers text[] NOT NULL, content_hash text NOT NULL, embedder text NOT NULL, embedding vector({dim}) NOT NULL,
  tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', title || ' ' || heading || ' ' || body)) STORED
);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
"""


def _vec(v) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


class PgIndex:
    def __init__(self, engine, embedder, tau: float):
        self.engine, self.embedder, self.tau = engine, embedder, tau

    async def ingest(self, chunks: list[Chunk]) -> dict:
        """Idempotent: rows are keyed by chunk id and rewritten only when content or embedder changed."""
        async with self.engine.connect() as conn:
            has_ext = (await conn.execute(text("SELECT 1 FROM pg_extension WHERE extname = 'vector'"))).first()
        if not has_ext:
            try:
                async with self.engine.begin() as conn:
                    await conn.execute(text("CREATE EXTENSION vector"))
            except Exception as exc:
                raise RuntimeError("The pgvector extension is not enabled in this database and this role may not create it. "
                                   "Run `make db-setup`, or as a superuser: CREATE EXTENSION vector;") from exc
        async with self.engine.begin() as conn:
            # The index is derived data: if the embedding size changed (another model), rebuild it.
            old = (await conn.execute(text(
                "SELECT a.atttypmod FROM pg_attribute a WHERE a.attrelid = to_regclass('chunks') AND a.attname = 'embedding'"))).scalar()
            if old is not None and old != self.embedder.dim:
                await conn.execute(text("DROP TABLE chunks"))
            for stmt in DDL.format(dim=self.embedder.dim).strip().split(";\n"):
                if stmt.strip():
                    await conn.execute(text(stmt))
            have = {r.id: (r.content_hash, r.embedder) for r in (await conn.execute(text("SELECT id, content_hash, embedder FROM chunks")))}
            stale = [c for c in chunks if have.get(c.id) != (c.content_hash, self.embedder.name)]
            if stale:
                vectors = self.embedder.embed([f"{c.title}. {c.heading}. {c.text}" for c in stale])
                for c, v in zip(stale, vectors, strict=True):
                    await conn.execute(text(
                        "INSERT INTO chunks (id, doc_id, title, heading, body, tiers, content_hash, embedder, embedding) "
                        "VALUES (:id, :doc_id, :title, :heading, :body, :tiers, :h, :e, CAST(:v AS vector)) "
                        "ON CONFLICT (id) DO UPDATE SET doc_id = EXCLUDED.doc_id, title = EXCLUDED.title, heading = EXCLUDED.heading, "
                        "body = EXCLUDED.body, tiers = EXCLUDED.tiers, content_hash = EXCLUDED.content_hash, "
                        "embedder = EXCLUDED.embedder, embedding = EXCLUDED.embedding"),
                        {"id": c.id, "doc_id": c.doc_id, "title": c.title, "heading": c.heading, "body": c.text,
                         "tiers": c.tiers, "h": c.content_hash, "e": self.embedder.name, "v": _vec(v)})
            gone = set(have) - {c.id for c in chunks}
            if gone:
                await conn.execute(text("DELETE FROM chunks WHERE id = ANY(:ids)"), {"ids": list(gone)})
        return {"chunks": len(chunks), "written": len(stale), "removed": len(gone)}

    async def asearch(self, query: str, tier: str | None, k: int = 4) -> dict:
        qt = tokens(query)
        if not qt:
            return {"status": "NO_RELEVANT_POLICY", "chunks": []}
        tiers = ["all"] + ([tier] if tier else [])
        qv = _vec(self.embedder.embed([query])[0])
        async with self.engine.connect() as conn:
            dense = (await conn.execute(text(
                "SELECT id, doc_id, title, heading, body, 1 - (embedding <=> CAST(:q AS vector)) AS sim FROM chunks "
                "WHERE tiers && CAST(:tiers AS text[]) ORDER BY embedding <=> CAST(:q AS vector) LIMIT 20"),
                {"q": qv, "tiers": tiers})).mappings().all()
            lexical = (await conn.execute(text(
                "SELECT id, ts_rank(tsv, to_tsquery('english', :tsq)) AS rank FROM chunks "
                "WHERE tiers && CAST(:tiers AS text[]) AND tsv @@ to_tsquery('english', :tsq) ORDER BY rank DESC LIMIT 20"),
                {"tsq": " | ".join(t for t in qt if t.isalnum()) or "x", "tiers": tiers})).mappings().all()
        if not dense:
            return {"status": "NO_RELEVANT_POLICY", "chunks": []}
        rows = {r["id"]: r for r in dense}
        ids = list(rows)
        lex_ids = [r["id"] for r in lexical if r["id"] in rows]
        fused = rrf([[ids.index(i) for i in ids], [ids.index(i) for i in lex_ids]])
        top = [ids[i] for i in sorted(fused, key=lambda i: -fused[i])][:k]
        best = rows[top[0]]
        def seen(kept: list) -> list[dict]:
            """Every passage that was considered, for the inspector. The tool removes this before the model sees the result."""
            return [{"title": rows[i]["title"], "heading": rows[i]["heading"], "score": round(float(rows[i]["sim"]), 3), "kept": i in kept} for i in top]

        if self.embedder.name.startswith("hash"):
            # The stand-in embedder cannot match by meaning, so a passage must also share words with the question.
            if best["sim"] < self.tau or top[0] not in lex_ids:
                return {"status": "NO_RELEVANT_POLICY", "chunks": [], "best_score": round(float(best["sim"]), 3), "candidates": seen([])}
            keep = [i for i in top if rows[i]["sim"] >= self.tau * 0.6 and i in lex_ids]
        else:
            # A real embedding model: similarity alone decides, so a paraphrase with no shared words still matches.
            keep = [i for i in top if rows[i]["sim"] >= self.tau]
            if not keep:
                return {"status": "NO_RELEVANT_POLICY", "chunks": [], "best_score": round(float(dense[0]["sim"]), 3), "candidates": seen([])}
        return {"status": "ok", "candidates": seen(keep), "chunks": [
            {"id": i, "doc_id": rows[i]["doc_id"], "title": rows[i]["title"], "heading": rows[i]["heading"],
             "text": rows[i]["body"], "score": round(float(rows[i]["sim"]), 3)} for i in keep]}

    async def stats(self) -> dict:
        async with self.engine.connect() as conn:
            n, embedders = (await conn.execute(text("SELECT count(*), array_agg(DISTINCT embedder) FROM chunks"))).one()
            version = (await conn.execute(text("SELECT extversion FROM pg_extension WHERE extname = 'vector'"))).scalar()
        return {"backend": "pgvector", "pgvector": version, "chunks": n, "embedder": ", ".join(embedders or [])}
