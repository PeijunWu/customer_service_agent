"""Policy index: chunking, embeddings and tier-filtered hybrid retrieval.

`MemoryIndex` is used with SQLite and in tests. The Postgres/pgvector index implements the same
`search` contract. Both gate on a retrieval threshold and return NO_RELEVANT_POLICY below it,
so the agent is never handed marginal text to improvise from.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

STOP = set(["a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does", "for", "from", "has", "have", "how", "i", "if", "in", "is", "it", "its", "me", "my", "of", "on", "or", "our", "so", "that", "the", "their", "there", "they", "this", "to", "was", "we", "what", "when", "where", "which", "who", "will", "with", "you", "your", "am", "not", "no", "about", "any", "please", "would", "could", "should", "than", "then", "them", "these", "those", "been", "being", "into", "out", "up"])


def tokens(text: str) -> list[str]:
    out = []
    for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?%?", text.lower()):
        if t in STOP:
            continue
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    heading: str
    text: str
    tiers: list[str]
    content_hash: str


def load_chunks(policies_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(policies_dir).glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        _, front, body = raw.split("---", 2)
        meta = yaml.safe_load(front)
        sections = re.split(r"\n(?=## )", re.sub(r"^# .*\n", "", body.strip(), count=1).strip())
        for i, section in enumerate(s for s in sections if s.strip()):
            m = re.match(r"## (.*)\n", section)
            heading = m.group(1).strip() if m else ""
            text = " ".join(section[m.end():].split()) if m else " ".join(section.split())
            chunks.append(Chunk(id=f"{meta['id']}#{i}", doc_id=meta["id"], title=meta["title"], heading=heading,
                                text=text, tiers=[str(t) for t in meta["tiers"]],
                                content_hash=hashlib.sha256(text.encode()).hexdigest()[:16]))
    return chunks


class HashEmbedder:
    """Deterministic feature-hashing embedder. No download, no key; used in tests and scripted mode."""

    name, dim = "hash-384", 384

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in tokens(text):
                h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "big")
                out[row, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
            n = np.linalg.norm(out[row])
            if n:
                out[row] /= n
        return out


class FastEmbedder:
    def __init__(self, model: str):
        from fastembed import TextEmbedding

        try:
            self.name, self._m = model, TextEmbedding(model)
        except Exception as exc:      # usually: first use and the model could not be downloaded
            raise RuntimeError(f"Could not load the embedding model {model!r}. Its first use needs a download; check the network, "
                               "or set EMBEDDING_PROVIDER=hash to run with the built-in stand-in.") from exc
        self.dim = len(next(iter(self._m.embed(["probe"]))))

    def embed(self, texts: list[str]) -> np.ndarray:
        v = np.array(list(self._m.embed(texts)), dtype=np.float32)
        return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-9, None)


class OpenAIEmbedder:
    """Hosted embeddings (EMBEDDING_PROVIDER=openai). Not exercised by the test suite: it needs a key and network."""

    def __init__(self, model: str, api_key: str):
        from langchain_openai import OpenAIEmbeddings

        self.name, self._m = f"openai:{model}", OpenAIEmbeddings(model=model, api_key=api_key)
        self.dim = len(self._m.embed_query("probe"))

    def embed(self, texts: list[str]) -> np.ndarray:
        v = np.array(self._m.embed_documents(list(texts)), dtype=np.float32)
        return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-9, None)


def make_embedder(provider: str, model: str, openai_api_key: str = ""):
    """hash: keyword-level stand-in, no download. local: a real sentence-embedding model run on this machine
    (downloaded on first use). openai: a hosted model. Scores differ between them, so TAU_RETRIEVE must be
    recalibrated (`make calibrate`) after switching."""
    if provider == "local":
        return FastEmbedder(model)
    if provider == "openai":
        return OpenAIEmbedder(model if model.startswith("text-embedding") else "text-embedding-3-small", openai_api_key)
    return HashEmbedder()


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    score: dict[int, float] = {}
    for ranking in rankings:
        for pos, idx in enumerate(ranking):
            score[idx] = score.get(idx, 0.0) + 1.0 / (k + pos + 1)
    return score


class MemoryIndex:
    def __init__(self, chunks: list[Chunk], embedder, tau: float):
        self.chunks, self.embedder, self.tau = chunks, embedder, tau
        self.matrix = embedder.embed([f"{c.title}. {c.heading}. {c.text}" for c in chunks])
        self.toks = [set(tokens(f"{c.title} {c.heading} {c.text}")) for c in chunks]
        df: dict[str, int] = {}
        for ts in self.toks:
            for t in ts:
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log(1 + len(chunks) / n) for t, n in df.items()}

    async def stats(self) -> dict:
        return {"backend": "in-memory", "chunks": len(self.chunks), "embedder": self.embedder.name}

    async def asearch(self, query: str, tier: str | None, k: int = 4) -> dict:
        """Same call as the pgvector index, so callers never care which one is behind it."""
        return self.search(query, tier, k)

    def search(self, query: str, tier: str | None, k: int = 4) -> dict:
        allowed = [i for i, c in enumerate(self.chunks) if "all" in c.tiers or (tier and tier in c.tiers)]
        if not allowed or not tokens(query):
            return {"status": "NO_RELEVANT_POLICY", "chunks": []}
        q = self.embedder.embed([query])[0]
        dense = {i: float(self.matrix[i] @ q) for i in allowed}
        qt = set(tokens(query))
        lexical = {i: sum(self.idf.get(t, 0.0) for t in qt & self.toks[i]) for i in allowed}
        by_dense = sorted(allowed, key=lambda i: -dense[i])
        by_lex = [i for i in sorted(allowed, key=lambda i: -lexical[i]) if lexical[i] > 0]    # no shared words: no vote
        fused = rrf([by_dense, by_lex])
        top = sorted(allowed, key=lambda i: -fused[i])[:k]
        best = top[0]
        def seen(kept: list[int]) -> list[dict]:
            """Every passage that was considered, for the inspector. The tool removes this before the model sees the result."""
            return [{"title": self.chunks[i].title, "heading": self.chunks[i].heading, "score": round(dense[i], 3), "kept": i in kept} for i in top]

        if self.embedder.name.startswith("hash"):
            # The stand-in embedder cannot match by meaning, so a passage must also share words with the question.
            if dense[best] < self.tau or lexical[best] <= 0:
                return {"status": "NO_RELEVANT_POLICY", "chunks": [], "best_score": round(dense[best], 3), "candidates": seen([])}
            keep = [i for i in top if dense[i] >= self.tau * 0.6 and lexical[i] > 0]
        else:
            # A real embedding model: similarity alone decides, so a paraphrase with no shared words still matches.
            keep = [i for i in top if dense[i] >= self.tau]
            if not keep:
                return {"status": "NO_RELEVANT_POLICY", "chunks": [], "best_score": round(dense[by_dense[0]], 3), "candidates": seen([])}
        return {"status": "ok", "candidates": seen(keep), "chunks": [
            {"id": self.chunks[i].id, "doc_id": self.chunks[i].doc_id, "title": self.chunks[i].title,
             "heading": self.chunks[i].heading, "text": self.chunks[i].text, "score": round(dense[i], 3)} for i in keep]}
