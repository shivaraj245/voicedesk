"""Knowledge-base RAG on Qdrant. Default: dense search (best in scripts/rag_eval.py); RAG_MODE=hybrid adds BM25 + RRF, RAG_MODE=rerank adds a cross-encoder.

Seed:  python -m graph.rag graph/faq.md graph/kb/*.md
All models are small local ONNX models (fastembed), free and keyless.
"""

import asyncio
import os
import re
import sys
import uuid

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import AsyncQdrantClient, models

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = "kb"
DENSE, SPARSE = "BAAI/bge-small-en-v1.5", "Qdrant/bm25"
RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"
CHUNK_WORDS, OVERLAP_WORDS = 220, 40  # ~300 tokens: small enough to answer one question each

_models: dict = {}
_client: AsyncQdrantClient | None = None


def _m(kind):
    if kind not in _models:
        _models[kind] = {"dense": lambda: TextEmbedding(DENSE), "sparse": lambda: SparseTextEmbedding(SPARSE),
                         "rerank": lambda: TextCrossEncoder(RERANKER)}[kind]()
    return _models[kind]


def client() -> AsyncQdrantClient:
    global _client
    _client = _client or AsyncQdrantClient(url=QDRANT_URL, api_key=os.getenv("QDRANT_API_KEY"))  # key: Qdrant Cloud
    return _client


def chunk_markdown(text: str, source: str) -> list[dict]:
    """Split on headings, keep the heading path as a prefix of every chunk (so a chunk stands alone),
    and window long sections by words with overlap."""
    chunks, path, body = [], [], []

    def flush():
        words = " ".join(body).split()
        if not words:
            return
        title = " > ".join(path)
        step = CHUNK_WORDS - OVERLAP_WORDS
        for start in range(0, max(len(words) - OVERLAP_WORDS, 1), step):
            piece = " ".join(words[start:start + CHUNK_WORDS])
            chunks.append({"text": f"{title}\n{piece}" if title else piece, "heading": title, "source": source})
        body.clear()

    for line in text.splitlines():
        m = re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            flush()
            level = len(m.group(1))
            path[:] = path[: level - 1] + [m.group(2).strip()]
        elif line.strip():
            body.append(line.strip())
    flush()
    return chunks


async def seed(paths: list[str]) -> None:
    chunks = [c for p in paths for c in chunk_markdown(open(p).read(), os.path.basename(p))]
    texts = [c["text"] for c in chunks]
    dense = [v.tolist() for v in _m("dense").passage_embed(texts)]
    sparse = list(_m("sparse").passage_embed(texts))
    q = client()
    if await q.collection_exists(COLLECTION):
        await q.delete_collection(COLLECTION)
    await q.create_collection(
        COLLECTION,
        vectors_config={"dense": models.VectorParams(size=len(dense[0]), distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    await q.upsert(COLLECTION, points=[
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c['source']}:{i}")),
            vector={"dense": d, "bm25": models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())},
            payload=c,
        )
        for i, (c, d, s) in enumerate(zip(chunks, dense, sparse))
    ])
    print(f"seeded {len(chunks)} chunks from {len(paths)} file(s) into Qdrant '{COLLECTION}'")


def _embed_query(question: str):
    d = list(_m("dense").query_embed(question))[0].tolist()
    s = list(_m("sparse").query_embed(question))[0]
    return d, models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())


# Measured by scripts/rag_eval.py (25 questions, ~20 ms dense).
# Hospital guide eval (hit@1 / MRR): dense 1.00 / 1.00, hybrid 0.88 / 0.94, hybrid+rerank 0.84 / 0.90 (+~0.5 s on CPU).
RAG_MODE = os.getenv("RAG_MODE", "dense")  # dense | hybrid | rerank


async def search(question: str, k: int = 3, candidates: int = 12) -> list[str]:
    dense, sparse = await asyncio.to_thread(_embed_query, question)
    if RAG_MODE == "dense":
        res = await client().query_points(COLLECTION, query=dense, using="dense", limit=k, with_payload=True)
        return [p.payload["text"] for p in res.points]
    res = await client().query_points(
        COLLECTION,
        prefetch=[models.Prefetch(query=dense, using="dense", limit=candidates),
                  models.Prefetch(query=sparse, using="bm25", limit=candidates)],
        query=models.FusionQuery(fusion=models.Fusion.RRF),  # keyword + semantic, rank-fused
        limit=candidates,
        with_payload=True,
    )
    texts = [p.payload["text"] for p in res.points]
    if RAG_MODE == "hybrid" or not texts:
        return texts[:k]
    scores = await asyncio.to_thread(lambda: list(_m("rerank").rerank(question, texts)))
    return [t for _, t in sorted(zip(scores, texts), reverse=True)[:k]]


if __name__ == "__main__":
    if sys.argv[1:2] == ["ask"]:
        for hit in asyncio.run(search(" ".join(sys.argv[2:]))):
            print("---\n" + hit)
    else:
        asyncio.run(seed(sys.argv[1:]))
