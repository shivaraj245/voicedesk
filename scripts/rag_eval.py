"""Retrieval eval for graph/rag.py: hit@1, hit@3, MRR and median latency for
full pipeline (hybrid + rerank) vs dense-only vs BM25-only vs hybrid RRF (no rerank).

Run: .venv-agent/bin/python -m scripts.rag_eval
A hit = a returned chunk whose heading path contains any of the expected substrings
(the same fact often lives in a "## " section, its "### Q:" FAQ, and graph/faq.md).
"""

import asyncio
import statistics
import subprocess
import sys
import time

from qdrant_client import models

from graph import rag

# (caller question, acceptable heading substrings)
CASES = [
    ("what should I carry when I come to see the doctor", ["What to Bring", "documents do I need", "What should I bring"]),
    ("do you take Star Health cashless", ["Insurance and Cashless", "accept health insurance", "accept insurance"]),
    ("how much does it cost to see a general physician", ["General Medicine", "general physician consultation cost", "Consultation Fees", "How much is a consultation"]),
    ("what's the fee for a skin specialist", ["specialist consultation", "Dermatology", "Consultation Fees", "How much is a consultation"]),
    ("how much is a dental check-up", ["Dental", "How much is a consultation"]),
    ("what does the full body checkup cost and what's included", ["Full Body Health Checkup", "full body checkup cost"]),
    ("can I eat breakfast before my health checkup", ["Fasting and Preparation", "fast for the health checkup", "prepare for the full body"]),
    ("when will my blood test results come", ["Lab Reports", "blood test report", "When will I get my lab reports"]),
    ("is the OPD open on Sunday", ["OPD Hours", "OPD open on Sunday", "What are your OPD hours"]),
    ("what's the last appointment time in the evening", ["OPD Hours", "earliest and latest", "evening appointment", "What are your OPD hours"]),
    ("my father has chest pain right now", ["Red-Flag Symptoms", "Emergency Department", "chest pain right now", "What should I do in an emergency"]),
    ("how do I get an ambulance", ["Emergency Department and Ambulance", "call an ambulance", "What should I do in an emergency"]),
    ("I need to move my appointment to Friday", ["Rescheduling", "reschedule my appointment", "cancel or reschedule"]),
    ("will I be charged if I don't turn up", ["No-Show", "miss my appointment"]),
    ("can I pay using PhonePe", ["Payment Methods", "UPI or Google Pay", "How do I pay"]),
    ("do I have to pay something to confirm the booking", ["Payment Methods", "pay when I book", "Do I need to pay to book"]),
    ("is there free parking", ["Parking", "Is there parking"]),
    ("when can relatives visit a patient in the ward", ["Visiting Hours", "visiting hours", "Maternity Ward Visiting"]),
    ("I want a copy of my old hospital records", ["Medical Records", "copy of my medical records"]),
    ("can I do a video call with the doctor instead of coming in", ["Telemedicine", "video consultation"]),
    ("is the medicine shop open at 2 am", ["Pharmacy", "pharmacy open at night"]),
    ("my mother uses a wheelchair, is the building accessible", ["Accessibility", "wheelchairs"]),
    ("I want to talk to a human", ["Talking to a Human", "real person", "talk to a person"]),
    ("I'm not happy with how I was treated, where do I complain", ["Complaints", "make a complaint"]),
    ("what's the paperwork when my husband gets discharged", ["Discharge Process", "discharge take"]),
]
K = 10  # rank depth for MRR


def heading(text: str) -> str:
    return text.split("\n", 1)[0]


def rank(headings: list[str], expected: list[str]) -> int | None:
    for i, h in enumerate(headings, 1):
        if any(e.lower() in h.lower() for e in expected):
            return i
    return None


async def full(q):
    rag.RAG_MODE = "rerank"  # search() follows RAG_MODE (default dense); force the full pipeline here
    return [heading(t) for t in await rag.search(q, k=K)]


async def _query(q, **kw):
    res = await rag.client().query_points(rag.COLLECTION, limit=K, with_payload=True, **kw)
    return [p.payload["heading"] for p in res.points]


async def dense_only(q):
    d, _ = await asyncio.to_thread(rag._embed_query, q)
    return await _query(q, query=d, using="dense")


async def bm25_only(q):
    _, s = await asyncio.to_thread(rag._embed_query, q)
    return await _query(q, query=s, using="bm25")


async def rrf(q):
    d, s = await asyncio.to_thread(rag._embed_query, q)
    return await _query(q, prefetch=[models.Prefetch(query=d, using="dense", limit=12),
                                     models.Prefetch(query=s, using="bm25", limit=12)],
                        query=models.FusionQuery(fusion=models.Fusion.RRF))


MODES = {"full (rrf+rerank)": full, "dense-only": dense_only, "bm25-only": bm25_only, "hybrid rrf": rrf}


async def ensure_seeded():
    for i in range(31):  # up to 5 min
        try:
            n = (await rag.client().count(rag.COLLECTION)).count if await rag.client().collection_exists(rag.COLLECTION) else 0
        except Exception:
            n = 0
        print(f"kb points: {n}")
        if n >= 100:
            return
        if i < 30:
            await asyncio.sleep(10)
    print("not seeded after 5 min, seeding myself")
    subprocess.run([sys.executable, "-m", "graph.rag", "graph/faq.md", "graph/kb/lotus_patient_guide.md"], check=True)


async def main():
    await ensure_seeded()
    for kind in ("dense", "sparse", "rerank"):  # load models before timing
        rag._m(kind)
    await full("warm up")
    results = {}
    for name, fn in MODES.items():
        ranks, lat, misses = [], [], []
        for q, exp in CASES:
            t = time.perf_counter()
            hs = await fn(q)
            lat.append((time.perf_counter() - t) * 1000)
            r = rank(hs, exp)
            ranks.append(r)
            if r != 1:
                misses.append((q, exp[0], r, hs[0] if hs else "-"))
        n = len(CASES)
        results[name] = dict(
            h1=sum(r == 1 for r in ranks) / n, h3=sum(bool(r and r <= 3) for r in ranks) / n,
            mrr=sum(1 / r for r in ranks if r) / n, p50=statistics.median(lat), misses=misses)

    print(f"\n{len(CASES)} questions, MRR@{K}\n")
    print(f"{'mode':<20}{'hit@1':>8}{'hit@3':>8}{'MRR':>8}{'p50 ms':>9}")
    for name, r in results.items():
        print(f"{name:<20}{r['h1']:>8.2f}{r['h3']:>8.2f}{r['mrr']:>8.3f}{r['p50']:>9.1f}")
    for name, r in results.items():
        print(f"\n-- {name}: not at rank 1 ({len(r['misses'])})")
        for q, exp, rk, top in r["misses"]:
            print(f"  [{rk or f'>{K}'}] {q!r}\n      want ~{exp!r}; top1: {top!r}")


if __name__ == "__main__":
    asyncio.run(main())
