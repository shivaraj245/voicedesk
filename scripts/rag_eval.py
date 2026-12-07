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
    ("can I get a GST invoice for my company", ["Invoices, GST and Refunds", "GST invoice with my GSTIN"]),
    ("is tax extra on top of the price", ["Invoices, GST and Refunds", "Is GST included"]),
    ("my dog gets scared of loud noises, is that a problem", ["Pets at Home During", "Can my pets stay", "okay with pets"]),
    ("will the chemicals harm my toddler", ["Allergies, Children and Pet Safety", "safe for children and pets"]),
    ("I sneeze a lot with strong smells, can you use something mild", ["Allergies, Children and Pet Safety", "allergies. Can you use fragrance-free"]),
    ("I saw cockroaches in my kitchen, can you get rid of them", ["Mould, Damp and Pest", "pest control"]),
    ("there are black patches on my bathroom wall from the rain", ["Mould, Damp and Pest"]),
    ("we just finished painting the flat, there is dust everywhere", ["Post-Construction and Renovation", "after renovation or painting"]),
    ("I'm vacating my rented apartment next week", ["Move-In and Move-Out", "Move-in and move-out", "move-out cleaning"]),
    ("do you come to Yelahanka", ["Localities Served and Not Served", "Yelahanka or Sarjapur"]),
    ("what if your guys break my vase", ["Damage, Breakage and Insurance", "something gets damaged"]),
    ("the house still looked dirty after you left", ["Quality Guarantee and Free Re-Clean", "not happy with the cleaning"]),
    ("how do I know the person at my door is genuine", ["Team Vetting, Background Checks", "cleaner is from Sparkle", "background-checked"]),
    ("can I pay with Google Pay", ["Payment Methods", "How can I pay", "How do I pay"]),
    ("do I have to pay anything upfront", ["Payment Methods", "pay in advance", "How do I pay"]),
    ("I need to move my appointment to another day", ["Rescheduling and Cancellation", "reschedule my booking", "cancel or reschedule"]),
    ("the cleaners haven't shown up yet and it's been an hour", ["Late Arrival and No-Show", "team is late"]),
    ("I won't be home, can the watchman let them in", ["Access, Keys, Gated", "keys with security", "need to be home", "need to be at home"]),
    ("do you guys clean on Sundays", ["Appointment Times and Working Days", "book a cleaning on Sunday", "working hours"]),
    ("is there a subscription for regular cleaning every month", ["Membership Plans", "monthly plan"]),
    ("I want to recommend you to my neighbour, do I get anything", ["Referral Programme", "referral programme"]),
    ("can you clean our startup's office space", ["Office and Corporate", "clean offices"]),
    ("my couch has coffee stains, how long till I can sit on it", ["Sofa Cleaning"]),
    ("does the intensive clean do the inside of the refrigerator", ["Deep Cleaning: What Is Included", "inside the fridge", "included in a deep cleaning"]),
    ("I want to speak to a real person", ["Complaints and Escalation", "talk to a human", "Contact Details"]),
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
    subprocess.run([sys.executable, "-m", "graph.rag", "graph/faq.md", "graph/kb/sparkle_handbook.md"], check=True)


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
