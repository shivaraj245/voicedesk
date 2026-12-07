"""Double-booking race test against the running API.

Run: .venv-agent/bin/python -m scripts.concurrency_test   (API_URL defaults to http://localhost:8000)
1. 20 concurrent POST /bookings for one free slot -> exactly one 201, nineteen 409.
2. Two bookings, 10 concurrent PATCHes (5 each) into one free slot -> exactly one booking gets it,
   every PATCH for the other booking is 409.
All bookings created here are cancelled at the end. Exit 1 on failure.
"""

import asyncio
import os
import random
import sys
from collections import Counter
from datetime import date, timedelta

import httpx

API = os.getenv("API_URL", "http://localhost:8000")


def phone():
    return "+91" + str(random.randint(6_000_000_000, 9_999_999_999))


async def free_slots(c, need):
    for d in range(3, 6):
        day = date.today() + timedelta(days=d)
        if day.weekday() == 6:
            continue
        slots = (await c.get("/availability", params={"day": day.isoformat(), "service": "general medicine"})).json()["slots"]
        if len(slots) >= need:
            return slots[:need]
    sys.exit(f"no day 3-5 days ahead with {need} free slots")


def book(c, slot):
    return c.post("/bookings", json={"name": "Race Test", "phone": phone(), "service": "general medicine", "start_at": slot})


async def main():
    ok, created = True, []
    async with httpx.AsyncClient(base_url=API, timeout=30) as c:
        target, a_slot, b_slot, patch_target = await free_slots(c, 4)
        try:
            # 1. 20 racing creates
            rs = await asyncio.gather(*(book(c, target) for _ in range(20)))
            codes = Counter(r.status_code for r in rs)
            created += [r.json()["id"] for r in rs if r.status_code == 201]
            print(f"POST x20 {target}: {dict(codes)}")
            if codes != {201: 1, 409: 19}:
                ok = False
                print("  FAIL: want exactly {201: 1, 409: 19}")

            # 2. 10 racing reschedules of two bookings into the same slot
            a, b = [(await book(c, s)).json()["id"] for s in (a_slot, b_slot)]
            created += [a, b]
            ids = [a, b] * 5
            rs = await asyncio.gather(*(c.patch(f"/bookings/{i}", json={"start_at": patch_target}) for i in ids))
            per = {i: Counter(r.status_code for j, r in zip(ids, rs) if j == i) for i in (a, b)}
            print(f"PATCH x10 {patch_target}: booking {a}: {dict(per[a])}, booking {b}: {dict(per[b])}")
            winners = [i for i in (a, b) if per[i].get(200)]
            losers = [i for i in (a, b) if i not in winners]
            if len(winners) != 1 or per[losers[0]] != {409: 5}:
                ok = False
                print("  FAIL: want exactly one booking to win and all 5 PATCHes of the other to 409")
            held = [x for x in (await c.get("/bookings", params={"status": "booked"})).json() if x["start_at"] == patch_target]
            print(f"  bookings now holding {patch_target}: {[x['id'] for x in held]}")
            if len(held) != 1:
                ok = False
                print("  FAIL: want exactly one booking in the slot")
        finally:
            for i in created:
                r = await c.delete(f"/bookings/{i}")
                print(f"DELETE {i}: {r.status_code}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    asyncio.run(main())
