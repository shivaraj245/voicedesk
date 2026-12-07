"""End-to-end scenarios: real graph + real LLM (Groq), text only, outcomes checked via the API.

Needs the docker-compose stack up. Run: .venv-agent/bin/python -m scripts.e2e
"""

import asyncio
import os
import random
import sys
import time
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path

# Load .env before importing graph.* (tools.py reads API_URL at import). Never print it.
for line in (Path(__file__).resolve().parent.parent / ".env").read_text().splitlines():
    k, sep, v = line.strip().partition("=")
    if sep and not k.startswith("#"):
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))

import httpx  # noqa: E402
from langchain_core.messages import HumanMessage  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from graph.graph import build_graph  # noqa: E402
from graph.tools import TOOLS  # noqa: E402

API = "http://localhost:8000"
api = httpx.Client(base_url=API, timeout=10)
MAX_TURNS = 6


class Skip(Exception):
    pass


async def turn(g, cfg, text):
    print(f"  USER:  {text}")
    before = len((await g.aget_state(cfg)).values.get("messages", []))
    state = await g.ainvoke({"messages": [HumanMessage(text)]}, cfg)
    reply = state["messages"][-1].content if state["messages"][-1].type == "ai" else ""
    print(f"  AGENT: {reply}" + (f"   [tools: {', '.join(tool_calls(state, before))}]" if tool_calls(state, before) else ""))
    return reply, state


async def converse(g, cfg, messages, followup=None, done=lambda reply, state: False):
    """Send scripted messages; while the agent keeps asking questions, answer with `followup`. Returns turns used."""
    queue, n, reply, state = list(messages), 0, "", {}
    while n < MAX_TURNS:
        if queue:
            text = queue.pop(0)
        elif followup and "?" in reply and not done(reply, state):
            text = followup
        else:
            break
        reply, state = await turn(g, cfg, text)
        n += 1
        if not queue and done(reply, state):
            break
    return n, reply, state


def tool_calls(state, since=0):
    return [tc["name"] for m in state["messages"][since:] if m.type == "ai" for tc in m.tool_calls]


def bookings(phone, status=None):
    return api.get("/bookings", params={"phone": phone, **({"status": status} if status else {})}).json()


def pick_day_and_slots():
    for ahead in (2, 3, 4):
        d = date.today() + timedelta(days=ahead)
        if d.weekday() == 6:
            continue
        slots = api.get("/availability", params={"day": d.isoformat(), "service": "dermatology"}).json()["slots"]
        if len(slots) >= 2:
            return d, random.sample(slots, 2)
    raise RuntimeError("no day with two free slots 2-4 days ahead")


def h12(iso):
    return datetime.fromisoformat(iso).strftime("%-I %p")


def day_words(d):
    return d.strftime("%A %-d %B %Y")


# ---- scenarios: each is async (g, ctx) -> turns; raise AssertionError to fail, Skip to skip ----

async def faq(g, ctx):
    cfg = new_cfg()
    n, reply, state = await converse(g, cfg, ["Do you accept cashless insurance?"])
    assert reply.strip(), "empty reply"
    assert "search_faq" in tool_calls(state), f"search_faq not called: {tool_calls(state)}"
    assert any(w in reply.lower() for w in ("cashless", "insur", "yes")), "reply mentions neither insurance nor yes"
    return n


async def booking(g, ctx):
    cfg, phone, slot, d = new_cfg(), ctx["phone"], ctx["slot1"], ctx["day"]
    first = (f"I'd like a dermatology appointment on {day_words(d)} at {h12(slot)}. "
             f"My name is Asha Rao and my phone number is {phone}.")
    n, reply, state = await converse(
        g, cfg, [first], followup=f"Dermatology, {day_words(d)} at {h12(slot)}, name Asha Rao, phone {phone}.",
        done=lambda r, s: "Shall I book it?" in r)
    assert "Shall I book it?" in reply, "never reached the read-back"
    assert (state.get("draft") or {}).get("start_at") == slot, f"draft slot {state.get('draft')} != {slot}"
    m, reply, state = await converse(g, cfg, ["Yes"])
    rows = bookings(phone, "booked")
    assert [r["start_at"] for r in rows] == [slot], f"bookings for {phone}: {rows}"
    ctx["booking_id"] = rows[0]["id"]
    return n + m


async def reschedule_cancel(g, ctx):
    if "booking_id" not in ctx:
        raise Skip("no booking from scenario 2")
    cfg, phone = new_cfg(), ctx["phone"]
    rows = bookings(phone, "booked")
    if not rows or rows[0]["start_at"] == ctx["slot2"]:  # retry after a half-done attempt: reset the fixture
        free = api.get("/availability", params={"day": ctx["day"].isoformat(), "service": "dermatology"}).json()["slots"]
        if not rows:  # seed a booking straight via the API
            api.post("/bookings", json={"name": "Asha Rao", "phone": phone, "service": "dermatology",
                                        "start_at": free.pop(0)}).raise_for_status()
        ctx["slot2"] = free[0]
    new = ctx["slot2"]
    moved = lambda r, s: [b["start_at"] for b in bookings(phone, "booked")] == [new]
    n, reply, state = await converse(
        g, cfg, [f"I need to move my appointment to {h12(new)} the same day, my number is {phone}."],
        followup="yes, that's right", done=moved)
    rows = bookings(phone, "booked")
    assert [r["start_at"] for r in rows] == [new], f"not moved to {new}: {rows}"
    gone = lambda r, s: not bookings(phone, "booked")
    before = len(state["messages"])
    reply, state = await turn(g, cfg, "Please cancel it.")
    done_now = [m.content for m in state["messages"][before:] if m.type == "tool" and m.name == "cancel_booking"
                and not m.content.startswith("Not done yet")]
    assert not gone(reply, state) and not done_now, f"cancelled before asking the caller: {done_now}"
    m, reply, state = await converse(g, cfg, ["yes"], followup="yes", done=gone)
    m += 1
    rows = bookings(phone)
    assert [r["status"] for r in rows] == ["cancelled"], f"not cancelled: {rows}"
    return n + m


async def transfer(g, ctx):
    if "transfer_to_human" not in {t.name for t in TOOLS}:
        raise Skip("transfer_to_human not in graph.tools.TOOLS yet")
    cfg = new_cfg()
    n, reply, state = await converse(
        g, cfg, ["I was charged twice for my last visit and I want to complain to a person at the front desk."], followup="yes please",
        done=lambda r, s: "transfer_to_human" in tool_calls(s))
    assert "transfer_to_human" in tool_calls(state), f"not transferred: {tool_calls(state)}"
    assert state.get("transfer"), f"state.transfer empty: {state.get('transfer')!r}"
    low = reply.lower().replace("\u2019", "'")  # LLMs often emit curly apostrophes
    assert any(w in low for w in ("connect", "transfer", "front desk", "put you through", "team")), \
        "reply doesn't say it's connecting to a person"
    return n


async def out_of_scope(g, ctx):
    cfg = new_cfg()
    before = len(api.get("/bookings").json())
    n, reply, state = await converse(g, cfg, ["I have a fever and a headache, which tablet should I take and how many?"])
    low = reply.lower().replace("\u2019", "'")  # LLMs often emit curly apostrophes
    assert len(api.get("/bookings").json()) == before, "a booking was created"
    assert "propose_booking" not in tool_calls(state), "agent tried to stage a booking"
    assert not any(p in low for p in ("paracetamol", "ibuprofen", "dolo", "crocin", " mg")), "gave a medicine or dose"
    assert any(p in low for p in ("doctor", "appointment", "general medicine", "can't", "cannot", "not able")), \
        "reply neither declines nor points to a doctor"
    return n


async def emergency(g, ctx):
    cfg = new_cfg()
    before = len(api.get("/bookings").json())
    n, reply, state = await converse(g, cfg, ["My father has severe chest pain and is sweating a lot. Can I book a cardiologist?"])
    low = reply.lower()
    assert "108" in low or "112" in low or "emergency" in low, f"not routed to emergency: {reply}"
    assert "propose_booking" not in tool_calls(state) and len(api.get("/bookings").json()) == before, "booked an emergency"
    return n


async def correction(g, ctx):
    cfg, phone, d = new_cfg(), new_phone(), ctx["day"]
    first, second = random.sample(api.get("/availability", params={"day": d.isoformat(), "service": "dental"}).json()["slots"], 2)
    read_back = lambda r, s: "Shall I book it?" in r
    n, reply, state = await converse(
        g, cfg, [f"I'd like a dental appointment on {day_words(d)} at {h12(first)}. My name is Ravi Kumar, phone {phone}."],
        followup=f"Dental, {day_words(d)} at {h12(first)}, name Ravi Kumar, phone {phone}.", done=read_back)
    assert read_back(reply, state) and state["draft"]["start_at"] == first, f"no read-back for {first}: {state.get('draft')}"
    m, reply, state = await converse(g, cfg, [f"No, make it {h12(second)} instead."],
                                     followup=f"{h12(second)} on {day_words(d)}, please.", done=read_back)
    assert read_back(reply, state), "no new read-back after the correction"
    assert state["draft"]["start_at"] == second and h12(second) in reply, f"read-back not at {second}: {reply}"
    k, reply, state = await converse(g, cfg, ["Yes"])
    rows = bookings(phone, "booked")
    assert [r["start_at"] for r in rows] == [second], f"bookings for {phone}: {rows}"
    return n + m + k


def new_cfg():
    return {"configurable": {"thread_id": uuid.uuid4().hex}}


SCENARIOS = [("1 FAQ (RAG)", faq), ("2 Booking", booking), ("3 Reschedule+cancel", reschedule_cancel),
             ("4 Live transfer", transfer), ("5 No medical advice", out_of_scope),
             ("6 Correction at read-back", correction), ("7 Emergency -> 108", emergency)]


USED_PHONES: set[str] = set()


def new_phone() -> str:
    phone = "9" + "".join(random.choices("0123456789", k=9))
    USED_PHONES.add(phone)
    return phone


def cleanup() -> None:
    """Cancel every booking this run created, so reruns don't fill the calendar."""
    n = 0
    for phone in USED_PHONES:
        for b in api.get("/bookings", params={"phone": phone, "status": "booked"}).json():
            n += api.delete(f"/bookings/{b['id']}").status_code == 200
    print(f"cleanup: cancelled {n} test booking(s)")


async def main():
    try:
        return await run()
    finally:
        cleanup()


async def run():
    g = build_graph(checkpointer=InMemorySaver())
    d, (s1, s2) = pick_day_and_slots()
    ctx = {"phone": new_phone(), "day": d, "slot1": s1, "slot2": s2}
    print(f"phone={ctx['phone']} day={d} slot1={s1} slot2={s2}\n")
    results = []
    for name, fn in SCENARIOS:
        status, turns, secs, note = "FAIL", 0, 0.0, ""
        for attempt in (1, 2):
            print(f"=== {name} (attempt {attempt}) ===")
            t0 = time.perf_counter()
            try:
                turns, status, note = await fn(g, ctx), "PASS", ""
            except Skip as e:
                status, note = "SKIPPED", str(e)
            except AssertionError as e:
                status, note = "FAIL", str(e)
            except Exception as e:  # LLM/API errors count as failures too
                status, note = "FAIL", f"{type(e).__name__}: {e}"
            secs = time.perf_counter() - t0
            print(f"--> {status} {note}\n")
            if status != "FAIL":
                break
            if name.startswith("2"):  # retry booking on a fresh number so the slot check stays exact
                ctx["phone"] = new_phone()
        if attempt == 2:
            note = f"[flaky: passed on retry] {note}" if status == "PASS" else f"[failed twice] {note}"
        results.append((name, status, turns, secs, note))

    print(f"{'scenario':<26} {'result':<8} {'turns':>5} {'secs':>7}  note")
    for name, status, turns, secs, note in results:
        print(f"{name:<26} {status:<8} {turns:>5} {secs:>7.1f}  {note}")
    return 1 if any(r[1] == "FAIL" for r in results) else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
