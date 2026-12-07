"""Live chat-mode test through the real stack (browser path): POST /token {"mode": "chat"} -> LiveKit room ->
agent worker. Runs RAG, booking (read-back + yes) and transfer-to-human (with a human accepting) by text.

Run: .venv-agent/bin/python -m scripts.live_chat   (docker-compose stack up, agent rebuilt)
"""

import asyncio
import random
import sys
import time
from datetime import date, datetime, timedelta

import httpx
from livekit import rtc

API = "http://localhost:8000"
AUTH = ("admin", "admin")
http = httpx.Client(base_url=API, timeout=15)


class Chat:
    """One chat-mode session. Each agent reply is one text stream on lk.transcription."""

    def __init__(self):
        self.room = rtc.Room()
        self.replies: asyncio.Queue[str] = asyncio.Queue()
        self.agent_left = asyncio.Event()

    async def open(self) -> str:
        t = http.post("/token", json={"mode": "chat", "name": "tester"}).json()
        self.name = t["room"]

        async def read(reader, who):
            if who.startswith("agent-"):
                await self.replies.put(await reader.read_all())

        self.room.register_text_stream_handler("lk.transcription", lambda r, who: asyncio.create_task(read(r, who)))
        self.room.on("participant_disconnected", lambda p: p.identity.startswith("agent-") and self.agent_left.set())
        await self.room.connect(t["url"], t["token"])
        return await self.reply(timeout=30)  # greeting

    async def reply(self, timeout=40) -> str:
        return await asyncio.wait_for(self.replies.get(), timeout)

    async def say(self, text: str) -> tuple[str, float]:
        print(f"  USER:  {text}")
        t0 = time.time()
        await self.room.local_participant.send_text(text, topic="lk.chat")
        r = await self.reply()
        dt = time.time() - t0
        print(f"  AGENT: {r}   ({dt:.1f}s)")
        return r, dt


def free_slot() -> tuple[str, str]:
    """A free dermatology start on the first non-Sunday 2-8 days ahead that has one."""
    for ahead in range(2, 9):
        d = date.today() + timedelta(days=ahead)
        slots = http.get("/availability", params={"day": d.isoformat(), "service": "dermatology"}).json()["slots"]
        if slots:
            return slots[len(slots) // 2], d.strftime("%A %-d %B")
    raise RuntimeError("no free dermatology slot in the next week")


async def rag(c: Chat):
    r, _ = await c.say("What should I bring to my appointment?")
    assert any(w in r.lower() for w in ("id", "prescription", "report")), r
    r, _ = await c.say("Do you accept cashless insurance?")
    assert any(w in r.lower() for w in ("cashless", "insur", "tpa")), r


async def booking(c: Chat):
    slot, day = free_slot()
    hour = datetime.fromisoformat(slot).strftime("%-I %p")
    phone = "9" + "".join(random.choices("0123456789", k=9))
    r, _ = await c.say(f"I want a dermatology appointment on {day} at {hour}. My name is Asha, phone {phone}.")
    for _ in range(3):  # answer any follow-up until the read-back
        if "shall i book" in r.lower():
            break
        r, _ = await c.say(f"Yes, {hour} on {day}, name Asha, phone {phone}.")
    assert "shall i book" in r.lower(), f"no read-back: {r}"
    assert " ".join(phone) in r, f"read-back missing exact phone digits: {r}"
    r, _ = await c.say("Yes")
    rows = http.get("/bookings", params={"phone": phone, "status": "booked"}).json()
    assert [b["start_at"] for b in rows] == [slot], f"booking not stored: {rows}"
    for b in rows:  # clean up so reruns don't fill the calendar
        http.delete(f"/bookings/{b['id']}")


async def unavailable_time(c: Chat):
    """A 2-hour health checkup at 4 PM can't finish by 5 PM: the agent must say so, not silently pick another time."""
    _, day = free_slot()
    phone = "9" + "".join(random.choices("0123456789", k=9))
    r, _ = await c.say(f"Book a health checkup on {day} at 4 PM. I'm Ravi, phone {phone}.")
    low = r.lower().replace("\u2019", "'")
    assert "shall i book" not in low, f"staged a time the caller didn't pick: {r}"
    assert any(w in low for w in ("not available", "isn't available", "not free", "can't", "cannot", "latest",
                                  "5 pm", "finish", "other time", "instead", "available", "don't have", "free times")), r
    assert not http.get("/bookings", params={"phone": phone, "status": "booked"}).json(), "booked anyway"


async def transfer(c: Chat):
    r, _ = await c.say("I was charged twice for my last visit and I want to complain to a person at the front desk.")
    assert any(w in r.lower() for w in ("connect", "front desk", "transfer", "team")), r
    await asyncio.wait_for(c.agent_left.wait(), 30)
    print("  (AI left the room; caller still connected)")
    waiting = [h for h in http.get("/handoffs", params={"status": "waiting"}, auth=AUTH).json() if h["room"] == c.name]
    assert waiting, "no waiting handoff for this room"
    print(f"  (handoff waiting, reason: {waiting[0]['reason']!r})")
    acc = http.post(f"/handoffs/{waiting[0]['id']}/accept", auth=AUTH).json()
    human, to_human, to_caller = rtc.Room(), asyncio.Queue(), asyncio.Queue()

    async def recv(reader, who, q, want):
        if who.startswith(want):
            await q.put(await reader.read_all())

    human.register_text_stream_handler("lk.chat", lambda r, who: asyncio.create_task(recv(r, who, to_human, "user-")))
    c.room.register_text_stream_handler("lk.chat", lambda r, who: asyncio.create_task(recv(r, who, to_caller, "human-")))
    await human.connect(acc["url"], acc["token"])
    for _ in range(50):  # wait for the caller's side to see the human join
        if any(p.startswith("human-") for p in c.room.remote_participants):
            break
        await asyncio.sleep(0.2)
    assert any(p.startswith("human-") for p in c.room.remote_participants), \
        f"caller can't see the human: {list(c.room.remote_participants)}"
    await c.room.local_participant.send_text("Hello, are you a person?", topic="lk.chat")
    got = await asyncio.wait_for(to_human.get(), 10)
    assert got == "Hello, are you a person?", got
    print(f"  (human received the caller's chat message: {got!r})")
    await human.local_participant.send_text("Hi, this is Priya from the front desk.", topic="lk.chat")
    got = await asyncio.wait_for(to_caller.get(), 10)
    assert got == "Hi, this is Priya from the front desk.", got
    print(f"  (caller received the human's reply: {got!r})")
    h = next(p for i, p in c.room.remote_participants.items() if i.startswith("human-"))
    audio = [t.sid for t in h.track_publications.values() if t.kind == rtc.TrackKind.KIND_AUDIO]
    assert not audio, f"human published audio in a chat room: {audio}"
    print("  (human published no audio track)")
    await human.disconnect()


async def main():
    results = []
    for name, fn in (("RAG", rag), ("Booking", booking), ("Unavailable time", unavailable_time),
                     ("Transfer to human", transfer)):
        print(f"\n== {name}")
        c, t0 = Chat(), time.time()
        try:
            greet = await c.open()
            print(f"  AGENT: {greet}")
            await fn(c)
            results.append((name, "PASS", time.time() - t0, ""))
        except Exception as e:  # report and continue with the next scenario
            results.append((name, "FAIL", time.time() - t0, f"{type(e).__name__}: {e}"[:160]))
        finally:
            await c.room.disconnect()
    print("\nscenario            result   secs")
    for n, r, s, err in results:
        print(f"{n:<19} {r:<8} {s:5.1f}  {err}")
    sys.exit(any(r == "FAIL" for _, r, _, _ in results))


if __name__ == "__main__":
    asyncio.run(main())
