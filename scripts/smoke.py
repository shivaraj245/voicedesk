"""Live end-to-end smoke test through the real LiveKit stack (text in via lk.chat, captions out via lk.transcription).

Needs the docker-compose stack up. Run: .venv-agent/bin/python -m scripts.smoke
"""

import asyncio
import sys
import time

import httpx
from livekit import rtc

API = "http://localhost:8000"
ADMIN = ("admin", "admin")
api = httpx.AsyncClient(base_url=API, timeout=10)


class Call:
    """One caller in a fresh room: records agent captions (one entry per text stream) and room events."""

    def __init__(self, name: str, mode: str = "voice"):
        self.name = name
        self.mode = mode
        self.room = rtc.Room()
        self.t0 = time.monotonic()
        self.segments: list[dict] = []  # {"t": first-chunk time, "text": str, "done": bool}
        self.agent_left = asyncio.Event()
        self.disconnected = asyncio.Event()
        self.room.on("participant_disconnected", self._left)
        self.room.on("disconnected", lambda *_: self.disconnected.set())
        self.room.register_text_stream_handler("lk.transcription", self._on_caption)

    def _left(self, p: rtc.RemoteParticipant):
        if p.identity.startswith("agent-"):
            self.agent_left.set()

    def _on_caption(self, reader: rtc.TextStreamReader, identity: str):
        if identity.startswith("agent-"):
            asyncio.create_task(self._read(reader))

    async def _read(self, reader):
        seg = {"t": None, "text": "", "done": False}
        self.segments.append(seg)
        try:
            async for chunk in reader:
                seg["t"] = seg["t"] or time.monotonic()
                seg["text"] += chunk
        except rtc.StreamError:  # room deleted mid-caption (hang-up)
            pass
        seg["done"] = True

    async def join(self) -> str:
        r = await api.post("/token", json={"name": f"smoke-{self.name}", "mode": self.mode})
        r.raise_for_status()
        info = r.json()
        self.t0 = time.monotonic()
        await self.room.connect(info["url"], info["token"])
        return info["room"]

    async def reply(self, since: int, timeout: float) -> tuple[float, str]:
        """Wait for the next agent utterance after segment index `since`: (seconds to first words, full text)."""
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            new = [s for s in self.segments[since:] if s["t"]]
            if new and all(s["done"] for s in self.segments[since:]):
                return new[0]["t"] - start, " ".join(s["text"].strip() for s in new).strip()
            await asyncio.sleep(0.2)
        raise TimeoutError(f"no complete agent reply within {timeout}s (got {self.segments[since:]})")

    async def greeting(self) -> float:
        _, text = await self.reply(0, 40)
        assert text, "empty greeting"
        print(f"  [{self.name}] greeting: {text[:80]!r}")
        return self.segments[0]["t"] - self.t0

    async def say(self, text: str, timeout: float = 45) -> tuple[float, str]:
        n = len(self.segments)
        await self.room.local_participant.send_text(text, topic="lk.chat")
        dt, reply = await self.reply(n, timeout)
        print(f"  [{self.name}] > {text}\n  [{self.name}] < {reply[:120]!r}")
        return dt, reply

    async def leave(self):
        await self.room.disconnect()

    def agent_audio(self) -> list[str]:
        return [t.sid for p in self.room.remote_participants.values() if p.identity.startswith("agent-")
                for t in p.track_publications.values() if t.kind == rtc.TrackKind.KIND_AUDIO]


timings: dict[str, float] = {}


async def test_chat(ctx):
    c = Call("chat", "chat")
    ctx["room"] = await c.join()
    try:
        assert ctx["room"].startswith("chat-"), ctx["room"]
        timings["chat: greeting start"] = await c.greeting()
        dt, reply = await c.say("What should I bring to my appointment?")
        timings["chat: first reply words"] = dt
        assert reply, "empty reply"
        assert dt < 5, f"chat reply took {dt:.1f}s to start; text mode should not wait on TTS"
        assert not c.agent_audio(), f"agent published audio in a chat room: {c.agent_audio()}"
    finally:
        await c.leave()


async def test_transfer(ctx, mode):
    c = Call(f"transfer-{mode}", mode)
    room = await c.join()
    human = rtc.Room()
    try:
        timings[f"transfer-{mode}: greeting start"] = await c.greeting()
        t = time.monotonic()
        await c.room.local_participant.send_text(
            "I was charged twice for my last visit and I want to complain to a person at the front desk.", topic="lk.chat")
        await asyncio.wait_for(c.agent_left.wait(), 45)
        timings[f"transfer-{mode}: agent left"] = time.monotonic() - t
        assert not c.disconnected.is_set(), "caller was disconnected instead of left waiting"
        print(f"  [{c.name}] agent said: {' '.join(s['text'] for s in c.segments[1:])[:120]!r}")

        r = await api.get("/handoffs", params={"status": "waiting"}, auth=ADMIN)
        r.raise_for_status()
        h = next((h for h in r.json() if h["room"] == room), None)
        assert h, f"no waiting handoff for {room}"
        print(f"  [{c.name}] handoff #{h['id']} reason={h['reason']!r}")
        r = await api.post(f"/handoffs/{h['id']}/accept", auth=ADMIN)
        r.raise_for_status()
        info = r.json()
        assert info["room"] == room
        await human.connect(info["url"], info["token"])
        for _ in range(50):  # participant lists sync asynchronously
            caller_sees = any(i.startswith("human-") for i in c.room.remote_participants)
            if caller_sees and c.room.local_participant.identity in human.remote_participants:
                break
            await asyncio.sleep(0.1)
        assert caller_sees, f"caller sees {list(c.room.remote_participants)}"
        assert c.room.local_participant.identity in human.remote_participants, \
            f"human sees {list(human.remote_participants)}"
    finally:
        await human.disconnect()
        await c.leave()


async def test_hangup(ctx, mode):
    c = Call(f"hangup-{mode}", mode)
    await c.join()
    try:
        await c.greeting()
        t = time.monotonic()
        await c.room.local_participant.send_text("That's all, thank you, bye.", topic="lk.chat")
        await asyncio.wait_for(c.disconnected.wait(), 45)
        timings[f"hangup-{mode}: disconnected after bye"] = time.monotonic() - t
    finally:
        await c.leave()


async def test_call_record(ctx):
    room = ctx.get("room")
    assert room, "chat test did not create a room"
    for _ in range(30):
        row = next((r for r in (await api.get("/calls")).json() if r["room"] == room), None)
        if row and row.get("ended_at"):
            break
        await asyncio.sleep(1)
    else:
        raise AssertionError(f"no ended call record for {room}: {row}")
    m = row["metrics"] or {}
    print(f"  [record] intent={row['intent']} cost_inr={row['cost_inr']} turns={len(row['transcript'])}")
    print(f"  [record] metrics keys: {sorted(m)}")
    empty = [k for k, v in m.items() if v in (None, [], 0, 0.0) or (isinstance(v, dict) and not any(v.values()))]
    print(f"  [record] empty/zero metrics: {empty}")
    assert row["transcript"], "empty transcript"


async def main():
    ctx: dict = {}
    results = []
    for name, fn in [("chat", test_chat), ("transfer voice", lambda c: test_transfer(c, "voice")),
                     ("transfer chat", lambda c: test_transfer(c, "chat")),
                     ("hang-up voice", lambda c: test_hangup(c, "voice")),
                     ("hang-up chat", lambda c: test_hangup(c, "chat")), ("call record", test_call_record)]:
        print(f"== {name}")
        try:
            await asyncio.wait_for(fn(ctx), 120)
            results.append((name, "PASS", ""))
        except Exception as e:  # report every test, not just the first failure
            results.append((name, "FAIL", f"{type(e).__name__}: {e}"[:200]))
            print(f"  FAIL {results[-1][2]}")
    print("\nTimings:")
    for k, v in timings.items():
        print(f"  {k:<34} {v:6.2f}s")
    print("\nResult:")
    for name, status, err in results:
        print(f"  {name:<15} {status}  {err}")
    await api.aclose()
    return all(s == "PASS" for _, s, _ in results)


if __name__ == "__main__":
    sys.exit(0 if asyncio.run(main()) else 1)
