"""State-machine test with a scripted LLM (no API keys). Needs the API up: docker-compose up -d."""

import asyncio
import uuid
from datetime import date, timedelta

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from graph.graph import build_graph
from graph import tools
from graph.tools import API_URL


LOOP = asyncio.new_event_loop()  # one loop for all tests: graph.tools._http is bound to the loop it first ran on


class ScriptedLLM(GenericFakeChatModel):
    def bind_tools(self, tools, **kw):
        return self


def call(tool, **args):
    return AIMessage("", tool_calls=[{"name": tool, "args": args, "id": uuid.uuid4().hex}])


def free_slot(service="dermatology") -> str:
    for ahead in range(3, 60):  # each booking-test run uses up a slot, so look further out as days fill
        d = date.today() + timedelta(days=ahead)
        if d.weekday() != 6 and (slots := httpx.get(f"{API_URL}/availability", params={"day": d.isoformat(), "service": service}).json()["slots"]):
            return slots[0]
    pytest.skip("no free slot")


async def say(g, cfg, text):
    spoken = []
    async for chunk, _ in g.astream({"messages": [HumanMessage(text)]}, cfg, stream_mode="messages"):
        if isinstance(chunk.content, str) and chunk.content and chunk.type in ("ai", "AIMessageChunk"):
            spoken.append(chunk.content)
    return "".join(spoken), (await g.aget_state(cfg)).values


def api_up_and_phone() -> str:
    try:
        httpx.get(f"{API_URL}/health")
    except httpx.ConnectError:
        pytest.skip("API not running")
    return "98765" + uuid.uuid4().hex[:5].translate(str.maketrans("abcdef", "123456"))


def test_booking_needs_read_back_then_yes():
    phone = api_up_and_phone()
    slot = free_slot()
    script = iter([
        call("confirm_booking"),  # turn 1: model jumps the gun -> refused, nothing read back yet
        call("propose_booking", name="Asha", phone=phone, service="Dermatology", start_at=slot),
        call("confirm_booking"),  # turn 2: caller said yes
        AIMessage("You're all booked."),
    ])
    g = build_graph(llm=ScriptedLLM(messages=script, disable_streaming=True), checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": uuid.uuid4().hex}}

    def turn(text):
        return say(g, cfg, text)

    async def run():
        spoken, state = await turn("book a dermatology appointment")
        refused = [m for m in state["messages"] if m.type == "tool" and m.content.startswith("Refused")]
        assert refused, "confirm before read-back must be refused"
        assert "Shall I book it?" in spoken and " ".join(phone) in spoken  # read-back is what the caller hears
        assert state["draft"]["read_back"] is True

        spoken, state = await turn("yes")
        assert spoken == "You're all booked." and state["draft"] is None
        rows = httpx.get(f"{API_URL}/bookings", params={"phone": phone}).json()
        assert [r["start_at"] for r in rows] == [slot]

    LOOP.run_until_complete(run())


def test_cancel_refused_until_caller_asked():
    phone = api_up_and_phone()
    r = httpx.post(f"{API_URL}/bookings", json={"name": "Ravi", "phone": phone, "service": "dental",
                                               "start_at": free_slot("dental")})
    bid = r.json()["id"]
    status = lambda: [b["status"] for b in httpx.get(f"{API_URL}/bookings", params={"phone": phone}).json()]
    script = iter([
        call("cancel_booking", booking_id=bid, phone=phone),  # turn 1: caller asked to cancel, model acts at once -> staged only
        call("cancel_booking", booking_id=bid, phone=phone),  # same turn, retries -> still refused, caller hasn't answered
        AIMessage("Cancel your dental appointment?"),
        call("cancel_booking", booking_id=bid, phone=phone),  # turn 2: caller said yes
        AIMessage("It's cancelled."),
    ])
    g = build_graph(llm=ScriptedLLM(messages=script, disable_streaming=True), checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": uuid.uuid4().hex}}

    async def run():
        spoken, state = await say(g, cfg, "please cancel my booking")
        assert status() == ["booked"], "cancel_booking must not act before the caller was asked"
        assert state["pending_change"]["booking_id"] == bid and spoken == "Cancel your dental appointment?"

        spoken, state = await say(g, cfg, "yes")
        assert status() == ["cancelled"] and state["pending_change"] is None and spoken == "It's cancelled."

    LOOP.run_until_complete(run())


def test_stale_confirmations_refused():
    phone = api_up_and_phone()
    slot = free_slot("dental")
    bid = httpx.post(f"{API_URL}/bookings", json={"name": "Ravi", "phone": phone, "service": "dental",
                                                 "start_at": slot}).json()["id"]
    script = iter([
        call("cancel_booking", booking_id=bid, phone=phone),  # turn 1: staged
        AIMessage("Cancel your dental appointment?"),
        AIMessage("A dental consultation is 500 rupees."),  # turn 2: caller changed topic instead of answering
        call("cancel_booking", booking_id=bid, phone=phone),  # turn 3: unrelated "yes" -> stale, must re-confirm
        AIMessage("Just to check, cancel your dental appointment?"),
        call("propose_booking", name="Ravi", phone=phone, service="dental", start_at=free_slot("dental")),  # turn 4
        AIMessage("Anything else?"),  # turn 5: caller ignored the read-back
        call("confirm_booking"),  # turn 6: a later "yes" must not book
        AIMessage("Let me read that back again."),
    ])
    g = build_graph(llm=ScriptedLLM(messages=script, disable_streaming=True), checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": uuid.uuid4().hex}}
    booked = lambda: [b["status"] for b in httpx.get(f"{API_URL}/bookings", params={"phone": phone}).json()]

    async def run():
        await say(g, cfg, "cancel my booking")
        await say(g, cfg, "how much is a dental consultation?")
        _, state = await say(g, cfg, "yes")
        assert booked() == ["booked"] and state["pending_change"]["booking_id"] == bid  # re-staged, not done
        _, state = await say(g, cfg, "also book another dental appointment")
        assert state["draft"]["read_back"]
        await say(g, cfg, "hmm")
        _, state = await say(g, cfg, "yes")
        assert booked() == ["booked"] and state["draft"] is None
        assert state["messages"][-2].content.startswith("Refused")

    LOOP.run_until_complete(run())


def test_tool_exception_becomes_message(monkeypatch):
    api_up_and_phone()

    async def down(*a, **kw):
        raise httpx.ConnectError("api down")

    monkeypatch.setattr(tools._http, "get", down)
    script = iter([call("find_bookings", phone="9876543210"), AIMessage("Sorry, shall I transfer you?")])
    g = build_graph(llm=ScriptedLLM(messages=script, disable_streaming=True), checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": uuid.uuid4().hex}}

    async def run():
        spoken, state = await say(g, cfg, "what are my bookings?")
        assert state["messages"][-2].content.startswith("Error: ConnectError") and spoken.startswith("Sorry")

    LOOP.run_until_complete(run())


def test_question_with_tool_call_is_asked_once():
    api_up_and_phone()
    script = iter([
        AIMessage("May I have your name and phone number?", tool_calls=[{"name": "propose_booking", "id": "x1", "args": {
            "name": "[name]", "phone": "[phone]", "service": "dermatology", "start_at": free_slot()}}]),
        AIMessage("Could you please give me your name and phone number?"),  # must not be reached this turn
    ])
    g = build_graph(llm=ScriptedLLM(messages=script, disable_streaming=True), checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": uuid.uuid4().hex}}

    async def run():
        spoken, state = await say(g, cfg, "1 PM please")
        assert spoken == "May I have your name and phone number?", spoken
        assert state["messages"][-1].content.startswith("Invalid phone")

    LOOP.run_until_complete(run())
