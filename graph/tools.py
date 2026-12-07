"""Tools the hospital receptionist can call. Appointments live behind the FastAPI backend; the patient FAQ is Qdrant RAG."""

import os
import re
from datetime import date, datetime
from typing import Annotated

import httpx
from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

API_URL = os.getenv("API_URL", "http://localhost:8000")
SERVICES = ("general medicine", "pediatrics", "orthopedics", "dermatology", "gynecology", "cardiology", "ent", "dental",
            "health checkup")  # mirrors api/main.py SERVICES
_http = httpx.AsyncClient(base_url=API_URL, timeout=10)


def _detail(r: httpx.Response) -> str:
    try:
        return str(r.json().get("detail", r.text))
    except ValueError:
        return r.text


def humans_since(msgs: list, at: int) -> int:
    return sum(m.type == "human" for m in msgs[at:])


def fresh(msgs: list, at: int) -> bool:
    """A staged booking/change is answerable only on the caller's very next turn: exactly one human message since."""
    return humans_since(msgs, at) == 1


def _phone(phone: str) -> str:
    return re.sub(r"[^\d+]", "", phone)


def say_time(dt: datetime) -> str:
    return dt.strftime("%A %-d %B at %-I %p")


@tool
async def check_availability(day: str, service: str) -> str:
    """List free appointment start times for a department on a day. `day` is YYYY-MM-DD.
    OPD is 9am-5pm, Monday to Saturday. `service` is the department, e.g. "dermatology" or "health checkup"."""
    r = await _http.get("/availability", params={"day": day, "service": service.lower()})
    if r.status_code != 200:
        return f"Error: {_detail(r)}"
    slots = [datetime.fromisoformat(s) for s in r.json()["slots"]]
    if not slots:
        return f"No free slots on {date.fromisoformat(day):%A %-d %B}."
    return "Free start times: " + ", ".join(s.strftime("%-I %p") for s in slots)


@tool
async def propose_booking(
    name: str,
    phone: str,
    service: str,
    start_at: str,
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Stage an appointment once you have the patient's name, phone number, department (`service`) and a free slot.
    `start_at` is ISO 'YYYY-MM-DDTHH:00'. This does NOT book: the system reads the details back
    to the caller and waits for a yes."""
    def reply(msg: str) -> Command:
        return Command(update={"messages": [ToolMessage(msg, tool_call_id=tool_call_id)]})

    phone = _phone(phone)
    if not re.fullmatch(r"\+?\d{10,15}", phone):
        return reply("Invalid phone number: ask the caller to repeat it, 10 digits.")
    if service.lower() not in SERVICES:
        return reply(f"Unknown department. Choose one of: {', '.join(SERVICES)}.")
    try:
        when = datetime.fromisoformat(start_at)
    except ValueError:
        return reply("start_at must be ISO like 2026-12-03T10:00.")
    r = await _http.get("/availability", params={"day": when.date().isoformat(), "service": service.lower()})
    if r.status_code != 200 or when.isoformat() not in r.json()["slots"]:
        return reply("That time is not available for this department (taken, or it would finish after 5 PM). Tell the "
                     "caller, offer the free times from check_availability, and wait for them to choose. Never stage "
                     "a different time than the caller picked.")
    draft = {"name": name, "phone": phone, "service": service.lower(), "start_at": when.isoformat(), "read_back": False}
    return Command(update={"draft": draft, "messages": [ToolMessage("Staged for read-back.", tool_call_id=tool_call_id)]})


@tool
async def confirm_booking(
    state: Annotated[dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Book the staged appointment. Call ONLY after the details were read back and the caller said yes."""
    draft = state.get("draft")
    if not draft or not draft.get("read_back"):
        msg = "Refused: nothing has been read back to the caller yet. Use propose_booking first."
        return Command(update={"messages": [ToolMessage(msg, tool_call_id=tool_call_id)]})
    if not fresh(state["messages"], draft["at"]):
        msg = "Refused: the caller has not just said yes to the read-back. Call propose_booking again to re-confirm."
        return Command(update={"draft": None, "messages": [ToolMessage(msg, tool_call_id=tool_call_id)]})
    r = await _http.post("/bookings", json={k: draft[k] for k in ("name", "phone", "service", "start_at")})
    if r.status_code == 201:
        msg = f"Booked. Booking id {r.json()['id']}."
        return Command(update={"draft": None, "messages": [ToolMessage(msg, tool_call_id=tool_call_id)]})
    msg = f"Booking failed: {_detail(r)}. Offer other free times."
    return Command(update={"draft": None, "messages": [ToolMessage(msg, tool_call_id=tool_call_id)]})


@tool
async def find_bookings(phone: str) -> str:
    """Find the caller's upcoming active bookings by phone number."""
    r = await _http.get("/bookings", params={"phone": _phone(phone), "status": "booked"})
    if r.status_code != 200:
        return f"Error: {_detail(r)}"
    rows = [b for b in r.json() if datetime.fromisoformat(b["start_at"]) > datetime.now()]
    if not rows:
        return "No upcoming bookings for that number."
    return "; ".join(f"id {b['id']}: {b['service']} on {say_time(datetime.fromisoformat(b['start_at']))}" for b in rows)


def _guard(state: dict, tool_call_id: str, change: dict) -> Command | None:
    """Two-step guard: the first call stages the change; it only runs on the caller's very next turn.
    Otherwise (not answered yet, or stale) it re-stages and asks for a fresh yes."""
    msgs, pending = state["messages"], state.get("pending_change")
    if pending and {k: v for k, v in pending.items() if k != "at"} == change and fresh(msgs, pending["at"]):
        return None
    msg = ("Not done yet. Ask the caller to confirm this change in one question, and call the tool again "
           "with the same arguments only after they say yes.")
    return Command(update={"pending_change": {**change, "at": len(msgs)},
                           "messages": [ToolMessage(msg, tool_call_id=tool_call_id)]})


@tool
async def reschedule_booking(
    booking_id: int,
    new_start_at: str,
    phone: str,
    state: Annotated[dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Move a booking to a new free slot. `phone` is the caller's number the booking is under.
    The first call only stages the move: ask the caller, then call again after yes."""
    try:  # normalise so "T12:00" and "T12:00:00" count as the same staged change
        new_start_at = datetime.fromisoformat(new_start_at).isoformat()
    except ValueError:
        return Command(update={"messages": [ToolMessage("new_start_at must be ISO like 2026-12-03T10:00.", tool_call_id=tool_call_id)]})
    phone = _phone(phone)
    change = {"action": "reschedule", "booking_id": booking_id, "new_start_at": new_start_at, "phone": phone}
    if refused := _guard(state, tool_call_id, change):
        return refused
    r = await _http.patch(f"/bookings/{booking_id}", params={"phone": phone}, json={"start_at": new_start_at})
    msg = f"Error: {_detail(r)}" if r.status_code != 200 else \
        f"Moved to {say_time(datetime.fromisoformat(r.json()['start_at']))}."
    return Command(update={"pending_change": None, "messages": [ToolMessage(msg, tool_call_id=tool_call_id)]})


@tool
async def cancel_booking(
    booking_id: int,
    phone: str,
    state: Annotated[dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Cancel a booking. `phone` is the caller's number the booking is under.
    The first call only stages the cancellation: ask the caller, then call again after yes."""
    phone = _phone(phone)
    if refused := _guard(state, tool_call_id, {"action": "cancel", "booking_id": booking_id, "phone": phone}):
        return refused
    r = await _http.delete(f"/bookings/{booking_id}", params={"phone": phone})
    msg = "Cancelled." if r.status_code == 200 else f"Error: {_detail(r)}"
    return Command(update={"pending_change": None, "messages": [ToolMessage(msg, tool_call_id=tool_call_id)]})


@tool
async def search_faq(question: str) -> str:
    """Search the hospital patient guide (fees, doctors, what to bring, insurance, reports, visiting, parking, policies)."""
    from graph.rag import search

    hits = await search(question)
    return "\n---\n".join(hits) if hits else "Nothing in the FAQ about that."


@tool
async def transfer_to_human(reason: str, tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
    """Hand the call to the front desk. ONLY when the caller asks for a person or complains about the hospital;
    never for emergencies (tell them to call 108) or medical questions (offer an appointment).
    `reason` is a short summary for the front desk."""
    msg = "Transfer started. Tell the caller in one short sentence that you are connecting them to the front desk now."
    return Command(update={"transfer": reason, "messages": [ToolMessage(msg, tool_call_id=tool_call_id)]})


@tool
async def end_call(tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
    """End the call when the caller is done or says goodbye. Then say one short goodbye."""
    return Command(update={"ended": True, "messages": [ToolMessage("Call will end after your goodbye.", tool_call_id=tool_call_id)]})


TOOLS = [check_availability, propose_booking, confirm_booking, find_bookings,
         reschedule_booking, cancel_booking, search_faq, transfer_to_human, end_call]
