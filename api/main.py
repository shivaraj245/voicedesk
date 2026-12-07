import os
import secrets
import time as clock
import uuid
from collections import defaultdict, deque
from typing import Literal
from contextlib import asynccontextmanager
from datetime import date, datetime, time, timedelta

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from livekit import api as lk
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from db import Booking, Call, Handoff, Session, init_db

# OPD departments -> appointment length in hours. Emergency is 24/7 and never booked here.
SERVICES = {d: 1 for d in ("general medicine", "pediatrics", "orthopedics", "dermatology", "gynecology",
                           "cardiology", "ent", "dental")} | {"health checkup": 2}
OPEN_HOUR, CLOSE_HOUR = 9, 17  # OPD slots start on the hour, Mon-Sat, must finish by 5pm


@asynccontextmanager
async def lifespan(_):
    init_db()
    yield


app = FastAPI(title="VoiceDesk API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:3000").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


class TokenIn(BaseModel):
    name: str = Field("Guest", max_length=50)
    mode: Literal["voice", "chat"] = "voice"  # the agent reads it from the room-name prefix


def _naive_local(v: datetime) -> datetime:
    # Slots are stored as naive business-local time; an offset like +05:30 is converted, not a 500.
    return v.astimezone().replace(tzinfo=None) if v.tzinfo else v


class BookingIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    phone: str = Field(pattern=r"^\+?\d{10,15}$")
    service: str
    start_at: datetime

    @field_validator("start_at")
    @classmethod
    def _local(cls, v: datetime) -> datetime:
        return _naive_local(v)


class RescheduleIn(BaseModel):
    start_at: datetime

    @field_validator("start_at")
    @classmethod
    def _local(cls, v: datetime) -> datetime:
        return _naive_local(v)


class HandoffIn(BaseModel):
    room: str = Field(min_length=1, max_length=100)
    reason: str = Field("", max_length=300)


class CallIn(BaseModel):
    room: str
    started_at: datetime
    ended_at: datetime | None = None
    intent: str | None = None
    transcript: list = []
    metrics: dict = {}
    cost_inr: float = 0.0


@app.get("/", include_in_schema=False)
def call_page():
    return FileResponse("static/index.html")


def _admin(cred: HTTPBasicCredentials = Depends(HTTPBasic())) -> None:
    ok_user = secrets.compare_digest(cred.username.encode(), b"admin")
    ok_pass = secrets.compare_digest(cred.password.encode(), os.getenv("ADMIN_PASSWORD", "admin").encode())
    if not (ok_user and ok_pass):
        raise HTTPException(401, "Bad credentials", headers={"WWW-Authenticate": "Basic"})


# ponytail: only the page is gated; the JSON APIs stay open (the agent and landing page use them).
@app.get("/admin", include_in_schema=False, dependencies=[Depends(_admin)])
def admin_page():
    return FileResponse("static/admin.html")


@app.get("/agent", include_in_schema=False, dependencies=[Depends(_admin)])
def agent_page():
    return FileResponse("static/agent.html")


@app.get("/health")
def health():
    return {"ok": True}


# Each /token starts an AI call (Groq + LiveKit minutes), so cap it per IP and per day to protect free quotas.
# ponytail: in-memory, one API instance; move to Redis/Postgres if the API ever runs on more than one instance.
PER_IP_HOUR = int(os.getenv("TOKEN_LIMIT_PER_IP_HOUR", "10"))
PER_DAY = int(os.getenv("TOKEN_LIMIT_PER_DAY", "300"))
_ip_hits: dict[str, deque] = defaultdict(deque)
_day_hits: deque = deque()


def _hit(q: deque, limit: int, window: float, now: float) -> bool:
    while q and q[0] <= now - window:
        q.popleft()
    if len(q) >= limit:
        return False
    q.append(now)
    return True


def _client_ip(request: Request) -> str:
    # Behind Render's proxy the real client is the last X-Forwarded-For hop (earlier hops are client-supplied).
    fwd = request.headers.get("x-forwarded-for")
    return fwd.split(",")[-1].strip() if fwd else request.client.host


@app.post("/token")
def token(body: TokenIn, request: Request):
    """LiveKit access token for a new room; the agent worker auto-joins every new room."""
    now = clock.monotonic()
    if not _hit(_ip_hits[_client_ip(request)], PER_IP_HOUR, 3600, now):
        raise HTTPException(429, "Too many calls from your network. Please try again in an hour.")
    if not _hit(_day_hits, PER_DAY, 86400, now):
        raise HTTPException(429, "The demo has reached today's call limit. Please try again tomorrow.")
    prefix = "chat" if body.mode == "chat" else "call"
    return _join(f"{prefix}-{uuid.uuid4().hex[:8]}", f"user-{uuid.uuid4().hex[:6]}", body.name)


def _join(room: str, identity: str, name: str) -> dict:
    jwt = (
        lk.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
        .with_identity(identity)
        .with_name(name)
        .with_grants(lk.VideoGrants(room_join=True, room=room))
        .with_ttl(timedelta(minutes=10))  # must join within 10 min; can't be stockpiled
        .to_jwt()
    )
    return {"url": os.environ["LIVEKIT_PUBLIC_URL"], "room": room, "token": jwt}


@app.get("/services")
def services():
    return [{"name": n, "hours": h} for n, h in SERVICES.items()]


def _taken(s, day: date, service: str) -> set[datetime]:
    start = datetime.combine(day, time())
    rows = s.scalars(
        select(Booking.start_at).where(
            Booking.status == "booked",
            Booking.service == service,
            Booking.start_at >= start,
            Booking.start_at < start + timedelta(days=1),
        )
    )
    return set(rows)


def _check_slot(start_at: datetime, service: str) -> None:
    if start_at.weekday() == 6 or not (OPEN_HOUR <= start_at.hour < CLOSE_HOUR) or start_at.minute:
        raise HTTPException(422, "OPD slots are on the hour, 9am-5pm, Monday to Saturday")
    if start_at.hour + SERVICES[service] > CLOSE_HOUR:
        raise HTTPException(422, f"A {service} appointment takes {SERVICES[service]} hours and must finish by 5pm")
    if start_at < datetime.now():
        raise HTTPException(422, "That time is in the past")


def _hours(service: str) -> int:
    if service not in SERVICES:
        raise HTTPException(422, f"Unknown service; choose one of {list(SERVICES)}")
    return SERVICES[service]


# ponytail: one appointment per department per start hour; a 2-hour checkup doesn't block its 2nd hour. Add range checks with per-doctor capacity.
@app.get("/availability")
def availability(day: date, service: str):
    """Free start times for a department that finish by closing."""
    last = CLOSE_HOUR - _hours(service)
    if day.weekday() == 6:
        return {"day": day, "slots": []}
    with Session() as s:
        taken = _taken(s, day, service)
    now = datetime.now()
    slots = [
        datetime.combine(day, time(h))
        for h in range(OPEN_HOUR, last + 1)
        if datetime.combine(day, time(h)) not in taken and datetime.combine(day, time(h)) > now
    ]
    return {"day": day, "slots": slots}


@app.post("/bookings", status_code=201)
def create_booking(body: BookingIn):
    _hours(body.service)
    _check_slot(body.start_at, body.service)
    with Session() as s:
        b = Booking(**body.model_dump())
        s.add(b)
        try:
            s.commit()
        except IntegrityError:
            raise HTTPException(409, "That slot was just taken")
        return b


@app.get("/bookings")
def list_bookings(phone: str | None = None, status: str | None = None):
    q = select(Booking).order_by(Booking.start_at)
    if phone:
        q = q.where(Booking.phone == phone)
    if status:
        q = q.where(Booking.status == status)
    with Session() as s:
        return list(s.scalars(q))


def _get(s, booking_id: int, phone: str | None) -> Booking:
    # `phone` scopes the agent to the caller's own bookings; the admin page omits it.
    b = s.get(Booking, booking_id)
    if not b or b.status != "booked" or (phone and b.phone != phone):
        raise HTTPException(404, "No active booking with that id")
    return b


@app.patch("/bookings/{booking_id}")
def reschedule(booking_id: int, body: RescheduleIn, phone: str | None = None):
    with Session() as s:
        b = _get(s, booking_id, phone)
        _check_slot(body.start_at, b.service)
        b.start_at = body.start_at
        try:
            s.commit()
        except IntegrityError:
            raise HTTPException(409, "That slot was just taken")
        return b


@app.delete("/bookings/{booking_id}")
def cancel(booking_id: int, phone: str | None = None):
    with Session() as s:
        b = _get(s, booking_id, phone)
        b.status = "cancelled"
        s.commit()
        return b


@app.post("/handoffs", status_code=201)
def create_handoff(body: HandoffIn):
    """The agent worker asks for a human; idempotent per room."""
    with Session() as s:
        h = s.scalar(select(Handoff).where(Handoff.room == body.room))
        if not h:
            h = Handoff(**body.model_dump())
            s.add(h)
            try:
                s.commit()
            except IntegrityError:  # lost a race with the same room
                s.rollback()
                h = s.scalar(select(Handoff).where(Handoff.room == body.room))
        return h


@app.get("/handoffs", dependencies=[Depends(_admin)])
def list_handoffs(status: str | None = None):
    q = select(Handoff).order_by(Handoff.created_at.desc(), Handoff.id.desc())
    if status:
        q = q.where(Handoff.status == status)
    with Session() as s:
        return list(s.scalars(q))


@app.post("/handoffs/{handoff_id}/accept", dependencies=[Depends(_admin)])
def accept_handoff(handoff_id: int):
    with Session() as s:
        # Conditional UPDATE: of two simultaneous accepts, exactly one wins.
        won = s.execute(update(Handoff).where(Handoff.id == handoff_id, Handoff.status == "waiting")
                        .values(status="accepted", accepted_at=datetime.now())).rowcount
        s.commit()
        h = s.get(Handoff, handoff_id)
        if not h:
            raise HTTPException(404, "No handoff with that id")
        if not won:
            raise HTTPException(409, "Already accepted")
        return _join(h.room, f"human-{uuid.uuid4().hex[:6]}", "Team member")


@app.put("/calls")
def upsert_call(body: CallIn):
    """The agent writes the call record at start and again at hang-up (same room = same row)."""
    with Session() as s:
        c = s.scalar(select(Call).where(Call.room == body.room)) or Call(room=body.room)
        for k, v in body.model_dump().items():
            setattr(c, k, v)
        s.add(c)
        s.commit()
        return c


@app.get("/calls")
def list_calls(limit: int = 50):
    with Session() as s:
        return list(s.scalars(select(Call).order_by(Call.started_at.desc()).limit(limit)))
