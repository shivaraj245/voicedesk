import os
from datetime import date, datetime, time, timedelta

os.environ["DATABASE_URL"] = "sqlite:///./test.db"
os.environ.update(LIVEKIT_API_KEY="devkey", LIVEKIT_API_SECRET="secret" * 6, LIVEKIT_PUBLIC_URL="ws://x")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from db import Base, engine  # noqa: E402
from main import app  # noqa: E402


@pytest.fixture()
def client():
    Base.metadata.drop_all(engine)
    with TestClient(app) as c:
        yield c


def next_weekday() -> date:
    d = date.today() + timedelta(days=1)
    return d + timedelta(days=1) if d.weekday() == 6 else d


def slot(h=10):
    return datetime.combine(next_weekday(), time(h)).isoformat()


def book(c, h=10, phone="9876543210", service="dermatology"):
    return c.post("/bookings", json={"name": "Asha", "phone": phone, "service": service, "start_at": slot(h)})


def test_book_then_slot_disappears(client):
    assert book(client).status_code == 201
    day = next_weekday().isoformat()
    slots = client.get("/availability", params={"day": day, "service": "dermatology"}).json()["slots"]
    assert slot(10) not in slots and slot(11) in slots
    other = client.get("/availability", params={"day": day, "service": "cardiology"}).json()["slots"]
    assert slot(10) in other  # capacity is per department


def test_double_booking_refused(client):
    assert book(client).status_code == 201
    assert book(client, phone="9999999999").status_code == 409
    assert book(client, phone="9999999999", service="dental").status_code == 201


def test_cancel_frees_slot_and_reschedule(client):
    b = book(client).json()
    assert client.delete(f"/bookings/{b['id']}").status_code == 200
    assert book(client).status_code == 201  # same slot bookable again
    b2 = client.get("/bookings", params={"phone": "9876543210", "status": "booked"}).json()[0]
    assert client.patch(f"/bookings/{b2['id']}", json={"start_at": slot(12)}).json()["start_at"] == slot(12)


def test_rejects_bad_input(client):
    assert book(client, h=20).status_code == 422  # after closing
    bad = {"name": "A", "phone": "12", "service": "dermatology", "start_at": slot()}
    assert client.post("/bookings", json=bad).status_code == 422


def test_token(client):
    r = client.post("/token", json={"name": "Asha"}).json()
    assert r["room"].startswith("call-") and r["token"].count(".") == 2


def test_call_upsert(client):
    call = {"room": "call-1", "started_at": datetime.now().isoformat()}
    client.put("/calls", json=call)
    client.put("/calls", json={**call, "intent": "book", "cost_inr": 1.5})
    calls = client.get("/calls").json()
    assert len(calls) == 1 and calls[0]["intent"] == "book"


def test_handoff(client):
    auth = ("admin", "admin")
    h = client.post("/handoffs", json={"room": "call-1", "reason": "wants a manager"})
    assert h.status_code == 201 and h.json()["status"] == "waiting"
    assert client.post("/handoffs", json={"room": "call-1", "reason": "again"}).json()["id"] == h.json()["id"]
    assert client.get("/handoffs").status_code == 401
    waiting = client.get("/handoffs", params={"status": "waiting"}, auth=auth).json()
    assert [w["id"] for w in waiting] == [h.json()["id"]]
    r = client.post(f"/handoffs/{h.json()['id']}/accept", auth=auth).json()
    assert r["room"] == "call-1" and r["token"].count(".") == 2
    assert client.post(f"/handoffs/{h.json()['id']}/accept", auth=auth).status_code == 409
    assert client.get("/handoffs", params={"status": "waiting"}, auth=auth).json() == []


def test_admin_needs_auth(client):
    assert client.get("/admin").status_code == 401
    assert client.get("/admin", auth=("admin", "nope")).status_code == 401
    assert client.get("/admin", auth=("admin", "admin")).status_code == 200


def test_offset_time_is_converted_not_500(client):
    r = client.post("/bookings", json={"name": "A", "phone": "9876543210", "service": "dermatology",
                                       "start_at": slot(11) + "+05:30"})
    assert r.status_code in (201, 422)


def test_phone_mismatch_is_404(client):
    b = book(client).json()
    assert client.patch(f"/bookings/{b['id']}", params={"phone": "1111111111"}, json={"start_at": slot(12)}).status_code == 404
    assert client.delete(f"/bookings/{b['id']}", params={"phone": "1111111111"}).status_code == 404
    assert client.delete(f"/bookings/{b['id']}", params={"phone": "9876543210"}).status_code == 200


def test_service_must_finish_by_closing(client):
    assert book(client, h=16, service="health checkup").status_code == 422  # 2-hour checkup at 4pm
    assert book(client, h=15, service="health checkup").status_code == 201  # 3pm-5pm fits
    assert book(client, h=17).status_code == 422  # OPD closes at 5pm
    b = book(client, h=10, service="health checkup").json()
    assert client.patch(f"/bookings/{b['id']}", json={"start_at": slot(16)}).status_code == 422
    day = {"day": next_weekday().isoformat()}
    assert slot(16) in client.get("/availability", params={**day, "service": "ent"}).json()["slots"]
    chk = client.get("/availability", params={**day, "service": "health checkup"}).json()["slots"]
    assert slot(14) in chk and slot(16) not in chk and slot(17) not in chk
    assert client.get("/availability", params={**day, "service": "car wash"}).status_code == 422


def test_token_rate_limited(client, monkeypatch):
    import main
    monkeypatch.setattr(main, "PER_IP_HOUR", 2)
    main._ip_hits.clear()
    codes = [client.post("/token", json={"name": "A"}).status_code for _ in range(3)]
    other = client.post("/token", json={"name": "A"}, headers={"x-forwarded-for": "1.2.3.4"}).status_code
    assert codes == [200, 200, 429] and other == 200
    main._ip_hits.clear()
