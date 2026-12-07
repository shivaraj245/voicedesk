"""Functional test of VoiceDesk pages + HTTP APIs against a running stack.

Run: .venv-agent/bin/python -m scripts.functional_test   (BASE_URL / ADMIN_PASSWORD env override defaults)
Leaves behind only rows the API cannot delete: one handoff and one call row per run (rooms prefixed "ftest-").
"""

import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import uuid
from datetime import date, datetime, timedelta

import httpx

BASE = os.getenv("BASE_URL", "http://localhost:8000")
AUTH = ("admin", os.getenv("ADMIN_PASSWORD", "admin"))
c = httpx.Client(base_url=BASE, timeout=15)
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, bool(ok), "" if ok else detail))
    return ok


def show(r: httpx.Response) -> str:
    body = r.text if r.content else ""
    return f"{r.request.method} {r.request.url.path}{'?' + r.request.url.query.decode() if r.request.url.query else ''} -> {r.status_code} {body[:300]}"


def jwt_payload(tok: str) -> dict:
    p = tok.split(".")[1]
    return json.loads(base64.urlsafe_b64decode(p + "=" * (-len(p) % 4)))


# ---------- pages ----------
def pages() -> dict[str, str]:
    html = {}
    r = c.get("/")
    html["/"] = r.text
    check("GET / 200", r.status_code == 200, show(r))
    check("/ has data-start=chat", 'data-start="chat"' in r.text)
    check("/ has data-start=voice (call)", 'data-start="voice"' in r.text)
    check("/ has livekit-client script", re.search(r'<script[^>]+src="[^"]*livekit-client[^"]*"', r.text) is not None)
    for p in ("/admin", "/agent"):
        r = c.get(p)
        check(f"GET {p} no auth 401", r.status_code == 401, show(r))
        r = c.get(p, auth=("admin", "wrong-password"))
        check(f"GET {p} wrong pw 401", r.status_code == 401, show(r))
        r = c.get(p, auth=AUTH)
        check(f"GET {p} admin 200", r.status_code == 200, show(r))
        html[p] = r.text

    urls = set()
    for text in html.values():
        urls |= set(re.findall(r'<script[^>]+src="(https?://[^"]+)"', text))
        urls |= set(re.findall(r'<link[^>]+href="(https?://[^"]+)"[^>]*rel="stylesheet"', text))
        urls |= set(re.findall(r'<link[^>]+rel="stylesheet"[^>]*href="(https?://[^"]+)"', text))
    for u in sorted(urls):
        try:
            r = httpx.get(u, timeout=20, follow_redirects=True)
            check(f"external {u[:70]}", r.status_code == 200, f"{r.status_code}")
        except httpx.HTTPError as e:
            check(f"external {u[:70]}", False, repr(e))

    for p, text in html.items():
        scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", text, re.DOTALL)
        check(f"{p} has inline script", bool(scripts))
        for i, js in enumerate(scripts):
            with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
                f.write(js)
            out = subprocess.run(["node", "--check", f.name], capture_output=True, text=True, check=False)
            os.unlink(f.name)
            check(f"node --check {p} script#{i}", out.returncode == 0, out.stderr.strip()[:300])
    return html


# ---------- token ----------
def token():
    for body, prefix in (({}, "call-"), ({"mode": "chat"}, "chat-")):
        r = c.post("/token", json=body)
        if not check(f"POST /token {body} 200", r.status_code == 200, show(r)):
            continue
        d = r.json()
        check(f"token {body} room starts {prefix}", d["room"].startswith(prefix), show(r))
        parts = d["token"].split(".")
        check(f"token {body} JWT 3 parts", len(parts) == 3, d["token"][:60])
        g = jwt_payload(d["token"]).get("video", {})
        check(f"token {body} grant room matches", g.get("room") == d["room"] and g.get("roomJoin"), str(g))
    r = c.post("/token", json={"mode": "bogus"})
    check("POST /token mode=bogus 422", r.status_code == 422, show(r))


# ---------- bookings ----------
def slots(day: date) -> list[str]:
    r = c.get("/availability", params={"day": day.isoformat(), "service": "dental"})
    r.raise_for_status()
    return [s[:19] for s in r.json()["slots"]]


def booking_body(start: str, **kw) -> dict:
    return {"name": "FTest", "phone": "+919999900000", "service": "dental", "start_at": start} | kw


def bookings(cleanup: list[int]):
    # first non-Sunday 3-7 days ahead with >=2 free slots (other test suites may have filled some days)
    days = [date.today() + timedelta(days=n) for n in range(3, 8)]
    day = next((d for d in days if d.weekday() != 6 and len(slots(d)) >= 2), days[0])
    free = slots(day)
    if not check(f"availability {day} has >=2 free slots", len(free) >= 2, str(free)):
        return
    a, b = free[0], free[-1]

    r = c.post("/bookings", json=booking_body(a))
    if not check("book free slot 201", r.status_code == 201, show(r)):
        return
    bid = r.json()["id"]
    cleanup.append(bid)
    check("booked slot gone from availability", a not in slots(day))

    r = c.post("/bookings", json=booking_body(a, phone="+919999900001"))
    check("book taken slot 409", r.status_code == 409, show(r))

    r = c.patch(f"/bookings/{bid}", json={"start_at": b})
    check("reschedule 200", r.status_code == 200 and r.json()["start_at"][:19] == b, show(r))
    s = slots(day)
    check("after reschedule: old slot back, new gone", a in s and b not in s, str(s))

    r = c.delete(f"/bookings/{bid}")
    check("cancel 200", r.status_code == 200 and r.json()["status"] == "cancelled", show(r))
    cleanup.remove(bid)
    check("after cancel: slot back", b in slots(day))

    r = c.delete(f"/bookings/{bid}")
    check("cancel already-cancelled 404", r.status_code == 404, show(r))
    r = c.patch(f"/bookings/{bid}", json={"start_at": a})
    check("reschedule cancelled 404", r.status_code == 404, show(r))
    r = c.delete("/bookings/999999999")
    check("cancel missing id 404", r.status_code == 404, show(r))
    r = c.patch("/bookings/999999999", json={"start_at": a})
    check("reschedule missing id 404", r.status_code == 404, show(r))

    sunday = day + timedelta(days=(6 - day.weekday()) % 7)
    bad = {
        "past time": booking_body((datetime.now() - timedelta(days=1)).replace(hour=10, minute=0, second=0, microsecond=0).isoformat()),
        "Sunday": booking_body(f"{sunday}T10:00:00"),
        "20:00": booking_body(f"{day}T20:00:00"),
        "minute 30": booking_body(f"{day}T10:30:00"),
        "unknown service": booking_body(f"{day}T10:00:00", service="window washing"),
        "bad phone": booking_body(f"{day}T10:00:00", phone="12ab"),
    }
    for name, body in bad.items():
        r = c.post("/bookings", json=body)
        check(f"book {name} 422", r.status_code == 422, show(r))
        if r.status_code == 201:
            cleanup.append(r.json()["id"])

    # +05:30 offset: accepted (201) or 422, never 500. Use a free slot so a 201 is possible.
    free = slots(day)
    r = c.post("/bookings", json=booking_body(f"{free[0]}+05:30"))
    check("book ISO +05:30 -> 201|422", r.status_code in (201, 422), show(r))
    if r.status_code == 201:
        cleanup.append(r.json()["id"])
        check("+05:30 stored as business-local wall time", r.json()["start_at"][:19] == free[0], show(r))
    r = c.post("/bookings", json=booking_body(f"{free[0]}Z"))
    check("book ISO Z offset -> 201|422", r.status_code in (201, 422), show(r))
    if r.status_code == 201:
        cleanup.append(r.json()["id"])


# ---------- handoffs ----------
def handoffs():
    room = f"ftest-{uuid.uuid4().hex[:8]}"
    r1 = c.post("/handoffs", json={"room": room, "reason": "functional test"})
    check("POST /handoffs 201", r1.status_code == 201, show(r1))
    r2 = c.post("/handoffs", json={"room": room, "reason": "again"})
    check("POST /handoffs idempotent (same id)", r2.status_code in (200, 201) and r2.json().get("id") == r1.json().get("id"), show(r2))
    hid = r1.json()["id"]

    r = c.get("/handoffs")
    check("GET /handoffs no auth 401", r.status_code == 401, show(r))
    r = c.get("/handoffs", auth=AUTH)
    check("GET /handoffs auth lists it", r.status_code == 200 and any(h["id"] == hid for h in r.json()), show(r))
    r = c.get("/handoffs", params={"status": "waiting"}, auth=AUTH)
    check("GET /handoffs?status=waiting has it", r.status_code == 200 and any(h["id"] == hid for h in r.json()), show(r))

    r = c.post(f"/handoffs/{hid}/accept")
    check("accept no auth 401", r.status_code == 401, show(r))
    r = c.post(f"/handoffs/{hid}/accept", auth=AUTH)
    if check("accept 200", r.status_code == 200, show(r)):
        d = r.json()
        p = jwt_payload(d["token"])
        check("accept token room matches", d["room"] == room and p.get("video", {}).get("room") == room, str(p))
        check("accept identity starts human-", p.get("sub", "").startswith("human-"), str(p))
    r = c.post(f"/handoffs/{hid}/accept", auth=AUTH)
    check("second accept 409", r.status_code == 409, show(r))
    r = c.post("/handoffs/999999999/accept", auth=AUTH)
    check("accept missing id 404", r.status_code == 404, show(r))


# ---------- calls ----------
def calls():
    room = f"ftest-{uuid.uuid4().hex[:8]}"
    t0 = datetime.now().replace(microsecond=0)
    r = c.put("/calls", json={"room": room, "started_at": t0.isoformat()})
    check("PUT /calls create 200", r.status_code == 200, show(r))
    id1 = r.json().get("id")
    r = c.put("/calls", json={"room": room, "started_at": t0.isoformat(), "ended_at": (t0 + timedelta(minutes=2)).isoformat(),
                              "intent": "book", "transcript": [{"role": "user", "text": "hi"}], "cost_inr": 1.5})
    check("PUT /calls upsert same id", r.status_code == 200 and r.json().get("id") == id1, show(r))
    check("PUT /calls fields updated", r.json().get("intent") == "book" and r.json().get("cost_inr") == 1.5, show(r))

    r = c.get("/calls", params={"limit": 500})
    rows = r.json()
    check("GET /calls 200", r.status_code == 200, show(r))
    check("GET /calls one row for room", sum(x["room"] == room for x in rows) == 1, f"{sum(x['room'] == room for x in rows)} rows")
    starts = [x["started_at"] for x in rows]
    check("GET /calls newest first", starts == sorted(starts, reverse=True), str(starts[:5]))
    r = c.get("/calls", params={"limit": 1})
    check("GET /calls?limit=1 -> 1 row", r.status_code == 200 and len(r.json()) == 1, show(r))
    r = c.get("/calls", params={"limit": 2})
    check("GET /calls?limit=2 -> <=2 rows", r.status_code == 200 and len(r.json()) <= 2, show(r))


# ---------- admin/agent data paths ----------
def data_paths(html: dict[str, str]):
    for p in ("/admin", "/agent"):
        # literal-URL GETs: fetch("/x") and the admin get("/x") helper; templated/POST/DELETE ones are covered above
        for m in re.finditer(r'\b(fetch|get)\(\s*["\'`]([^"\'`$]+)["\'`]\s*(,[^)]*)?\)', html[p]):
            url, opts = m.group(2), m.group(3) or ""
            if not url.startswith("/") or "method" in opts:
                continue
            r = c.get(url, auth=AUTH)
            try:
                r.json()
                ok = r.status_code == 200
            except ValueError:
                ok = False
            check(f"{p} data GET {url} 200 JSON", ok, show(r))


def main() -> int:
    cleanup: list[int] = []
    try:
        html = pages()
        token()
        bookings(cleanup)
        handoffs()
        calls()
        data_paths(html)
    except Exception as e:  # a crash is a failure, not a traceback-and-leak
        check("unexpected exception", False, repr(e))
    finally:
        for bid in cleanup:
            r = c.delete(f"/bookings/{bid}")
            check(f"cleanup cancel booking {bid}", r.status_code == 200, show(r))

    w = max(len(n) for n, _, _ in results)
    for n, ok, d in results:
        print(f"{'PASS' if ok else 'FAIL'}  {n:<{w}}  {d}")
    fails = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - fails}/{len(results)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
