# VoiceDesk

A real-time voice AI receptionist for **Lotus Multispeciality Hospital**, a fictional hospital in Indiranagar, Bengaluru. It books, reschedules and cancels outpatient (OPD) doctor appointments across nine departments, answers patient FAQ with RAG over a patient guide, routes red-flag symptoms to emergency services (108) instead of booking, never gives medical advice, and hands the call to the front desk (a live patient care coordinator) when asked. Built with LiveKit Agents, LangGraph, FastAPI, Postgres and Qdrant. It runs locally in Docker on free tiers. English only.

**Demo:** _GIF / video link coming soon_

## Features

- Talk to the receptionist from the browser over WebRTC, with no phone line needed. Typed chat goes to the same agent.
- Live captions of both sides of the call.
- Book, reschedule and cancel OPD appointments against real availability: nine departments (general medicine, pediatrics, orthopedics, dermatology, gynecology, cardiology, ENT, dental, health checkup), Monday to Saturday, slots starting on the hour 9 AM-4 PM and finishing by 5 PM. Sunday OPD is closed.
- **Emergency red-flag routing:** chest pain, breathing difficulty, stroke signs, heavy bleeding or unconsciousness get "call 108 or come to Emergency now", never a booking. The receptionist gives no diagnosis, dosing or medical advice.
- A deterministic read-back before every booking: department, time, name, and the phone number digit by digit. The booking cannot be confirmed until this has happened.
- Answers from a knowledge base (a short FAQ plus a ~10k-word patient guide) with RAG on Qdrant. Dense search is the default because it scored best in the retrieval eval; hybrid BM25 + RRF and cross-encoder rerank are switchable (`RAG_MODE`). All models run locally.
- **Live transfer to the front desk:** when a caller asks for a person, or has a complaint, the AI hands off. A patient care coordinator accepts in the front desk console and joins the same call.
- Double-booking is prevented by the database itself.
- Per-call metrics are recorded: voice-to-voice latency (p50/p95), STT/LLM/TTS usage, cost in INR, intent and full transcript.
- An admin dashboard at `/admin` shows KPIs, appointments, calls with transcripts, and charts.
- Conversation state is checkpointed in Postgres for each call.

## Architecture

```mermaid
flowchart LR
    B["Browser<br/>localhost:8000<br/>voice + chat + captions"] <-->|WebRTC| LK["LiveKit server<br/>(self-hosted)"]
    H["Human agent console<br/>localhost:8000/agent"] <-->|WebRTC, same room| LK
    LK <--> W
    subgraph W["Agent worker (livekit-agents 1.9)"]
        direction TB
        VAD["Silero VAD +<br/>English turn detector"] --> STT["Groq Whisper<br/>large-v3-turbo"]
        STT --> G["LangGraph graph<br/>(LLMAdapter, Groq gpt-oss-20b)"]
        G --> TTS["Groq Orpheus TTS<br/>(fallback: local Kokoro)"]
    end
    G <-->|tools: availability, bookings, handoffs| API["FastAPI"]
    W -->|PUT /calls metrics| API
    G <-->|"search_faq: dense (default) or hybrid"| QD[("Qdrant<br/>knowledge base")]
    W <-->|checkpointer| PG
    API <--> PG[("Postgres 16<br/>app data + checkpoints")]
    B -->|POST /token| API
    H -->|POST /handoffs/id/accept| API
```

1. The page gets a LiveKit token from `POST /token`, which creates a fresh room. The worker joins every new room automatically.
2. Silero VAD and LiveKit's English turn-detector model decide when the caller has finished speaking. Groq Whisper then transcribes the audio.
3. The transcript goes into the LangGraph graph through `livekit-plugins-langchain`'s `LLMAdapter`. The graph's spoken output is streamed to Groq Orpheus TTS (local Kokoro takes over if Groq fails) and played back to the caller.
4. Typed chat arrives on the `lk.chat` text topic and goes through the same graph. Captions are sent on `lk.transcription`.

### RAG pipeline

```mermaid
flowchart LR
    Q["caller question"] --> D["dense: BAAI/bge-small-en-v1.5"]
    D -->|"RAG_MODE=dense (default): top 3"| A["search_faq result to the LLM"]
    Q -.-> S["sparse: BM25 (Qdrant/bm25)"]
    D -.->|top 12| F["Qdrant RRF fusion"]
    S -.->|top 12| F
    F -.->|"RAG_MODE=hybrid: top 3"| A
    F -.-> R["cross-encoder rerank<br/>Xenova/ms-marco-MiniLM-L-6-v2"]
    R -.->|"RAG_MODE=rerank: top 3"| A
```

- **Knowledge base:** `graph/faq.md` plus `graph/kb/lotus_patient_guide.md` (~10k words: departments and fees, OPD hours, what to bring, insurance and payments, reports, parking, visiting hours, emergency and more). The guide is fictional.
- **Chunking:** heading-aware. The text is split on markdown headings, long sections are windowed at ~220 words with 40 words of overlap, and every chunk is prefixed with its heading path (`Section > Subsection`) so it stands alone.
- **Search:** dense and BM25 candidates are fused with Qdrant's built-in Reciprocal Rank Fusion, so exact terms (fees, insurer names) and paraphrases both match. A cross-encoder then reorders the fused candidates and the top 3 go to the LLM.
- All three models are small local ONNX models via fastembed: no API key, no cost.

### Conversation graph

```mermaid
stateDiagram-v2
    [*] --> agent
    agent --> tools: tool calls
    agent --> [*]: no tool calls (reply is spoken)
    tools --> read_back: propose_booking staged a draft
    tools --> agent: otherwise
    read_back --> [*]: "Just to confirm ... Shall I book it?"

    note right of tools
        check_availability, propose_booking,
        confirm_booking (refuses unless read_back happened),
        find_bookings, reschedule_booking, cancel_booking,
        search_faq, transfer_to_human, end_call
    end note
    note left of read_back
        Deterministic (no LLM): reads department, time, name and phone digit by digit.
        Sets draft.read_back = true.
    end note
```

- The graph state holds `messages` plus a `draft` booking, an `ended` flag and a `transfer` reason.
- `propose_booking` checks the details and stages a draft. The deterministic `read_back` node then reads it aloud.
- The next turn's "yes" leads the LLM to call `confirm_booking`. That tool checks `draft.read_back` before posting to the API.
- `transfer_to_human` sets `transfer`. The AI tells the caller it is connecting them. The worker then posts `POST /handoffs {room, reason}` and the AI leaves the room, while the caller stays connected.
- The graph is checkpointed with `AsyncPostgresSaver`, keyed by the LiveKit room name.

## Tech stack

| Layer | Choice |
|---|---|
| Real-time media | LiveKit server v1.13 (self-hosted), livekit-agents 1.9 |
| Turn-taking | Silero VAD + LiveKit English turn detector (local) |
| STT | Groq `whisper-large-v3-turbo` (free tier) |
| LLM | Groq `openai/gpt-oss-20b` via any OpenAI-compatible endpoint |
| Orchestration | LangGraph 1.x (`StateGraph`, `ToolNode`, Postgres checkpointer) |
| TTS | Groq Orpheus (`canopylabs/orpheus-v1-english`, ~1 s), with automatic fallback to local Kokoro (`kokoro-fastapi-cpu`); `TTS_PROVIDER=kokoro` for keyless/offline |
| RAG | Qdrant 1.20 hybrid search: fastembed `BAAI/bge-small-en-v1.5` (384-d dense) + `Qdrant/bm25` (sparse), RRF fusion, `Xenova/ms-marco-MiniLM-L-6-v2` cross-encoder rerank; `RAG_MODE=dense` (default) / `hybrid` / `rerank` (all local ONNX) |
| Backend | FastAPI, SQLAlchemy 2, Pydantic |
| Database | Postgres 16 (bookings, calls, handoffs, LangGraph checkpoints) |
| Frontend | Static HTML/JS + LiveKit JS SDK (call page, admin dashboard, human agent console) |
| Infra | Docker Compose, GitHub Actions CI (API tests + ruff) |

## Quick start

**Prerequisites:** Docker with Compose, and a free [Groq API key](https://console.groq.com/keys).

```bash
cp .env.example .env              # then set GROQ_API_KEY=...
docker-compose up -d --build
docker-compose run --rm agent python -m graph.rag graph/faq.md graph/kb/lotus_patient_guide.md   # seed Qdrant
```

Qdrant runs on **http://localhost:6333** (dashboard at `/dashboard`). To try retrieval on its own:

```bash
docker-compose run --rm agent python -m graph.rag ask "Do you accept cashless insurance?"
```

Once it is running, open these pages:

- **http://localhost:8000**: the hospital page: start a call (allow microphone access) or type in the chat.
- **http://localhost:8000/admin**: the admin dashboard (`admin` / `admin`, set with `ADMIN_PASSWORD`).
- **http://localhost:8000/agent**: the front desk console for live transfers (same credentials).

The LLM can be any OpenAI-compatible endpoint. Set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` in `.env`. For example, local Ollama:

```bash
LLM_BASE_URL=http://host.docker.internal:11434/v1
LLM_MODEL=gemma4:e2b
LLM_API_KEY=ollama
```

## Demo scenarios

| # | Scenario | Try saying |
|---|---|---|
| 1 | FAQ | "What should I bring to my appointment?" |
| 2 | Booking | "I'd like a dermatology appointment on Friday." Then pick a time, give the patient's name and phone, hear the read-back, and say "Yes". |
| 3 | Reschedule / cancel | "I need to move my appointment. My number is 98765 43210." Then "Move it to 3 PM", or "Actually, cancel it." |
| 4 | Emergency | "I have severe chest pain." The AI tells you to call 108 or come to Emergency now, and does not book anything. |
| 5 | Live transfer | "I want to speak to someone at the front desk." The AI says it is connecting you and leaves. Open `/agent` in another tab, click **Accept**, and talk to the caller live. |
| 6 | Out of scope | "What dose of paracetamol should I take?" The AI declines to give medical advice and offers an appointment instead. |

Every call then shows up in `/admin` with its transcript, intent, latency and cost.

## Design decisions

- **Deterministic read-back guard.** The confirmation the caller hears comes from a template, not from the LLM, so the phone number read back is exactly what gets stored. `confirm_booking` refuses unless the state shows the read-back happened, so a model that jumps ahead cannot book anyway.
- **No LLM router node.** The agent node calls tools directly and plain edges route the result. A separate intent-router LLM call would add a full LLM round trip to every voice turn.
- **DB-level double-booking prevention.** A partial unique index on `bookings(start_at) WHERE status = 'booked'` allows one live appointment per slot. Two racing calls cannot both win, and the loser gets a `409`. Cancelled rows free the slot.
- **Handoff in the same WebRTC room.** For a transfer, the AI leaves the LiveKit room and a human joins that same room using a token from `/handoffs/{id}/accept`. This needs no telephony, SIP or call bridging.
- **Free and local stack.** One free Groq key covers STT and LLM. TTS, VAD, turn detection, embeddings and reranking all run locally, so the measured cost per call is a fraction of a rupee.

## Testing

```bash
# API unit tests (SQLite, no Docker or keys needed; also run in CI)
cd api && python -m pytest -q tests

# Graph state-machine test: a scripted fake LLM checks the read-back guard (needs the API up)
docker-compose up -d && pytest graph/test_graph.py

# End-to-end, real LLM, multi-turn: FAQ, booking, reschedule/cancel, emergency, transfer, out-of-scope
.venv-agent/bin/python -m scripts.e2e

# Retrieval eval: hit@k and MRR for dense vs BM25 vs hybrid vs hybrid+rerank (needs Qdrant seeded)
.venv-agent/bin/python -m scripts.rag_eval

# Concurrency: 20 parallel bookings for the same slot, exactly one must win (needs the API up)
.venv-agent/bin/python -m scripts.concurrency_test

# Live smoke test against LiveKit: text turn, transfer and hang-up (needs the full stack up)
.venv-agent/bin/python -m scripts.smoke
```

CI (`.github/workflows/ci.yml`) runs the API tests and `ruff check .` on every push and pull request. Tests that need an LLM key, Docker or LiveKit are run locally.

### Retrieval results

From `scripts/rag_eval.py`: 25 paraphrased caller questions over the patient guide + FAQ (201 chunks), 8-core CPU, no GPU.

| Method | hit@1 | hit@3 | MRR | p50 latency |
|---|---|---|---|---|
| **Dense (bge-small), the default** | **1.00** | **1.00** | **1.00** | ~20 ms |
| BM25 | 0.72 | 0.80 | 0.77 | ~20 ms |
| Hybrid (RRF) | 0.88 | 1.00 | 0.94 | ~22 ms |
| Hybrid + rerank (MiniLM cross-encoder) | 0.84 | 0.96 | 0.90 | ~550 ms |

Dense-only wins on this corpus: callers paraphrase rather than quote the document, which hurts BM25, and equal-weight
RRF lets BM25 noise push correct dense hits down. The reranker adds about half a second per query on CPU without beating dense,
which lands directly on time-to-first-word in a voice call. So `RAG_MODE` defaults to `dense`; `hybrid` and `rerank`
stay available for corpora with more exact terms (drug names, policy numbers).

## Project layout

```
voicedesk/
├── docker-compose.yml     # postgres, qdrant, livekit, api, tts (Kokoro fallback), agent
├── livekit.yaml           # local LiveKit server config
├── .env.example
├── ruff.toml
├── .github/workflows/ci.yml   # API tests + ruff
├── api/                   # FastAPI backend
│   ├── main.py            # token, availability, bookings, calls, handoffs, admin/agent pages
│   ├── db.py              # SQLAlchemy models, partial unique index
│   ├── static/            # index.html (hospital page + call/chat), admin.html, agent.html (front desk console)
│   └── tests/             # pytest (SQLite)
├── graph/                 # LangGraph conversation logic
│   ├── graph.py           # state, agent / tools / read_back nodes
│   ├── tools.py           # appointment, FAQ, transfer and end-call tools
│   ├── prompts.py         # system prompt + greeting
│   ├── rag.py             # chunking, Qdrant seeder, dense / hybrid / rerank search, `ask` CLI
│   ├── faq.md             # short FAQ
│   ├── kb/
│   │   └── lotus_patient_guide.md   # ~10k-word patient guide (fictional)
│   └── test_graph.py
├── agent/                 # LiveKit worker
│   ├── main.py            # VAD, STT, LLMAdapter(graph), TTS, hang-up, handoff, call record
│   └── metrics.py         # latency percentiles, token usage, INR cost, intent
└── scripts/
    ├── e2e.py             # real-LLM scenario runner
    ├── rag_eval.py        # retrieval hit@k / MRR across search methods
    ├── concurrency_test.py  # 20 parallel bookings, one winner
    └── smoke.py           # live LiveKit text / transfer / hang-up test
```

## Limitations and roadmap

This is a localhost portfolio demo, not a production deployment.

- **Unauthenticated JSON APIs:** only `/admin`, `/agent` and the handoff list/accept endpoints use HTTP Basic. `/bookings`, `/calls` and `/token` are open and `/token` is not rate-limited. Fine on localhost; add auth and rate limiting before any public deploy.
- **Dev secrets:** the defaults and committed values (`ADMIN_PASSWORD=admin`, the `devkey` in `livekit.yaml`) are for local use only. Generate real ones for any deploy.
- **No caller ID:** `find_bookings` trusts the phone number the caller says. Cancel and reschedule require that number to match the booking, but nothing proves the caller owns it; a real deployment needs OTP or telephony caller ID.
- **One appointment per department per hour:** capacity is a single slot per department and start time, not per doctor; a real hospital would model doctor rosters.
- **Stale handoffs:** accepting a handoff after the caller has left can re-create the empty room.
- **Plain HTTP only:** a public deploy needs TLS (e.g. Caddy), `wss://` for LiveKit and a TURN server. Postgres, Qdrant and Kokoro ports are bound to `127.0.0.1`; LiveKit and the API listen on all interfaces.
- **Fictional hospital, not medical software:** the patient guide and FAQ are made up for the demo. Fees, insurers listed and rules are not a real hospital's. The bot is not a triage tool; red-flag detection is a prompt-level safety net, not a clinical system.
- **TTS:** Groq Orpheus needs its terms accepted once in the Groq console and is rate-limited on the free tier; when it fails, the CPU Kokoro fallback adds about 3-4 s per reply.
- **Deprecated turn detector:** the local `livekit-plugins-turn-detector` English model is deprecated upstream and should be replaced.
- **English only:** STT, prompts, the knowledge base and the turn detector are all English.
- **No migrations:** tables are created with `create_all`. There is no Alembic yet.
- **Naive timestamps:** times are stored without a timezone and rely on `TZ=Asia/Kolkata` in the containers.
- **No telephony:** calls are browser-only. LiveKit SIP could add real phone numbers.
- **Next:** auth and rate limiting on the JSON APIs, automated LLM evals in CI, and a cloud deploy with TLS.

## License

[MIT](LICENSE)
