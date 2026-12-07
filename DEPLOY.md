# Deploying VoiceDesk on free tiers

```
Browser ──HTTPS──▶ Render (FastAPI: pages + API)  ──▶ Supabase Postgres
   │                       ▲
   └──WebRTC──▶ LiveKit Cloud ◀──▶ Agent (hosted on LiveKit Cloud) ──▶ Groq (STT, LLM, TTS)
                                         └──▶ Qdrant Cloud (knowledge base), Supabase (checkpoints)
```

Deploys come from the `prod` branch: `git switch prod && git merge main && git push`.

| Service | Free plan limits (check the pricing pages, they change) |
|---|---|
| LiveKit Cloud (Build) | 1,000 agent minutes/month, 5 concurrent calls, hard cap |
| Render (free web service) | sleeps after 15 min idle, ~1 min cold start |
| Supabase (free) | 500 MB; project pauses after 7 days without activity |
| Qdrant Cloud (free) | 1 GB cluster |
| Groq (free) | per-minute and per-day rate limits; Orpheus TTS terms accepted once |

## 1. Accounts and secrets

1. **Supabase** → New project → Connect → copy the **Session pooler** URI (IPv4; the direct host is IPv6-only and
   Render can't reach it). Append `?sslmode=require`. The API creates its tables on first start.
2. **Qdrant Cloud** → create a free cluster → copy the cluster URL (`https://…:6333`) and an API key.
3. **LiveKit Cloud** → new project → Settings → Keys: copy the `wss://` URL, API key and secret.
   Install the CLI (`curl -sSL https://get.livekit.io/cli | bash`) and run `lk cloud auth`.
4. **Groq**: the same key as local, with Orpheus terms accepted.

## 2. Seed the knowledge base (from your machine)

```bash
QDRANT_URL=https://<cluster>:6333 QDRANT_API_KEY=<key> \
  .venv-agent/bin/python -m graph.rag graph/faq.md graph/kb/lotus_patient_guide.md
```

## 3. API on Render

Render → New → **Blueprint** → this repo (it reads `render.yaml`, branch `prod`). Fill in `DATABASE_URL`,
`LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`, `LIVEKIT_PUBLIC_URL`. `ADMIN_PASSWORD` is generated; see it under
Environment. Check `https://voicedesk-api.onrender.com/health` (the name may differ if taken).

## 4. Agent on LiveKit Cloud

```bash
cp .env.agent.example .env.agent.prod   # fill in; API_URL = your Render URL
git switch prod
lk agent create --secrets-file .env.agent.prod   # first time: writes livekit.toml, builds ./Dockerfile
lk agent deploy                                  # later deploys
lk agent logs                                    # tail logs
```

The cloud agent uses Groq TTS only. The Kokoro fallback is a local container and isn't deployed.

## 5. Abuse protection already in the code

- `POST /token` (starts a call): 10 per IP per hour, 300 per day (`TOKEN_LIMIT_PER_IP_HOUR`, `TOKEN_LIMIT_PER_DAY`).
  Tokens expire in 10 minutes.
- Calls end after `MAX_CALL_SECONDS` (600).
- Each caller message is capped at 1,000 characters before it reaches the LLM.
- LiveKit's Build plan is a hard cap, so a spike can't create a bill.
