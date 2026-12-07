"""Per-call latency, token usage and INR cost for the /calls record."""

from statistics import quantiles

from langchain_core.callbacks import AsyncCallbackHandler
from livekit.agents.metrics import STTModelUsage, TTSModelUsage

# ponytail: prices hardcoded from Groq's published USD list (whisper $0.04/audio-hr,
# gpt-oss-20b $0.075/$0.30 per 1M tokens); update when Groq reprices. TTS is local Kokoro, so 0
# (Groq Orpheus was $22/1M chars = 1870 INR if it comes back).
USD_INR = 85
STT_INR_PER_AUDIO_HOUR = 0.04 * USD_INR
LLM_INR_PER_1M_INPUT = 0.075 * USD_INR
LLM_INR_PER_1M_OUTPUT = 0.30 * USD_INR
TTS_INR_PER_1M_CHARS = 0.0

BOOKING_TOOLS = {"check_availability", "propose_booking", "confirm_booking",
                 "find_bookings", "reschedule_booking", "cancel_booking"}


class TokenUsage(AsyncCallbackHandler):
    """Sums token usage of every chat-model call made inside the LangGraph graph.

    LiveKit only sees the LLMAdapter stream, so its LLM metrics carry no tokens.
    """

    def __init__(self):
        self.input_tokens = self.output_tokens = 0

    async def on_llm_end(self, response, **kwargs):
        for gens in response.generations:
            for g in gens:
                u = getattr(getattr(g, "message", None), "usage_metadata", None)
                if u:
                    self.input_tokens += u.get("input_tokens", 0)
                    self.output_tokens += u.get("output_tokens", 0)
                    return
        u = (response.llm_output or {}).get("token_usage") or {}
        self.input_tokens += u.get("prompt_tokens", 0)
        self.output_tokens += u.get("completion_tokens", 0)


def _pct_ms(xs: list[float]) -> dict:
    if not xs:
        return {"p50_ms": None, "p95_ms": None}
    if len(xs) == 1:
        return {"p50_ms": round(xs[0] * 1000), "p95_ms": round(xs[0] * 1000)}
    q = quantiles(xs, n=100, method="inclusive")
    return {"p50_ms": round(q[49] * 1000), "p95_ms": round(q[94] * 1000)}


def call_metrics(session, tokens: TokenUsage) -> tuple[dict, float]:
    """Raw numbers + latency percentiles from the session, and the call's cost in INR."""
    usage = session.usage.model_usage
    stt_s = sum(u.audio_duration for u in usage if isinstance(u, STTModelUsage))
    tts_chars = sum(u.characters_count for u in usage if isinstance(u, TTSModelUsage))

    # Per-turn latencies live on ChatMessage.metrics in livekit-agents 1.9 (metrics_collected is
    # deprecated). Voice-to-voice = e2e_latency: user stopped speaking -> agent audio started, as
    # LiveKit measures it, which already includes EOU delay + LLM TTFT + TTS TTFB + playback.
    msgs = session.history.messages()
    m = lambda role, key: [x.metrics[key] for x in msgs if x.role == role and key in x.metrics]
    eou = m("user", "end_of_turn_delay")
    llm_ttft = m("assistant", "llm_node_ttft")
    tts_ttfb = m("assistant", "tts_node_ttfb")
    v2v = m("assistant", "e2e_latency")

    cost = (stt_s / 3600 * STT_INR_PER_AUDIO_HOUR
            + tokens.input_tokens / 1e6 * LLM_INR_PER_1M_INPUT
            + tokens.output_tokens / 1e6 * LLM_INR_PER_1M_OUTPUT
            + tts_chars / 1e6 * TTS_INR_PER_1M_CHARS)
    metrics = {
        "stt_audio_s": round(stt_s, 2), "tts_chars": tts_chars,
        "llm_input_tokens": tokens.input_tokens, "llm_output_tokens": tokens.output_tokens,
        "eou_delay_s": eou, "llm_ttft_s": llm_ttft, "tts_ttfb_s": tts_ttfb,
        "voice_to_voice_s": v2v, "latency": _pct_ms(v2v),
    }
    return metrics, round(cost, 4)


def call_intent(messages) -> str:
    called = {tc["name"] for msg in messages for tc in (getattr(msg, "tool_calls", None) or [])}
    return ("book" if called & BOOKING_TOOLS else "transfer" if "transfer_to_human" in called
            else "faq" if "search_faq" in called else "other")
