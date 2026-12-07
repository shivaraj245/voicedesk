"""VoiceDesk LiveKit worker: Groq Whisper STT -> LangGraph (graph/) -> Groq Orpheus or local Kokoro TTS, one job per room.

Run: python -m agent.main dev   (or `console` to talk in the terminal)
"""

import asyncio
import logging
import os
from datetime import datetime

import httpx
from langchain_core.messages import AIMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, JobProcess, cli, room_io
from livekit.agents import tts as lk_tts
from livekit.plugins import groq, langchain, silero
from livekit.plugins import openai as lk_openai
from livekit.plugins.turn_detector.english import EnglishModel

from agent.metrics import TokenUsage, call_intent, call_metrics
from graph.graph import build_graph
from graph.prompts import GREETING
MAX_CALL_SECONDS = int(os.getenv("MAX_CALL_SECONDS", "600"))  # caps Groq/LiveKit minutes per caller
DB_URL = os.getenv("DATABASE_URL", "postgresql://voicedesk:voicedesk@localhost:5432/voicedesk")
from graph.tools import API_URL

log = logging.getLogger("voicedesk")
server = AgentServer()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


class _SpokenOnly:
    """LLMAdapter voices every message the graph streams, ToolMessages included (FAQ hits, "Transfer
    started. Tell the caller..."). Pass only AI messages (model tokens and read_back) through to TTS."""

    def __init__(self, graph):
        self._graph = graph

    def __getattr__(self, name):  # aget_state, checkpointer, ...
        return getattr(self._graph, name)

    async def astream(self, *args, **kwargs):
        async for item in self._graph.astream(*args, **kwargs):  # stream_mode="messages": (token, meta)
            if isinstance(item[0], AIMessage):
                yield item


def tts():
    """TTS_PROVIDER=groq (default): Orpheus on Groq (~1 s; accept its terms once in the Groq console), falling back to
    local Kokoro if Groq errors (rate limit, outage). TTS_PROVIDER=kokoro: local CPU only, keyless."""
    kokoro = lk_openai.TTS(base_url=os.getenv("TTS_BASE_URL", "http://localhost:8880/v1"), api_key="not-needed",
                           model="kokoro", voice=os.getenv("TTS_VOICE", "af_heart"))
    if os.getenv("TTS_PROVIDER", "groq") != "groq":
        return kokoro
    return lk_tts.FallbackAdapter([groq.TTS(voice=os.getenv("GROQ_TTS_VOICE", "autumn")), kokoro], max_retry_per_tts=1,
                                  sample_rate=48000)  # Groq plugin is 48 kHz; Kokoro gets upsampled


@server.rtc_session()
async def entrypoint(ctx: JobContext):
    started = datetime.now()
    # Per-call Postgres checkpointer: the graph's memory survives a worker restart mid-call.
    saver_cm = AsyncPostgresSaver.from_conn_string(DB_URL)
    saver = await saver_cm.__aenter__()
    save_call = None  # set below once the session exists
    saver_closed = False

    # Registered before anything that can fail so the Postgres connection never leaks. Shutdown callbacks
    # run concurrently, so the call record is saved here first, then the saver is closed.
    async def _shutdown():
        nonlocal saver_closed
        try:
            if save_call:
                await save_call()
        finally:
            saver_closed = True
            await saver_cm.__aexit__(None, None, None)

    ctx.add_shutdown_callback(_shutdown)
    await saver.setup()
    graph = build_graph(checkpointer=saver)
    config = {"configurable": {"thread_id": ctx.room.name}}
    tokens = TokenUsage()  # LLM runs inside LangGraph, so count its tokens via a LangChain callback

    session = AgentSession(
        vad=ctx.proc.userdata["vad"],
        stt=groq.STT(model="whisper-large-v3-turbo", language="en"),  # free tier; VAD segments the audio
        llm=langchain.LLMAdapter(_SpokenOnly(graph), config={**config, "callbacks": [tokens]}),
        tts=tts(),
        # semantic end-of-turn runs locally; VAD interruptions (LiveKit Cloud otherwise enables its adaptive detector,
        # which held back the greeting in chat rooms)
        turn_handling={"turn_detection": EnglishModel(), "interruption": {"mode": "vad"}},
    )

    tasks: set[asyncio.Task] = set()  # strong refs so fire-and-forget tasks aren't GC'd mid-run

    @session.on("agent_state_changed")
    def _on_state(ev):
        # After the goodbye (end_call set `ended`) or the "connecting you" line (transfer_to_human set
        # `transfer`) finishes playing, close the room or hand it to a person. Also after a turn that was
        # interrupted or said nothing (thinking -> listening), or the transfer never happens.
        if ev.old_state in ("speaking", "thinking") and ev.new_state == "listening":
            task = asyncio.create_task(_maybe_hang_up())
            tasks.add(task)
            task.add_done_callback(tasks.discard)

    transferred = False

    async def _maybe_hang_up():
        nonlocal transferred
        if saver_closed:
            return
        try:
            state = await graph.aget_state(config)
        except Exception as e:  # saver closed by a concurrent shutdown
            log.warning("could not read graph state %s: %s", ctx.room.name, e)
            return
        if state.values.get("ended"):
            log.info("call ended by agent room=%s", ctx.room.name)
            await ctx.delete_room()
        elif (reason := state.values.get("transfer")) and not transferred:
            transferred = True
            try:
                async with httpx.AsyncClient(base_url=API_URL, timeout=10) as http:
                    (await http.post("/handoffs", json={"room": ctx.room.name, "reason": reason[:300]})).raise_for_status()
            except httpx.HTTPError as e:
                log.warning("handoff failed room=%s: %s", ctx.room.name, e)
                transferred = False  # stay on the line rather than leave the caller alone
                return
            log.info("handoff to human room=%s reason=%s", ctx.room.name, reason)
            # Leave without deleting the room so the caller waits there for the front desk.
            await session.aclose()
            ctx.shutdown(reason="transferred to human")

    async def _save_call():
        transcript = [
            {"role": m.role, "text": m.text_content}
            for m in session.history.messages()
            if m.role in ("user", "assistant") and m.text_content
        ]
        metrics, cost = call_metrics(session, tokens)
        try:
            intent = call_intent((await graph.aget_state(config)).values.get("messages", []))
        except Exception as e:  # never lose the call record over the intent
            log.warning("could not read graph state %s: %s", ctx.room.name, e)
            intent = None
        call = {"room": ctx.room.name, "started_at": started.isoformat(),
                "ended_at": datetime.now().isoformat(), "transcript": transcript,
                "intent": intent, "metrics": metrics, "cost_inr": cost}
        log.info("call %s intent=%s cost_inr=%s latency=%s", ctx.room.name, intent, cost, metrics["latency"])
        try:
            async with httpx.AsyncClient(base_url=API_URL, timeout=10) as http:
                await http.put("/calls", json=call)
        except httpx.HTTPError as e:
            log.warning("could not save call %s: %s", ctx.room.name, e)

    save_call = _save_call

    # "chat-" rooms (POST /token mode=chat) are text in, text out: no STT/TTS, replies stream as captions.
    chat = ctx.room.name.startswith("chat-")
    options = room_io.RoomOptions(audio_input=not chat, audio_output=not chat)
    await session.start(room=ctx.room, agent=Agent(instructions=""), room_options=options)  # prompts live in the graph
    await session.say(GREETING)

    async def _time_limit():
        await asyncio.sleep(MAX_CALL_SECONDS)
        log.info("call time limit room=%s", ctx.room.name)
        await session.say("Sorry, we've reached the time limit for this call. Please call again if you need more "
                          "help. Goodbye.", allow_interruptions=False)
        await ctx.delete_room()

    limit = asyncio.create_task(_time_limit())
    tasks.add(limit)

    async def _stop_limit():  # shutdown callbacks must be async
        limit.cancel()

    ctx.add_shutdown_callback(_stop_limit)


if __name__ == "__main__":
    cli.run_app(server)
