"""VoiceDesk conversation graph (Lotus Hospital receptionist).

    START → agent ──tool calls──→ tools ──staged booking──→ read_back → END
              ↑                     │
              └─────── otherwise ───┘
    agent with no tool calls → END (its words are spoken)

The read-back is deterministic (no LLM), so the phone number and time the caller hears are
exactly what will be stored, and confirm_booking refuses unless that read-back happened.
cancel_booking / reschedule_booking likewise only stage `pending_change` on their first call and refuse to act
until the caller has spoken since (see tools._guard). Both stagings expire once a second caller turn arrives.
"""

import os
from datetime import datetime

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from graph.prompts import SYSTEM
from graph.tools import TOOLS, humans_since, say_time


class State(MessagesState):
    draft: dict | None  # booking staged by propose_booking, awaiting the caller's yes
    ended: bool
    pending_change: dict | None  # cancel/reschedule staged by its first tool call; runs only after the caller replies
    transfer: str | None  # reason, set by transfer_to_human; the worker hands the room to a person


MAX_TURN_CHARS = 1000


def default_llm():
    # Any OpenAI-compatible endpoint: Groq (default, free tier), Ollama (http://localhost:11434/v1), OpenAI...
    return ChatOpenAI(
        base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
        api_key=os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY"),
        model=os.getenv("LLM_MODEL", "openai/gpt-oss-20b"),
        reasoning_effort=os.getenv("LLM_REASONING_EFFORT") or None,  # "low" keeps gpt-oss fast for voice
        temperature=0.3,
    )


def tool_error(e: Exception) -> str:
    # API down, Qdrant down, bad JSON...: the LLM gets a message it can recover from instead of the turn crashing.
    return f"Error: {type(e).__name__}. Apologise briefly and offer to transfer to the front desk."


def build_graph(llm=None, checkpointer=None):
    # Retry once: the LLM occasionally emits malformed tool-call JSON, which the provider rejects with a 400.
    # One tool call per step: two Commands writing `draft`/`pending_change` in one step raise InvalidUpdateError.
    model = (llm or default_llm()).bind_tools(TOOLS, parallel_tool_calls=False).with_retry(stop_after_attempt=2)

    async def agent(state: State):
        # A staging the caller didn't answer on the very next turn (declined, changed topic) is dropped.
        draft, change = state.get("draft"), state.get("pending_change")
        msgs = state["messages"]
        draft = None if draft and draft.get("read_back") and humans_since(msgs, draft["at"]) > 1 else draft
        change = None if change and humans_since(msgs, change["at"]) > 1 else change
        pending = f"\nA booking read-back is waiting for the caller's answer: {draft}" if draft else ""
        if change:
            pending += f"\nA change is waiting for the caller's yes: {change}"
        system = SystemMessage(SYSTEM.format(now=datetime.now().strftime("%A %Y-%m-%d %H:%M")) + pending)
        # Cap each caller turn: a pasted wall of text in chat shouldn't burn tokens or smuggle in long instructions.
        history = [HumanMessage(m.content[:MAX_TURN_CHARS]) if m.type == "human" and isinstance(m.content, str)
                   and len(m.content) > MAX_TURN_CHARS else m for m in msgs]
        return {"messages": [await model.ainvoke([system, *history])], "draft": draft, "pending_change": change}

    def read_back(state: State):
        d = state["draft"]
        digits = " ".join(d["phone"].lstrip("+"))
        text = (f"Just to confirm: a {d['service']} appointment on {say_time(datetime.fromisoformat(d['start_at']))}, "
                f"for {d['name']}, phone number {digits}. Shall I book it?")
        return {"messages": [AIMessage(text)], "draft": {**d, "read_back": True, "at": len(state["messages"])}}

    def after_agent(state: State):
        return "tools" if state["messages"][-1].tool_calls else END

    def after_tools(state: State):
        d = state.get("draft")
        if d and not d["read_back"]:
            return "read_back"
        # The model asked the caller something in the same message as its tool calls (e.g. "May I have your name?"
        # plus a propose_booking with placeholders): the caller must answer first, so don't let it ask again.
        caller = next(m for m in reversed(state["messages"]) if m.type == "ai")
        spoken = caller.content.strip() if isinstance(caller.content, str) else ""
        return END if spoken.endswith("?") else "agent"

    g = StateGraph(State)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(TOOLS, handle_tool_errors=tool_error))
    g.add_node("read_back", read_back)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, ["tools", END])
    g.add_conditional_edges("tools", after_tools, ["read_back", "agent", END])
    g.add_edge("read_back", END)
    return g.compile(checkpointer=checkpointer)
