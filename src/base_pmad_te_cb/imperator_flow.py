"""
Imperator — LangGraph ReAct agent (Context Broker mode).

Outer graph: resolves conversation_id, loads CB context, invokes inner ReAct subgraph
Inner graph: ReAct loop with AE tools, checkpointed via PostgresSaver

Conversation state persisted via PostgresSaver on the inner subgraph.
The outer graph resolves the thread_id BEFORE invoking the subgraph.

conversation_id handling:
  - Pass "new" → call get_context without conv_id, CB creates new conversation
  - Pass nothing → use default Imperator conversation
  - Pass a conversation_id → load that conversation from CB

All tools provided by the AE — this TE has zero tool implementations.

ARCH-05: ReAct loop is graph edges, not a while loop inside a node.
"""

import logging
import os
import socket
import uuid
from typing import Annotated, Optional

import httpx
import openai
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

from base_pmad_te_cb._ctx import get_ctx

_log = logging.getLogger("base_pmad_te_cb.imperator")

_MAD_HOSTNAME = socket.gethostname()
_MAX_ITERATIONS = 10

_DEFAULT_THREAD_ID: str | None = None
_DEFAULT_THREAD_FILE = "/data/imperator_default_thread.txt"


def _get_default_thread_id() -> str:
    global _DEFAULT_THREAD_ID
    if _DEFAULT_THREAD_ID is not None:
        return _DEFAULT_THREAD_ID
    try:
        if os.path.exists(_DEFAULT_THREAD_FILE):
            with open(_DEFAULT_THREAD_FILE, encoding="utf-8") as f:
                _DEFAULT_THREAD_ID = f.read().strip()
                if _DEFAULT_THREAD_ID:
                    return _DEFAULT_THREAD_ID
    except OSError:
        pass
    _DEFAULT_THREAD_ID = str(uuid.uuid4())
    try:
        os.makedirs(os.path.dirname(_DEFAULT_THREAD_FILE), exist_ok=True)
        with open(_DEFAULT_THREAD_FILE, "w", encoding="utf-8") as f:
            f.write(_DEFAULT_THREAD_ID)
    except OSError as exc:
        _log.warning("Failed to persist default thread ID: %s", exc)
    _log.info("Created default Imperator thread: %s", _DEFAULT_THREAD_ID)
    return _DEFAULT_THREAD_ID


def _get_cb_url(config: dict) -> Optional[str]:
    cb_config = config.get("context_broker", {})
    if not cb_config:
        return None
    url = cb_config.get("url")
    if not url or url == "null":
        return None
    return url.rstrip("/")


async def _cb_call(cb_url: str, tool_name: str, arguments: dict) -> dict:
    async with httpx.AsyncClient(timeout=60.0) as client:
        rpc_payload = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }
        response = await client.post(f"{cb_url}/mcp", json=rpc_payload)
        response.raise_for_status()
        result = response.json()
        if "error" in result:
            raise RuntimeError(f"CB tool {tool_name} failed: {result['error']}")
        return result.get("result", {})


# ── Inner ReAct graph state ──────────────────────────────────────────


class ReactState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    config: dict
    response_text: Optional[str]
    error: Optional[str]
    iteration_count: int


# ── Inner ReAct graph nodes ──────────────────────────────────────────


async def llm_call_node(state: ReactState) -> dict:
    config = state.get("config", {})
    ctx = get_ctx()

    from app.tools import get_tools_for_model, TOOL_REGISTRY

    tool_names = list(TOOL_REGISTRY.keys())
    active_tools = get_tools_for_model("host", tool_names)

    llm = ctx.get_chat_model(config, role="imperator")
    llm_with_tools = llm.bind_tools(active_tools) if active_tools else llm

    messages = list(state["messages"])
    max_react_messages = ctx.get_tuning(config, "imperator_max_react_messages", 40)
    if len(messages) > max_react_messages:
        cut_index = len(messages) - (max_react_messages - 1)
        while cut_index < len(messages) and isinstance(messages[cut_index], ToolMessage):
            cut_index += 1
        messages = [messages[0]] + messages[cut_index:]

    _log.info("CB Imperator LLM call: %d messages", len(messages))

    try:
        response = await llm_with_tools.ainvoke(messages)
    except (openai.APIError, ValueError, RuntimeError, OSError) as exc:
        _log.error("CB Imperator LLM call failed: %s", exc)
        return {
            "messages": [AIMessage(content="I encountered an error processing your request.")],
            "error": str(exc),
        }

    return {
        "messages": [response],
        "iteration_count": state.get("iteration_count", 0) + 1,
    }


def should_continue(state: ReactState) -> str:
    if state.get("error"):
        return "store_and_extract"
    messages = state.get("messages", [])
    if not messages:
        return "store_and_extract"
    last = messages[-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        if state.get("iteration_count", 0) >= _MAX_ITERATIONS:
            return "max_iterations_fallback"
        return "tool_node"
    return "store_and_extract"


async def max_iterations_fallback(state: ReactState) -> dict:
    return {
        "messages": [AIMessage(content=(
            "I was unable to complete that request within the allowed "
            "number of steps. Please try again."
        ))],
    }


async def store_and_extract(state: ReactState) -> dict:
    """Store messages to CB and extract response."""
    config = state.get("config", {})
    cb_url = _get_cb_url(config)

    # Extract the conversation_id from the checkpointer thread config.
    # The outer graph passes it as the thread_id.
    conv_id = None  # Will be set by outer graph via thread_id

    response_text = ""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, AIMessage) and msg.content:
            response_text = str(msg.content)
            break
    if not response_text:
        response_text = "[No response generated]"

    if cb_url:
        user_content = None
        for msg in state.get("messages", []):
            if isinstance(msg, HumanMessage):
                user_content = msg.content
        user_identity = config.get("imperator", {}).get("_request_user", "unknown")

        if user_content:
            try:
                await _cb_call(cb_url, "store_message", {
                    "role": "user",
                    "sender": user_identity,
                    "recipient": _MAD_HOSTNAME,
                    "content": user_content,
                })
            except (ValueError, RuntimeError, OSError, httpx.HTTPError) as exc:
                _log.warning("Failed to store user message: %s", exc)

        if response_text and not response_text.startswith("[No response"):
            try:
                await _cb_call(cb_url, "store_message", {
                    "role": "assistant",
                    "sender": _MAD_HOSTNAME,
                    "recipient": user_identity,
                    "content": response_text,
                })
            except (ValueError, RuntimeError, OSError, httpx.HTTPError) as exc:
                _log.warning("Failed to store assistant message: %s", exc)

    return {"response_text": response_text}


# ── Outer graph state ────────────────────────────────────────────────


class OuterState(TypedDict):
    payload: dict
    response_text: Optional[str]
    conversation_id: Optional[str]


# ── Build ────────────────────────────────────────────────────────────


def build_imperator_flow(config: dict | None = None):
    """Build the CB-mode Imperator as an outer graph wrapping a checkpointed ReAct subgraph.

    Outer graph: resolves conversation_id, loads CB context, invokes subgraph
    Inner graph: ReAct loop with tools, checkpointed via PostgresSaver
    """
    from app.tools import get_tools_for_model, TOOL_REGISTRY
    from app.checkpointer import get_checkpointer

    # Build inner ReAct graph with checkpointer
    tool_names = list(TOOL_REGISTRY.keys())
    active_tools = get_tools_for_model("host", tool_names)
    tool_node_instance = ToolNode(active_tools) if active_tools else None

    inner = StateGraph(ReactState)
    inner.add_node("llm_call_node", llm_call_node)
    inner.add_node("store_and_extract", store_and_extract)
    inner.add_node("max_iterations_fallback", max_iterations_fallback)
    if tool_node_instance:
        inner.add_node("tool_node", tool_node_instance)

    inner.set_entry_point("llm_call_node")
    if tool_node_instance:
        inner.add_conditional_edges("llm_call_node", should_continue, {
            "tool_node": "tool_node",
            "max_iterations_fallback": "max_iterations_fallback",
            "store_and_extract": "store_and_extract",
        })
        inner.add_edge("tool_node", "llm_call_node")
    else:
        inner.add_edge("llm_call_node", "store_and_extract")
    inner.add_edge("max_iterations_fallback", "store_and_extract")
    inner.add_edge("store_and_extract", END)

    cp = get_checkpointer()
    _log.info("Compiling inner ReAct graph with checkpointer: %s", type(cp).__name__)
    compiled_inner = inner.compile(checkpointer=cp)

    # Build outer graph — no checkpointer, just preprocessing + CB integration
    async def resolve_and_invoke(state: OuterState) -> dict:
        """Parse payload, resolve conversation_id via CB, invoke inner subgraph."""
        payload = state.get("payload", {})
        ctx = get_ctx()
        config = ctx.load_merged_config()

        imperator_cfg = config.get("imperator", {})
        prompt_name = imperator_cfg.get("system_prompt", "imperator_identity")
        try:
            system_content = await ctx.async_load_prompt(prompt_name)
        except RuntimeError as exc:
            _log.error("Failed to load system prompt '%s': %s", prompt_name, exc)
            return {
                "response_text": "I encountered a configuration error.",
                "conversation_id": None,
            }

        # Resolve conversation_id
        conv_id = payload.get("conversation_id")
        is_new = conv_id == "new"
        if is_new:
            conv_id = None

        cb_url = _get_cb_url(config)
        history_messages = []

        if cb_url:
            build_type = imperator_cfg.get("build_type", "tiered-summary")
            budget = imperator_cfg.get("max_context_tokens", 8192)
            if not isinstance(budget, int):
                budget = 8192

            get_context_args = {
                "build_type": build_type,
                "budget": budget,
            }
            if conv_id:
                get_context_args["conversation_id"] = str(conv_id)

            # Extract last user message for CB context request
            raw_messages = payload.get("messages", [])
            for m in reversed(raw_messages):
                if m.get("role", "user") == "user":
                    get_context_args["user_prompt"] = m.get("content", "")
                    break

            try:
                ctx_result = await _cb_call(cb_url, "get_context", get_context_args)

                # Capture the conversation_id returned by the CB
                returned_conv_id = ctx_result.get("conversation_id")
                if returned_conv_id:
                    conv_id = returned_conv_id

                context_messages = ctx_result.get("context", [])
                for msg in context_messages:
                    role = msg.get("role", "user")
                    content = msg.get("content", "")
                    if role == "assistant":
                        history_messages.append(AIMessage(content=content, tool_calls=msg.get("tool_calls", [])))
                    elif role == "tool":
                        history_messages.append(ToolMessage(content=content, tool_call_id=msg.get("tool_call_id", "unknown")))
                    elif role == "system":
                        if content and content.strip() == system_content.strip():
                            continue
                        history_messages.append(SystemMessage(content=content))
                    else:
                        history_messages.append(HumanMessage(content=content))
            except (ValueError, RuntimeError, OSError, httpx.HTTPError) as exc:
                _log.warning("Failed to load context from CB: %s", exc)

        # If no conv_id resolved yet, use default thread
        if not conv_id:
            conv_id = _get_default_thread_id()

        # Parse messages from payload
        raw_messages = payload.get("messages", [])
        lc_messages = []
        for m in raw_messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system":
                lc_messages.append(SystemMessage(content=content))
            elif role == "assistant":
                lc_messages.append(AIMessage(content=content, tool_calls=m.get("tool_calls", [])))
            elif role == "tool":
                lc_messages.append(ToolMessage(content=content, tool_call_id=m.get("tool_call_id", "unknown")))
            else:
                lc_messages.append(HumanMessage(content=content))

        # Extract just the new user message
        new_user_msg = None
        for msg in reversed(lc_messages):
            if isinstance(msg, HumanMessage):
                new_user_msg = msg
                break
        if not new_user_msg:
            new_user_msg = HumanMessage(content="")

        # Check if this is a new thread (no prior messages in checkpointer)
        inner_config = {"configurable": {"thread_id": conv_id}}
        checkpoint = await cp.aget_tuple(inner_config)
        if checkpoint and checkpoint.checkpoint.get("channel_values", {}).get("messages"):
            # Resumed thread — send new user message + config
            inner_input = {"messages": [new_user_msg], "config": config}
        else:
            # New thread — send system prompt + CB history + user message + config
            system_msg = SystemMessage(content=system_content)
            if history_messages:
                inner_input = {
                    "messages": [system_msg] + history_messages + [new_user_msg],
                    "config": config,
                }
            else:
                inner_input = {
                    "messages": [system_msg, new_user_msg],
                    "config": config,
                }

        result = await compiled_inner.ainvoke(inner_input, config=inner_config)

        return {
            "response_text": result.get("response_text", ""),
            "conversation_id": conv_id,
        }

    outer = StateGraph(OuterState)
    outer.add_node("resolve_and_invoke", resolve_and_invoke)
    outer.set_entry_point("resolve_and_invoke")
    outer.add_edge("resolve_and_invoke", END)

    # Outer graph has NO checkpointer — it's stateless
    return outer.compile()
