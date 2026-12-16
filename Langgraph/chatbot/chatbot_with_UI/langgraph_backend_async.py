"""
Async LangGraph chatbot backend — MCP Client edition.

Instead of defining tools locally, this module connects to
`mcp_server.py` via FastMCP's Client (stdio transport), discovers the
tools at runtime, wraps them as LangChain tools, and wires them into
the LangGraph StateGraph.

Usage:
    from langgraph_backend_async import build_chatbot

    async def main():
        async with build_chatbot() as chatbot:
            config = {"configurable": {"thread_id": "t1"}}
            async for chunk, metadata in chatbot.astream(
                {"messages": [HumanMessage(content="hi")]},
                config=config,
                stream_mode="messages",
            ):
                ...
"""

import os
import sys
from contextlib import asynccontextmanager
from typing import Annotated, TypedDict

import aiosqlite
from dotenv import load_dotenv
from fastmcp import Client
from langchain_core.messages import BaseMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field

load_dotenv()

# ──────────────────────────── LLM ────────────────────────────────────

llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
)

# ──────────────────────────── MCP server path ────────────────────────

# Resolve the path to the MCP server script (sits next to this file)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MCP_SERVER_PATH = os.path.join(_THIS_DIR, "mcp_server.py")


# ──────────────────────────── MCP → LangChain bridge ─────────────────

def _mcp_tool_to_langchain(mcp_tool, client: Client) -> StructuredTool:
    """
    Convert a single MCP tool descriptor into a LangChain StructuredTool
    that calls the MCP server via the connected client.
    """
    tool_name = mcp_tool.name
    tool_desc = mcp_tool.description or tool_name

    # Build a Pydantic model for the tool's input schema so that
    # LangChain / LLM knows what arguments to pass.
    schema_props = {}
    if mcp_tool.inputSchema and "properties" in mcp_tool.inputSchema:
        for prop_name, prop_info in mcp_tool.inputSchema["properties"].items():
            field_type = str
            field_desc = prop_info.get("description", "")
            schema_props[prop_name] = (field_type, Field(description=field_desc))

    if schema_props:
        ArgsModel = type(f"{tool_name}_args", (BaseModel,), {
            "__annotations__": {k: v[0] for k, v in schema_props.items()},
            **{k: v[1] for k, v in schema_props.items()},
        })
    else:
        ArgsModel = type(f"{tool_name}_args", (BaseModel,), {})

    async def _call_mcp(**kwargs) -> str:
        """Forward the call to the MCP server."""
        result = await client.call_tool(tool_name, kwargs)
        # FastMCP client returns a CallToolResult object
        if hasattr(result, "data") and result.data is not None:
            return str(result.data)

        content = getattr(result, "content", []) or []
        parts = []
        for block in content:
            if hasattr(block, "text"):
                parts.append(block.text)
            else:
                parts.append(str(block))
        return "\n".join(parts) if parts else str(result)


    return StructuredTool(
        name=tool_name,
        description=tool_desc,
        coroutine=_call_mcp,
        args_schema=ArgsModel,
    )


# ──────────────────────────── Graph ──────────────────────────────────

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


@asynccontextmanager
async def build_chatbot(db_path: str = "chatbot.db"):
    """
    Async context manager that:
      1. Connects to the MCP server (mcp_server.py via stdio)
      2. Discovers tools and wraps them as LangChain tools
      3. Builds the LangGraph with an async SQLite checkpointer
      4. Yields the compiled chatbot
    """
    # 1. Connect to MCP server
    client = Client(MCP_SERVER_PATH)
    async with client:
        # 2. Discover tools from MCP server
        mcp_tools = await client.list_tools()
        print(f"[MCP Client] Connected to server. Discovered {len(mcp_tools)} tools:")
        for t in mcp_tools:
            print(f"  • {t.name}: {t.description[:60]}...")

        # 3. Convert MCP tools → LangChain tools
        lc_tools = [_mcp_tool_to_langchain(t, client) for t in mcp_tools]
        llm_with_tools = llm.bind_tools(lc_tools)

        # Async chat node
        async def chat_node(state: ChatState):
            response = await llm_with_tools.ainvoke(state["messages"])
            return {"messages": [response]}

        # 4. Build graph
        graph = StateGraph(ChatState)
        graph.add_node("chat_node", chat_node)
        graph.add_node("tools", ToolNode(lc_tools))
        graph.add_edge(START, "chat_node")
        graph.add_conditional_edges("chat_node", tools_condition)
        graph.add_edge("tools", "chat_node")

        # 5. Async SQLite checkpointer
        conn = await aiosqlite.connect(db_path)
        try:
            checkpointer = AsyncSqliteSaver(conn=conn)
            await checkpointer.setup()
            chatbot = graph.compile(checkpointer=checkpointer)
            yield chatbot
        finally:
            await conn.close()


# ──────────────────────────── Interactive CLI ─────────────────────────

async def _main():
    """Interactive loop — run with `python langgraph_backend_async.py`."""
    import asyncio
    import uuid
    from langchain_core.messages import HumanMessage

    thread_id = f"cli-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    print("=" * 60)
    print("🤖 LangGraph MCP Chatbot (Interactive Terminal Mode)")
    print(f"Session Thread ID: {thread_id}")
    print("Type your message and press Enter.")
    print("Type 'exit', 'quit', or 'q' to end the session.")
    print("=" * 60)

    async with build_chatbot() as bot:
        while True:
            try:
                user_input = await asyncio.to_thread(input, "\nYou: ")
            except (KeyboardInterrupt, EOFError):
                print("\nExiting chat. Goodbye!")
                break

            user_input = user_input.strip()
            if not user_input:
                continue

            if user_input.lower() in ("exit", "quit", "q"):
                print("Exiting chat. Goodbye!")
                break

            print("\nAssistant: ", end="", flush=True)
            try:
                async for chunk, metadata in bot.astream(
                    {"messages": [HumanMessage(content=user_input)]},
                    config=config,
                    stream_mode="messages",
                ):
                    node = metadata.get("langgraph_node")
                    tool_calls = (
                        getattr(chunk, "tool_call_chunks", None)
                        or getattr(chunk, "tool_calls", None)
                        or []
                    )
                    for call in tool_calls:
                        name = call.get("name")
                        if name:
                            print(f"\n[Tool Invoked: {name}]...", end="", flush=True)

                    if (
                        node == "chat_node"
                        and getattr(chunk, "type", None) in ("ai", "AIMessageChunk")
                        and chunk.content
                    ):
                        print(chunk.content, end="", flush=True)
                print()
            except Exception as e:
                print(f"\n[Error: {e}]")


if __name__ == "__main__":
    import asyncio
    asyncio.run(_main())

