"""Gate spike 2: MCP tools loaded via langchain.mcp.MCPAdapter work inside a custom StateGraph.

Starts a tiny MCP server (stdio), loads its tool, and calls it through a ToolNode
in a two-node graph. Prints PASS when the tool result appears in state. No LLM needed.
"""
import asyncio
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

SERVER_SRC = '''
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("spike_server", version="0.1.0")


@mcp.tool()
def get_account(customer_id: str) -> str:
    """Return a stub account record for the customer."""
    return f"account for {customer_id}: plan=pro"


if __name__ == "__main__":
    mcp.run(transport="stdio")
'''


async def main() -> int:
    from langchain.mcp import MCPAdapter
    from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
    from langgraph.graph import END, START, StateGraph
    from langgraph.graph.message import add_messages
    from langgraph.prebuilt import ToolNode
    from typing import Annotated, TypedDict

    server_path = HERE / "_spike_mcp_server.py"
    server_path.write_text(SERVER_SRC, encoding="utf-8")
    try:
        async with MCPAdapter(server_path) as adapter:
            tools = await adapter.list_tools()
            print("Tools loaded:", [t.name for t in tools])

            class State(TypedDict):
                messages: Annotated[list[AnyMessage], add_messages]

            def propose(state: State):
                call = {"name": "get_account", "args": {"customer_id": "C-42"}, "id": "call_1", "type": "tool_call"}
                return {"messages": [AIMessage(content="", tool_calls=[call])]}

            g = StateGraph(State)
            g.add_node("propose", propose)
            g.add_node("tools", ToolNode(tools))
            g.add_edge(START, "propose")
            g.add_edge("propose", "tools")
            g.add_edge("tools", END)
            app = g.compile()

            out = await app.ainvoke({"messages": [("user", "look up C-42")]})
            tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
            for m in tool_msgs:
                print(f"ToolMessage name={m.name} status={m.status} text={m.text!r}")
            ok = bool(tool_msgs) and tool_msgs[-1].status != "error" and "plan=pro" in tool_msgs[-1].text
            print("PASS" if ok else "FAIL")
            return 0 if ok else 1
    finally:
        server_path.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
