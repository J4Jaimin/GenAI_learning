"""
MCP Server — exposes calculate, web_search, and get_stock_price as
MCP tools using FastMCP.

Run standalone:
    python mcp_server.py            # stdio transport (for MCP clients)
    python mcp_server.py --sse      # SSE transport  (for HTTP clients)
"""

import ast
import json
import math
import operator
import os
from datetime import datetime, timezone

import aiohttp
from dotenv import load_dotenv
from fastmcp import FastMCP

load_dotenv()

# ──────────────────────────── Server instance ────────────────────────

mcp = FastMCP(
    name="LangGraph Tools Server",
    instructions=(
        "This server provides three tools: a safe arithmetic calculator, "
        "a live web search via Tavily, and a real-time stock price lookup "
        "via Yahoo Finance."
    ),
)


# ──────────────────────────── Safe Math Evaluator ────────────────────

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _evaluate_math(node):
    """Recursively evaluate an AST node containing only numeric literals
    and basic arithmetic operators."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left, right = _evaluate_math(node.left), _evaluate_math(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent is too large")
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_evaluate_math(node.operand))
    raise ValueError(
        "Only numeric literals and +, -, *, /, //, %, ** are supported"
    )


# ──────────────────────────── Tools ──────────────────────────────────

@mcp.tool()
async def calculate(expression: str) -> str:
    """Calculate a basic arithmetic expression, for example '(12 + 3) * 4'.

    Args:
        expression: A string containing a mathematical expression using
                    +, -, *, /, //, %, ** and numeric literals.
    """
    try:
        result = _evaluate_math(ast.parse(expression, mode="eval").body)
        if isinstance(result, float) and not math.isfinite(result):
            raise ValueError("Result is not finite")
        return str(result)
    except (
        SyntaxError, ValueError, TypeError,
        ZeroDivisionError, OverflowError,
    ) as exc:
        return f"Could not calculate expression: {exc}"


@mcp.tool()
async def web_search(query: str) -> str:
    """Search the web for current information using the Tavily Search API.

    Args:
        query: The search query string.
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return (
            "Web search is not configured. "
            "Set the TAVILY_API_KEY environment variable."
        )

    payload = {"api_key": api_key, "query": query, "max_results": 5}
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                "https://api.tavily.com/search",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=15),
            ) as resp:
                data = await resp.json()
                results = data.get("results", [])

        if not results:
            return "No search results found."
        return "\n".join(
            f"{item.get('title', 'Result')}: {item.get('content', '')}\n"
            f"URL: {item.get('url', '')}"
            for item in results
        )
    except (aiohttp.ClientError, TimeoutError, json.JSONDecodeError) as exc:
        return f"Web search failed: {exc}"


@mcp.tool()
async def get_stock_price(symbol: str) -> str:
    """Get the latest available stock price and market date for a ticker symbol.

    Args:
        symbol: Stock ticker symbol, e.g. AAPL, TSLA, NVDA.
    """
    ticker = symbol.strip().upper()
    if not ticker or any(
        c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-^=" for c in ticker
    ):
        return "Please provide a valid stock ticker symbol."

    url = (
        "https://query1.finance.yahoo.com/v8/finance/chart/"
        + ticker
        + "?range=5d&interval=1d"
    )
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(
                url,
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=aiohttp.ClientTimeout(total=15),
            ) as resp:
                payload = await resp.json(content_type=None)

        result = payload["chart"]["result"][0]
        quotes = result["indicators"]["quote"][0]["close"]
        index = next(
            (i for i in range(len(quotes) - 1, -1, -1) if quotes[i] is not None),
            None,
        )
        if index is None:
            return f"No recent price data found for {ticker}."
        price = quotes[index]
        timestamps = result.get("timestamp", [])
        market_date = datetime.fromtimestamp(
            timestamps[index], timezone.utc
        ).strftime("%Y-%m-%d")
        currency = result.get("meta", {}).get("currency", "")
        return (
            f"{ticker}: {price:.4f} {currency} "
            f"(latest available daily close: {market_date})"
        )
    except (
        aiohttp.ClientError, TimeoutError, json.JSONDecodeError,
        KeyError, IndexError, TypeError,
    ) as exc:
        return f"Could not retrieve a price for {ticker}: {exc}"


# ──────────────────────────── Entry point ────────────────────────────

if __name__ == "__main__":
    import sys
    transport = "sse" if "--sse" in sys.argv else "stdio"
    mcp.run(transport=transport)
