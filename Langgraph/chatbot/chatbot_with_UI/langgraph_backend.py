import ast
import json
import math
import operator
import os
import re
import sqlite3
import hashlib
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnableConfig
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
)

DOCUMENTS_ROOT = Path(__file__).parent / "user_documents"
_embeddings = None
_vector_stores = {}


def _get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-mpnet-base-v2",
            model_kwargs={"device": "cpu"},
        )
    return _embeddings


def _thread_document_dir(thread_id: str) -> Path:
    # Thread ids are internal UUIDs, but sanitize before using them as path parts.
    safe_thread_id = re.sub(r"[^a-zA-Z0-9_-]", "", thread_id)
    if not safe_thread_id:
        raise ValueError("A valid chat thread is required to store documents.")
    return DOCUMENTS_ROOT / safe_thread_id


def _load_thread_vector_store(thread_id: str):
    if thread_id in _vector_stores:
        return _vector_stores[thread_id]

    index_dir = _thread_document_dir(thread_id) / "faiss_index"
    if not (index_dir / "index.faiss").exists():
        return None
    store = FAISS.load_local(
        str(index_dir),
        _get_embeddings(),
        allow_dangerous_deserialization=True,
    )
    _vector_stores[thread_id] = store
    return store


def add_pdf_to_thread(thread_id: str, filename: str, content: bytes) -> str:
    """Save and index one uploaded PDF for this conversation."""
    if not filename.lower().endswith(".pdf"):
        raise ValueError("Only PDF files can be added.")
    if not content:
        raise ValueError("The uploaded PDF is empty.")

    thread_dir = _thread_document_dir(thread_id)
    uploads_dir = thread_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(content).hexdigest()
    pdf_path = uploads_dir / f"{digest}.pdf"
    if pdf_path.exists():
        return f"{filename} is already added to this conversation."
    pdf_path.write_bytes(content)

    try:
        docs = PyPDFLoader(str(pdf_path)).load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(docs)
        if not chunks:
            raise ValueError("No readable text was found in this PDF.")

        # Preserve the user's filename in citations instead of exposing local paths.
        for chunk in chunks:
            chunk.metadata["source"] = filename

        store = _load_thread_vector_store(thread_id)
        if store is None:
            store = FAISS.from_documents(chunks, _get_embeddings())
        else:
            store.add_documents(chunks)
        store.save_local(str(thread_dir / "faiss_index"))
        _vector_stores[thread_id] = store

        manifest_path = thread_dir / "documents.json"
        try:
            manifest = json.loads(manifest_path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            manifest = []
        manifest.append({"filename": filename, "sha256": digest})
        manifest_path.write_text(json.dumps(manifest, indent=2))
        return f"Added **{filename}** ({len(docs)} pages, {len(chunks)} searchable sections)."
    except Exception:
        # Keep failed uploads from accumulating on disk or being retried as indexed files.
        pdf_path.unlink(missing_ok=True)
        raise


def get_thread_documents(thread_id: str) -> list[str]:
    manifest_path = _thread_document_dir(thread_id) / "documents.json"
    try:
        return [item["filename"] for item in json.loads(manifest_path.read_text())]
    except (FileNotFoundError, json.JSONDecodeError, KeyError, TypeError):
        return []


def remove_thread_documents(thread_id: str) -> None:
    import shutil

    _vector_stores.pop(thread_id, None)
    shutil.rmtree(_thread_document_dir(thread_id), ignore_errors=True)


def clear_all_thread_documents(thread_ids: list[str]) -> None:
    for thread_id in thread_ids:
        remove_thread_documents(thread_id)


_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _evaluate_math(node):
    """Evaluate a small arithmetic expression without using eval()."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left, right = _evaluate_math(node.left), _evaluate_math(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent is too large")
        return _BINARY_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate_math(node.operand))
    raise ValueError("Only numeric literals and +, -, *, /, //, %, ** are supported")


@tool
def calculate(expression: str) -> str:
    """Calculate a basic arithmetic expression, for example '(12 + 3) * 4'."""
    try:
        result = _evaluate_math(ast.parse(expression, mode="eval").body)
        if isinstance(result, float) and not math.isfinite(result):
            raise ValueError("Result is not finite")
        return str(result)
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
        return f"Could not calculate expression: {exc}"


@tool
def web_search(query: str) -> str:
    """Search the web for current information using the Tavily Search API."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return "Web search is not configured. Set the TAVILY_API_KEY environment variable."

    payload = json.dumps({"api_key": api_key, "query": query, "max_results": 5}).encode()
    request = urllib.request.Request(
        "https://api.tavily.com/search",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            results = json.loads(response.read().decode()).get("results", [])
        if not results:
            return "No search results found."
        return "\n".join(
            f"{item.get('title', 'Result')}: {item.get('content', '')}\nURL: {item.get('url', '')}"
            for item in results
        )
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return f"Web search failed: {exc}"


@tool
def get_stock_price(symbol: str) -> str:
    """Get the latest available stock price and market date for a ticker symbol."""
    ticker = symbol.strip().upper()
    if not ticker or any(char not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-^=" for char in ticker):
        return "Please provide a valid stock ticker symbol."
    url = "https://query1.finance.yahoo.com/v8/finance/chart/" + urllib.parse.quote(ticker, safe=".-^=")
    request = urllib.request.Request(url + "?range=5d&interval=1d", headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            payload = json.loads(response.read().decode())
        result = payload["chart"]["result"][0]
        quotes = result["indicators"]["quote"][0]["close"]
        index = next((i for i in range(len(quotes) - 1, -1, -1) if quotes[i] is not None), None)
        if index is None:
            return f"No recent price data found for {ticker}."
        price = quotes[index]
        timestamps = result.get("timestamp", [])
        market_date = datetime.fromtimestamp(timestamps[index], timezone.utc).strftime("%Y-%m-%d")
        currency = result.get("meta", {}).get("currency", "")
        return f"{ticker}: {price:.4f} {currency} (latest available daily close: {market_date})"
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
        return f"Could not retrieve a price for {ticker}: {exc}"


@tool
def rag_tool(query: str, config: RunnableConfig) -> dict:
    """Answer questions about PDFs uploaded to this chat by retrieving relevant passages.

    Use this for questions about the user's uploaded files, personal notes, documents,
    or when the user asks to summarize or find information in an uploaded PDF.
    """
    thread_id = config.get("configurable", {}).get("thread_id")
    if not thread_id:
        return {"query": query, "context": [], "metadata": [], "message": "No chat thread is available."}

    store = _load_thread_vector_store(thread_id)
    if store is None:
        return {
            "query": query,
            "context": [],
            "metadata": [],
            "message": "There are no PDFs uploaded to this conversation yet.",
        }

    retriever = store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    documents = retriever.invoke(query)
    return {
        "query": query,
        "context": [doc.page_content for doc in documents],
        "metadata": [doc.metadata for doc in documents],
    }


tools = [calculate, web_search, get_stock_price, rag_tool]
llm_with_tools = llm.bind_tools(tools)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    system_message = SystemMessage(
        content=(
            "You are a helpful assistant. If the user asks about a PDF or other document "
            "uploaded to the current conversation, use rag_tool to retrieve relevant passages. "
            "Answer document questions from those passages, mention the source page when available, "
            "and say when the uploaded documents do not contain the answer."
        )
    )
    response = llm_with_tools.invoke([system_message, *state["messages"]])
    return {"messages": [response]}


conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)
