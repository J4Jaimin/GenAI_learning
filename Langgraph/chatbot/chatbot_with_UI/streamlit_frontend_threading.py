import json
import uuid
from datetime import datetime

import streamlit as st
from langchain_core.messages import HumanMessage
from langgraph_backend import (
    add_pdf_to_thread,
    chatbot,
    checkpointer,
    clear_all_thread_documents,
    get_thread_documents,
    remove_thread_documents,
)

# ──────────────────────────── Page Config ────────────────────────────

st.set_page_config(
    page_title="LangGraph AI",
    page_icon="✨",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ──────────────────────────── Custom CSS ─────────────────────────────
# We keep CSS minimal and strictly scoped to chat bubbles to prevent breaking native buttons.

st.markdown("""
<style>
    /* Tighten layout */
    .block-container { 
        padding-top: 2rem; 
        padding-bottom: 4rem; 
        max-width: 850px;
    }

    /* Style for the welcome section */
    .welcome-header {
        text-align: center;
        margin-bottom: 2rem;
    }
    .welcome-header h1 {
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.5rem;
    }
    .welcome-header p {
        color: #64748B;
        font-size: 1.1rem;
    }

    /* User bubble: right-aligned, light blue background */
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {
        flex-direction: row-reverse;
        background-color: #F0F9FF;
        border: 1px solid #E0F2FE;
        border-radius: 16px;
        padding: 0.5rem 1rem;
        margin-bottom: 1rem;
    }
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) div[data-testid="stChatMessageContent"] {
        text-align: right;
    }

    /* Assistant bubble: soft gray background */
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"]) {
        background-color: #F8FAFC;
        border: 1px solid #F1F5F9;
        border-radius: 16px;
        padding: 0.5rem 1rem;
        margin-bottom: 1rem;
    }

    /* Hide default Streamlit footer */
    footer {visibility: hidden;}
    
    /* Make sidebar columns align items nicely */
    [data-testid="column"] {
        display: flex;
        align-items: center;
        justify-content: center;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────── Helpers ────────────────────────────────

def format_assistant_markdown(text: str) -> str:
    """Convert common LaTeX math delimiters to Streamlit's Markdown math syntax."""
    return (
        text.replace(r"\[", "$$")
        .replace(r"\]", "$$")
        .replace(r"\(", "$")
        .replace(r"\)", "$")
    )

def _new_thread_id() -> str:
    return str(uuid.uuid4())

def _retrieve_all_threads() -> list[str]:
    threads: list[str] = []
    try:
        for cp in checkpointer.list(None):
            tid = cp.config.get("configurable", {}).get("thread_id")
            if tid and tid not in threads:
                threads.append(tid)
    except Exception:
        pass
    return threads

def _load_conversation(thread_id: str) -> list[dict]:
    try:
        state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
        messages = state.values.get("messages", [])
    except Exception:
        messages = []

    history: list[dict] = []
    for msg in messages:
        if msg.type == "human":
            history.append({"role": "user", "content": msg.content})
        elif msg.type == "ai" and msg.content:
            history.append({"role": "assistant", "content": msg.content})
    return history

def _thread_title(thread_id: str) -> str:
    cache = st.session_state.setdefault("_title_cache", {})
    if thread_id in cache:
        return cache[thread_id]

    history = _load_conversation(thread_id)
    title = thread_id[:8] + "…"
    for m in history:
        if m["role"] == "user" and m["content"].strip():
            line = m["content"].strip().splitlines()[0]
            title = (line[:30] + "…") if len(line) > 30 else line
            break

    cache[thread_id] = title
    return title

def _reset_chat():
    st.session_state["thread_id"] = _new_thread_id()
    st.session_state["messages"] = []
    st.session_state.pop("_pending_prompt", None)

def _register_thread(thread_id: str):
    threads = st.session_state["threads"]
    if thread_id not in threads:
        threads.insert(0, thread_id)

def _delete_thread(thread_id: str):
    threads = st.session_state["threads"]
    if thread_id in threads:
        threads.remove(thread_id)
    st.session_state.get("_title_cache", {}).pop(thread_id, None)
    remove_thread_documents(thread_id)
    if st.session_state.get("thread_id") == thread_id:
        _reset_chat()

def _export_markdown(history: list[dict], thread_id: str) -> str:
    lines = [
        f"# Chat Export — {thread_id[:12]}",
        f"_Exported {datetime.now().strftime('%Y-%m-%d %H:%M')}_",
        "---", "",
    ]
    for m in history:
        role = "**You**" if m["role"] == "user" else "**Assistant**"
        lines.append(f"{role}:\n{m['content']}\n")
    return "\n".join(lines)


# ──────────────────────────── Session State ──────────────────────────

if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "threads" not in st.session_state:
    st.session_state["threads"] = _retrieve_all_threads()
if "thread_id" not in st.session_state:
    if st.session_state["threads"]:
        st.session_state["thread_id"] = st.session_state["threads"][0]
        st.session_state["messages"] = _load_conversation(st.session_state["thread_id"])
    else:
        st.session_state["thread_id"] = _new_thread_id()


# ──────────────────────────── Sidebar ────────────────────────────────

with st.sidebar:
    st.markdown("## ✨ AI Assistant")
    st.caption("Powered by LangGraph & Groq")
    
    if st.button("➕ New Conversation", use_container_width=True, type="primary"):
        _reset_chat()
        st.rerun()

    st.markdown("---")
    
    search = st.text_input("Search", placeholder="🔍 Find a conversation...", label_visibility="collapsed")
    
    threads = st.session_state["threads"]
    visible = threads
    if search.strip():
        q = search.strip().lower()
        visible = [t for t in threads if q in _thread_title(t).lower()]

    if visible:
        st.markdown("<div style='margin-bottom: 0.5rem; font-size: 0.85rem; color: #64748B; font-weight: 600;'>RECENT CHATS</div>", unsafe_allow_html=True)
        for tid in visible:
            active = tid == st.session_state["thread_id"]
            title = _thread_title(tid)
            
            # Use native Streamlit columns. 4/1 ratio prevents the delete button from squishing the title.
            col_title, col_del = st.columns([4, 1])
            with col_title:
                label = f"🟢 {title}" if active else f"💬 {title}"
                if st.button(label, key=f"t_{tid}", use_container_width=True, disabled=active):
                    st.session_state["thread_id"] = tid
                    st.session_state["messages"] = _load_conversation(tid)
                    st.rerun()
            with col_del:
                # Use a simple "X" mark which looks cleaner and fits the small column natively
                if st.button("✖", key=f"d_{tid}", help="Delete chat", use_container_width=True):
                    _delete_thread(tid)
                    st.rerun()
    else:
        st.caption("No conversations yet." if not search else "No matching results.")

    st.markdown("---")
    
    with st.expander("🛠️ Connected Tools"):
        st.markdown(
            "• **Web Search** (Tavily)\n"
            "• **Stock Prices** (Yahoo Finance)\n"
            "• **Calculator** (Math Eval)\n"
            "• **PDF Q&A** (your uploaded documents)"
        )

    current_thread_id = st.session_state["thread_id"]
    with st.expander("📄 Ask about your PDFs", expanded=True):
        st.caption(
            "PDFs and indexes stay in local storage for this conversation. "
            "Relevant passages are sent to the configured Groq model when you ask a PDF question."
        )
        uploaded_pdfs = st.file_uploader(
            "Add PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"pdf_upload_{current_thread_id}",
        )
        if st.button(
            "➕ Add to this chat",
            key=f"add_pdfs_{current_thread_id}",
            use_container_width=True,
            disabled=not uploaded_pdfs,
        ):
            with st.spinner("Reading and indexing your PDFs locally..."):
                for uploaded_pdf in uploaded_pdfs or []:
                    try:
                        result = add_pdf_to_thread(
                            current_thread_id,
                            uploaded_pdf.name,
                            uploaded_pdf.getvalue(),
                        )
                        st.success(result)
                    except Exception as exc:
                        st.error(f"Could not add {uploaded_pdf.name}: {exc}")

        attached_documents = get_thread_documents(current_thread_id)
        if attached_documents:
            st.markdown("**Available in this chat:**")
            for filename in attached_documents:
                st.caption(f"📎 {filename}")
            st.caption("Ask a question about a PDF in the chat to search it.")
        else:
            st.caption("No PDFs added to this conversation yet.")

    with st.expander("⚙️ Settings & Export"):
        tid = st.session_state["thread_id"]
        if st.session_state["messages"]:
            st.download_button(
                "📥 Download Markdown",
                data=_export_markdown(st.session_state["messages"], tid),
                file_name=f"chat_{tid[:8]}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        if threads:
            if st.button("🚨 Clear All History", use_container_width=True):
                clear_all_thread_documents(st.session_state["threads"])
                st.session_state["threads"] = []
                st.session_state["_title_cache"] = {}
                _reset_chat()
                st.rerun()


# ──────────────────────────── Main Area ──────────────────────────────

CONFIG = {"configurable": {"thread_id": st.session_state["thread_id"]}}

# ── Welcome screen (empty thread) ──
if not st.session_state["messages"]:
    st.markdown("""
        <div class="welcome-header">
            <h1>How can I assist you?</h1>
            <p>I have access to real-time tools. Try asking me anything.</p>
        </div>
    """, unsafe_allow_html=True)

    suggestions = [
        ("🌐 Search the Web", "What are the latest AI breakthroughs this week?"),
        ("📈 Check a Stock", "What is the current price of AAPL and TSLA?"),
        ("🧮 Do some Math", "Calculate (2048 * 16) / 3 + 7² step by step"),
        ("🧠 Explain a Concept", "How does LangGraph's StateGraph work?"),
    ]

    col1, col2 = st.columns(2)
    for i, (title, prompt) in enumerate(suggestions):
        col = col1 if i % 2 == 0 else col2
        with col:
            # Wrap in a styled container for native "card" look without messing up global button CSS
            with st.container(border=True):
                st.markdown(f"**{title}**")
                if st.button(f'"{prompt}"', key=f"s{i}", use_container_width=True):
                    st.session_state["_pending_prompt"] = prompt
                    st.rerun()


# ── Render chat history ──
for msg in st.session_state["messages"]:
    avatar = "👤" if msg["role"] == "user" else "✨"
    with st.chat_message(msg["role"], avatar=avatar):
        content = msg["content"]
        if msg["role"] == "assistant":
            content = format_assistant_markdown(content)
        st.markdown(content)


# ──────────────────────────── Input Handling ─────────────────────────

pending = st.session_state.pop("_pending_prompt", None)
typed = st.chat_input("Ask me anything...")
prompt = pending or typed

if prompt:
    _register_thread(st.session_state["thread_id"])
    
    first_line = prompt.strip().splitlines()[0]
    title = (first_line[:30] + "…") if len(first_line) > 30 else first_line
    st.session_state.setdefault("_title_cache", {})[st.session_state["thread_id"]] = title

    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="✨"):
        placeholder = st.empty()
        full_response = ""

        with st.status("Thinking...", expanded=True) as status:
            try:
                for chunk, meta in chatbot.stream(
                    {"messages": [HumanMessage(content=prompt)]},
                    config=CONFIG,
                    stream_mode="messages",
                ):
                    node = meta.get("langgraph_node")

                    calls = (
                        getattr(chunk, "tool_call_chunks", None)
                        or getattr(chunk, "tool_calls", None)
                        or []
                    )
                    for call in calls:
                        name = call.get("name")
                        if name:
                            icon = "🛠️"
                            if "search" in name: icon = "🌐"
                            elif "stock" in name: icon = "📈"
                            elif "calculate" in name: icon = "🧮"
                            elif "rag" in name: icon = "📄"
                            status.write(f"{icon} Using **{name.replace('_', ' ')}**...")

                    if node == "tools" and chunk.content:
                        status.write("✅ Analyzed tool results...")

                    elif (
                        node == "chat_node"
                        and getattr(chunk, "type", None) in ("ai", "AIMessageChunk")
                        and chunk.content
                    ):
                        full_response += chunk.content
                        placeholder.markdown(format_assistant_markdown(full_response) + " ▌")

                placeholder.markdown(format_assistant_markdown(full_response))
                status.update(label="Response ready", state="complete", expanded=False)

            except Exception as exc:
                status.update(label="An error occurred", state="error", expanded=True)
                full_response = f"I encountered an issue: `{exc}`"
                placeholder.markdown(full_response)

    st.session_state["messages"].append(
        {"role": "assistant", "content": full_response}
    )
