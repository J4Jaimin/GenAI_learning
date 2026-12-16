import streamlit as st
from langgraph_backend import chatbot
from langchain_core.messages import HumanMessage

# st.session_state -> dict -> 
CONFIG = {'configurable': {'thread_id': 'thread-1'}}


def format_assistant_markdown(text: str) -> str:
    """Convert common LaTeX math delimiters to Streamlit's Markdown math syntax."""
    return (
        text.replace(r"\[", "$$")
        .replace(r"\]", "$$")
        .replace(r"\(", "$")
        .replace(r"\)", "$")
    )


if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

# loading the conversation history
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

#{'role': 'user', 'content': 'Hi'}
#{'role': 'assistant', 'content': 'Hi=ello'}

user_input = st.chat_input('Type here')

if user_input:

    # first add the message to message_history
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        with st.status("Thinking...", expanded=True) as activity:
            activity.write("Preparing a response")
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                node = metadata.get("langgraph_node")
                tool_calls = getattr(message_chunk, "tool_call_chunks", None) or getattr(message_chunk, "tool_calls", None) or []
                for call in tool_calls:
                    tool_name = call.get("name")
                    if tool_name:
                        activity.write(f"Calling **{tool_name.replace('_', ' ')}**…")

                if node == "tools" and message_chunk.content:
                    activity.write("Tool finished; using its result")
                elif (
                    node == "chat_node"
                    and getattr(message_chunk, "type", None) in ("ai", "AIMessageChunk")
                    and message_chunk.content
                ):
                    full_response += message_chunk.content
                    message_placeholder.markdown(format_assistant_markdown(full_response))

            activity.update(label="Response ready", state="complete", expanded=False)
    
    ai_message = full_response
    # first add the message to message_history
    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})
