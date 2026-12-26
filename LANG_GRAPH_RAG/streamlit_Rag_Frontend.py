# RUN-->streamlit run streamlit_Rag_Frontend.py
import uuid
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langGraph_Rag_Backend import (chatbot, ingest_pdf, retrieve_all_threads, thread_document_metadata)

# Utility Function-->
def generate_thread_id():
    thread_id = str(uuid.uuid4())
    return thread_id

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(st.session_state['thread_id'])
    st.session_state['message_history'] = []
    
def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].insert(0, thread_id)

def load_conversation(thread_id):
    state = chatbot.get_state(config={'configurable': {'thread_id': thread_id}})
    return state.values.get('messages', [])

def get_chat_title(thread_id):
    messages = load_conversation(thread_id)

    for msg in messages:
        if isinstance(msg, HumanMessage):
            title = msg.content

            if isinstance(title, list):
                title = " ".join(block.get("text", "") for block in title
                                 if isinstance(block, dict))

            title = str(title).strip()
            return title[:35] + "..." if len(title) > 35 else title

    return "New Chat"


# Session Setup-->
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

if "ingested_docs" not in st.session_state:
    st.session_state["ingested_docs"] = {}

add_thread(st.session_state["thread_id"])

thread_key = str(st.session_state["thread_id"])
thread_docs = st.session_state["ingested_docs"].setdefault(thread_key, {})
threads = st.session_state["chat_threads"]
selected_thread = None


# Sidebar UI-->
st.sidebar.title("LangGraph ChatBot")
#st.sidebar.markdown(f"**Thread ID:** `{thread_key}`")

if st.sidebar.button("New Chat", use_container_width=True):
    reset_chat()
    st.rerun()

if thread_docs:
    latest_doc = list(thread_docs.values())[-1]
    st.sidebar.success(f"Using `{latest_doc.get('filename')}` "
                       f"({latest_doc.get('chunks')} chunks from {latest_doc.get('documents')} pages)")
else:
    st.sidebar.info("No PDF Indexed Yet.")

uploaded_pdf = st.sidebar.file_uploader("Upload a PDF for this Chat", type=["pdf"])

if uploaded_pdf:
    if uploaded_pdf.name in thread_docs:
        st.sidebar.info(f"`{uploaded_pdf.name}` Already processed for this chat.")

    else:
        with st.sidebar.status("Indexing PDF…", expanded=True) as status_box:
            summary = ingest_pdf(
                uploaded_pdf.getvalue(),
                thread_id=thread_key,
                filename=uploaded_pdf.name)
            
            thread_docs[uploaded_pdf.name] = summary
            status_box.update(label="✅ PDF indexed", state="complete", expanded=False)

st.sidebar.subheader("Recent Chats")

if not threads:
    st.sidebar.write("No Recent Chat Yet.")

else:
    for thread_id in threads:
        chat_title = get_chat_title(thread_id)

        if st.sidebar.button(chat_title, key=f"side-thread-{thread_id}"):
            selected_thread = thread_id


# Main UI-->Loading the Conversation History-->
st.title("Multi Utility ChatBot")

# Chat Area-->
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])

user_input = st.chat_input("Ask about your document or use tools")

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.text(user_input)

    CONFIG = {
        "configurable": {"thread_id": thread_key},
        "metadata": {"thread_id": thread_key},
        "run_name": "chat_turn",
    }

    # Assistant with Streaming
    with st.chat_message("assistant"):
        status_holder = {"box": None}

        def ai_only_stream():
            for message_chunk, _ in chatbot.stream({"messages": [HumanMessage(content=user_input)]}, config=CONFIG, stream_mode="messages"):
                
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")

                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(f"🔧 Using `{tool_name}` …", expanded=True)
                        
                    else:
                        status_holder["box"].update(label=f"🔧 Using `{tool_name}` …", state="running", expanded=True)

                if isinstance(message_chunk, AIMessage):
                    content = message_chunk.content

                    if isinstance(content, str):
                        yield content

                    elif isinstance(content, list):
                        for block in content:
                            if isinstance(block, str):
                                yield block
                            elif isinstance(block, dict) and block.get("type") == "text":
                                yield block.get("text", "")

        ai_message = st.write_stream(ai_only_stream())

        if status_holder["box"] is not None:
            status_holder["box"].update( label="✅ Tool finished", state="complete", expanded=False)

    st.session_state["message_history"].append({"role": "assistant", "content": ai_message})

    doc_meta = thread_document_metadata(thread_key)

    if doc_meta:
        st.caption(
            f"Document indexed: {doc_meta.get('filename')} "
            f"(chunks: {doc_meta.get('chunks')}, pages: {doc_meta.get('documents')})"
        )


st.divider()

if selected_thread:
    st.session_state["thread_id"] = selected_thread
    messages = load_conversation(selected_thread)

    temp_messages = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            temp_messages.append({"role": "user", "content": msg.content})

        elif isinstance(msg, AIMessage):
            if isinstance(msg.content, list):
                content = " ".join(block.get("text", "") for block in msg.content
                                   if isinstance(block, dict) and block.get("type") == "text")
            else:
                content = msg.content

            if content:
                temp_messages.append({"role": "assistant", "content": content})

    st.session_state["message_history"] = temp_messages
    st.session_state["ingested_docs"].setdefault(str(selected_thread), {})
    st.rerun()