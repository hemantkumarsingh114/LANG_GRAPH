# RUN-->python -m streamlit run streamlit_Frontend_Database.py
import uuid
import json, os
import streamlit as st
from langchain_core.messages import HumanMessage
from chatbot_Tools_Backend import chatbot, retrieve_all_threads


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


# Session Setup-->
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()

if 'thread_titles' not in st.session_state:
    if os.path.exists('thread_titles.json'):
        st.session_state['thread_titles'] = json.load(open('thread_titles.json'))
    else:
        st.session_state['thread_titles'] = {}

add_thread(st.session_state['thread_id'])


# Sidebar UI-->
st.sidebar.title('LangGraph ChatBot')

if st.sidebar.button('New Chat'):
    reset_chat()

st.sidebar.header('Recent Chat')

for thread_id in st.session_state['chat_threads']:
    if thread_id not in st.session_state['thread_titles']:
        continue
    title = st.session_state['thread_titles'].get(thread_id)
    
    if st.sidebar.button(title, key=thread_id):
        st.session_state['thread_id'] = thread_id
        messages = load_conversation(thread_id)
        
        temp_messages = []
        for msg in messages:
            role = 'user' if isinstance(msg, HumanMessage) else 'assistant'
            temp_messages.append({'role': role, 'content': msg.content})
        
        st.session_state['message_history'] = temp_messages


# Main UI-->Loading the Conversation History-->
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])


user_input = st.chat_input('Ask anything')

if user_input:
    
    is_new_thread = st.session_state['thread_id'] not in st.session_state['thread_titles']
    if is_new_thread:
        st.session_state['thread_titles'][st.session_state['thread_id']] = user_input[:30]
        json.dump(st.session_state['thread_titles'], open('thread_titles.json', 'w'))
    
    # User->
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)


    # Assistant with Streaming
    #CONFIG = {'configurable': {'thread_id': st.session_state['thread_id']}}
    CONFIG = {
        'configurable': {'thread_id': st.session_state['thread_id']},
        'metadata': {'thread_id': st.session_state['thread_id']},
        'run_name': 'chat_turn'
    }

    with st.chat_message('assistant'):
        
        ai_message = st.write_stream(message_chunk.content for message_chunk, metadata in chatbot.stream(
            {'messages': [HumanMessage(content=user_input)]},
            config=CONFIG,
            stream_mode='messages'
        )

        if metadata.get('langgraph_node') == 'chat_node'
        and message_chunk.content
        and not message_chunk.tool_calls)

    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})

    if is_new_thread:
        st.rerun()
