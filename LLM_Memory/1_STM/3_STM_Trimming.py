import os
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, MessagesState
from langchain_core.messages.utils import trim_messages,count_tokens_approximately

load_dotenv()

# Set Project Name:
os.environ['LANGCHAIN_PROJECT'] = 'LANGGRAPH_STM'

# 1. LLM & TOKEN
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
MAX_TOKENS = 150

# 2. Node Function
def call_model(state: MessagesState):
    
    # Trim conversation history -> last N messages that fit within the token budget
    messages = trim_messages(
        state["messages"],
        strategy="last",                      
        token_counter=count_tokens_approximately,
        max_tokens=MAX_TOKENS
    )

    print('Current Token Count ->', count_tokens_approximately(messages=messages))
    
    for message in messages:
        content = message.content
        if isinstance(content, list):
            print(content[0]["text"])
        else:
            print(content)

    response = llm.invoke(messages)
    return {"messages": [response]}

# 3. GRAPH
builder = StateGraph(MessagesState)

builder.add_node("call_model", call_model)
builder.add_edge(START, "call_model")

# Checkpointer
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)
#print(graph)

# 4. THREAD & Invoke LLM-1
config = {"configurable": {"thread_id": "chat-1"}}

result = graph.invoke({"messages": [{"role": "user", "content": "Hi, my name is Hemant."}]}, config)
print(result["messages"][-1].content[0]["text"])

# Invoke LLM-2
result = graph.invoke({"messages": [{"role": "user", "content": "I am learning LangGraph."}]}, config)
print(result["messages"][-1].content[0]["text"])

# Invoke LLM-3
result = graph.invoke({"messages": [{"role": "user", "content": "Can you explain short term memory?"}]}, config)
print(result["messages"][-1].content[0]["text"])

# Invoke LLM-4
result = graph.invoke({"messages": [{"role": "user", "content": "What is my name?"}]}, config)
print(result["messages"][-1].content[0]["text"])


# 5. Summarization
for item in graph.get_state(config).values['messages']:
    content = item.content
    print(content[0]["text"] if isinstance(content, list) else content)
    print('-'*120)