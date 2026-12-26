# STM - InMemorySaver

import os
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, MessagesState

load_dotenv()

# Set Project Name:
os.environ['LANGCHAIN_PROJECT'] = 'LANGGRAPH_STM'

# 1. LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# 2. Node Function
def call_model(state: MessagesState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

# 3. GRAPH
builder = StateGraph(MessagesState)

builder.add_node("call_model", call_model)
builder.add_edge(START, "call_model")

# Compile
graph = builder.compile()
#print(graph)

# 4. Without Checkpointer
print(graph.invoke({"messages": [{"role": "user", "content": "Hi! My name is Hemant."}]}))
print(graph.invoke({"messages": [{"role": "user", "content": "What is my name?"}]}))

# 5. Node Function
def call_model(state: MessagesState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}
# 3. GRAPH
builder = StateGraph(MessagesState)

builder.add_node("call_model", call_model)
builder.add_edge(START, "call_model")

# Compile
graph = builder.compile()
#print(graph)

# 4. Checkpointer & Thread
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "thread-1"}}
config2 = {"configurable": {"thread_id": "thread-2"}}

# 5. Invoke
graph.invoke({"messages": [{"role": "user", "content": "Hi! My name is Hemant."}]}, config)
graph.invoke({"messages": [{"role": "user", "content": "What is my name?"}]}, config)
#graph.invoke({"messages": [{"role": "user", "content": "What is my name?"}]}, config2)

# 6. See the State
snap = graph.get_state(config)
#snap = graph.get_state(config2)
vals = snap.values

for m in vals.get("messages", []):
    if isinstance(m, HumanMessage):
        print("HumanMessage :", m.content)
    elif isinstance(m, AIMessage):
        print("AIMessage :", m.content[0]["text"])
