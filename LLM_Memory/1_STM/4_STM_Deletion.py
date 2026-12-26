import os
from dotenv import load_dotenv
from langchain.messages import RemoveMessage
from langgraph.checkpoint.memory import InMemorySaver
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END, MessagesState

load_dotenv()

# Set Project Name:
os.environ['LANGCHAIN_PROJECT'] = 'LANGGRAPH_STM'

# 1. LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# 2. Node Function
def chat(state: MessagesState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

def delete_old_messages(state: MessagesState):
    msgs = state["messages"]

    # if more than 10 messages, delete the earliest 6
    if len(msgs) > 10:
        to_remove = msgs[:6]
        return {"messages": [RemoveMessage(id=m.id) for m in to_remove]}

    return {}

# 3. GRAPH
builder = StateGraph(MessagesState)

builder.add_node("chat", chat)
builder.add_node("cleanup", delete_old_messages)

builder.add_edge(START, "chat")
builder.add_edge("chat", "cleanup")   # run deletion after each response
builder.add_edge("cleanup", END)

# Compile & Checkpointer
graph = builder.compile(checkpointer=InMemorySaver())
#print(graph)

# 4. THREAD
config = {"configurable": {"thread_id": "t1"}}

# Run multiple turns
print(graph.invoke({"messages": [{"role": "user", "content": "Hi, I'm Hemant"}]}, config)["messages"][-1].content[0]["text"])
print(graph.invoke({"messages": [{"role": "user", "content": "Tell me about LangGraph"}]}, config)["messages"][-1].content[0]["text"])
print(graph.invoke({"messages": [{"role": "user", "content": "Now explain checkpointers"}]}, config)["messages"][-1].content[0]["text"])
print(graph.invoke({"messages": [{"role": "user", "content": "What is Langchain"}]}, config)["messages"][-1].content[0]["text"])
print(graph.invoke({"messages": [{"role": "user", "content": "What is Quantum Mechanics"}]}, config)["messages"][-1].content[0]["text"])
print(graph.invoke({"messages": [{"role": "user", "content": "What is Gen AI"}]}, config)["messages"][-1].content[0]["text"])
print(graph.invoke({"messages": [{"role": "user", "content": "What is my name"}]}, config)["messages"][-1].content[0]["text"])


# After the Cleanup
snap = graph.get_state(config)
print("Stored messages after cleanup:", len(snap.values["messages"]))