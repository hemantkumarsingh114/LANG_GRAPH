import os
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, RemoveMessage
from langgraph.graph import StateGraph, START, END, MessagesState

load_dotenv()

# Set Project Name:
os.environ['LANGCHAIN_PROJECT'] = 'LANGGRAPH_STM'

# 1. LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# 2. State
class ChatState(MessagesState):
    summary: str

# 3. Node Function
def summarize_conversation(state: ChatState):
    existing_summary = state.get("summary", "")

    # Build summarization prompt
    if existing_summary:
        prompt = (
            f"Existing summary:\n{existing_summary}\n\n"
            "Extend the summary using the new conversation above."
        )
    else:
        prompt = "Summarize the conversation above."

    messages_for_summary = state["messages"] + [HumanMessage(content=prompt)]
    response = llm.invoke(messages_for_summary)

    # Keep only last 2 messages verbatim
    messages_to_delete = state["messages"][:-2]

    summary = response.content
    if isinstance(summary, list):
        summary = "".join(block["text"] for block in summary if block.get("type") == "text")

    return {
        "summary": summary,
        "messages": [RemoveMessage(id=m.id) for m in messages_to_delete],
    }

def chat_node(state: ChatState):
    messages = []

    if state.get("summary", ""):
        messages.append({
            "role": "system",
            "content": f"Conversation summary:\n{state.get('summary', '')}"
    })

    messages.extend(state["messages"])
    print(messages)

    response = llm.invoke(messages)
    return {"messages": [response]}

def should_summarize(state: ChatState):
    return len(state["messages"]) > 4

# 3. GRAPH
builder = StateGraph(ChatState)

builder.add_node("chat", chat_node)
builder.add_node("summarize", summarize_conversation)

builder.add_edge(START, "chat")
builder.add_conditional_edges(
    "chat",
    should_summarize,
    {
        True: "summarize",
        False: END,
    }
)

builder.add_edge("summarize", END)

# Compile & Checkpointer
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)
#print(graph)

# 4. THREAD
config = {"configurable": {"thread_id": "t1"}}

def run_turn(text: str):
    out = graph.invoke({"messages": [HumanMessage(content=text)]}, config=config)
    return out

# 5. Utility Function
def show_state():
    snap = graph.get_state(config)
    vals = snap.values
    print("\n--- STATE ---")
    print("summary:", vals.get("summary", ""))
    print("num_messages:", len(vals.get("messages", [])))
    print("messages:")
    for m in vals.get("messages", []):
        print("-", type(m).__name__, ":", m.content[:80])


# 6. Invoke
# Interaction 1
result = run_turn("What is Quantum Physics?")
content = result["messages"][-1].content
print(content[0]["text"] if isinstance(content, list) else content)

# Interaction 2
result = run_turn("What is Artificial Intelligence?")
content = result["messages"][-1].content
print(content[0]["text"] if isinstance(content, list) else content)

# Interaction 3
result = run_turn("How does Machine Learning work?")
content = result["messages"][-1].content
print(content[0]["text"] if isinstance(content, list) else content)

# After Summarization
show_state()