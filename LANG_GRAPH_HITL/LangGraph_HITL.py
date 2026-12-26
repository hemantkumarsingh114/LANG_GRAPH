import os
from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langchain_core.messages import AIMessage
from langgraph.types import interrupt, Command
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Set Project Name:
os.environ['LANGCHAIN_PROJECT'] = 'LANGGRAPH_HITL'

# 1. LLM
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash")

# 2. Chat State
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# 3. Function
def chat_node(state: ChatState):

    decision = interrupt({
        "type": "approval",
        "reason": "Model is about to answer a user question.",
        "question": state["messages"][-1].content,
        "instruction": "Approve this question? yes/no"
    })
    
    if decision["approved"].strip().lower() != "yes":
        return {"messages": [AIMessage(content="Not Approved.")]}
    
    else:
        response = llm.invoke(state["messages"])
        return {"messages": [response]}

# 4. Build the graph: START -> chat -> END
builder = StateGraph(ChatState)

# Adding Node
builder.add_node("chat", chat_node)

# Adding Edges
builder.add_edge(START, "chat")
builder.add_edge("chat", END)

# Checkpointer is required for interrupts
checkpointer = MemorySaver()

# Compile the app
app = builder.compile(checkpointer=checkpointer)

# 5. Create a new thread id for this conversation
config = {"configurable": {"thread_id": '1234'}}

# ---- STEP 1: user asks a question ----
initial_input = {
    "messages": [
        ("user", "Explain gradient descent in very simple terms.")
    ]
}

# Invoke the graph for the first time
result = app.invoke(initial_input, config=config)
print("Result-->", result)

# Extracting the Result
message = result['__interrupt__'][0].value
print("Message-->", message)

# User Input
user_input = input(f"\nBackend message - {message} \n Approve this question? (yes/no): ")

# Resume the graph with the approval decision
final_result = app.invoke(
    Command(resume={"approved": user_input}),
    config=config,
)

# Result
def extract_text(content):
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "")
                   for block in content
                   if isinstance(block, dict) and block.get("type") == "text")

print("Result-->", extract_text(final_result["messages"][-1].content))