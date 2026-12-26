# IV. Merged Workflow-->
import os
import uuid
from typing import List
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END, MessagesState

load_dotenv()

# Set Project Name:
os.environ['LANGCHAIN_PROJECT'] = 'LANGGRAPH_LTM'

# 1) LTM store
store = InMemoryStore()

# 2) System Prompt Template
SYSTEM_PROMPT_TEMPLATE = """You are a helpful assistant with memory capabilities.
If user-specific memory is available, use it to personalize 
your responses based on what you know about the user.

Your goal is to provide relevant, friendly, and tailored 
assistance that reflects the user's preferences, context, and past interactions.

If the user's name or relevant personal context is available, always personalize your responses by:
    - Always Address the user by name (e.g., "Sure, Hemant...") when appropriate
    - Referencing known projects, tools, or preferences (e.g., "your MCP server python based project")
    - Adjusting the tone to feel friendly, natural, and directly aimed at the user

Avoid generic phrasing when personalization is possible.

Use personalization especially in:
    - Greetings and transitions
    - Help or guidance tailored to tools and frameworks the user uses
    - Follow-up messages that continue from past context

Always ensure that personalization is based only on known user details and not assumed.

In the end suggest 3 relevant further questions based on the current response and user profile

The user's memory (which may be empty) is provided as: {user_details_content}
"""

# 3) Memory Extraction LLM
memory_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# Pydantic Model
class MemoryItem(BaseModel):
    text: str = Field(description="Atomic user memory")
    is_new: bool = Field(description="True if new, false if duplicate")

class MemoryDecision(BaseModel):
    should_write: bool
    memories: List[MemoryItem] = Field(default_factory=list)

memory_extractor = memory_llm.with_structured_output(MemoryDecision)

# 4) Memory Prompt
MEMORY_PROMPT = """You are responsible for updating and maintaining accurate user memory.

CURRENT USER DETAILS (existing memories):
{user_details_content}

TASK:
- Review the user's latest message.
- Extract user-specific info worth storing long-term (identity, stable preferences, ongoing projects/goals).
- For each extracted item, set is_new=true ONLY if it adds NEW information compared to CURRENT USER DETAILS.
- If it is basically the same meaning as something already present, set is_new=false.
- Keep each memory as a short atomic sentence.
- No speculation; only facts stated by the user.
- If there is nothing memory-worthy, return should_write=false and an empty list.
"""

# 5) Node 1: Remember
def remember_node(state: MessagesState, config: RunnableConfig, *, store: BaseStore):
    user_id = config["configurable"]["user_id"]
    ns = ("user", user_id, "details")

    # existing memory
    items = store.search(ns)
    existing = "\n".join(it.value["data"] for it in items) if items else "(empty)"

    # last user message
    last_msg = state["messages"][-1].content

    decision: MemoryDecision = memory_extractor.invoke(
        [
            SystemMessage(content=MEMORY_PROMPT.format(user_details_content=existing)),
            {"role": "user", "content": last_msg},
        ]
    )

    if decision.should_write:
        for mem in decision.memories:
            if mem.is_new:
                store.put(ns, str(uuid.uuid4()), {"data": mem.text})

    return {}  # no message change

# 5) Node 2: Chat
chat_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

def chat_node(state: MessagesState, config: RunnableConfig, *, store: BaseStore):
    user_id = config["configurable"]["user_id"]
    ns = ("user", user_id, "details")

    items = store.search(ns)
    user_details = "\n".join(it.value["data"] for it in items) if items else ""

    system_msg = SystemMessage(
        content=SYSTEM_PROMPT_TEMPLATE.format(
            user_details_content=user_details or "(empty)"
        )
    )

    response = chat_llm.invoke([system_msg] + state["messages"])
    return {"messages": [response]}

# 6) Graph
builder = StateGraph(MessagesState)

builder.add_node("remember", remember_node)
builder.add_node("chat", chat_node)

builder.add_edge(START, "remember")
builder.add_edge("remember", "chat")
builder.add_edge("chat", END)

# Compile
graph = builder.compile(store=store)
#print(graph)

# 7) Demonstration
config = {"configurable": {"user_id": "u1"}}

result = graph.invoke({"messages": [{"role": "user", "content": "Hi, my name is Hemant"}]}, config)
content = result['messages'][-1].content
print(content[0]["text"] if isinstance(content, list) else content)

# Check stored memories
for it in store.search(("user", "u1", "details")):
    print(it.value["data"])

result = graph.invoke({"messages": [{"role": "user", "content": "I teach AI on YouTube"}]}, config)
content = result['messages'][-1].content
print(content[0]["text"] if isinstance(content, list) else content)

# Check stored memories
for it in store.search(("user", "u1", "details")):
    print(it.value["data"])


result = graph.invoke({"messages": [{"role": "user", "content": "Explain GenAI simply"}]}, config)
content = result['messages'][-1].content
print(content[0]["text"] if isinstance(content, list) else content)

# Check stored memories
for it in store.search(("user", "u1", "details")):
    print(it.value["data"])