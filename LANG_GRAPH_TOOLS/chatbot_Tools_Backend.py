import os
import sqlite3
import requests
from dotenv import load_dotenv
from langchain_core.tools import tool
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

load_dotenv()

os.environ["GOOGLE_GENAI_API_VERSION"] = "v1beta"

# 1. LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
r'''llm_endpoint = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation")

llm = ChatHuggingFace(llm=llm_endpoint)'''

# 2. Tools
search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul,div
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Divison by Zero is not allowed!"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}
            
        return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}
  
    except Exception as e:
        return {"error": str(e)}
        

@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage with API Key in the URL.
    """
    api_key = os.getenv("ALPHAVANTAGE_API_KEY")
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={api_key}"
    
    response = requests.get(url)
    return response.json()
    

# 3. Make tool List
tools = [search_tool, get_stock_price, calculator]
llm_with_tools = llm.bind_tools(tools)

# 4. Creating State
class ChatState(TypedDict):

    messages: Annotated[list[BaseMessage], add_messages]
    
# 5. Function
def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call."""
    messages = state['messages']
    response = llm_with_tools.invoke(messages)

    return {'messages': [response]}
    
tool_node = ToolNode(tools)

# 6. Connection & CheckPointer
conn = sqlite3.connect(database=r"D:\LANG_GRAPH\LANG_GRAPH_TOOLS\chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

# 7. Graph
graph = StateGraph(ChatState)

# Add Nodes
graph.add_node('chat_node', chat_node)
graph.add_node('tools', tool_node)
graph.add_edge('tools', 'chat_node')

# Add Edges
graph.add_edge(START, 'chat_node')
graph.add_conditional_edges('chat_node', tools_condition)

# Compile
chatbot = graph.compile(checkpointer=checkpointer)

# 7. Helper Function
def retrieve_all_threads():
    all_threads = []
    for checkpoint in checkpointer.list(None):
        thread_id = checkpoint.config['configurable']['thread_id']
        if thread_id not in all_threads:
            all_threads.append(thread_id)
    
    return all_threads
