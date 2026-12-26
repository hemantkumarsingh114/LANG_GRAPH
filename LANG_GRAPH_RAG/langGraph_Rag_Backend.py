from __future__ import annotations

import os
import sqlite3
import requests
import tempfile
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph.message import add_messages
from langchain_community.vectorstores import FAISS
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.runnables import RunnableConfig
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import Annotated, Any, Dict, Optional, TypedDict
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

load_dotenv()

# Set Project Name:
os.environ['LANGCHAIN_PROJECT'] = 'LANGRAPH_RAG'

# 1. LLM + Embeddings
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")   # gemini-2.5-flash
#llm = ChatOllama(model="qwen2.5:0.5b", temperature=0)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


# 2. RAG-->PDF Ingestion, Chunking, Vector Store, Retreivers
_THREAD_RETRIEVERS: Dict[str, Any] = {}
_THREAD_METADATA: Dict[str, dict] = {}


def _get_retriever(thread_id: Optional[str]):
    """Fetch the retriever for a thread if available."""
    if thread_id and thread_id in _THREAD_RETRIEVERS:
        return _THREAD_RETRIEVERS[thread_id]
    return None


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    """
    Build a FAISS retriever for the uploaded PDF and store it for the thread.
    Returns a summary dict that can be surfaced in the UI.
    """
    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        loader = PyMuPDFLoader(temp_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""])
        chunks = splitter.split_documents(docs)

        vector_store = FAISS.from_documents(chunks, embeddings)
        retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

        _THREAD_RETRIEVERS[str(thread_id)] = retriever
        _THREAD_METADATA[str(thread_id)] = {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }

        return {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks)
        }
    
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass


# 3. Tools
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


@tool
def rag_tool(query: str, config: RunnableConfig) -> dict:
    """Retrieve relevant information from uploaded PDF."""

    thread_id = config["configurable"]["thread_id"]
    retriever = _get_retriever(thread_id)

    if retriever is None:
        return {"error": "No document indexed for this chat."}

    result = retriever.invoke(query)

    return {
        "query": query,
        "context": [doc.page_content for doc in result],
        "metadata": [doc.metadata for doc in result],
        "source_file": _THREAD_METADATA.get(str(thread_id), {}).get("filename")
    }


# 4. Make tool List
tools = [ get_stock_price, calculator, rag_tool]
llm_with_tools = llm.bind_tools(tools)


# 5. Creating State
class ChatState(TypedDict):

    messages: Annotated[list[BaseMessage], add_messages]


# 6. Function
def chat_node(state: ChatState, config):
    """LLM node that may answer or request a tool call."""

    thread_id = config["configurable"]["thread_id"]

    system_prompt = SystemMessage(content="""
    You are an Indian Legal Assistant.

    1. For questions related to the uploaded PDF, always use rag_tool.
    2. For general knowledge questions, use search_tool.
    3. For latest information, current events, and updated facts, use search_tool.
    4. Answer legal questions only using the retrieved PDF context.
    5. Do not use general knowledge or laws from other countries for legal questions.
    6. Mention relevant Section numbers wherever available.
    7. If the answer is not available in the PDF, clearly say so.
    8. Never invent information.
    """)

    messages = [system_prompt] + state['messages']
    response = llm_with_tools.invoke(messages)

    return {'messages': [response]}

tool_node = ToolNode(tools)

# 7. Connection & CheckPointer
conn = sqlite3.connect(database=r"D:\LANG_GRAPH\LANG_GRAPH_RAG\rag.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

# 8. Graph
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

# 9. Helper Function
def retrieve_all_threads():
    all_threads = []
    for checkpoint in checkpointer.list(None):
        thread_id = checkpoint.config['configurable']['thread_id']
        if thread_id not in all_threads:
            all_threads.append(thread_id)
    
    return all_threads


def thread_has_document(thread_id: str) -> bool:
    return str(thread_id) in _THREAD_RETRIEVERS


def thread_document_metadata(thread_id: str) -> dict:
    return _THREAD_METADATA.get(str(thread_id), {})