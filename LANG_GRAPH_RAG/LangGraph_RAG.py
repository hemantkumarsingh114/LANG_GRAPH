import os
from dotenv import load_dotenv
from langchain_core.tools import tool
from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages
from langchain_community.vectorstores import FAISS
from langgraph.graph import StateGraph, START, END
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# Set Project Name:
os.environ['LANGCHAIN_PROJECT'] = 'LANGRAPH_RAG'

# 1. LLM-->
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")


# 2. LOAD THE DOCUMENT-->
loader = PyMuPDFLoader("intro-to-ml.pdf")
docs = loader.load()
print(len(docs))


# 3. CHUNKING-->
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)
print(len(chunks))


# 4. EMBEDDINGS-->
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_store = FAISS.from_documents(chunks, embeddings)
print(vector_store)


# 5. RETRIEVER-->
retriever = vector_store.as_retriever(search_type='similarity', search_kwargs={'k':4})


# 6. RAG TOOL--> 
@tool
def rag_tool(query):

    """
    Retrieve relevant information from the pdf document.
    Use this tool when the user asks factual / conceptual questions
    that might be answered from the stored documents.
    """
    result = retriever.invoke(query)

    context = [doc.page_content for doc in result]
    metadata = [doc.metadata for doc in result]

    return {
        'query': query,
        'context': context,
        'metadata': metadata
    }

tools = [rag_tool]
llm_with_tools = llm.bind_tools(tools)


# 7. LANGGRAPH CHATSTATE-->
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    

# 8. Function-->
def chat_node(state: ChatState):

    messages = state['messages']
    response = llm_with_tools.invoke(messages)
    return {'messages': [response]}
    
tool_node = ToolNode(tools)


# 9. Graph-->
graph = StateGraph(ChatState)

# Add Nodes
graph.add_node('chat_node', chat_node)
graph.add_node('tools', tool_node)

# Add Edges
graph.add_edge(START, 'chat_node')
graph.add_conditional_edges('chat_node', tools_condition)
graph.add_edge('tools', 'chat_node')

# Compile
chatbot = graph.compile()

# 10. RESULT-->
result = chatbot.invoke(
    {
        "messages": [HumanMessage(content=("What is supervised learning?"))]
    }
)

#print(result['messages'][-1].content)
print(result["messages"][-1].text)