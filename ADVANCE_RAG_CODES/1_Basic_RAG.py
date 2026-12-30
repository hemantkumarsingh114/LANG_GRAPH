import os
from dotenv import load_dotenv
from typing import TypedDict, List
from langchain_ollama import ChatOllama
from langchain_core.documents import Document
from langgraph.graph import StateGraph, START, END
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# Set Project Name:
os.environ['LANGCHAIN_PROJECT'] = 'ADVANCE_RAG'

# 1) Load Multiple PDF Documents using PyMuPDF
docs = []

folder_path = "./Documents"

for file in os.listdir(folder_path):
    if file.endswith(".pdf"):
        docs.extend(
            PyMuPDFLoader(os.path.join(folder_path, file)).load()
        )

print("Total Documents Loaded->:", len(docs))

# 2) Chunk
chunks = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150).split_documents(docs)

# 3) Clean text to avoid UnicodeEncodeError (surrogates from PDF extraction)
for d in chunks:
    d.page_content = d.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")

print("Total Chunks:", len(chunks))
#print("First Chunk:", chunks[10].page_content)
#print("First Chunk Metadata:", chunks[10].metadata)

# 4) Index
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

if os.path.exists("./faiss_index/index.faiss"):
    vector_store = FAISS.load_local("./faiss_index", embeddings, allow_dangerous_deserialization=True)
    print("Existing FAISS Index Loaded")

else:
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local("./faiss_index")
    print("New FAISS Index Created and Saved")

# 5) Retriever
retriever = vector_store.as_retriever(search_type='similarity', search_kwargs={'k':4})

# 6) LLM +  State + Prompt
#llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
llm = ChatOllama(model="qwen3.5:4b", temperature=0)

class State(TypedDict):
    question: str
    docs: List[Document]
    answer: str

# 7) Prompt + Node Function
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Answer only from the context. If not in context, say you don't know."),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ]
)

def retrieve(state):
    q = state["question"]
    return {"docs": retriever.invoke(q)}

def generate(state):
    context = "\n\n".join(d.page_content for d in state["docs"])
    out = (prompt | llm).invoke({"question": state["question"], "context": context})
    return {"answer": out.content}

# 8) Build Graph
g = StateGraph(State)

g.add_node("retrieve", retrieve)
g.add_node("generate", generate)

g.add_edge(START, "retrieve")
g.add_edge("retrieve", "generate")
g.add_edge("generate", END)

# Compile
app = g.compile()
#print(app.get_graph().draw_ascii())

# 9) Run
res = app.invoke({"question": "What is deep learning.", "docs": [], "answer": ""})
print(res["answer"][0]["text"] if isinstance(res["answer"], list) else res["answer"])


# Retrieved Documents
print(res['docs'][0].page_content)
print('*'*100)
print(res['docs'][1].page_content)
print('*'*100)
print(res['docs'][2].page_content)
print('*'*100)
print(res['docs'][3].page_content)