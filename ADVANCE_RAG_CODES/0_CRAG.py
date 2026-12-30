import os, re, json
from dotenv import load_dotenv
from typing import TypedDict, List
from langchain_ollama import ChatOllama
from langchain_core.documents import Document
from langgraph.graph import StateGraph, START, END
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# Set Project Name:
#os.environ['LANGCHAIN_PROJECT'] = 'ADVANCE_CRAG'

# 1) Load Multiple PDF Documents using PyMuPDF
docs = []
folder_path = "./Documents"

if not os.path.isdir(folder_path):
    raise FileNotFoundError(f"Folder not found: {folder_path}")

pdf_files = [
    file for file in os.listdir(folder_path)
    if file.lower().endswith(".pdf")
]

if not pdf_files:
    raise ValueError("No PDF files found in Documents folder.")

for file in pdf_files:
    docs.extend(
        PyMuPDFLoader(os.path.join(folder_path, file)).load()
    )

print("Total Documents Loaded:", len(docs))

# 2) Chunk
chunks = RecursiveCharacterTextSplitter(
    chunk_size=900,
    chunk_overlap=150
).split_documents(docs)

# Clean text
for d in chunks:
    d.page_content = d.page_content.encode(
        "utf-8", "ignore"
    ).decode("utf-8", "ignore")

print("Total Chunks:", len(chunks))

if not chunks:
    raise ValueError("No text chunks generated from PDFs.")

# 3) Index
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

index_path = "./faiss_index"

if os.path.exists(os.path.join(index_path, "index.faiss")):
    vector_store = FAISS.load_local(
        index_path,
        embeddings,
        allow_dangerous_deserialization=True
    )

    existing_sources = {
        doc.metadata.get("source")
        for doc in vector_store.docstore._dict.values()
    }

    new_chunks = [
        doc for doc in chunks
        if doc.metadata.get("source") not in existing_sources
    ]

    if new_chunks:
        vector_store.add_documents(new_chunks)
        vector_store.save_local(index_path)

    print("Existing FAISS Index Loaded")

else:
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(index_path)
    print("New FAISS Index Created and Saved")

# 4) Retriever
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

# 5) LLM + State
llm = ChatOllama(
    model="qwen3.5:4b",
    temperature=0,
    options={"num_predict": 700}
)

class State(TypedDict):
    question: str
    docs: List[Document]

    strips: List[str]
    kept_strips: List[str]
    refined_context: str

    answer: str

# 6) Retrieve Node
def retrieve(state: State):
    q = state["question"]
    return {
        "docs": retriever.invoke(q)
    }

# 7) Sentence Decomposer
def decompose_to_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)

    return [
        s.strip()
        for s in sentences
        if len(s.strip()) > 20
    ]

# 8) Batch Filter Prompt
filter_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict relevance filter.\n"
            "Select all sentence numbers that directly help answer the question.\n"
            "Do not miss relevant information.\n"
            "Do not rewrite the sentences.\n"
            "Return ONLY valid JSON in this format: "
            '{{"keep": [1, 3, 5]}}'
        ),
        (
            "human",
            "Question: {question}\n\n"
            "Sentences:\n{sentences}"
        ),
    ]
)

filter_chain = filter_prompt | llm.bind(format="json")

# 9) REFINING (Decompose -> Batch Filter -> Recompose)
def refine(state: State) -> State:
    q = state["question"]

    # Combine retrieved docs into one context
    context = "\n\n".join(
        d.page_content for d in state["docs"]
    ).strip()

    # 1) DECOMPOSITION
    strips = decompose_to_sentences(context)

    # 2) BATCH FILTERING
    kept = []

    if strips:
        sentences = "\n".join(
            f"{i+1}. {s}"
            for i, s in enumerate(strips)
        )

        try:
            response = filter_chain.invoke({
                "question": q,
                "sentences": sentences
            })

            raw_response = response.content
            if not isinstance(raw_response, str) or not raw_response.strip():
                raise ValueError("Empty filter response")

            print("\nFILTER RAW RESPONSE:", repr(raw_response))

            result = json.loads(raw_response)

            if not isinstance(result, dict):
                raise ValueError("Invalid JSON structure")

            selected = result.get("keep")

            if not isinstance(selected, list) or not selected:
                raise ValueError("Empty or invalid keep list")

            if not all(
                type(i) is int and 1 <= i <= len(strips)
                for i in selected
            ):
                raise ValueError("Invalid sentence numbers")

            selected = set(selected)

            kept = [
                s for i, s in enumerate(strips)
                if i + 1 in selected
            ]

        except (ValueError, TypeError, json.JSONDecodeError, AttributeError) as e:

            print("Filtering failed:", str(e))
            print("Keeping original context.")

            kept = strips

    # 3) RECOMPOSE
    refined_context = "\n".join(kept).strip()

    return {
        "strips": strips,
        "kept_strips": kept,
        "refined_context": refined_context,
    }

# 10) Answer Prompt
answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful ML tutor. "
            "Answer ONLY using the provided refined context.\n"
            "If the context is empty or insufficient, say: "
            "'I don't know based on the provided books.'",
        ),
        (
            "human",
            "Question: {question}\n\n"
            "Refined context:\n{refined_context}"
        ),
    ]
)

# 11) Generate Answer
def get_text(content):

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        return "".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ).strip()

    return ""

def generate(state: State) -> State:

    answer_chain = answer_prompt | llm

    inputs = {
        "question": state["question"],
        "refined_context": state["refined_context"]
    }

    out = answer_chain.invoke(inputs)

    answer = get_text(out.content)

    # Retry only if the model returns an empty response
    if not answer:
        print("Empty answer received. Retrying once...")

        out = answer_chain.invoke(inputs)
        answer = get_text(out.content)

    if not answer:
        answer = "The model returned an empty response. Please try again."

    return {
        "answer": answer
    }

# 12) Build Graph
g = StateGraph(State)

g.add_node("retrieve", retrieve)
g.add_node("refine", refine)
g.add_node("generate", generate)

g.add_edge(START, "retrieve")
g.add_edge("retrieve", "refine")
g.add_edge("refine", "generate")
g.add_edge("generate", END)

# Compile
app = g.compile()

# 13) RUN
res = app.invoke({
    "question": "Explain the bias-variance tradeoff",
    "docs": [],
    "strips": [],
    "kept_strips": [],
    "refined_context": "",
    "answer": ""
})

print("\nTotal Sentences:", len(res["strips"]))
print("Kept Sentences:", len(res["kept_strips"]))

print("\nFINAL ANSWER:\n")
print(res["answer"])