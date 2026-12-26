import os
from dotenv import load_dotenv
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Set Project Name:
os.environ['LANGCHAIN_PROJECT'] = 'LANGGRAPH_SubGraph'

# 1. Sub State
class ParentState(TypedDict):

    question: str
    answer_eng: str
    answer_hin: str

# 2. SubGraph and Parent LLM
subgraph_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
parent_llm  = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# 3. Parent Node
def translate_text(state: ParentState):
    prompt = f"""
    Translate the following text to Hindi.
    Keep it natural and clear. Do not add extra content.

    Text:{state["answer_eng"]}
    """.strip()
    
    translated_text = subgraph_llm.invoke(prompt).content
    return {'answer_hin': translated_text[0]['text']}

# 4. Graph SubGraph
subgraph_builder = StateGraph(ParentState)

subgraph_builder.add_node('translate_text', translate_text)

subgraph_builder.add_edge(START, 'translate_text')
subgraph_builder.add_edge('translate_text', END)

# Compile
subgraph = subgraph_builder.compile()

# 5. SubGraph Node
def generate_answer(state: ParentState):

    answer = parent_llm.invoke(f"You are a helpful assistant. Answer clearly.\n\nQuestion: {state['question']}").content
    return {'answer_eng': answer[0]['text']}

# 7. Parent Graph
parent_builder = StateGraph(ParentState)

parent_builder.add_node("answer", generate_answer)
parent_builder.add_node("translate", subgraph)

parent_builder.add_edge(START, 'answer')
parent_builder.add_edge('answer', 'translate')
parent_builder.add_edge('translate', END)

# Compile
graph = parent_builder.compile()

result = graph.invoke({'question': 'What is supervised learning?'})

print("English:->\n", result['answer_eng'])
print("\nHindi:->\n", result['answer_hin'])