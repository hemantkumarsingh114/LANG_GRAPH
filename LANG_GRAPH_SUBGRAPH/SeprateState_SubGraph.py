import os
from dotenv import load_dotenv
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Set Project Name:
os.environ['LANGCHAIN_PROJECT'] = 'LANGGRAPH_SubGraph'

# 1. Sub State
class SubState(TypedDict):

    input_text: str
    translated_text: str

#2. SubGraph LLM
subgraph_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# 3. SubGraph Node
def translate_text(state: SubState):
    prompt = f"""
    Translate the following text to Hindi.
    Keep it natural and clear. Do not add extra content.

    Text: {state["input_text"]}
    """.strip()
    
    translated_text = subgraph_llm.invoke(prompt).content
    return {'translated_text': translated_text}

# 6. Graph SubGraph
subgraph_builder = StateGraph(SubState)

subgraph_builder.add_node('translate_text', translate_text)

subgraph_builder.add_edge(START, 'translate_text')
subgraph_builder.add_edge('translate_text', END)

# Compile
subgraph = subgraph_builder.compile()

# 7. Parent State
class ParentState(TypedDict):

    question: str
    answer_eng: str
    answer_hin: str

# 8. Parent LLM
parent_llm  = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# 9. Parent Node
def generate_answer(state: ParentState):

    answer = parent_llm.invoke(f"You are a helpful assistant. Answer clearly.\n\nQuestion: {state['question']}").content
    return {'answer_eng': answer[0]['text']}

def translate_answer(state: ParentState):
    
    # call the subgraph
    result = subgraph.invoke({'input_text': state['answer_eng']})
    return {'answer_hin': result['translated_text'][0]['text']}

# 10. Parent Graph
parent_builder = StateGraph(ParentState)

parent_builder.add_node("answer", generate_answer)
parent_builder.add_node("translate", translate_answer)

parent_builder.add_edge(START, 'answer')
parent_builder.add_edge('answer', 'translate')
parent_builder.add_edge('translate', END)

# Compile
graph = parent_builder.compile()

result = graph.invoke({'question': 'What is quantum physics'})

print("English:->\n", result['answer_eng'])
print("\nHindi:->\n", result['answer_hin'])