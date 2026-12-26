# WITHOUT MEMORY-->

import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Set Project Name:
os.environ['LANGCHAIN_PROJECT'] = 'LANGGRAPH_MEMORY'

# 1. LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

#2. INVOKE
print(llm.invoke('My Name is Hemant!').content)

print(llm.invoke('What is My Nmae?').content)