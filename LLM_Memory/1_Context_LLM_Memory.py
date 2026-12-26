# SHORT TERM MEMORY-->

import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Set Project Name:
os.environ['LANGCHAIN_PROJECT'] = 'LANGGRAPH_MEMORY'

# 1. LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

#2. Context
msg = ['My Name is HEMANT!']

# 3. INVOKE
Output = llm.invoke(msg).content
print(Output[0]["text"])

# 4. Append
msg.append(Output[0]["text"])
print(msg)

# 5. Append Question
msg.append("What is my Name?")
print(msg)

# 6. Result
result = llm.invoke(msg).content
print(result[0]["text"])