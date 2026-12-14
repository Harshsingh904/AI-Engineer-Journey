import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
load_dotenv()
my_api_key=os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("API key is missing")

client=Groq(api_key=my_api_key)
model="openai/gpt-oss-120b"
#step1
knowledge_base={
    "age": "Narendra Modi was born on 17 September 1950, making him 73 years old as of 2023.",
    "net_worth": "Narendra Modi's net worth is estimated to be around $1.3 million, according to various sources."
}
#step2 retrievel
def retrieve_info(question):
    context=""
    if "age" in question.lower():
        context=knowledge_base["age"]
    elif "net worth" in question.lower():
        context=knowledge_base["net_worth"]
    else:
        context="I don't have information on that topic."
    return context

def ask_llm(question):
    context=retrieve_info(question)
    sys_prompt=f"ans in one line only, based on the context provided: '{context}', if no context is provided, say 'I don't know'."
    system_message={"role":"system",
                    "content":sys_prompt}
    message={"role":"user",
             "content":question}
    messages=[system_message, message]
    response=client.chat.completions.create(model=model,messages=messages)
    answer=response.choices[0].message.content
    return answer

question="Do you know the net worth of Narendra Modi? "
answer=ask_llm(question)
print(answer)
