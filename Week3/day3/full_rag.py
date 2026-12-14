
import os
from dotenv import load_dotenv
from groq import Groq
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API key is missing")

client = Groq(api_key=my_api_key)
groqmodel = "openai/gpt-oss-120b"

documents = [
    "Employees receive a 10% discount on all products.",
    "Employees receive 15 days of paid annual leave.",
    "The standard working hours are 9 AM to 6 PM.",
    "Employees can work remotely two days per week.",
    "All products come with a one-year warranty.",
    "Customers can return products within 30 days.",
    "Refunds are processed within seven business days.",
    "New employees must complete a two-week onboarding program.",
]

document_embeddings = model.encode(documents)


def cosine_similarity(a, b):
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        return 0

    return dot_product / (norm_a * norm_b)


def retrieve(qembedding):
    scores = []

    for i, document in enumerate(document_embeddings):
        score = cosine_similarity(qembedding, document)
        scores.append((score, documents[i]))

    scores.sort(reverse=True)

    return scores[0]


def ask_llm(question, context):

    sys_prompt = f"""Answer in one line only, based on the context provided:
    '{context}'.
    If the answer is not available in the context, say 'I don't know'."""

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": question}
    ]

    response = client.chat.completions.create(
        model=groqmodel,
        messages=messages
    )

    return response.choices[0].message.content


query = "What is the refund policy?"

qembedding = model.encode(query)

score, context = retrieve(qembedding)

print("Retrieved context:", context)
print("Similarity score:", score)

answer = ask_llm(query, context)

print("Answer:", answer)
