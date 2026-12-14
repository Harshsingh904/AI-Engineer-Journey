import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
import numpy as np
from sentence_transformers import SentenceTransformer

def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    return dot_product / (norm_vec1 * norm_vec2)

model=SentenceTransformer("all-MiniLM-L6-v2") #384
text="Machine learning is fun"

res=model.encode(text)
print(res.shape)
print(res[:10])

t1="Machine learning is fun"
t2="deep learning is headache"

vec1=model.encode(t1)
vec2=model.encode(t2)
print(cosine_similarity(vec1, vec2))