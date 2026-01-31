from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import openai
import pickle

# Load FAISS index
index = faiss.read_index("index/faiss.index")

# Load embeddings metadata
with open("index/metadata.pkl", "rb") as f:
    metadata = pickle.load(f)

# Load documents (optional if needed)
with open("index/documents.pkl", "rb") as f:
    documents = pickle.load(f)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Semantic Search
def semantic_search(query, top_k=10):
    query_vec = model.encode([query]).astype("float32")
    distances, indices = index.search(query_vec, top_k)

    results = []
    for idx in indices[0]:
        results.append({
            "text": documents[idx],
            "meta": metadata[idx]
        })
    return results

# LLM Prompt
def build_prompt(query, results):
    context = ""
    for i, r in enumerate(results):
        context += f"""
Paper {i+1}
Title: {r['meta']['title']}
Excerpt: {r['text']}
"""
    prompt = f"""
You are an AI research assistant.

User Query:
"{query}"

Relevant Papers:
{context}

Tasks:
1. Identify common themes across papers
2. Count how many papers mention each theme
3. Quote exact phrases where possible
4. Provide structured bullet-point answer
5. Cite papers using titles

Answer:
"""
    return prompt

# Call LLM
openai.api_key = "YOUR_API_KEY"

def llm_answer(query):
    results = semantic_search(query, top_k=12)
    prompt = build_prompt(query, results)

    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )
    return response["choices"][0]["message"]["content"]
