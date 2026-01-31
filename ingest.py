import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import os
import pickle

# -------------------------------
# STEP 1: Load Dataset
# -------------------------------
DATA_PATH = "data/arxiv-metadata-oai-snapshot.json"

# Use lines=False because your JSON is a single array
df = pd.read_json(DATA_PATH, lines=False)

print("Total papers:", len(df))
print("Columns:", df.columns)

# -------------------------------
# STEP 2: Clean + Chunk Text
# -------------------------------
def chunk_text(text, chunk_size=200, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
    return chunks

documents = []
metadata = []

for _, row in df.iterrows():
    if pd.isna(row["summary"]): continue  # Skip papers with empty summaries
    chunks = chunk_text(row["summary"])

    for c in chunks:
        documents.append(c)
        metadata.append({
    "paper_id": row["id"],
    "title": row["title"],
    "authors": row["author"],   # fixed
    "categories": row["tag"]    # fixed
})


print("Total chunks:", len(documents))

# -------------------------------
# STEP 3: Generate Embeddings
# -------------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(
    documents,
    batch_size=64,
    show_progress_bar=True
)
embeddings = np.array(embeddings).astype("float32")
print("Embeddings generated:", embeddings.shape)

# -------------------------------
# STEP 4: Build FAISS Index
# -------------------------------
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)
print("Indexed", index.ntotal, "chunks")

# -------------------------------
# STEP 5: Save Index + Metadata
# -------------------------------
if not os.path.exists("index"):
    os.makedirs("index")

faiss.write_index(index, "index/faiss.index")
print("FAISS index saved at index/faiss.index")

# Save documents + metadata for fast search later
with open("index/documents.pkl", "wb") as f:
    pickle.dump(documents, f)

with open("index/metadata.pkl", "wb") as f:
    pickle.dump(metadata, f)

print("Documents and metadata saved for later use.")
