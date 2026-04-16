import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

index = faiss.read_index("data/embeddings/faiss.index")

with open("data/embeddings/meta.json") as f:
    metadata = json.load(f)

def retrieve(query, k=3):
    q_emb = model.encode([query])
    D, I = index.search(np.array(q_emb), k)
    return [metadata[idx] for idx in I[0]]