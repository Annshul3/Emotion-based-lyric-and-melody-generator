import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

def create_embeddings(data_path):
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    texts = [
        f"{d['emotion']} {d['genre']} {d['lyrics'][:300]}"
        for d in data
    ]

    embeddings = model.encode(texts)

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))

    faiss.write_index(index, "data/embeddings/faiss.index")

    with open("data/embeddings/meta.json", "w") as f:
        json.dump(data, f)

    print("Embeddings ready.")

if __name__ == "__main__":
    create_embeddings("data/processed/songs_cleaned.json")