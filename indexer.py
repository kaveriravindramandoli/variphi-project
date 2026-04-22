import faiss
import numpy as np
from embedding import get_image_embedding, get_text_embedding

def build_index(frames):
    embeddings = []
    timestamps = []

    for frame, ts in frames:
        emb = get_image_embedding(frame)
        embeddings.append(emb)
        timestamps.append(ts)

    embeddings = np.array(embeddings)

    index = faiss.IndexFlatL2(512)
    index.add(embeddings)

    return index, timestamps


def search_index(query, index, timestamps, top_k=5):
    q_emb = get_text_embedding(query)

    D, I = index.search(np.array([q_emb]), top_k)

    results = []
    for i, idx in enumerate(I[0]):
        results.append({
            "timestamp": timestamps[idx],
            "score": float(D[0][i])
        })

    return results