import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from pathlib import Path

# Load your sentence-transformer model (same as the one used for dataset)
model = SentenceTransformer("all-MiniLM-L6-v2")  

# Paths
INDEX_PATH = "data/embeddings/clauses_index.faiss"
METADATA_PATH = "data/embeddings/metadata.jsonl"

# Load FAISS index
def load_faiss_index():
    index = faiss.read_index(INDEX_PATH)
    return index

# Load metadata
def load_metadata():
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = [json.loads(line) for line in f]
    return metadata

# Embed a list of clause texts
def embed_clauses(clauses):
    return model.encode(clauses, convert_to_numpy=True)

# Search FAISS index for similar clauses
def search_similar_clauses(query_embeddings, index, metadata, top_k=3):
    results = []
    distances, indices = index.search(query_embeddings, top_k)

    for i, clause_indices in enumerate(indices):
        clause_results = []
        for j in range(top_k):
            idx = clause_indices[j]
            meta = metadata[idx]
            meta["similarity_score"] = float(1 - distances[i][j])  # optional
            clause_results.append(meta)
        results.append(clause_results)
    return results
