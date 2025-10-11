import pandas as pd
import faiss
import json
import os
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

#Paths
INPUT_CSV = "data/clean/IndianContractsandNDARedFlagDataset(Draft1) - Sheet1.csv"
INDEX_OUTPUT = "data/embeddings/clauses_index.faiss"
META_OUTPUT = "data/embeddings/metadata.jsonl"

df = pd.read_csv(INPUT_CSV)

clauses = df["clause_text"].fillna("").tolist()

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

#Convert to embeddings
print("Encoding clauses into embeddings...")
embeddings = model.encode(clauses, show_progress_bar=True)

#Create FAISS index
d = embeddings.shape[1]
index = faiss.IndexFlatL2(d)
index.add(embeddings)

#Save FAISS index
os.makedirs("data/embeddings", exist_ok=True)
faiss.write_index(index, INDEX_OUTPUT)

#Save metadata
print("Saving metadata...")
with open(META_OUTPUT, "w", encoding="utf-8") as f:
    for i, row in df.iterrows():
        meta = {
            "clause_id": row["clause_id"],
            "document_id": row["document_id"],
            "clause_title": row["clause_title"],
            "clause_text": row["clause_text"],
            "clause_type": row["clause_type"],
            "risk_category": row["risk_category"],
            "risk_level": row["risk_level"],
            "explanation": row["explanation"]
        }
        f.write(json.dumps(meta) + "\n")

print("FAISS index and metadata saved.")
