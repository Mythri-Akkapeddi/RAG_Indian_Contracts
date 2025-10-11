from utils.extract_text import extract_text
from utils.split_clauses import split_into_clauses
from utils.embed_and_retrieve import (
    load_faiss_index, load_metadata,
    embed_clauses, search_similar_clauses
)

file_path = "data/raw_contracts/Loan Agreement.pdf"
text = extract_text(file_path)
clauses = split_into_clauses(text)

index = load_faiss_index()
metadata = load_metadata()

query_embeddings = embed_clauses(clauses)

search_results = search_similar_clauses(query_embeddings, index, metadata, top_k=2)

for i, clause_results in enumerate(search_results[:5]):  # just show 5
    print(f"\nClause {i+1}: {clauses[i][:200]}...")
    print("Top similar risky clauses:")
    for match in clause_results:
        print(f"→ Risk Type: {match['risk_category']} | Level: {match['risk_level']}")
        print(f"   Explanation: {match['explanation']}")
        print("-" * 40)
