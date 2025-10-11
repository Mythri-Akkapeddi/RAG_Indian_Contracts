from utils.extract_text import extract_text
from utils.split_clauses import split_into_clauses
from utils.embed_and_retrieve import load_faiss_index, load_metadata, embed_clauses, search_similar_clauses
from utils.llm_risk_analyzer import assess_clause_risk

file_path = "data/raw_contracts/Loan Agreement.pdf"
text = extract_text(file_path)
clauses = split_into_clauses(text)

index = load_faiss_index()
metadata = load_metadata()
embeddings = embed_clauses(clauses)
results = search_similar_clauses(embeddings, index, metadata, top_k=3)

for i in range(3):
    print(f"\nClause {i+1}: {clauses[i]}")
    llm_response = assess_clause_risk(clauses[i], results[i])
    print("Llama 2's Risk Assessment:\n", llm_response)
    print("=" * 50)
