# test_extract_text.py

from utils.extract_text import extract_text
from utils.split_clauses import split_into_clauses

file_path = "data/raw_contracts/Loan Agreement.pdf" 

# Step 1: Extract raw text from file
text = extract_text(file_path)

print("First 500 characters of raw text:")
print(text[:500])
print("\n" + "="*50 + "\n")

# Step 2: Split into clauses
clauses = split_into_clauses(text)

print(f"Total clauses extracted: {len(clauses)}\n")
for i, clause in enumerate(clauses[:5], 1):
    print(f"Clause {i}:\n{clause}\n{'-'*40}")
