import re

def split_into_clauses(text):
    # Heuristic: split by double newlines, section headers, or bullet points
    raw_clauses = re.split(r'\n{2,}|\n\d+\.|\n[A-Z ]{3,}', text)

    clauses = [c.strip() for c in raw_clauses if len(c.strip()) > 30]
    return clauses
