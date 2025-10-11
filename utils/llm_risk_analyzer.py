import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama2"  # Or use "mistral", "codellama", etc.

def build_prompt(input_clause, similar_clauses):
    examples = "\n\n".join([
        f"Example {i+1}:\nClause: {c['clause_text']}\nRisk Category: {c['risk_category']}\nRisk Level: {c['risk_level']}\nExplanation: {c['explanation']}"
        for i, c in enumerate(similar_clauses)
    ])

    prompt = f"""
You are a legal AI trained on Indian contracts.

Given the clause below from a new contract and a few similar example clauses with risk assessments, analyze the input clause and provide:
1. Risk Category
2. Risk Level (Low, Medium, High)
3. Explanation (in plain English)

Input Clause:
{input_clause}

Similar Examples:
{examples}

Now respond with the analysis in this JSON format:
{{
  "risk_category": "...",
  "risk_level": "...",
  "explanation": "..."
}}
"""
    return prompt.strip()


def assess_clause_risk(input_clause, similar_clauses, model=OLLAMA_MODEL):
    prompt = build_prompt(input_clause, similar_clauses)

    response = requests.post(OLLAMA_URL, json={
        "model": model,
        "prompt": prompt,
        "stream": False
    })

    if response.status_code == 200:
        content = response.json()
        return content.get("response", "").strip()
    else:
        raise RuntimeError(f"Error from Ollama: {response.status_code} — {response.text}")
