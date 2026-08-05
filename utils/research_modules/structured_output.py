from utils.llm_local import llm

def generate_structured_output(context, query):
    prompt = f"""
Generate a structured research report.

Question:
{query}

Context:
{context}

Format:
1. Key Findings
2. Cross-Paper Comparison
3. Research Gaps
4. Conclusion
"""

    response = llm(
        prompt,
        max_tokens=500
    )

    return response["choices"][0]["text"].strip()