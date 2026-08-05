from utils.llm_local import llm

def detect_research_gaps(context):
    prompt = f"""
Analyze the following research context and identify:

1. Research gaps
2. Missing experiments
3. Limitations
4. Future work opportunities

Context:
{context}

Provide structured bullet points.
"""

    response = llm(
        prompt,
        max_tokens=300
    )

    return response["choices"][0]["text"].strip()