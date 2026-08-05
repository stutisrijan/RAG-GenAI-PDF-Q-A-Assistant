from llama_cpp import Llama
import os
from dotenv import load_dotenv

load_dotenv()

print("⏳ Loading Phi-3.1 Mini 128K (safe mode)...")

# Correct path
LLM_MODEL_PATH = "./models/Phi-3.1-mini-128k-instruct-Q4_K_M.gguf"

# IMPORTANT:
# Your RAM = 8GB → cannot load 120k context (needs ~47 GB)
# Solution → load with safe n_ctx (4096–5000)

SAFE_CONTEXT = 4096   # do not increase; your RAM cannot handle more

# Initialize model
llm = Llama(
    model_path=LLM_MODEL_PATH,
    n_ctx=SAFE_CONTEXT,     # safe limit for 8GB RAM
    n_threads=6,            # Ryzen 5500U best performance
    temperature=0.1,
    top_p=0.9,
    repeat_penalty=1.1,
    verbose=False
)

print("✅ Phi-3.1 Mini 128K Loaded in SAFE mode (n_ctx=4096)")


def generate_answer(context, query):
    """
    Generate answer using ONLY provided PDF context.
    Prevent overflow by trimming context.
    """

    # HARD limit to prevent overflow crash
    if len(context) > 2500:
        context = context[:2500]

    prompt = f"""
<s>[INST]
<<SYS>>
You are an academic research assistant.
You ONLY use the provided PDF context.
No outside knowledge is allowed.
If the answer is not in the context, reply EXACTLY:
"Information not found in the provided PDFs."
<</SYS>>

Context:
{context}

Question:
{query}

Answer:
[/INST]
"""

    response = llm(prompt, max_tokens=300)

    return response["choices"][0]["text"].strip()
