import streamlit as st
import numpy as np
from utils.pdf_loader import load_pdfs
from utils.text_splitter import split_text
from utils.embeddings import embed_text
from utils.vectorstore import build_faiss_index, load_faiss, search_faiss
from utils.llm_local import generate_answer
from utils.voice import speech_to_text, text_to_speech

from utils.research_modules.context_refiner import refine_context
from utils.research_modules.cross_paper_engine import compare_papers
from utils.research_modules.research_gap_detector import detect_research_gaps
from utils.research_modules.structured_output import generate_structured_output

st.set_page_config(page_title="Offline RAG App", layout="wide")

st.title("📚 Offline Research PDF QA (Local RAG)")
st.caption("🚀 Fully Offline • Local LLM • Local Embeddings • Accurate Scientific Search")


# =========================
# Sidebar: Upload + Build
# =========================
st.sidebar.header("📁 Upload PDFs")
uploaded_files = st.sidebar.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)

build_btn = st.sidebar.button("📦 Build Index")

st.sidebar.markdown("---")
st.sidebar.header("🎙️ Voice Input")
voice_btn = st.sidebar.button("🎤 Speak Question")

st.sidebar.markdown("---")
st.sidebar.header("🔊 Voice Output")
tts_btn = st.sidebar.button("🔈 Speak Answer")


# =====================================================
# STEP 1 — BUILD INDEX (PDF → chunks → embeddings)
# =====================================================
if build_btn:
    if not uploaded_files:
        st.sidebar.error("❌ Please upload PDFs first.")
    else:
        st.sidebar.success("📄 Reading PDFs...")

        # 1. Load PDF Content
        pages = load_pdfs(uploaded_files)

        # 2. Chunk pages using research-friendly splitter
        all_chunks = []
        metadata = []

        st.sidebar.write("🧩 Splitting text into chunks...")

        for page in pages:
            chunks = split_text(page["text"])
            for ch in chunks:
                all_chunks.append(ch)
                metadata.append({
                    "text": ch,
                    "source": page["source"],
                    "page": page["page"]
                })

        # 3. Embed chunks
        st.sidebar.write("🔢 Generating embeddings...")
        embeddings = np.array([embed_text(ch) for ch in all_chunks])

        # 4. Build FAISS index
        st.sidebar.write("📦 Saving FAISS index...")
        build_faiss_index(embeddings, metadata)

        st.sidebar.success("✅ Index built successfully!")
        st.balloons()


# =====================================================
# STEP 2 — USER QUESTION INPUT
# =====================================================
st.subheader("❓ Ask a Question About Your PDFs:")

query = st.text_input("Type your question:", "")

# Voice input
if voice_btn:
    st.info("🎙️ Listening...")
    query = speech_to_text()
    st.success(f"You said: **{query}**")


# =====================================================
# STEP 3 — SEARCH + LLM ANSWER
# =====================================================
if st.button("🚀 Get Answer"):
    if not query.strip():
        st.error("Please enter a question.")
    else:
        # Load FAISS
        index, metadata = load_faiss()

        if index is None:
            st.error("❌ No FAISS index found. Please build the index first.")
        else:
            # Embed user query
            query_embed = embed_text(query)

            # Retrieve relevant chunks
            results = search_faiss(query_embed, k=5)

            if not results:
                st.error("⚠️ No relevant context found.")
            else:
                ## STEP 1: Refine retrieved chunks
                refined_results = refine_context(results, query)

                # STEP 2: Build refined context
                context = ""
                for r in refined_results:
                    context += f"Source: {r['source']} | Page: {r['page']}\n{r['text']}\n\n---\n\n"

                # STEP 3: Standard Answer
                answer = generate_answer(context, query)

                # STEP 4: Cross-Paper Comparison
                paper_comparison = compare_papers(refined_results)

                # STEP 5: Research Gap Detection
                research_gaps = detect_research_gaps(context)

                # STEP 6: Structured Output
                structured_report = generate_structured_output(
                    context=context,
                    query=query
                )

                st.markdown("### ✅ Answer")
                st.write(answer)
                st.markdown("### 📊 Cross-Paper Comparison")
                st.write(paper_comparison)

                st.markdown("### 🔍 Research Gaps")
                st.write(research_gaps)

                st.markdown("### 📑 Structured Research Report")
                st.write(structured_report)
                # Voice output
                if tts_btn:
                    text_to_speech(answer)

                # Citations
                st.markdown("### 📌 Sources Used")
                for r in results:
                    st.markdown(f"- **{r['source']}** — page *{r['page']}*")


# ----------------------------------------
# END OF APP
# ----------------------------------------
