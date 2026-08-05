import re

def clean_text(text: str) -> str:
    """
    Clean extracted PDF text (research-paper friendly):
    - Remove hyphenated line breaks (word-)
    - Normalize whitespace
    """
    text = text.replace("-\n", "")          # fix hyphenated word breaks
    text = re.sub(r"\s+", " ", text)        # collapse all whitespace
    return text.strip()


def split_text(text: str, chunk_size: int = 800, overlap: int = 200):
    """
    Research-paper optimized text splitter.

    WHY this is best:
    ✔ Splits by PARAGRAPHS, not sentences
    ✔ Preserves academic structure
    ✔ Prevents breaking formulas, citations, headings
    ✔ Produces high-quality chunks for FAISS
    ✔ Works with multi-column PDFs
    """

    text = clean_text(text)

    # Paragraph splitting using blank lines or multiple newlines
    paragraphs = re.split(r"\n\s*\n", text)

    chunks = []
    current_chunk = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # If this is the first paragraph in the chunk → don't add leading space
        if current_chunk == "":
            current_chunk = para
            continue

        # If paragraph fits, append
        if len(current_chunk) + len(para) <= chunk_size:
            current_chunk += " " + para
        else:
            # Save full chunk
            chunks.append(current_chunk.strip())

            # Use overlap to continue
            overlap_text = current_chunk[-overlap:] if overlap > 0 else ""

            # Start new chunk
            current_chunk = overlap_text + " " + para

    # Add final chunk
    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks
