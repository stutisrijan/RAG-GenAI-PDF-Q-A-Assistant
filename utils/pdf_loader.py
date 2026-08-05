import fitz  # PyMuPDF

def load_pdfs(pdf_files):
    """
    Extract text from multiple PDFs page-wise.
    Returns clean text with metadata.

    Example output for each page:
    {
        "text": "cleaned text...",
        "source": "paper.pdf",
        "page": 3
    }
    """

    pages_data = []

    for uploaded_file in pdf_files:
        try:
            # Load PDF from uploaded stream
            doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
            filename = uploaded_file.name

            for page_num, page in enumerate(doc, start=1):
                text = page.get_text("text")

                if not text or not text.strip():
                    continue

                # Clean common PDF issues
                text = text.replace("-\n", "")            # fix hyphenated line breaks
                text = " ".join(text.split())            # normalize whitespace

                pages_data.append({
                    "text": text,
                    "source": filename,
                    "page": page_num
                })

        except Exception as e:
            print(f"❌ Error loading PDF {uploaded_file.name}: {e}")

    return pages_data
