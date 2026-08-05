def refine_context(results, query):
    """
    Filters and reranks retrieved chunks
    to improve retrieval quality.
    """
    refined = []

    for r in results:
        if len(r["text"]) > 50:
            refined.append(r)

    return refined[:3]