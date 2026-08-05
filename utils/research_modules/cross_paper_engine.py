def compare_papers(results):
    """
    Groups retrieved chunks by source
    for cross-paper comparison.
    """
    grouped = {}

    for r in results:
        src = r["source"]

        if src not in grouped:
            grouped[src] = []

        grouped[src].append(r["text"])

    return grouped