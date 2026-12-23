from collections import defaultdict


def merge(rankings, c=60):
    """Merge ranked lists of doc ids into one list, using positions only."""
    points = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            points[doc_id] += 1 / (c + rank)
    return sorted(points, key=lambda doc_id: -points[doc_id])