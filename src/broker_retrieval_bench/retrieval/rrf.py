from collections import defaultdict

def reciprocal_rank_fusion(rankings: dict[str, list[str]], *, k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for doc_ids in rankings.values():
        for rank, doc_id in enumerate(doc_ids, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
