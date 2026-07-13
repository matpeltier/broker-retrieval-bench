from broker_retrieval_bench.retrieval.rrf import reciprocal_rank_fusion

def test_single_ranking_preserves_order():
    fused = reciprocal_rank_fusion({"bm25": ["a","b","c"]}, k=60)
    assert [d for d,_ in fused] == ["a","b","c"]
    assert abs(fused[0][1] - 1/61) < 1e-9

def test_overlap_sums_scores():
    # both rank "a" first -> "a" score = 2/61, highest
    fused = reciprocal_rank_fusion({"bm25":["a","b"], "vector":["a","c"]}, k=60)
    assert fused[0][0] == "a"
    assert abs(fused[0][1] - 2/61) < 1e-9

def test_non_overlap_ranks_independently():
    # bm25=["a","b"], vector=["c","d"] -> all distinct; tie-break stable
    fused = reciprocal_rank_fusion({"bm25":["a","b"], "vector":["c","d"]}, k=60)
    ids = {d for d,_ in fused}
    assert ids == {"a","b","c","d"}

def test_custom_k_changes_scores():
    fused = reciprocal_rank_fusion({"x":["a"]}, k=1)
    assert abs(fused[0][1] - 1/2) < 1e-9

def test_empty_rankings_returns_empty():
    assert reciprocal_rank_fusion({"bm25":[], "vector":[]}) == []

def test_all_empty_raises_or_returns_empty():
    # one empty, one non-empty -> returns the non-empty one in order
    fused = reciprocal_rank_fusion({"bm25":[], "vector":["a","b"]}, k=60)
    assert [d for d,_ in fused] == ["a","b"]
