"""Exact, normalized, and TF-IDF cosine similarity detection for reviews."""

from typing import Any, Dict, List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.ml.preprocessing import clean_review_text, normalize_for_duplicate_check


def find_similar_reviews_for_target(
    target_review_id: int,
    target_text: str,
    candidate_reviews: List[Tuple[int, str]],
    threshold: float = 0.85,
    max_candidates: int = 500,
) -> List[Dict[str, Any]]:
    """
    Compare target_text against up to `max_candidates` existing reviews.
    Detects exact, normalized, and TF-IDF cosine matches >= threshold.
    """
    if not target_text or not candidate_reviews:
        return []

    subset = [(rid, txt) for rid, txt in candidate_reviews if rid != target_review_id and txt]
    if not subset:
        return []
    subset = subset[:max_candidates]

    target_norm = normalize_for_duplicate_check(target_text)
    target_clean = clean_review_text(target_text)

    matches: Dict[int, Dict[str, Any]] = {}
    remaining: List[Tuple[int, str]] = []

    for rid, txt in subset:
        if txt.strip() == target_text.strip():
            matches[rid] = {
                "similar_review_id": rid,
                "similarity_score": 1.0,
                "method": "exact",
                "excerpt": txt[:180],
            }
        elif target_norm and normalize_for_duplicate_check(txt) == target_norm:
            matches[rid] = {
                "similar_review_id": rid,
                "similarity_score": 0.99,
                "method": "normalized",
                "excerpt": txt[:180],
            }
        else:
            remaining.append((rid, clean_review_text(txt)))

    if remaining and target_clean:
        corpus = [target_clean] + [txt for _, txt in remaining]
        try:
            vec = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, min_df=1)
            matrix = vec.fit_transform(corpus)
            sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
            for idx, score in enumerate(sims):
                if float(score) >= threshold:
                    rid = remaining[idx][0]
                    orig_txt = next(t for r, t in subset if r == rid)
                    matches[rid] = {
                        "similar_review_id": rid,
                        "similarity_score": round(float(score), 4),
                        "method": "tfidf_cosine",
                        "excerpt": orig_txt[:180],
                    }
        except ValueError:
            pass

    return sorted(matches.values(), key=lambda m: m["similarity_score"], reverse=True)


def compute_pairwise_similarity_edges(
    reviews: List[Tuple[int, str]],
    threshold: float = 0.85,
    max_reviews: int = 400,
) -> List[Dict[str, Any]]:
    """
    Compute pairwise similarity edges among up to `max_reviews` stored reviews
    to stay memory- and CPU-safe on free-tier hosting.
    """
    valid = [(rid, txt) for rid, txt in reviews if txt and txt.strip()][:max_reviews]
    if len(valid) < 2:
        return []

    cleaned = [clean_review_text(txt) for _, txt in valid]
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, min_df=1)
        matrix = vec.fit_transform(cleaned)
        sim_matrix = cosine_similarity(matrix)
    except ValueError:
        return []

    edges: List[Dict[str, Any]] = []
    n = len(valid)
    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_matrix[i, j])
            if score >= threshold:
                rid_a, txt_a = valid[i]
                rid_b, txt_b = valid[j]
                if txt_a.strip() == txt_b.strip():
                    method = "exact"
                elif normalize_for_duplicate_check(txt_a) == normalize_for_duplicate_check(txt_b):
                    method = "normalized"
                else:
                    method = "tfidf_cosine"
                edges.append(
                    {
                        "review_id": rid_a,
                        "similar_review_id": rid_b,
                        "similarity_score": round(score, 4),
                        "method": method,
                    }
                )
    return edges
