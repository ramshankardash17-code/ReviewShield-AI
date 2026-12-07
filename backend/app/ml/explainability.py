"""Explainable AI module: feature contributions, deterministic indicators, and selective LIME."""

from typing import Any, Callable, Dict, List, Optional

import numpy as np

try:
    from lime.lime_text import LimeTextExplainer
except ImportError:  # pragma: no cover
    LimeTextExplainer = None


def build_deterministic_indicators(
    features: Dict[str, Any],
    similarity_matches: Optional[List[Dict[str, Any]]] = None,
    reviewer_behaviour: Optional[Dict[str, Any]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Compute strictly observed factors increasing or decreasing suspicion risk."""
    increasing: List[Dict[str, Any]] = []
    decreasing: List[Dict[str, Any]] = []

    promo_count = int(features.get("promotional_phrase_count", 0))
    if promo_count > 0:
        increasing.append(
            {
                "factor": "Promotional language patterns",
                "detail": f"Detected {promo_count} common promotional phrase(s).",
                "impact": min(0.35, 0.12 * promo_count),
            }
        )

    exclam = int(features.get("exclamation_count", 0))
    caps_ratio = float(features.get("capitalization_ratio", 0.0))
    if exclam >= 3 or caps_ratio >= 0.25:
        increasing.append(
            {
                "factor": "Punctuation & capitalization intensity",
                "detail": f"{exclam} exclamation mark(s) and {caps_ratio * 100:.1f}% uppercase letters.",
                "impact": 0.18,
            }
        )

    repeated_ratio = float(features.get("repeated_word_ratio", 0.0))
    word_count = int(features.get("word_count", 0))
    if word_count > 5 and repeated_ratio >= 0.35:
        increasing.append(
            {
                "factor": "Repetitive vocabulary",
                "detail": f"Repeated word ratio is {repeated_ratio:.2f}.",
                "impact": 0.16,
            }
        )

    if word_count <= 8:
        increasing.append(
            {
                "factor": "Very short review text",
                "detail": f"Only {word_count} word(s), limiting verifiable product detail.",
                "impact": 0.10,
            }
        )
    elif word_count >= 22 and repeated_ratio < 0.25 and promo_count == 0:
        decreasing.append(
            {
                "factor": "Substantive descriptive detail",
                "detail": f"{word_count} words with low repetition and no promotional templates.",
                "impact": -0.18,
            }
        )

    if float(features.get("verified_purchase_flag", 0.0)) == 1.0:
        decreasing.append(
            {
                "factor": "Verified purchase metadata",
                "detail": "Review is marked as a verified purchase.",
                "impact": -0.15,
            }
        )
    elif float(features.get("is_extreme_rating", 0.0)) == 1.0:
        increasing.append(
            {
                "factor": "Extreme rating without verified purchase",
                "detail": f"Rating of {features.get('rating', 5.0):.1f}/5 without verified-purchase flag.",
                "impact": 0.14,
            }
        )

    mismatch = float(features.get("rating_sentiment_mismatch", 0.0))
    if mismatch >= 0.9:
        increasing.append(
            {
                "factor": "Rating–sentiment divergence",
                "detail": f"Numeric rating diverges from text sentiment polarity (gap={mismatch:.2f}).",
                "impact": 0.15,
            }
        )

    if similarity_matches:
        top = similarity_matches[0]
        increasing.append(
            {
                "factor": "High similarity to existing review(s)",
                "detail": f"Matched review #{top['similar_review_id']} ({top['method']}, score={top['similarity_score']:.2f}).",
                "impact": 0.28,
            }
        )

    if reviewer_behaviour and reviewer_behaviour.get("history_available"):
        freq = reviewer_behaviour.get("review_frequency_per_day")
        dup_cnt = int(reviewer_behaviour.get("duplicate_review_count", 0))
        ext_pct = float(reviewer_behaviour.get("extreme_rating_pct", 0.0))
        if freq is not None and freq >= 3.0:
            increasing.append(
                {
                    "factor": "Elevated reviewer posting frequency",
                    "detail": f"Observed {freq:.1f} reviews/day across {reviewer_behaviour['total_reviews']} reviews.",
                    "impact": 0.20,
                }
            )
        if dup_cnt > 0:
            increasing.append(
                {
                    "factor": "Repeated reviews by same reviewer",
                    "detail": f"{dup_cnt} duplicate/near-duplicate review(s) in reviewer history.",
                    "impact": 0.22,
                }
            )
        if ext_pct < 50.0 and reviewer_behaviour["total_reviews"] >= 3:
            decreasing.append(
                {
                    "factor": "Balanced reviewer rating distribution",
                    "detail": f"Only {ext_pct:.0f}% extreme (1★/5★) ratings across history.",
                    "impact": -0.12,
                }
            )

    return {"risk_increasing": increasing, "risk_decreasing": decreasing}


def compute_lime_text_weights(
    raw_text: str,
    predict_proba_fn: Callable[[List[str]], np.ndarray],
    num_features: int = 8,
    num_samples: int = 120,
) -> List[Dict[str, Any]]:
    """
    Run LIME selectively for a single review. Uses lightweight num_samples=120
    to remain fast on free-tier CPU, with graceful fallback on error.
    """
    if LimeTextExplainer is None or not raw_text or len(raw_text.split()) < 2:
        return []
    try:
        explainer = LimeTextExplainer(class_names=["Likely Genuine", "Suspicious"])
        exp = explainer.explain_instance(
            raw_text,
            predict_proba_fn,
            num_features=num_features,
            num_samples=num_samples,
        )
        return [
            {
                "token": token,
                "weight": round(float(weight), 4),
                "direction": "increases_risk" if weight > 0 else "decreases_risk",
            }
            for token, weight in exp.as_list()
        ]
    except Exception:
        return []


def build_explanation_summary(
    prediction_label: str,
    risk_score: float,
    indicators: Dict[str, List[Dict[str, Any]]],
    model_used: bool,
) -> Dict[str, Any]:
    """Assemble structured human-readable explanation and investigation guidance."""
    inc = indicators.get("risk_increasing", [])
    dec = indicators.get("risk_decreasing", [])

    if inc:
        top_reasons = "; ".join(item["factor"].lower() for item in inc[:3])
        summary = (
            f"Classified as {prediction_label} (risk score {risk_score:.1f}/100) based on observed indicators: "
            f"{top_reasons}. Treat as an investigation signal requiring human review, not proof of fraud."
        )
    elif dec:
        top_calm = "; ".join(item["factor"].lower() for item in dec[:2])
        summary = (
            f"Classified as {prediction_label} (risk score {risk_score:.1f}/100). "
            f"Signals lowering suspicion include {top_calm}."
        )
    else:
        summary = (
            f"Classified as {prediction_label} (risk score {risk_score:.1f}/100) with neutral linguistic and metadata signals."
        )

    if risk_score >= 80:
        next_steps = [
            "Open or escalate an investigation case for manual analyst review.",
            "Inspect matched duplicate/similar reviews and cross-product reviewer overlap.",
            "Verify purchase order provenance before taking any moderation action.",
        ]
    elif risk_score >= 60:
        next_steps = [
            "Queue review for human verification alongside product rating trends.",
            "Check reviewer behaviour profile for burst posting or repeated phrasing.",
        ]
    elif risk_score >= 30:
        next_steps = [
            "Monitor alongside upcoming reviews for this product; no immediate escalation required.",
        ]
    else:
        next_steps = [
            "No anomalous indicators detected; routine monitoring only.",
        ]

    limitations = (
        "Model probability reflects statistical similarity to labelled training patterns, not proof of deceptive intent. "
        "Short reviews, enthusiastic praise, or non-native phrasing can legitimately trigger linguistic flags."
        if model_used
        else "Trained ML artifact unavailable; explanation reflects deterministic linguistic and similarity rules only."
    )

    return {
        "summary": summary,
        "risk_increasing_factors": inc,
        "risk_decreasing_factors": dec,
        "recommended_next_steps": next_steps,
        "what_model_cannot_determine": limitations,
    }
