"""Linguistic, behavioural, and metadata feature extraction for fake review detection."""

import math
import re
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

from app.ml.preprocessing import analyze_punctuation, analyze_sentiment_vader, clean_review_text, tokenize

FIRST_PERSON_PRONOUNS = frozenset({"i", "me", "my", "mine", "myself", "we", "us", "our", "ours"})
PROMOTIONAL_PHRASES = (
    "must buy",
    "best ever",
    "best product",
    "life changing",
    "changed my life",
    "100% recommend",
    "buy now",
    "worth every penny",
    "five stars",
    "5 stars",
    "miracle",
    "don't hesitate",
    "do not hesitate",
    "exceeded all expectations",
    "highly recommend to everyone",
)
SENTENCE_SPLIT_PATTERN = re.compile(r"[.!?]+")

NUMERIC_FEATURE_NAMES = [
    "char_length",
    "word_count",
    "sentence_count",
    "avg_word_length",
    "repeated_word_ratio",
    "unique_word_ratio",
    "exclamation_count",
    "question_count",
    "capitalization_ratio",
    "all_caps_word_count",
    "first_person_ratio",
    "promotional_phrase_count",
    "digit_ratio",
    "sentiment_compound",
    "rating",
    "is_extreme_rating",
    "verified_purchase_flag",
    "rating_sentiment_mismatch",
]


def extract_text_and_metadata_features(
    review_text: str,
    rating: float = 5.0,
    verified_purchase: bool = False,
) -> Dict[str, Any]:
    """Compute interpretable linguistic, punctuation, sentiment, and metadata features."""
    raw = review_text or ""
    cleaned = clean_review_text(raw)
    tokens = tokenize(raw, remove_stopwords=False)
    word_count = len(tokens)
    unique_words = len(set(tokens))

    sentences = [s.strip() for s in SENTENCE_SPLIT_PATTERN.split(raw) if s.strip()]
    sentence_count = max(1, len(sentences)) if raw.strip() else 0

    avg_word_length = sum(len(t) for t in tokens) / word_count if word_count > 0 else 0.0
    unique_word_ratio = unique_words / word_count if word_count > 0 else 0.0
    repeated_word_ratio = 1.0 - unique_word_ratio if word_count > 0 else 0.0

    first_person_count = sum(1 for t in tokens if t in FIRST_PERSON_PRONOUNS)
    first_person_ratio = first_person_count / word_count if word_count > 0 else 0.0

    promo_count = sum(1 for phrase in PROMOTIONAL_PHRASES if phrase in cleaned)
    digit_count = sum(1 for c in raw if c.isdigit())
    digit_ratio = digit_count / max(1, len(raw))

    punct = analyze_punctuation(raw)
    sentiment_label, sentiment_compound, sentiment_scores = analyze_sentiment_vader(raw)

    # Check alignment between numeric rating (1..5 mapped to -1..1) and VADER compound (-1..1)
    expected_sentiment = (float(rating) - 3.0) / 2.0
    rating_sentiment_mismatch = abs(expected_sentiment - sentiment_compound)
    is_extreme_rating = 1.0 if (rating <= 1.0 or rating >= 5.0) else 0.0

    features = {
        "char_length": float(len(raw)),
        "word_count": float(word_count),
        "sentence_count": float(sentence_count),
        "avg_word_length": round(avg_word_length, 4),
        "repeated_word_ratio": round(repeated_word_ratio, 4),
        "unique_word_ratio": round(unique_word_ratio, 4),
        "exclamation_count": float(punct["exclamation_count"]),
        "question_count": float(punct["question_count"]),
        "capitalization_ratio": float(punct["capitalization_ratio"]),
        "all_caps_word_count": float(punct["all_caps_word_count"]),
        "first_person_ratio": round(first_person_ratio, 4),
        "promotional_phrase_count": float(promo_count),
        "digit_ratio": round(digit_ratio, 4),
        "sentiment_compound": float(sentiment_compound),
        "rating": float(rating),
        "is_extreme_rating": is_extreme_rating,
        "verified_purchase_flag": 1.0 if verified_purchase else 0.0,
        "rating_sentiment_mismatch": round(rating_sentiment_mismatch, 4),
        # Extra human-readable details (not in numeric vector)
        "sentiment_label": sentiment_label,
        "sentiment_scores": sentiment_scores,
        "processed_text": cleaned,
    }
    return features


def feature_dict_to_vector(feat: Dict[str, Any]) -> np.ndarray:
    """Convert extracted feature dict to ordered float32 numpy vector."""
    return np.array([float(feat.get(name, 0.0)) for name in NUMERIC_FEATURE_NAMES], dtype=np.float64)


def compute_reviewer_behaviour_features(
    reviews_data: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Compute observable reviewer-level behaviour features from a list of review dicts:
    each item has {rating, review_text, review_date, product_id, is_duplicate}.
    Returns explicit history_available flag when history is limited.
    """
    count = len(reviews_data)
    if count == 0:
        return {
            "total_reviews": 0,
            "average_rating": 0.0,
            "rating_deviation": 0.0,
            "review_frequency_per_day": None,
            "extreme_rating_pct": 0.0,
            "duplicate_review_count": 0,
            "duplicate_review_frequency": 0.0,
            "average_review_length": 0.0,
            "review_length_variation": 0.0,
            "product_diversity": 0,
            "timing_pattern": "No reviewer history available",
            "history_available": False,
        }

    ratings = [float(r["rating"]) for r in reviews_data]
    lengths = [len((r.get("review_text") or "").split()) for r in reviews_data]
    products = {r.get("product_id") for r in reviews_data if r.get("product_id") is not None}
    dates: List[datetime] = sorted([r["review_date"] for r in reviews_data if isinstance(r.get("review_date"), datetime)])

    avg_rating = sum(ratings) / count
    rating_dev = float(np.std(ratings)) if count > 1 else 0.0
    extreme_count = sum(1 for rt in ratings if rt <= 1.0 or rt >= 5.0)
    extreme_pct = round((extreme_count / count) * 100.0, 2)

    avg_len = sum(lengths) / count
    len_var = float(np.std(lengths)) if count > 1 else 0.0

    # Duplicate text check within reviewer's own reviews
    norm_texts = [clean_review_text(r.get("review_text") or "") for r in reviews_data]
    text_counts = Counter(norm_texts)
    dup_count = sum(c - 1 for c in text_counts.values() if c > 1)
    dup_freq = round(dup_count / count, 4)

    freq_per_day: Optional[float] = None
    timing_pattern = "Single review observed"
    if len(dates) >= 2:
        span_hours = max(0.01, (dates[-1] - dates[0]).total_seconds() / 3600.0)
        span_days = max(1.0 / 24.0, span_hours / 24.0)
        freq_per_day = round(count / span_days, 2)
        avg_gap_hours = span_hours / (len(dates) - 1)
        if avg_gap_hours < 2.0 and count >= 3:
            timing_pattern = f"Rapid burst ({avg_gap_hours:.1f}h avg interval)"
        elif avg_gap_hours < 24.0:
            timing_pattern = f"Frequent ({avg_gap_hours:.1f}h avg interval)"
        else:
            timing_pattern = f"Distributed ({avg_gap_hours / 24.0:.1f}d avg interval)"

    return {
        "total_reviews": count,
        "average_rating": round(avg_rating, 2),
        "rating_deviation": round(rating_dev, 3),
        "review_frequency_per_day": freq_per_day,
        "extreme_rating_pct": extreme_pct,
        "duplicate_review_count": dup_count,
        "duplicate_review_frequency": dup_freq,
        "average_review_length": round(avg_len, 1),
        "review_length_variation": round(len_var, 2),
        "product_diversity": len(products),
        "timing_pattern": timing_pattern,
        "history_available": count >= 2,
    }
