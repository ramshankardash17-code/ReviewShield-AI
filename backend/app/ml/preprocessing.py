"""Text preprocessing, date normalization, and VADER sentiment analysis."""

import hashlib
import html
import re
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
NON_ALPHA_PATTERN = re.compile(r"[^a-z0-9\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")
TOKEN_PATTERN = re.compile(r"\b[a-z0-9']+\b", re.IGNORECASE)

# Built-in compact English stopwords so preprocessing never fails if NLTK corpora aren't downloaded
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for", "from",
    "had", "has", "have", "he", "her", "his", "i", "in", "is", "it", "its", "my",
    "of", "on", "or", "our", "she", "that", "the", "their", "them", "they", "this",
    "to", "was", "we", "were", "with", "you", "your",
})

_VADER = SentimentIntensityAnalyzer()


def clean_review_text(text: str) -> str:
    """Clean review text while preserving semantic words for TF-IDF and matching."""
    if not text:
        return ""
    unescaped = html.unescape(text)
    no_html = HTML_TAG_PATTERN.sub(" ", unescaped)
    no_urls = URL_PATTERN.sub(" ", no_html)
    lowered = no_urls.lower()
    normalized = WHITESPACE_PATTERN.sub(" ", lowered).strip()
    return normalized


def normalize_for_duplicate_check(text: str) -> str:
    """Aggressive normalization for exact/near-exact duplicate matching."""
    cleaned = clean_review_text(text)
    alnum = NON_ALPHA_PATTERN.sub(" ", cleaned)
    return WHITESPACE_PATTERN.sub(" ", alnum).strip()


def text_fingerprint(text: str) -> str:
    """Stable SHA-256 hash of normalized text for fast duplicate lookup."""
    norm = normalize_for_duplicate_check(text)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def tokenize(text: str, remove_stopwords: bool = False) -> List[str]:
    """Extract lowercase word tokens from cleaned text."""
    tokens = TOKEN_PATTERN.findall(clean_review_text(text))
    if remove_stopwords:
        return [t for t in tokens if t not in STOPWORDS]
    return tokens


def analyze_punctuation(raw_text: str) -> Dict[str, float]:
    """Extract punctuation and capitalization cues from the raw uncleaned text."""
    if not raw_text:
        return {
            "exclamation_count": 0,
            "question_count": 0,
            "capitalization_ratio": 0.0,
            "all_caps_word_count": 0,
        }
    alpha_chars = [c for c in raw_text if c.isalpha()]
    upper_chars = [c for c in alpha_chars if c.isupper()]
    words = raw_text.split()
    all_caps_words = sum(1 for w in words if len(w) >= 2 and w.isalpha() and w.isupper())
    return {
        "exclamation_count": raw_text.count("!"),
        "question_count": raw_text.count("?"),
        "capitalization_ratio": round(len(upper_chars) / max(1, len(alpha_chars)), 4),
        "all_caps_word_count": all_caps_words,
    }


def analyze_sentiment_vader(raw_text: str) -> Tuple[str, float, Dict[str, float]]:
    """Run VADER sentiment analysis and return (label, compound_score, full_scores)."""
    scores = _VADER.polarity_scores(raw_text or "")
    compound = float(scores["compound"])
    if compound >= 0.05:
        label = "Positive"
    elif compound <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"
    return label, round(compound, 4), scores


def normalize_review_date(value: Optional[object]) -> Tuple[Optional[datetime], Optional[str]]:
    """Parse flexible date formats into UTC datetime; return (dt, error_reason)."""
    if value is None or str(value).strip() == "":
        return datetime.now(timezone.utc), None

    raw = str(value).strip()
    # Handle trailing Z for ISO strings
    iso_candidate = raw.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(iso_candidate)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc), None
    except ValueError:
        pass

    formats = [
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d-%m-%Y",
        "%m/%d/%Y",
        "%Y-%m-%d %H:%M:%S",
        "%m/%d/%Y %H:%M",
        "%b %d, %Y",
        "%B %d, %Y",
    ]
    for fmt in formats:
        try:
            dt = datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
            return dt, None
        except ValueError:
            continue

    return None, f"Unrecognized date format: '{raw}'"
