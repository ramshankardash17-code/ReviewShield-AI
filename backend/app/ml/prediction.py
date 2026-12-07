"""Model artifact loader, single-review inference, and vectorized batch scoring."""

import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

from app.core.config import get_settings
from app.ml.explainability import (
    build_deterministic_indicators,
    build_explanation_summary,
    compute_lime_text_weights,
)
from app.ml.feature_engineering import extract_text_and_metadata_features, feature_dict_to_vector
from app.ml.preprocessing import clean_review_text


class ModelPredictor:
    """Loads saved joblib artifacts and performs calibrated review scoring."""

    def __init__(self, artifacts_dir: Path):
        self.artifacts_dir = artifacts_dir
        self.bundle_path = artifacts_dir / "reviewshield_model.joblib"
        self.summary_path = artifacts_dir / "evaluation_summary.json"
        self.bundle: Optional[Dict[str, Any]] = None
        self.summary: Optional[Dict[str, Any]] = None
        self.load()

    def load(self) -> None:
        if self.bundle_path.exists():
            self.bundle = joblib.load(self.bundle_path)
        else:
            self.bundle = None

        if self.summary_path.exists():
            self.summary = json.loads(self.summary_path.read_text(encoding="utf-8"))
        else:
            self.summary = None

    @property
    def is_ready(self) -> bool:
        return self.bundle is not None

    def get_status(self) -> Dict[str, Any]:
        if not self.is_ready:
            return {
                "model_available": False,
                "model_name": None,
                "model_version": None,
                "dataset_name": None,
                "trained_at": None,
                "message": "Trained ML model artifact not found. Run scripts/train_models.py to train and save the model.",
            }
        return {
            "model_available": True,
            "model_name": self.bundle["model_name"],
            "model_version": self.bundle["model_version"],
            "dataset_name": self.bundle.get("dataset_name"),
            "feature_count": self.bundle.get("feature_count"),
            "label_mapping": self.bundle.get("label_mapping"),
            "trained_at": self.bundle.get("trained_at"),
            "message": "Trained ML artifact loaded and ready for inference.",
        }

    def _vectorize(
        self,
        texts: List[str],
        ratings: List[float],
        categories: Optional[List[str]] = None,
        verified_flags: Optional[List[bool]] = None,
    ) -> csr_matrix:
        vectorizer = self.bundle["vectorizer"]
        scaler = self.bundle["scaler"]
        category_encoder = self.bundle.get("category_encoder")

        cleaned = [clean_review_text(t) for t in texts]
        tfidf_mat = vectorizer.transform(cleaned)

        cats = categories or ["General"] * len(texts)
        vflags = verified_flags or [False] * len(texts)

        num_rows = []
        for txt, rt, vp in zip(texts, ratings, vflags):
            feat = extract_text_and_metadata_features(txt, rating=float(rt), verified_purchase=bool(vp))
            num_rows.append(feature_dict_to_vector(feat))
        num_scaled = np.clip(scaler.transform(np.vstack(num_rows)), 0.0, 1.0)

        parts = [tfidf_mat]
        if category_encoder is not None:
            cat_arr = np.array([[str(c or "General").strip()] for c in cats])
            parts.append(category_encoder.transform(cat_arr))
        parts.append(csr_matrix(num_scaled))
        return hstack(parts).tocsr()

    def predict_proba_texts(
        self,
        texts: List[str],
        rating: float = 5.0,
        product_category: str = "General",
        verified_purchase: bool = False,
    ) -> np.ndarray:
        """Predict [P(Likely Genuine), P(Suspicious)] for a list of raw texts (used by LIME)."""
        n = len(texts)
        X = self._vectorize(
            texts,
            ratings=[rating] * n,
            categories=[product_category] * n,
            verified_flags=[verified_purchase] * n,
        )
        model = self.bundle["model"]
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)
        scores = model.decision_function(X)
        probs_pos = 1.0 / (1.0 + np.exp(-scores))
        return np.column_stack([1.0 - probs_pos, probs_pos])

    def predict_batch_fast(
        self,
        texts: List[str],
        ratings: List[float],
        categories: List[str],
    ) -> List[Dict[str, Any]]:
        """
        Vectorized batch inference for large CSV imports (e.g. 40,432 records).
        Computes ML probability, risk score, predicted label, VADER sentiment, and processed text.
        """
        if not self.is_ready:
            raise RuntimeError("Trained ML model artifact is not loaded.")

        settings = get_settings()
        X = self._vectorize(texts, ratings, categories, [False] * len(texts))
        model = self.bundle["model"]
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)[:, 1]
        else:
            scores = model.decision_function(X)
            probs = 1.0 / (1.0 + np.exp(-scores))

        results: List[Dict[str, Any]] = []
        for idx, (txt, rt, prob) in enumerate(zip(texts, ratings, probs)):
            prob_f = float(prob)
            feat = extract_text_and_metadata_features(txt, rating=float(rt), verified_purchase=False)
            exclam = int(feat["exclamation_count"])
            caps = float(feat["capitalization_ratio"])
            promo = int(feat["promotional_phrase_count"])

            # Bounded linguistic cues without inventing unavailable reviewer/similarity fields
            ling_boost = min(20.0, (promo * 6.0) + (4.0 if exclam >= 3 or caps >= 0.25 else 0.0))
            risk_score = round(min(100.0, max(0.0, prob_f * 85.0 + ling_boost)), 1)
            prediction = (
                "Suspicious"
                if prob_f >= 0.50 or risk_score >= settings.RISK_MODERATE_THRESHOLD
                else "Likely Genuine"
            )
            results.append(
                {
                    "processed_text": feat["processed_text"],
                    "sentiment": feat["sentiment_label"],
                    "sentiment_score": feat["sentiment_compound"],
                    "prediction": prediction,
                    "model_probability": round(prob_f, 4),
                    "risk_score": risk_score,
                    "model_version": self.bundle["model_version"],
                }
            )
        return results

    def _compute_feature_contributions(self, X_row: csr_matrix, top_k: int = 8) -> List[Dict[str, Any]]:
        """Extract top linear coefficient feature contributions for a scored review."""
        model = self.bundle["model"]
        vectorizer = self.bundle["vectorizer"]
        num_names = self.bundle["numeric_feature_names"]
        cat_names = self.bundle.get("category_feature_names", [])
        vocab_names = list(vectorizer.get_feature_names_out())
        all_names = vocab_names + list(cat_names) + list(num_names)

        coefs = None
        if hasattr(model, "coef_"):
            coefs = model.coef_[0]
        elif hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
            base_est = model.calibrated_classifiers_[0].estimator
            if hasattr(base_est, "coef_"):
                coefs = base_est.coef_[0]

        if coefs is None:
            return []

        row_dense = X_row.toarray().flatten()
        contributions = row_dense * coefs
        non_zero_idx = np.where(row_dense > 0)[0]
        if len(non_zero_idx) == 0:
            return []

        sorted_idx = sorted(non_zero_idx, key=lambda i: abs(contributions[i]), reverse=True)[:top_k]
        return [
            {
                "feature": all_names[i],
                "contribution": round(float(contributions[i]), 4),
                "direction": "increases_risk" if contributions[i] > 0 else "decreases_risk",
            }
            for i in sorted_idx
            if i < len(all_names) and abs(contributions[i]) > 1e-4
        ]

    @staticmethod
    def risk_band(risk_score: float, settings) -> Dict[str, str]:
        if risk_score < settings.RISK_LOW_THRESHOLD:
            return {"band": "Low risk", "range": f"0-{settings.RISK_LOW_THRESHOLD - 1}"}
        if risk_score < settings.RISK_MODERATE_THRESHOLD:
            return {
                "band": "Moderate risk",
                "range": f"{settings.RISK_LOW_THRESHOLD}-{settings.RISK_MODERATE_THRESHOLD - 1}",
            }
        if risk_score < settings.RISK_HIGH_THRESHOLD:
            return {
                "band": "High risk",
                "range": f"{settings.RISK_MODERATE_THRESHOLD}-{settings.RISK_HIGH_THRESHOLD - 1}",
            }
        return {"band": "Very high risk", "range": f"{settings.RISK_HIGH_THRESHOLD}-100"}

    def analyze_review(
        self,
        review_text: str,
        rating: float = 5.0,
        product_category: str = "General",
        verified_purchase: bool = False,
        similarity_matches: Optional[List[Dict[str, Any]]] = None,
        reviewer_behaviour: Optional[Dict[str, Any]] = None,
        run_lime: bool = True,
    ) -> Dict[str, Any]:
        """Run preprocessing, category + text + numeric vectorization, ML inference, and explainability."""
        if not self.is_ready:
            raise RuntimeError("ML model artifact is not trained or loaded.")

        settings = get_settings()
        features = extract_text_and_metadata_features(
            review_text=review_text,
            rating=rating,
            verified_purchase=verified_purchase,
        )
        X = self._vectorize([review_text], [rating], [product_category], [verified_purchase])
        model = self.bundle["model"]
        if hasattr(model, "predict_proba"):
            prob_suspicious = float(model.predict_proba(X)[0, 1])
        else:
            score = float(model.decision_function(X)[0])
            prob_suspicious = float(1.0 / (1.0 + np.exp(-score)))

        indicators = build_deterministic_indicators(
            features=features,
            similarity_matches=similarity_matches,
            reviewer_behaviour=reviewer_behaviour,
        )

        sim_boost = 20.0 if similarity_matches else 0.0
        behav_boost = 0.0
        if reviewer_behaviour and reviewer_behaviour.get("history_available"):
            if (reviewer_behaviour.get("review_frequency_per_day") or 0.0) >= 3.0:
                behav_boost += 10.0
            if int(reviewer_behaviour.get("duplicate_review_count", 0)) > 0:
                behav_boost += 12.0

        ling_impact = sum(
            float(f.get("impact", 0.0))
            for f in indicators.get("risk_increasing", [])
            if "similarity" not in f.get("factor", "").lower()
        )
        ling_boost = min(30.0, ling_impact * 45.0)

        composite = prob_suspicious * 85.0 + sim_boost + behav_boost + ling_boost
        risk_score = round(min(100.0, max(0.0, composite)), 1)
        prediction_label = (
            "Suspicious"
            if prob_suspicious >= 0.50 or risk_score >= settings.RISK_MODERATE_THRESHOLD
            else "Likely Genuine"
        )

        dist_from_boundary = abs(prob_suspicious - 0.5)
        if dist_from_boundary >= 0.30:
            confidence_level = "High"
        elif dist_from_boundary >= 0.15:
            confidence_level = "Moderate"
        else:
            confidence_level = "Low"

        coef_contribs = self._compute_feature_contributions(X[0])
        lime_weights = (
            compute_lime_text_weights(
                review_text,
                lambda texts: self.predict_proba_texts(
                    texts,
                    rating=rating,
                    product_category=product_category,
                    verified_purchase=verified_purchase,
                ),
            )
            if run_lime
            else []
        )

        explanation = build_explanation_summary(
            prediction_label=prediction_label,
            risk_score=risk_score,
            indicators=indicators,
            model_used=True,
        )
        explanation["feature_contributions"] = coef_contribs
        explanation["lime_tokens"] = lime_weights
        explanation["similarity_matches"] = similarity_matches or []
        explanation["risk_band"] = self.risk_band(risk_score, settings)

        return {
            "processed_text": features["processed_text"],
            "sentiment": features["sentiment_label"],
            "sentiment_score": features["sentiment_compound"],
            "prediction": prediction_label,
            "model_probability": round(prob_suspicious, 4),
            "risk_score": risk_score,
            "risk_band": explanation["risk_band"]["band"],
            "confidence_level": confidence_level,
            "model_name": self.bundle["model_name"],
            "model_version": self.bundle["model_version"],
            "predicted_at": datetime.now(timezone.utc).isoformat(),
            "text_indicators": {
                "word_count": int(features["word_count"]),
                "sentence_count": int(features["sentence_count"]),
                "repeated_word_ratio": features["repeated_word_ratio"],
                "exclamation_count": int(features["exclamation_count"]),
                "capitalization_ratio": features["capitalization_ratio"],
                "promotional_phrase_count": int(features["promotional_phrase_count"]),
                "first_person_ratio": features["first_person_ratio"],
                "rating_sentiment_mismatch": features["rating_sentiment_mismatch"],
                "product_category": product_category,
            },
            "explanation_summary": explanation["summary"],
            "explanation_details": explanation,
        }


@lru_cache
def get_predictor() -> ModelPredictor:
    settings = get_settings()
    return ModelPredictor(Path(settings.MODEL_PATH))
