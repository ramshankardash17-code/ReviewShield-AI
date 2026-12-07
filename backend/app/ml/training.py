"""Lightweight ML model training, comparison, and artifact persistence."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC

from app.ml.feature_engineering import (
    NUMERIC_FEATURE_NAMES,
    extract_text_and_metadata_features,
    feature_dict_to_vector,
)
from app.ml.preprocessing import clean_review_text


def _build_feature_matrix(
    texts: List[str],
    ratings: List[float],
    vectorizer: TfidfVectorizer,
    scaler: MinMaxScaler,
    fit: bool = False,
) -> csr_matrix:
    """Build combined sparse matrix of TF-IDF + MinMax-scaled linguistic/rating features."""
    cleaned_texts = [clean_review_text(t) for t in texts]
    if fit:
        tfidf_mat = vectorizer.fit_transform(cleaned_texts)
    else:
        tfidf_mat = vectorizer.transform(cleaned_texts)

    num_rows = []
    for txt, rt in zip(texts, ratings):
        feat = extract_text_and_metadata_features(txt, rating=float(rt), verified_purchase=False)
        num_rows.append(feature_dict_to_vector(feat))
    num_array = np.vstack(num_rows)

    if fit:
        num_scaled = scaler.fit_transform(num_array)
    else:
        num_scaled = scaler.transform(num_array)

    # Clip to >=0 so MultinomialNB never fails on slight out-of-range test values
    num_scaled = np.clip(num_scaled, 0.0, 1.0)
    return hstack([tfidf_mat, csr_matrix(num_scaled)]).tocsr()


def _evaluate_model(model: Any, X_test: csr_matrix, y_test: np.ndarray) -> Dict[str, Any]:
    """Compute real classification and ranking metrics on test split."""
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        scores = model.decision_function(X_test)
        y_prob = 1.0 / (1.0 + np.exp(-scores))

    cm = confusion_matrix(y_test, y_pred).tolist()
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "confusion_matrix": cm,
    }


def train_and_evaluate_models(
    dataset_path: Path,
    artifacts_dir: Path,
    max_rows: int = 45000,
) -> Dict[str, Any]:
    """
    Train and compare 4 lightweight models on a labelled public fake-review dataset.
    Deduplicates cleaned texts prior to splitting to prevent text leakage.
    """
    df = pd.read_csv(dataset_path)
    df = df.dropna(subset=["text_", "label"]).copy()
    df["text_"] = df["text_"].astype(str)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(5.0).clip(1.0, 5.0)
    df["category"] = df["category"].fillna("General").astype(str)
    df["cleaned_text"] = df["text_"].apply(clean_review_text)

    # Leakage prevention: drop empty or duplicate cleaned reviews
    df = df[df["cleaned_text"].str.len() > 3]
    df = df.drop_duplicates(subset=["cleaned_text"]).reset_index(drop=True)

    if len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=42).reset_index(drop=True)

    # Map CG (Computer Generated / Suspicious) -> 1, OR (Original / Likely Genuine) -> 0
    df["target"] = df["label"].astype(str).str.upper().map(lambda v: 1 if v in {"CG", "1", "FAKE", "SUSPICIOUS"} else 0)

    train_idx, test_idx = train_test_split(
        np.arange(len(df)),
        test_size=0.20,
        stratify=df["target"].values,
        random_state=42,
    )

    vectorizer = TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=3,
    )
    scaler = MinMaxScaler()

    X_train = _build_feature_matrix(
        df.iloc[train_idx]["text_"].tolist(),
        df.iloc[train_idx]["rating"].tolist(),
        vectorizer,
        scaler,
        fit=True,
    )
    y_train = df.iloc[train_idx]["target"].values

    X_test = _build_feature_matrix(
        df.iloc[test_idx]["text_"].tolist(),
        df.iloc[test_idx]["rating"].tolist(),
        vectorizer,
        scaler,
        fit=False,
    )
    y_test = df.iloc[test_idx]["target"].values

    candidates: List[Tuple[str, Any]] = [
        (
            "Logistic Regression",
            LogisticRegression(max_iter=1000, C=1.5, class_weight="balanced", random_state=42),
        ),
        (
            "Multinomial Naive Bayes",
            MultinomialNB(alpha=0.5),
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=24,
                min_samples_leaf=2,
                class_weight="balanced",
                n_jobs=-1,
                random_state=42,
            ),
        ),
        (
            "Calibrated Linear SVM",
            CalibratedClassifierCV(
                estimator=LinearSVC(C=1.0, class_weight="balanced", random_state=42),
                cv=3,
                method="sigmoid",
            ),
        ),
    ]

    results = []
    trained_models: Dict[str, Any] = {}
    for name, clf in candidates:
        clf.fit(X_train, y_train)
        metrics = _evaluate_model(clf, X_test, y_test)
        metrics["split_strategy"] = "stratified_80_20_deduplicated"
        metrics["train_samples"] = int(len(train_idx))
        metrics["test_samples"] = int(len(test_idx))
        results.append({"model_name": name, "metrics": metrics})
        trained_models[name] = clf

    # Select best model by F1 + PR-AUC (emphasizing precision/recall balance over raw accuracy)
    best_entry = max(results, key=lambda r: (r["metrics"]["f1"], r["metrics"]["pr_auc"]))
    best_name = best_entry["model_name"]
    best_model = trained_models[best_name]

    # Secondary group generalization check across unseen product categories
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    g_train_idx, g_test_idx = next(gss.split(df, df["target"], groups=df["category"]))
    g_vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True, min_df=3)
    g_scaler = MinMaxScaler()
    Xg_train = _build_feature_matrix(
        df.iloc[g_train_idx]["text_"].tolist(),
        df.iloc[g_train_idx]["rating"].tolist(),
        g_vec,
        g_scaler,
        fit=True,
    )
    Xg_test = _build_feature_matrix(
        df.iloc[g_test_idx]["text_"].tolist(),
        df.iloc[g_test_idx]["rating"].tolist(),
        g_vec,
        g_scaler,
        fit=False,
    )
    if best_name == "Logistic Regression":
        g_clf = LogisticRegression(max_iter=1000, C=1.5, class_weight="balanced", random_state=42)
    elif best_name == "Calibrated Linear SVM":
        g_clf = CalibratedClassifierCV(
            estimator=LinearSVC(C=1.0, class_weight="balanced", random_state=42),
            cv=3,
            method="sigmoid",
        )
    else:
        g_clf = LogisticRegression(max_iter=1000, C=1.5, class_weight="balanced", random_state=42)
    g_clf.fit(Xg_train, df.iloc[g_train_idx]["target"].values)
    group_metrics = _evaluate_model(g_clf, Xg_test, df.iloc[g_test_idx]["target"].values)

    model_version = f"v1.0-{best_name.lower().replace(' ', '_')}"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = artifacts_dir / "reviewshield_model.joblib"
    summary_path = artifacts_dir / "evaluation_summary.json"

    feature_names = list(vectorizer.get_feature_names_out()) + list(NUMERIC_FEATURE_NAMES)
    bundle = {
        "model_name": best_name,
        "model_version": model_version,
        "model": best_model,
        "vectorizer": vectorizer,
        "scaler": scaler,
        "numeric_feature_names": list(NUMERIC_FEATURE_NAMES),
        "feature_count": len(feature_names),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": "mexwell/fake-reviews-dataset (Kaggle)",
    }
    joblib.dump(bundle, bundle_path, compress=3)

    summary = {
        "dataset_name": "mexwell/fake-reviews-dataset (Kaggle)",
        "total_deduplicated_rows": int(len(df)),
        "selected_model": best_name,
        "model_version": model_version,
        "selection_rationale": (
            f"Selected {best_name} based on highest F1-score ({best_entry['metrics']['f1']:.4f}) "
            f"and PR-AUC ({best_entry['metrics']['pr_auc']:.4f}) on deduplicated stratified holdout, "
            "with compact memory footprint suitable for Render free-tier deployment."
        ),
        "cross_category_generalization": {
            "held_out_categories": sorted(df.iloc[g_test_idx]["category"].unique().tolist()),
            "metrics": group_metrics,
        },
        "models": results,
        "trained_at": bundle["trained_at"],
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
