"""Lightweight ML model training, cross-validation, comparison, and artifact persistence."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.svm import LinearSVC

from app.core.config import get_settings
from app.ml.feature_engineering import (
    NUMERIC_FEATURE_NAMES,
    extract_text_and_metadata_features,
    feature_dict_to_vector,
)
from app.ml.preprocessing import clean_review_text, text_fingerprint


def _build_feature_matrix(
    texts: List[str],
    ratings: List[float],
    categories: List[str],
    vectorizer: TfidfVectorizer,
    category_encoder: OneHotEncoder,
    scaler: MinMaxScaler,
    fit: bool = False,
) -> csr_matrix:
    """Build combined sparse matrix: TF-IDF + OneHot(category) + MinMax(text/rating features)."""
    cleaned_texts = [clean_review_text(t) for t in texts]
    cat_array = np.array([[str(c or "General").strip()] for c in categories])

    if fit:
        tfidf_mat = vectorizer.fit_transform(cleaned_texts)
        cat_mat = category_encoder.fit_transform(cat_array)
    else:
        tfidf_mat = vectorizer.transform(cleaned_texts)
        cat_mat = category_encoder.transform(cat_array)

    num_rows = []
    for txt, rt in zip(texts, ratings):
        feat = extract_text_and_metadata_features(txt, rating=float(rt), verified_purchase=False)
        num_rows.append(feature_dict_to_vector(feat))
    num_array = np.vstack(num_rows)

    if fit:
        num_scaled = scaler.fit_transform(num_array)
    else:
        num_scaled = scaler.transform(num_array)

    num_scaled = np.clip(num_scaled, 0.0, 1.0)
    return hstack([tfidf_mat, cat_mat, csr_matrix(num_scaled)]).tocsr()


def _evaluate_model(model: Any, X_test: csr_matrix, y_test: np.ndarray) -> Dict[str, Any]:
    """Compute real classification metrics, confusion matrix, and classification report."""
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        scores = model.decision_function(X_test)
        y_prob = 1.0 / (1.0 + np.exp(-scores))

    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(
        y_test,
        y_pred,
        target_names=["OR (Likely Genuine)", "CG (Suspicious)"],
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "confusion_matrix": cm,
        "classification_report": report,
    }


def _make_candidates() -> List[Tuple[str, Any]]:
    return [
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


def train_and_evaluate_models(
    dataset_path: Path,
    artifacts_dir: Path,
    label_mapping: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Train and compare 4 models on the actual 40,432-record fake reviews CSV.
    Preserves duplicate records in the dataset while grouping by normalized text
    fingerprint so duplicates never leak across train/test or CV splits.
    """
    settings = get_settings()
    mapping = label_mapping or settings.label_mapping_dict

    df = pd.read_csv(dataset_path)
    raw_count = int(len(df))

    # Map actual CSV columns -> canonical columns
    rename_cols = {}
    if "text_" in df.columns and "review_text" not in df.columns:
        rename_cols["text_"] = "review_text"
    if "category" in df.columns and "product_category" not in df.columns:
        rename_cols["category"] = "product_category"
    if "label" in df.columns and "original_label" not in df.columns:
        rename_cols["label"] = "original_label"
    if rename_cols:
        df = df.rename(columns=rename_cols)

    missing_before = {col: int(df[col].isna().sum()) for col in ["product_category", "rating", "original_label", "review_text"] if col in df.columns}

    df = df.dropna(subset=["review_text", "original_label"]).copy()
    df["review_text"] = df["review_text"].astype(str)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(5.0).clip(1.0, 5.0)
    df["product_category"] = df["product_category"].fillna("General").astype(str).str.strip()
    df["original_label"] = df["original_label"].astype(str).str.strip().str.upper()
    df["cleaned_text"] = df["review_text"].apply(clean_review_text)
    df["fingerprint"] = df["review_text"].apply(text_fingerprint)

    # Identify duplicates without deleting them
    dup_mask = df.duplicated(subset=["fingerprint"], keep="first")
    duplicate_count = int(dup_mask.sum())

    # Label encoding via configurable mapping
    def _encode_target(lbl: str) -> int:
        mapped = mapping.get(lbl, "")
        if "suspicious" in mapped.lower() or lbl in {"CG", "1", "FAKE", "SUSPICIOUS"}:
            return 1
        return 0

    df["target"] = df["original_label"].apply(_encode_target)

    # Group-aware stratified 80/20 split (5-fold StratifiedGroupKFold, fold 0 as test)
    sgkf_split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(sgkf_split.split(df, df["target"].values, groups=df["fingerprint"].values))

    vectorizer = TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=3,
    )
    category_encoder = OneHotEncoder(handle_unknown="ignore")
    scaler = MinMaxScaler()

    X_train = _build_feature_matrix(
        df.iloc[train_idx]["review_text"].tolist(),
        df.iloc[train_idx]["rating"].tolist(),
        df.iloc[train_idx]["product_category"].tolist(),
        vectorizer,
        category_encoder,
        scaler,
        fit=True,
    )
    y_train = df.iloc[train_idx]["target"].values
    groups_train = df.iloc[train_idx]["fingerprint"].values

    X_test = _build_feature_matrix(
        df.iloc[test_idx]["review_text"].tolist(),
        df.iloc[test_idx]["rating"].tolist(),
        df.iloc[test_idx]["product_category"].tolist(),
        vectorizer,
        category_encoder,
        scaler,
        fit=False,
    )
    y_test = df.iloc[test_idx]["target"].values

    # 3-fold StratifiedGroupKFold CV inside training split
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    cv_folds = list(cv.split(X_train, y_train, groups=groups_train))

    results = []
    trained_models: Dict[str, Any] = {}
    for name, clf in _make_candidates():
        cv_f1s = []
        cv_aucs = []
        for f_tr, f_val in cv_folds:
            # Clone fresh estimator per fold
            fold_clf = dict(_make_candidates())[name]
            fold_clf.fit(X_train[f_tr], y_train[f_tr])
            fold_metrics = _evaluate_model(fold_clf, X_train[f_val], y_train[f_val])
            cv_f1s.append(fold_metrics["f1"])
            cv_aucs.append(fold_metrics["roc_auc"])

        clf.fit(X_train, y_train)
        metrics = _evaluate_model(clf, X_test, y_test)
        metrics["cv_f1_mean"] = round(float(np.mean(cv_f1s)), 4)
        metrics["cv_f1_std"] = round(float(np.std(cv_f1s)), 4)
        metrics["cv_roc_auc_mean"] = round(float(np.mean(cv_aucs)), 4)
        metrics["split_strategy"] = "stratified_group_80_20_by_text_fingerprint"
        metrics["cv_strategy"] = "3-fold StratifiedGroupKFold"
        metrics["train_samples"] = int(len(train_idx))
        metrics["test_samples"] = int(len(test_idx))
        results.append({"model_name": name, "metrics": metrics})
        trained_models[name] = clf

    best_entry = max(results, key=lambda r: (r["metrics"]["f1"], r["metrics"]["pr_auc"]))
    best_name = best_entry["model_name"]
    best_model = trained_models[best_name]

    # Secondary cross-category unseen holdout check
    cat_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    g_train_idx, g_test_idx = next(cat_sgkf.split(df, df["target"].values, groups=df["product_category"].values))
    g_vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True, min_df=3)
    g_cat_enc = OneHotEncoder(handle_unknown="ignore")
    g_scaler = MinMaxScaler()
    Xg_train = _build_feature_matrix(
        df.iloc[g_train_idx]["review_text"].tolist(),
        df.iloc[g_train_idx]["rating"].tolist(),
        df.iloc[g_train_idx]["product_category"].tolist(),
        g_vec,
        g_cat_enc,
        g_scaler,
        fit=True,
    )
    Xg_test = _build_feature_matrix(
        df.iloc[g_test_idx]["review_text"].tolist(),
        df.iloc[g_test_idx]["rating"].tolist(),
        df.iloc[g_test_idx]["product_category"].tolist(),
        g_vec,
        g_cat_enc,
        g_scaler,
        fit=False,
    )
    g_clf = dict(_make_candidates())[best_name]
    g_clf.fit(Xg_train, df.iloc[g_train_idx]["target"].values)
    group_metrics = _evaluate_model(g_clf, Xg_test, df.iloc[g_test_idx]["target"].values)

    model_version = f"v2.0-{best_name.lower().replace(' ', '_')}"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = artifacts_dir / "reviewshield_model.joblib"
    summary_path = artifacts_dir / "evaluation_summary.json"

    cat_feature_names = list(category_encoder.get_feature_names_out(["category"]))
    feature_names = list(vectorizer.get_feature_names_out()) + cat_feature_names + list(NUMERIC_FEATURE_NAMES)

    bundle = {
        "model_name": best_name,
        "model_version": model_version,
        "model": best_model,
        "vectorizer": vectorizer,
        "category_encoder": category_encoder,
        "scaler": scaler,
        "numeric_feature_names": list(NUMERIC_FEATURE_NAMES),
        "category_feature_names": cat_feature_names,
        "feature_count": len(feature_names),
        "label_mapping": mapping,
        "feature_config": {
            "tfidf_max_features": 8000,
            "tfidf_ngram_range": [1, 2],
            "category_encoding": "OneHotEncoder(handle_unknown='ignore')",
            "numeric_scaling": "MinMaxScaler",
        },
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": "datasets/fake reviews dataset.csv (mexwell/fake-reviews-dataset)",
    }
    joblib.dump(bundle, bundle_path, compress=3)

    summary = {
        "dataset_name": bundle["dataset_name"],
        "total_records": raw_count,
        "missing_values_detected": missing_before,
        "duplicate_text_records_preserved": duplicate_count,
        "label_distribution": df["original_label"].value_counts().to_dict(),
        "rating_distribution": {str(k): int(v) for k, v in df["rating"].value_counts().sort_index().items()},
        "category_distribution": df["product_category"].value_counts().to_dict(),
        "label_mapping": mapping,
        "selected_model": best_name,
        "model_version": model_version,
        "selection_rationale": (
            f"Selected {best_name} based on highest test F1-score ({best_entry['metrics']['f1']:.4f}), "
            f"PR-AUC ({best_entry['metrics']['pr_auc']:.4f}), and 3-fold group CV F1 ({best_entry['metrics']['cv_f1_mean']:.4f}), "
            "using group-aware splitting by normalized text fingerprint so duplicate records never leak across splits."
        ),
        "cross_category_generalization": {
            "held_out_categories": sorted(df.iloc[g_test_idx]["product_category"].unique().tolist()),
            "metrics": {
                "accuracy": group_metrics["accuracy"],
                "precision": group_metrics["precision"],
                "recall": group_metrics["recall"],
                "f1": group_metrics["f1"],
                "roc_auc": group_metrics["roc_auc"],
                "pr_auc": group_metrics["pr_auc"],
            },
        },
        "models": results,
        "trained_at": bundle["trained_at"],
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
