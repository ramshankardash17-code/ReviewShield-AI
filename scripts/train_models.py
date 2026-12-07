"""Train and evaluate fake-review detection models on datasets/fake reviews dataset.csv."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(BACKEND_DIR))

from scripts.download_dataset import download_fake_reviews_dataset  # noqa: E402
from app.ml.training import train_and_evaluate_models  # noqa: E402


def main() -> None:
    preferred_csv = ROOT_DIR / "datasets" / "fake reviews dataset.csv"
    if preferred_csv.exists():
        dataset_path = preferred_csv
    else:
        dataset_path = download_fake_reviews_dataset()

    artifacts_dir = ROOT_DIR / "ml_artifacts"
    summary = train_and_evaluate_models(dataset_path=dataset_path, artifacts_dir=artifacts_dir)

    print("\n=== ReviewShield AI Model Evaluation Summary ===")
    print(f"Dataset: {summary['dataset_name']} ({summary['total_records']} total rows, {summary['duplicate_text_records_preserved']} duplicates preserved)")
    print(f"Selected Model: {summary['selected_model']} ({summary['model_version']})")
    for entry in summary["models"]:
        m = entry["metrics"]
        print(
            f"- {entry['model_name']:25s} | Acc={m['accuracy']:.4f} | "
            f"Prec={m['precision']:.4f} | Rec={m['recall']:.4f} | "
            f"F1={m['f1']:.4f} | ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | "
            f"CV-F1={m['cv_f1_mean']:.4f}±{m['cv_f1_std']:.4f}"
        )
    cg = summary["cross_category_generalization"]["metrics"]
    print(
        f"Cross-Category Unseen Holdout: F1={cg['f1']:.4f}, ROC-AUC={cg['roc_auc']:.4f}, PR-AUC={cg['pr_auc']:.4f}"
    )


if __name__ == "__main__":
    main()
