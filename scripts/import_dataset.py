"""Import the actual 40,432-record datasets/fake reviews dataset.csv into Neon PostgreSQL."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(BACKEND_DIR))

from app.database.seed import seed_model_runs  # noqa: E402
from app.database.session import SessionLocal, init_db  # noqa: E402
from app.services.review_service import import_actual_dataset_csv  # noqa: E402


def main() -> None:
    csv_path = ROOT_DIR / "datasets" / "fake reviews dataset.csv"
    if not csv_path.exists():
        csv_path = ROOT_DIR / "datasets" / "raw" / "fake_reviews.csv"
    if not csv_path.exists():
        raise FileNotFoundError("Could not find datasets/fake reviews dataset.csv")

    init_db()
    db = SessionLocal()
    try:
        seed_model_runs(db)
        dataset = import_actual_dataset_csv(
            db=db,
            csv_path=csv_path,
            dataset_name="Fake Reviews Dataset (40,432)",
            replace_existing=True,
        )
        print(f"Successfully imported Dataset #{dataset.id}: {dataset.name} ({dataset.total_records} records, {dataset.duplicate_count} duplicates flagged)")
    finally:
        db.close()


if __name__ == "__main__":
    main()
