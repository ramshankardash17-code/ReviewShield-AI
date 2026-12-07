"""Standalone idempotent database seeding script."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.database.seed import seed_demo_data  # noqa: E402
from app.database.session import SessionLocal, init_db  # noqa: E402


def main() -> None:
    init_db()
    db = SessionLocal()
    try:
        seed_demo_data(db)
        print("Database seed completed successfully.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
