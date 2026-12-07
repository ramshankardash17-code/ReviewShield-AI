"""Comprehensive backend & ML pytest suite for ReviewShield AI."""

import io
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
sys.path.insert(0, str(BACKEND_DIR))

TEST_DB = ROOT_DIR / "test_reviewshield_suite.db"
if TEST_DB.exists():
    TEST_DB.unlink()

os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB.as_posix()}"
os.environ["MODEL_PATH"] = str(ROOT_DIR / "ml_artifacts")
os.environ["SEED_DEMO_DATA"] = "true"
os.environ["GROQ_API_KEY"] = ""  # Force deterministic fallback test

from app.main import app  # noqa: E402
from app.ml.feature_engineering import extract_text_and_metadata_features  # noqa: E402
from app.ml.prediction import get_predictor  # noqa: E402
from app.ml.preprocessing import analyze_sentiment_vader, clean_review_text  # noqa: E402
from app.ml.similarity import find_similar_reviews_for_target  # noqa: E402


@pytest.fixture(scope="module")
def client():
    get_predictor.cache_clear()
    with TestClient(app) as c:
        yield c
    if TEST_DB.exists():
        try:
            TEST_DB.unlink()
        except PermissionError:
            pass


def test_ml_preprocessing_and_features():
    cleaned = clean_review_text("<b>GREAT</b> visit https://example.com   now!!")
    assert "<b>" not in cleaned
    assert "https://" not in cleaned
    label, score, _ = analyze_sentiment_vader("Terrible broken device, total disappointment.")
    assert label == "Negative"
    assert score < 0

    feats = extract_text_and_metadata_features("MUST BUY BEST EVER!!!", rating=5.0, verified_purchase=False)
    assert feats["exclamation_count"] == 3.0
    assert feats["promotional_phrase_count"] >= 1.0


def test_similarity_detection():
    matches = find_similar_reviews_for_target(
        target_review_id=-1,
        target_text="OMG AMAZING BEST PRODUCT EVER MUST BUY RIGHT NOW",
        candidate_reviews=[
            (1, "OMG AMAZING BEST PRODUCT EVER MUST BUY RIGHT NOW"),
            (2, "Comfortable headphones with good battery life on flights."),
        ],
        threshold=0.80,
    )
    assert len(matches) == 1
    assert matches[0]["similar_review_id"] == 1
    assert matches[0]["similarity_score"] >= 0.99


def test_health_and_model_status(client: TestClient):
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["model_available"] is True

    m_resp = client.get("/api/v1/models/metrics")
    assert m_resp.status_code == 200
    assert len(m_resp.json()["runs"]) == 4


def test_dashboard_summary_and_trends(client: TestClient):
    sum_resp = client.get("/api/v1/dashboard/summary")
    assert sum_resp.status_code == 200
    summary = sum_resp.json()
    assert summary["kpis"]["total_reviews"] == 18
    assert summary["is_sample_only"] is True
    assert len(summary["category_analysis"]) > 0

    tr_resp = client.get("/api/v1/dashboard/trends")
    assert tr_resp.status_code == 200
    assert len(tr_resp.json()) > 0


def test_analyze_single_review_and_validation(client: TestClient):
    bad_resp = client.post(
        "/api/v1/reviews/analyze",
        json={"review_text": "hi", "rating": 5.0, "product_id": "P1"},
    )
    assert bad_resp.status_code == 422

    ok_resp = client.post(
        "/api/v1/reviews/analyze",
        json={
            "review_text": "Used this espresso machine for three weeks. Preheating takes 10 minutes and steam wand pressure is steady.",
            "rating": 4.0,
            "product_id": "PROD-TEST-99",
            "product_name": "Test Espresso",
            "category": "Home & Kitchen",
            "reviewer_id": "REV-TEST-01",
            "verified_purchase": True,
            "save_to_db": True,
        },
    )
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["prediction"] in {"Likely Genuine", "Suspicious"}
    assert 0.0 <= body["risk_score"] <= 100.0
    assert body["sentiment"] in {"Positive", "Neutral", "Negative"}
    assert "explanation_details" in body


def test_csv_bulk_upload_validation_and_chunking(client: TestClient):
    csv_content = (
        "review_id,reviewer_id,product_id,product_name,category,rating,review_date,verified_purchase,review_text\n"
        "CSV-001,REV-CSV-1,PROD-CSV-1,Desk Lamp,Office,5,2026-12-01,true,Bright adjustable desk lamp with solid aluminum arm.\n"
        "CSV-002,REV-CSV-2,PROD-CSV-1,Desk Lamp,Office,99,2026-12-01,false,Invalid rating row should be reported cleanly.\n"
        "CSV-003,REV-CSV-1,PROD-CSV-1,Desk Lamp,Office,5,bad-date,false,Invalid date row should be reported cleanly.\n"
        "CSV-001,REV-CSV-1,PROD-CSV-1,Desk Lamp,Office,5,2026-12-01,true,Duplicate review_id row should be skipped.\n"
    ).encode("utf-8")

    up_resp = client.post(
        "/api/v1/reviews/bulk-upload",
        files={"file": ("test_batch.csv", io.BytesIO(csv_content), "text/csv")},
        data={"dataset_name": "pytest_batch"},
    )
    assert up_resp.status_code == 200
    batch = up_resp.json()
    assert batch["total_rows"] == 4
    assert batch["processed_rows"] == 1
    assert batch["failed_rows"] == 2
    assert batch["duplicate_rows"] == 1
    assert len(batch["error_details"]) == 3

    # Also verify direct upload of mexwell/fake-reviews-dataset schema (category,rating,label,text_)
    kaggle_csv = (
        "category,rating,label,text_\n"
        "Home_and_Kitchen_5,5.0,OR,\"Sturdy stainless steel kettle that boils water quickly and pours cleanly.\"\n"
        "Electronics_5,5.0,CG,\"Best headphones ever 100% recommend to everyone must buy now!!\"\n"
    ).encode("utf-8")
    k_resp = client.post(
        "/api/v1/reviews/bulk-upload",
        files={"file": ("mexwell_sample.csv", io.BytesIO(kaggle_csv), "text/csv")},
        data={"dataset_name": "mexwell_sample"},
    )
    assert k_resp.status_code == 200
    k_batch = k_resp.json()
    assert k_batch["processed_rows"] == 2
    assert k_batch["failed_rows"] == 0


def test_investigations_network_assistant_and_reports(client: TestClient):
    # List reviews to pick an ID
    revs = client.get("/api/v1/reviews").json()["items"]
    target_id = revs[0]["id"]

    inv_resp = client.post(
        "/api/v1/investigations",
        json={
            "title": "Pytest Investigation Case",
            "description": "Testing end-to-end investigation workflow.",
            "priority": "High",
            "review_ids": [target_id],
            "initial_note": "Initial automated test note.",
        },
    )
    assert inv_resp.status_code == 201
    inv_id = inv_resp.json()["id"]

    patch_resp = client.patch(
        f"/api/v1/investigations/{inv_id}",
        json={"status": "Reviewed", "human_decision": "Needs Further Monitoring"},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["status"] == "Reviewed"

    note_resp = client.post(
        f"/api/v1/investigations/{inv_id}/notes",
        json={"note": "Follow-up analyst verification logged."},
    )
    assert note_resp.status_code == 201
    assert len(note_resp.json()["notes"]) == 2

    net_resp = client.get("/api/v1/network")
    assert net_resp.status_code == 200
    assert net_resp.json()["metrics"]["node_count"] > 0

    chat_resp = client.post(
        "/api/v1/assistant/chat",
        json={"question": "Summarise the suspicious reviews and top products in this dataset."},
    )
    assert chat_resp.status_code == 200
    chat = chat_resp.json()
    assert chat["llm_used"] is False
    assert chat["fallback_reason"] is not None
    assert "Dataset Summary" in chat["answer"]

    pdf_resp = client.post(
        "/api/v1/reports/generate",
        json={"title": "Pytest PDF Report", "format": "pdf", "investigation_id": inv_id},
    )
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content[:4] == b"%PDF"

    csv_resp = client.post(
        "/api/v1/reports/generate",
        json={"title": "Pytest CSV Report", "format": "csv"},
    )
    assert csv_resp.status_code == 200
    assert "external_review_id" in csv_resp.text
