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
    runs = m_resp.json()["runs"]
    assert len(runs) == 4
    assert "classification_report" in runs[0]["evaluation_metrics"]


def test_dashboard_summary_and_trends(client: TestClient):
    sum_resp = client.get("/api/v1/dashboard/summary")
    assert sum_resp.status_code == 200
    summary = sum_resp.json()
    assert summary["kpis"]["total_reviews"] == 18
    assert len(summary["category_analysis"]) > 0
    assert len(summary["rating_distribution"]) > 0
    assert summary["model_performance"] is not None

    tr_resp = client.get("/api/v1/dashboard/trends")
    assert tr_resp.status_code == 200
    assert tr_resp.json()["available"] is True
    assert len(tr_resp.json()["points"]) > 0


def test_analyze_single_review_and_validation(client: TestClient):
    bad_resp = client.post(
        "/api/v1/reviews/analyze",
        json={"review_text": "hi", "rating": 5.0, "product_category": "Home_and_Kitchen_5"},
    )
    assert bad_resp.status_code == 422

    ok_resp = client.post(
        "/api/v1/reviews/analyze",
        json={
            "review_text": "Used this espresso machine for three weeks. Preheating takes 10 minutes and steam wand pressure is steady.",
            "rating": 4.0,
            "product_category": "Home_and_Kitchen_5",
            "save_to_db": True,
        },
    )
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["prediction"] in {"Likely Genuine", "Suspicious"}
    assert 0.0 <= body["risk_score"] <= 100.0
    assert body["sentiment"] in {"Positive", "Neutral", "Negative"}
    assert body["category"] == "Home_and_Kitchen_5"
    assert "explanation_details" in body


def test_csv_bulk_upload_preserves_duplicates_and_limitations(client: TestClient):
    # Actual fake reviews dataset schema: category, rating, label, text_ (with an intentional duplicate and invalid row)
    kaggle_csv = (
        "category,rating,label,text_\n"
        'Home_and_Kitchen_5,5.0,OR,"Sturdy stainless steel kettle that boils water quickly and pours cleanly."\n'
        'Home_and_Kitchen_5,5.0,OR,"Sturdy stainless steel kettle that boils water quickly and pours cleanly."\n'
        'Electronics_5,5.0,CG,"10 Stars, I would highly recommend this item. We love this headset."\n'
        'Electronics_5,99.0,CG,"Invalid rating row must be logged cleanly."\n'
    ).encode("utf-8")

    up_resp = client.post(
        "/api/v1/reviews/bulk-upload",
        files={"file": ("actual_schema_sample.csv", io.BytesIO(kaggle_csv), "text/csv")},
        data={"dataset_name": "actual_schema_test"},
    )
    assert up_resp.status_code == 200
    batch = up_resp.json()
    ds_id = batch["dataset_id"]
    assert batch["total_rows"] == 4
    assert batch["processed_rows"] == 3  # Duplicate preserved, invalid rating rejected
    assert batch["failed_rows"] == 1
    assert batch["duplicate_rows"] == 1

    # Verify Category-Review-Similarity graph works without fabricating reviewer_id/product_id
    net_resp = client.get(f"/api/v1/network?dataset_id={ds_id}")
    assert net_resp.status_code == 200
    net = net_resp.json()
    assert net["available"] is True
    assert net["graph_mode"] == "category_similarity"
    assert net["metrics"]["similarity_edge_count"] >= 1
    assert all(n["node_type"] in {"category", "review"} for n in net["nodes"])

    rev_behav = client.get(f"/api/v1/reviewers?dataset_id={ds_id}")
    assert rev_behav.status_code == 200
    assert rev_behav.json()["available"] is False

    tr_resp = client.get(f"/api/v1/dashboard/trends?dataset_id={ds_id}")
    assert tr_resp.status_code == 200
    assert tr_resp.json()["available"] is False

    # Verify original_label preserved separately from prediction
    ds_sum = client.get(f"/api/v1/dashboard/summary?dataset_id={ds_id}").json()
    assert ds_sum["kpis"]["total_reviews"] == 3
    assert ds_sum["kpis"]["duplicate_reviews"] == 1
    assert len(ds_sum["original_label_distribution"]) == 2


def test_investigations_network_assistant_and_reports(client: TestClient):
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

    chat_resp = client.post(
        "/api/v1/assistant/chat",
        json={"question": "Summarise the suspicious reviews and top categories in this dataset."},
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
    assert "original_label" in csv_resp.text
