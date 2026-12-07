"""Controlled LangGraph + ChatGroq investigation & assistant workflow with deterministic fallback."""

import json
import re
from typing import Any, Dict, List, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from sqlalchemy.orm import Session, joinedload

from app.core.config import get_settings
from app.core.logging import logger
from app.models.entities import Review, ReviewSimilarity
from app.rag.retriever import retrieve_database_context


class AssistantState(TypedDict):
    question: str
    review_id: Optional[int]
    context: Dict[str, Any]
    focused_review: Optional[Dict[str, Any]]
    evidence_summary: str
    answer: str
    llm_used: bool
    fallback_reason: Optional[str]


def _build_workflow(db: Session):
    """Create a controlled LangGraph StateGraph backed by read-only DB tool steps."""

    def retrieve_records(state: AssistantState) -> Dict[str, Any]:
        ctx = retrieve_database_context(db, state["question"], top_k=6)
        focused = None
        target_id = state.get("review_id")

        # Also check if user mentioned a review ID like DEMO-002 or #4 in question
        if target_id is None:
            m = re.search(r"\b(DEMO-\d+|REV-[A-Z0-9-]+|BATCH-\d+-\d+)\b", state["question"], re.IGNORECASE)
            if m:
                ext = m.group(1).upper()
                rev = (
                    db.query(Review)
                    .options(joinedload(Review.product), joinedload(Review.reviewer))
                    .filter(Review.external_review_id == ext)
                    .first()
                )
                if rev:
                    target_id = rev.id

        if target_id is not None:
            rev = (
                db.query(Review)
                .options(joinedload(Review.product), joinedload(Review.reviewer))
                .filter(Review.id == target_id)
                .first()
            )
            if rev:
                sims = (
                    db.query(ReviewSimilarity)
                    .filter(ReviewSimilarity.review_id == rev.id)
                    .all()
                )
                focused = {
                    "id": rev.id,
                    "external_review_id": rev.external_review_id,
                    "product_name": rev.product.product_name if rev.product else "Unknown",
                    "reviewer_id": rev.reviewer.external_reviewer_id if rev.reviewer else "Unknown",
                    "reviewer_stats": rev.reviewer.behaviour_features if rev.reviewer else None,
                    "rating": rev.rating,
                    "sentiment": rev.sentiment,
                    "sentiment_score": rev.sentiment_score,
                    "prediction": rev.prediction,
                    "risk_score": rev.risk_score,
                    "model_probability": rev.model_probability,
                    "explanation_summary": rev.explanation_summary,
                    "explanation_details": rev.explanation_details,
                    "similarity_matches": [
                        {
                            "similar_review_id": s.similar_review_id,
                            "similarity_score": s.similarity_score,
                            "method": s.method,
                        }
                        for s in sims
                    ],
                    "review_text": rev.review_text,
                }

        return {"context": ctx, "focused_review": focused}

    def prepare_evidence(state: AssistantState) -> Dict[str, Any]:
        ctx = state["context"]
        ds = ctx["dataset_summary"]
        lines = [
            f"Database Snapshot: {ds['total_reviews']} total reviews "
            f"({ds['suspicious_reviews']} Suspicious, {ds['likely_genuine_reviews']} Likely Genuine, "
            f"{ds['high_risk_reviews']} High-Risk >=60, avg risk {ds['average_risk_score']}/100)."
        ]
        if state.get("focused_review"):
            fr = state["focused_review"]
            lines.append(
                f"Focused Review {fr['external_review_id']} on '{fr['product_name']}': "
                f"Prediction={fr['prediction']}, Risk={fr['risk_score']}/100, Sentiment={fr['sentiment']} ({fr['sentiment_score']}). "
                f"Explanation: {fr['explanation_summary']}"
            )
            if fr.get("similarity_matches"):
                lines.append(f"Matched {len(fr['similarity_matches'])} similar review(s) in DB.")
            if fr.get("reviewer_stats"):
                rs = fr["reviewer_stats"]
                lines.append(
                    f"Reviewer {fr['reviewer_id']} history: {rs.get('total_reviews')} reviews, "
                    f"avg rating {rs.get('average_rating')}, timing: {rs.get('timing_pattern')}."
                )

        if ctx["top_products"]:
            top_p = sorted(ctx["top_products"], key=lambda p: p["suspicious_proportion"], reverse=True)[:3]
            prod_str = "; ".join(
                f"{p['product_name']} ({p['suspicious_review_count']}/{p['total_reviews']} suspicious, "
                f"{p['suspicious_proportion'] * 100:.1f}%)"
                for p in top_p
            )
            lines.append(f"Products with highest suspicious proportion: {prod_str}.")

        if ctx["retrieved_reviews"]:
            rev_str = "; ".join(
                f"{r['external_review_id']} (risk {r['risk_score']}, {r['prediction']})"
                for r in ctx["retrieved_reviews"][:4]
            )
            lines.append(f"Relevant retrieved reviews: {rev_str}.")

        return {"evidence_summary": "\n".join(lines)}

    def generate_response(state: AssistantState) -> Dict[str, Any]:
        settings = get_settings()
        if not settings.GROQ_API_KEY.strip():
            return {
                "answer": _deterministic_answer(state["question"], state["context"], state["focused_review"]),
                "llm_used": False,
                "fallback_reason": "GROQ_API_KEY is not configured. Returned deterministic database-backed evidence summary.",
            }

        system_prompt = (
            "You are ReviewShield AI Investigation Assistant, a strict decision-support analyst helper. "
            "ONLY cite numbers, review IDs, product names, and observations present in the provided JSON context. "
            "Never invent statistics or reviews. Never claim a reviewer is definitely a fraudster or criminal; "
            "present ML predictions as risk indicators requiring human verification."
        )
        context_blob = json.dumps(
            {
                "focused_review": state.get("focused_review"),
                "database_context": state["context"],
            },
            default=str,
        )[:12000]

        candidate_models = [settings.GROQ_MODEL] + [
            m for m in ("openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b")
            if m != settings.GROQ_MODEL
        ]
        last_exc: Optional[Exception] = None
        for model_id in candidate_models:
            try:
                llm = ChatGroq(
                    api_key=settings.GROQ_API_KEY.strip(),
                    model=model_id,
                    temperature=0.1,
                    max_tokens=700,
                    timeout=20,
                )
                resp = llm.invoke(
                    [
                        SystemMessage(content=system_prompt),
                        HumanMessage(
                            content=f"User Question: {state['question']}\n\nGrounded Database Evidence:\n{context_blob}"
                        ),
                    ]
                )
                content = resp.content if isinstance(resp.content, str) else str(resp.content)
                return {
                    "answer": content.strip(),
                    "llm_used": True,
                    "fallback_reason": None,
                }
            except Exception as exc:
                last_exc = exc
                if "model_not_found" in str(exc) or "NotFoundError" in type(exc).__name__:
                    continue
                break

        logger.warning("Groq API unavailable or rate-limited (%s); using deterministic fallback.", last_exc)
        return {
            "answer": _deterministic_answer(state["question"], state["context"], state["focused_review"]),
            "llm_used": False,
            "fallback_reason": f"Groq API unavailable ({type(last_exc).__name__ if last_exc else 'Error'}). Returned deterministic evidence-based analysis.",
        }

    graph = StateGraph(AssistantState)
    graph.add_node("retrieve_records", retrieve_records)
    graph.add_node("prepare_evidence", prepare_evidence)
    graph.add_node("generate_response", generate_response)
    graph.add_edge(START, "retrieve_records")
    graph.add_edge("retrieve_records", "prepare_evidence")
    graph.add_edge("prepare_evidence", "generate_response")
    graph.add_edge("generate_response", END)
    return graph.compile()


def _deterministic_answer(
    question: str,
    ctx: Dict[str, Any],
    focused: Optional[Dict[str, Any]],
) -> str:
    """Deterministic template-based response strictly grounded in retrieved DB facts."""
    ds = ctx["dataset_summary"]
    q_lower = question.lower()
    sections: List[str] = []

    if focused:
        sections.append(
            f"**Review {focused['external_review_id']} ({focused['product_name']})**\n"
            f"- **Prediction:** {focused['prediction']} (Risk Score: {focused['risk_score']}/100, "
            f"Model Probability: {focused['model_probability']})\n"
            f"- **Sentiment:** {focused['sentiment']} (VADER compound: {focused['sentiment_score']})\n"
            f"- **Observed Indicators:** {focused['explanation_summary']}"
        )
        if focused.get("similarity_matches"):
            matches = ", ".join(
                f"Review #{m['similar_review_id']} ({m['method']}, {m['similarity_score']:.2f})"
                for m in focused["similarity_matches"]
            )
            sections.append(f"- **Similarity Matches:** {matches}")
        if focused.get("reviewer_stats") and focused["reviewer_stats"].get("history_available"):
            rs = focused["reviewer_stats"]
            sections.append(
                f"- **Reviewer Behaviour ({focused['reviewer_id']}):** {rs['total_reviews']} total reviews, "
                f"avg rating {rs['average_rating']}/5, timing pattern: {rs.get('timing_pattern')}."
            )

    if "product" in q_lower and ctx["top_products"]:
        top_p = sorted(ctx["top_products"], key=lambda p: p["suspicious_proportion"], reverse=True)[:5]
        lines = [
            f"- **{p['product_name']}** ({p['category']}): {p['suspicious_review_count']}/{p['total_reviews']} suspicious "
            f"({p['suspicious_proportion'] * 100:.1f}%), avg rating {p['average_rating']}/5"
            for p in top_p
        ]
        sections.append("**Product Risk Breakdown (from database):**\n" + "\n".join(lines))

    if not focused or "summari" in q_lower or "pattern" in q_lower or "compare" in q_lower or len(sections) == 0:
        sections.append(
            f"**Dataset Summary (from PostgreSQL):**\n"
            f"- Total Reviews Analysed: **{ds['total_reviews']}**\n"
            f"- Suspicious Reviews: **{ds['suspicious_reviews']}** | Likely Genuine: **{ds['likely_genuine_reviews']}**\n"
            f"- High-Risk Reviews (score ≥ 60): **{ds['high_risk_reviews']}** | Average Risk Score: **{ds['average_risk_score']}/100**"
        )
        if ctx["retrieved_reviews"]:
            top_revs = "\n".join(
                f"- `{r['external_review_id']}` ({r['product_name']}): Risk {r['risk_score']}/100 [{r['prediction']}] — {r['review_text'][:110]}..."
                for r in ctx["retrieved_reviews"][:4]
            )
            sections.append("**Relevant Retrieved Reviews:**\n" + top_revs)

    sections.append(
        "_Note: Predictions and risk scores are decision-support signals for human review, not proof of deceptive intent._"
    )
    return "\n\n".join(sections)


def run_investigation_assistant(
    db: Session,
    question: str,
    review_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute the controlled LangGraph workflow and return grounded answer + evidence."""
    workflow = _build_workflow(db)
    initial_state: AssistantState = {
        "question": question.strip(),
        "review_id": review_id,
        "context": {},
        "focused_review": None,
        "evidence_summary": "",
        "answer": "",
        "llm_used": False,
        "fallback_reason": None,
    }
    result = workflow.invoke(initial_state)
    return {
        "answer": result["answer"],
        "llm_used": result["llm_used"],
        "fallback_reason": result["fallback_reason"],
        "evidence_summary": result["evidence_summary"],
        "retrieved_reviews": result["context"].get("retrieved_reviews", []),
        "dataset_summary": result["context"].get("dataset_summary", {}),
    }
