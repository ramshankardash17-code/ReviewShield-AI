"""SQLAlchemy 2.0 ORM models for ReviewShield AI."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(160), unique=True, nullable=False, index=True)
    source_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    total_records: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    duplicate_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    has_reviewer_ids: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    has_product_ids: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    has_timestamps: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    has_verified_purchase: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    has_original_labels: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    label_mapping: Mapped[Optional[Dict[str, str]]] = mapped_column(JSON, nullable=True)
    summary_stats: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    is_sample: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    reviews: Mapped[List["Review"]] = relationship("Review", back_populates="dataset", cascade="all, delete-orphan")


class Batch(Base):
    __tablename__ = "batches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    dataset_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True, index=True
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    dataset_name: Mapped[str] = mapped_column(String(120), nullable=False, default="uploaded_csv")
    total_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processed_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    duplicate_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    suspicious_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(String(40), nullable=False, default="completed")
    error_details: Mapped[Optional[List[Dict[str, Any]]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)

    reviews: Mapped[List["Review"]] = relationship("Review", back_populates="batch")


class Reviewer(Base):
    __tablename__ = "reviewers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    external_reviewer_id: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    total_reviews: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    average_rating: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    average_review_length: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    suspicious_review_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    behaviour_features: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    dataset_source: Mapped[str] = mapped_column(String(80), nullable=False, default="manual_analysis")
    is_sample: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )

    reviews: Mapped[List["Review"]] = relationship("Review", back_populates="reviewer")


class Product(Base):
    __tablename__ = "products"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    external_product_id: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    product_name: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str] = mapped_column(String(120), nullable=False, default="General", index=True)
    total_reviews: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    average_rating: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    suspicious_review_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    dataset_source: Mapped[str] = mapped_column(String(80), nullable=False, default="manual_analysis")
    is_sample: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    reviews: Mapped[List["Review"]] = relationship("Review", back_populates="product")


class Review(Base):
    __tablename__ = "reviews"
    __table_args__ = (
        Index("idx_reviews_risk_score", "risk_score"),
        Index("idx_reviews_prediction", "prediction"),
        Index("idx_reviews_sentiment", "sentiment"),
        Index("idx_reviews_ds_pred", "dataset_id", "prediction"),
        Index("idx_reviews_ds_cat", "dataset_id", "product_category"),
        Index("idx_reviews_ds_orig", "dataset_id", "original_label"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    external_review_id: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    dataset_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=True, index=True
    )
    reviewer_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("reviewers.id", ondelete="SET NULL"), nullable=True, index=True
    )
    product_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("products.id", ondelete="SET NULL"), nullable=True, index=True
    )
    batch_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("batches.id", ondelete="SET NULL"), nullable=True, index=True
    )
    product_category: Mapped[str] = mapped_column(String(120), nullable=False, default="General", index=True)
    review_text: Mapped[str] = mapped_column(Text, nullable=False)
    processed_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    rating: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    review_date: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True, index=True)
    verified_purchase: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    helpful_votes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    sentiment: Mapped[str] = mapped_column(String(30), nullable=False, default="Neutral")
    sentiment_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    original_label: Mapped[Optional[str]] = mapped_column(String(40), nullable=True, index=True)
    prediction: Mapped[str] = mapped_column(String(40), nullable=False, default="Likely Genuine")
    risk_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    model_probability: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    model_version: Mapped[str] = mapped_column(String(80), nullable=False, default="unscored")
    explanation_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    explanation_details: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    is_duplicate: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    duplicate_group_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    dataset_source: Mapped[str] = mapped_column(String(120), nullable=False, default="manual_analysis", index=True)
    is_sample: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    dataset: Mapped[Optional["Dataset"]] = relationship("Dataset", back_populates="reviews")
    reviewer: Mapped[Optional["Reviewer"]] = relationship("Reviewer", back_populates="reviews")
    product: Mapped[Optional["Product"]] = relationship("Product", back_populates="reviews")
    batch: Mapped[Optional["Batch"]] = relationship("Batch", back_populates="reviews")
    investigation_links: Mapped[List["InvestigationReview"]] = relationship(
        "InvestigationReview", back_populates="review", cascade="all, delete-orphan"
    )


class Investigation(Base):
    __tablename__ = "investigations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(40), nullable=False, default="New", index=True)
    priority: Mapped[str] = mapped_column(String(40), nullable=False, default="Medium", index=True)
    human_decision: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )

    review_links: Mapped[List["InvestigationReview"]] = relationship(
        "InvestigationReview", back_populates="investigation", cascade="all, delete-orphan"
    )
    notes: Mapped[List["InvestigationNote"]] = relationship(
        "InvestigationNote",
        back_populates="investigation",
        cascade="all, delete-orphan",
        order_by="InvestigationNote.created_at.desc()",
    )


class InvestigationReview(Base):
    __tablename__ = "investigation_reviews"
    __table_args__ = (UniqueConstraint("investigation_id", "review_id", name="uq_investigation_review"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    investigation_id: Mapped[int] = mapped_column(
        ForeignKey("investigations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    review_id: Mapped[int] = mapped_column(ForeignKey("reviews.id", ondelete="CASCADE"), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    investigation: Mapped["Investigation"] = relationship("Investigation", back_populates="review_links")
    review: Mapped["Review"] = relationship("Review", back_populates="investigation_links")


class InvestigationNote(Base):
    __tablename__ = "investigation_notes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    investigation_id: Mapped[int] = mapped_column(
        ForeignKey("investigations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    note: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    investigation: Mapped["Investigation"] = relationship("Investigation", back_populates="notes")


class ModelRun(Base):
    __tablename__ = "model_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    model_version: Mapped[str] = mapped_column(String(80), nullable=False)
    dataset_name: Mapped[str] = mapped_column(String(150), nullable=False)
    evaluation_metrics: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    is_selected: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class ReviewSimilarity(Base):
    __tablename__ = "review_similarity"
    __table_args__ = (
        UniqueConstraint("review_id", "similar_review_id", "method", name="uq_sim_pair"),
        CheckConstraint("review_id <> similar_review_id", name="chk_sim_distinct"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    review_id: Mapped[int] = mapped_column(ForeignKey("reviews.id", ondelete="CASCADE"), nullable=False, index=True)
    similar_review_id: Mapped[int] = mapped_column(
        ForeignKey("reviews.id", ondelete="CASCADE"), nullable=False, index=True
    )
    similarity_score: Mapped[float] = mapped_column(Float, nullable=False)
    method: Mapped[str] = mapped_column(String(50), nullable=False, default="tfidf_cosine")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
