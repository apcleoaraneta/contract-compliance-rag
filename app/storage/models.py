from sqlalchemy import Column, String, DateTime, Boolean, ForeignKey
from sqlalchemy.orm import relationship
from datetime import datetime
import uuid

from app.storage.database import Base


def generate_uuid():
    return str(uuid.uuid4())


class DBDocument(Base):
    __tablename__ = "documents"
    id = Column(String, primary_key=True, default=generate_uuid)
    filename = Column(String, nullable=False)
    status = Column(String, default="UPLOADED")
    created_at = Column(DateTime, default=datetime.utcnow)


class DBReview(Base):
    __tablename__ = "reviews"
    id = Column(String, primary_key=True, default=generate_uuid)
    document_id = Column(String, ForeignKey("documents.id"))
    overall_risk = Column(String)
    status = Column(String, default="COMPLETED")
    llm_model = Column(String, default="gemini-3.5-flash")
    embedding_model = Column(String, default="gemini-embedding-001")
    created_at = Column(DateTime, default=datetime.utcnow)

    findings = relationship("DBReviewFinding", back_populates="review")


class DBReviewFinding(Base):
    __tablename__ = "review_findings"
    id = Column(String, primary_key=True, default=generate_uuid)
    document_id = Column(String, ForeignKey("documents.id"), nullable=True)
    review_id = Column(String, ForeignKey("reviews.id"), nullable=True)
    category = Column(String)
    severity = Column(String)
    issue = Column(String)
    contract_value = Column(String)
    contract_excerpt = Column(String, default="")
    policy_requirement = Column(String)
    page = Column(String)
    chunk_id = Column(String)
    requires_review = Column(Boolean)

    review = relationship("DBReview", back_populates="findings")
