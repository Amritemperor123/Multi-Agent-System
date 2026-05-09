from sqlalchemy import Column, Integer, String, JSON, DateTime, ForeignKey, Boolean, Float
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
import datetime

Base = declarative_base()

class Job(Base):
    __tablename__ = 'jobs'
    id = Column(String, primary_key=True)
    query = Column(String)
    status = Column(String)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    completed_at = Column(DateTime)
    trace = relationship("Trace", back_populates="job")

class Trace(Base):
    __tablename__ = 'traces'
    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String, ForeignKey('jobs.id'))
    agent_id = Column(String)
    event_type = Column(String)
    content = Column(JSON)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    job = relationship("Job", back_populates="trace")

class ToolCall(Base):
    __tablename__ = 'tool_calls'
    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String, ForeignKey('jobs.id'))
    tool_name = Column(String)
    input = Column(JSON)
    output = Column(JSON)
    latency_ms = Column(Float)
    accepted = Column(Boolean)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

class Evaluation(Base):
    __tablename__ = 'evaluations'
    id = Column(Integer, primary_key=True, autoincrement=True)
    test_case_id = Column(String)
    job_id = Column(String, ForeignKey('jobs.id'))
    category = Column(String)
    scores = Column(JSON) # {dimension: {score: float, justification: str}}
    raw_output = Column(String) # For diff-ability
    full_context = Column(JSON) # For reproducibility
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

class PromptVersion(Base):
    __tablename__ = 'prompt_versions'
    id = Column(Integer, primary_key=True, autoincrement=True)
    agent_id = Column(String)
    prompt_text = Column(String)
    version = Column(Integer)
    is_active = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

class PromptReview(Base):
    __tablename__ = 'prompt_reviews'
    id = Column(Integer, primary_key=True, autoincrement=True)
    prompt_version_id = Column(Integer, ForeignKey('prompt_versions.id'))
    approved = Column(Boolean)
    reviewer_notes = Column(String)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

class PolicyViolation(Base):
    __tablename__ = 'policy_violations'
    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String, ForeignKey('jobs.id'))
    agent_id = Column(String)
    violation_type = Column(String)
    details = Column(String)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
