import os, datetime as dt
from sqlalchemy import create_engine, Column, Integer, String, Text, Float, DateTime, ForeignKey, JSON
from sqlalchemy.orm import declarative_base, sessionmaker

url = os.getenv("DATABASE_URL", "sqlite:///./local.db").replace("postgres://", "postgresql://", 1)
engine = create_engine(url, pool_pre_ping=True)
Session = sessionmaker(engine, expire_on_commit=False)
Base = declarative_base()
now = lambda: dt.datetime.now(dt.timezone.utc)
pk = lambda: Column(Integer, primary_key=True)
ts = lambda: Column(DateTime(timezone=True), default=now)

class User(Base):
    __tablename__ = "users"
    id = pk(); name = Column(String(80)); email = Column(String(200), unique=True)
    password_hash = Column(String(100)); role = Column(String(40)); created_at = ts()

class Document(Base):
    __tablename__ = "documents"
    id = pk(); filename = Column(String(200)); file_type = Column(String(10))
    processing_status = Column(String(60)); uploaded_by = Column(Integer, nullable=True)  # null = shared sample
    text = Column(Text); source_url = Column(String(300)); entities = Column(JSON, default=list); created_at = ts()

class Chunk(Base):  # durable copy; Chroma is rebuilt from this after restarts
    __tablename__ = "chunks"
    id = pk(); document_id = Column(Integer, ForeignKey("documents.id")); text = Column(Text); embedding = Column(JSON)

class Query(Base):
    __tablename__ = "queries"
    id = pk(); user_id = Column(Integer); conversation_id = Column(String(36)); question = Column(Text)
    answer = Column(Text); status = Column(String(60)); unsupported = Column(JSON); created_at = ts()

class Evidence(Base):
    __tablename__ = "evidence"
    id = pk(); query_id = Column(Integer, index=True); document_id = Column(Integer); passage = Column(Text)
    relevance_score = Column(Float, nullable=True); citation = Column(String(400)); kind = Column(String(10))
    label = Column(String(8)); stance = Column(String(20))

def row(o, *skip):
    return {c.name: getattr(o, c.name) for c in o.__table__.columns if c.name not in skip}
