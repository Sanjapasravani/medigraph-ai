import os, io, time, uuid, logging, datetime as dt
from collections import defaultdict, deque
from contextlib import asynccontextmanager
import bcrypt, jwt
from fastapi import FastAPI, Depends, HTTPException, UploadFile, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPBearer
from pydantic import BaseModel, EmailStr, Field
from typing import Literal
from .db import *
from . import rag, seed

SECRET = os.getenv("JWT_SECRET", "")
if len(SECRET) < 32:
    raise RuntimeError("Set JWT_SECRET (32+ characters)")
LOGS = deque(maxlen=100)

@asynccontextmanager
async def life(app):
    Base.metadata.create_all(engine)
    with Session() as s:
        for d in s.query(Document).all():
            rag.index(d.id, s.query(Chunk).filter_by(document_id=d.id).all())
    if os.getenv("LLM_API_KEY"):
        try: seed.seed()
        except Exception: logging.exception("seed failed")
    yield

app = FastAPI(title="MediGraph AI", lifespan=life)
app.add_middleware(CORSMiddleware, allow_origins=[o for o in os.getenv("CORS_ORIGINS", "").split(",") if o],
                   allow_methods=["*"], allow_headers=["*"])
hits = defaultdict(deque)

@app.middleware("http")
async def limit(req: Request, call_next):
    if req.url.path.startswith("/api/") and req.method == "POST":
        ip = req.headers.get("x-forwarded-for", req.client.host).split(",")[-1].strip()
        q, t = hits[ip], time.time()
        while q and t - q[0] > 60: q.popleft()
        if len(q) >= 20:
            return JSONResponse({"detail": "Too many requests. Wait a minute."}, 429)
        q.append(t)
    return await call_next(req)

@app.exception_handler(Exception)
async def oops(req, exc):
    logging.exception("error"); LOGS.append(f"{now():%F %T} {req.url.path}: {type(exc).__name__}")
    return JSONResponse({"detail": "Server error. Check the service logs."}, 500)

def me(c=Depends(HTTPBearer())):
    try: uid = int(jwt.decode(c.credentials, SECRET, algorithms=["HS256"])["sub"])
    except Exception: raise HTTPException(401, "Please log in again")
    with Session() as s:
        u = s.get(User, uid)
    if not u: raise HTTPException(401, "Please log in again")
    return u

def admin(u=Depends(me)):
    if u.role != "Administrator": raise HTTPException(403, "Administrators only")
    return u

def token(u):
    return {"token": jwt.encode({"sub": str(u.id), "exp": now() + dt.timedelta(hours=12)}, SECRET, "HS256")}

class Login(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=72)
class Register(Login):
    name: str = Field(min_length=1, max_length=80)
    role: Literal["Researcher", "Healthcare Professional", "Student"] = "Student"
class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    conversation_id: str | None = Field(None, max_length=36)

@app.post("/api/auth/register")
def register(b: Register):
    email = b.email.lower()
    with Session() as s:
        if s.query(User).filter_by(email=email).first(): raise HTTPException(409, "Email already registered")
        # NOTE: no email verification; register the ADMIN_EMAIL account yourself right after deploying
        role = "Administrator" if email == os.getenv("ADMIN_EMAIL", "").lower() else b.role
        u = User(name=b.name, email=email, role=role, password_hash=bcrypt.hashpw(b.password.encode(), bcrypt.gensalt()).decode())
        s.add(u); s.commit()
    return token(u)

@app.post("/api/auth/login")
def login(b: Login):
    with Session() as s:
        u = s.query(User).filter_by(email=b.email.lower()).first()
    if not u or not bcrypt.checkpw(b.password.encode(), u.password_hash.encode()):
        raise HTTPException(401, "Wrong email or password")
    return token(u)

@app.get("/api/auth/me")
def whoami(u=Depends(me)): return row(u, "password_hash")

def visible(s, u):
    return s.query(Document).filter((Document.uploaded_by == u.id) | (Document.uploaded_by == None))

def doc_ids(u):
    with Session() as s: return [d.id for d in visible(s, u)]

@app.post("/api/chat/ask")
def ask(b: Ask, u=Depends(me)):
    cid = b.conversation_id or str(uuid.uuid4())
    with Session() as s:
        prev = s.query(Query).filter_by(user_id=u.id, conversation_id=cid).order_by(Query.id.desc()).first()
    r = rag.answer(b.question, doc_ids(u), prev.question if prev else "")
    with Session() as s:
        q = Query(user_id=u.id, conversation_id=cid, question=b.question, answer=r["answer"], status=r["status"], unsupported=r["unsupported"])
        s.add(q); s.flush()
        s.add_all(Evidence(query_id=q.id, **e) for e in r["evidence"]); s.commit()
        return {**row(q), "evidence": r["evidence"]}

@app.get("/api/chat/history")
def history(search: str = "", u=Depends(me)):
    with Session() as s:
        return [row(q) for q in s.query(Query).filter(Query.user_id == u.id, Query.question.ilike(f"%{search}%")).order_by(Query.id.desc()).limit(100)]

def own_query(s, qid, u):
    q = s.get(Query, qid)
    if not q or q.user_id != u.id: raise HTTPException(404, "Not found")
    return q

@app.get("/api/chat/{qid}")
def one(qid: int, u=Depends(me)):
    with Session() as s: return row(own_query(s, qid, u))

@app.get("/api/evidence/{query_id}")
def evidence(query_id: int, u=Depends(me)):
    with Session() as s:
        own_query(s, query_id, u)
        return [row(e) for e in s.query(Evidence).filter_by(query_id=query_id).order_by(Evidence.id)]

@app.post("/api/documents/upload")
def upload(file: UploadFile, bg: BackgroundTasks, u=Depends(me)):
    ext = (file.filename or "").rsplit(".", 1)[-1].lower()
    data = file.file.read(5_000_001)
    if ext not in ("pdf", "txt", "docx"): raise HTTPException(400, "Only PDF, TXT or DOCX")
    if len(data) > 5_000_000: raise HTTPException(413, "Maximum size is 5 MB")
    try:
        if ext == "pdf":
            from pypdf import PdfReader
            text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages[:100])
        elif ext == "docx":
            from docx import Document as Docx
            text = "\n".join(p.text for p in Docx(io.BytesIO(data)).paragraphs)
        else: text = data.decode("utf-8")
    except Exception: raise HTTPException(400, "Could not read this file")
    text = text.replace("\x00", "").strip()[:100_000]
    if not text: raise HTTPException(400, "No text found (scanned PDFs are not supported)")
    with Session() as s:
        d = Document(filename=file.filename[:200], file_type=ext, processing_status="processing", uploaded_by=u.id, text=text)
        s.add(d); s.commit()
    bg.add_task(rag.ingest, d.id)
    return row(d, "text")

@app.get("/api/documents")
def documents(search: str = "", u=Depends(me)):
    with Session() as s:
        return [row(d, "text") for d in visible(s, u).filter(Document.filename.ilike(f"%{search}%")).order_by(Document.id.desc())]

def own_doc(s, did, u, write=False):
    d = s.get(Document, did)
    ok = d and (d.uploaded_by == u.id or (d.uploaded_by is None and not write) or u.role == "Administrator")
    if not ok: raise HTTPException(404, "Not found")
    return d

@app.get("/api/documents/{did}")
def document(did: int, u=Depends(me)):
    with Session() as s:
        d = own_doc(s, did, u); return {**row(d), "text": d.text[:3000]}

@app.delete("/api/documents/{did}")
def delete(did: int, u=Depends(me)):
    with Session() as s:
        d = own_doc(s, did, u, write=True)
        if d.processing_status == "processing": raise HTTPException(409, "Still processing")
        try: rag.cypher("MATCH ()-[r:REL {doc_id:$d}]->() DELETE r", d=did); rag.cypher("MATCH (n:Entity) WHERE NOT (n)--() DELETE n")
        except RuntimeError: pass
        rag.vectors.delete(where={"doc_id": did})
        s.query(Chunk).filter_by(document_id=did).delete()
        s.query(Evidence).filter_by(document_id=did).update({"passage": "[source document deleted]"})
        s.delete(d); s.commit()
    return {"deleted": did}

def edges(u, where="true", **p):
    try: return rag.graph_edges(doc_ids(u), where, **p)
    except Exception: raise HTTPException(503, "Knowledge graph unavailable. Check the Neo4j settings.")

@app.get("/api/graph/explore")
def explore(u=Depends(me)): return edges(u)
@app.get("/api/graph/search")
def search(q: str, u=Depends(me)): return edges(u, "(a.key CONTAINS $q OR b.key CONTAINS $q)", q=q.lower())
@app.get("/api/graph/entity/{key}")
def entity(key: str, u=Depends(me)): return edges(u, "(a.key=$k OR b.key=$k)", k=key.lower())

@app.get("/api/dashboard/stats")
def stats(u=Depends(me)):
    ids = doc_ids(u)
    try:
        e = rag.graph_edges(ids); rel = len(e); nodes = len({x for r in e for x in (r["source"], r["target"])})
    except Exception: rel = nodes = None
    with Session() as s:
        qs = s.query(Query).filter_by(user_id=u.id).all()
        by = defaultdict(int)
        for q in qs: by[q.status] += 1
        return {"documents": len(ids), "nodes": nodes, "relationships": rel, "queries": len(qs), "by_status": by,
                "recent": [row(q) for q in qs[-5:][::-1]]}

@app.get("/api/health")
def health():
    try: rag.cypher("RETURN 1"); g = "up"
    except Exception: g = "down"
    return {"api": "up", "neo4j": g, "llm": "configured" if os.getenv("LLM_API_KEY") else "missing key", "vector_chunks": rag.vectors.count()}

@app.get("/api/admin")
def panel(u=Depends(admin)):
    with Session() as s:
        return {"users": [row(x, "password_hash") for x in s.query(User)], "documents": [row(d, "text", "entities") for d in s.query(Document)],
                "queries": s.query(Query).count(), "errors": list(LOGS)}

@app.delete("/api/admin/users/{uid}")
def remove_user(uid: int, u=Depends(admin)):
    if uid == u.id: raise HTTPException(400, "You cannot delete yourself")
    with Session() as s:
        s.query(User).filter_by(id=uid).delete(); s.commit()
    return {"deleted": uid}

@app.get("/")
def home(): return FileResponse(os.path.join(os.path.dirname(__file__), "static/index.html"))
