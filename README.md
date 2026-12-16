# MediGraph AI
GraphRAG medical information and research-support platform. **Not a diagnostic tool.**

## Structure
`backend/app`: main.py (API), rag.py (GraphRAG + checks), db.py, seed.py, static/index.html (UI).

## Run locally (Python 3.11)
    cd backend
    python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    cp .env.example .env      # fill in values
    uvicorn app.main:app --reload --env-file .env
Open http://localhost:8000 (API docs: /docs). Tests: `python -m pytest`

## Databases
- PostgreSQL: set DATABASE_URL (SQLite works locally). Tables are created automatically.
- Neo4j: create a free AuraDB instance and copy URI, username, password.
- ChromaDB: in memory, rebuilt at startup from chunks stored in PostgreSQL.

## Deploy on Render
1. Get a Gemini API key (Google AI Studio) and Neo4j AuraDB credentials.
2. Unzip and push the contents to a GitHub repository (render.yaml at the root).
3. Render dashboard: New > Blueprint > select the repository.
4. Enter LLM_API_KEY, NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, ADMIN_EMAIL. Apply.
5. When live, open /api/health: neo4j should be "up", llm "configured", vector_chunks above 0.
6. Immediately register with ADMIN_EMAIL to claim the admin account.

Free tier: the service sleeps after 15 minutes idle, and free Postgres expires after 30 days.
No free Postgres slot? Delete the old one or edit render.yaml.

## Limitations
- UI is plain HTML/JS, not React/Vite/Tailwind/Shadcn.
- No streaming, password reset or email verification.
- Claim checking uses an LLM and can be wrong. Sample data is paraphrased: verify with the linked WHO pages.
- Graph entity matching is by name (no synonyms). Rate limit and error log are per process.
