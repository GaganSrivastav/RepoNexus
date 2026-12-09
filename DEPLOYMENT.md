# RepoNexus Deployment Guide (Render)

RepoNexus is configured to deploy as a **single Render Web Service** (serving both the Flask API and static `frontend/` assets via Gunicorn) backed by a **Render Managed PostgreSQL** database with `pgvector`.

## 1. Architecture on Render

- **Web Service (`reponexus`)**:
  - Runtime: Python (`3.12.8` via `render.yaml`)
  - Server: `gunicorn backend.app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 180`
  - Health Check: `GET /health` -> returns `200 {"status": "healthy"}`
  - Frontend: Served directly by Flask at `/` (content-negotiated for browsers), `/index.html`, `/style.css`, and `/script.js` — no separate Live Server needed.
- **Database (`reponexus-db`)**:
  - Render Managed PostgreSQL (`pgvector` is supported natively on Render PostgreSQL 13+ including the Free tier).
  - Connected automatically via the `DATABASE_URL` environment variable.
  - On startup, `RAGService._init_vector_schema()` automatically runs `CREATE EXTENSION IF NOT EXISTS vector;` and creates `reponexus_code_chunks` (`VECTOR(384)`) + HNSW index, while `DatabaseService._init_schema()` creates `repositories`, `chat_sessions`, and `chat_messages`.

## 2. Memory & Render Plan Sizing (Important)

Empirical local measurement of the current stack (`requirements.txt`):
- Flask + `psycopg` + `LangChain` + `Tree-sitter` at boot: **~126.5 MB RAM**
- After lazy-loading PyTorch + `sentence-transformers` (`all-MiniLM-L6-v2`): **~625.4 MB RAM**

Because Render's **Free** and **Starter (\$7/mo)** Web Service plans have a **512 MB RAM** limit, loading PyTorch + `all-MiniLM-L6-v2` inside the web container can hit an out-of-memory (`OOM`) restart on 512 MB instances.

**Workable options:**
1. **Keep PyTorch + `all-MiniLM-L6-v2` unchanged**: Use Render **Standard (2 GB RAM, \$25/mo)** for the Web Service (PostgreSQL can use Free or Basic-256MB).
2. **Least-expensive alternative to fit Render Free (512 MB RAM)**: Replace local PyTorch inference in production with either:
   - External 384-dimensional embeddings via API (e.g., Gemini `gemini-embedding-001` with `output_dimensionality=384` or HuggingFace Inference API for `all-MiniLM-L6-v2`), keeping the exact same PostgreSQL `VECTOR(384)` schema, **or**
   - ONNX-quantized `all-MiniLM-L6-v2` via `onnxruntime` (~150–200 MB RAM) without `torch`.

*(Note: `render.yaml` currently defaults to `plan: free` so you are never billed unexpectedly; switch the Web Service `plan` to `standard` before production traffic if keeping PyTorch, or switch to API/ONNX embeddings to stay on `free`.)*

## 3. Deployment Steps via Render Blueprint

1. **Push your repository to GitHub**, ensuring `.env` is NOT committed (`.gitignore` excludes `.env`).
2. Log in to the [Render Dashboard](https://dashboard.render.com/).
3. Click **New +** -> **Blueprint**.
4. Select your GitHub repository containing `render.yaml`.
5. Render will detect `reponexus` (Web Service) and `reponexus-db` (PostgreSQL).
6. Enter the prompted secret environment variables:
   - `OPENAI_API_KEY`: Your Google Gemini API key (used with `https://generativelanguage.googleapis.com/v1beta/openai/`).
   - `GITHUB_TOKEN`: Optional GitHub Personal Access Token to raise API rate limits.
7. Click **Apply** to deploy.

## 4. Production Environment Variables

| Variable | Purpose |
|---|---|
| `DATABASE_URL` | Render PostgreSQL internal connection string (auto-injected by `render.yaml`) |
| `OPENAI_API_KEY` | Gemini API key (or compatible OpenAI API key) |
| `OPENAI_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai/` |
| `OPENAI_MODEL` | `gemini-3.5-flash` |
| `GITHUB_TOKEN` | Optional GitHub PAT for higher GitHub REST API rate limits |
| `FLASK_ENV` | `production` (disables debug mode and disables browser `.env` writes) |
| `FLASK_DEBUG` | `0` |
| `PORT` | Automatically assigned by Render |

## 5. Security & Free-Tier Notes

- **Settings endpoint protection**: `POST /api/config/settings` is disabled automatically when `RENDER` or `FLASK_ENV=production` is set. Strangers cannot modify server credentials from the deployed frontend.
- **Ephemeral filesystem**: Render containers reset local files on restart; all persistent repository analyses, vector embeddings, and chat history live in Render PostgreSQL.
- **Free database expiration**: Render Free PostgreSQL databases expire 30 days after creation unless upgraded.
