# RepoNexus — Vercel Hobby (`₹0`) Deployment & Neon PostgreSQL Guide

This branch (`vercel-deploy`) prepares RepoNexus for **Vercel Hobby** (`₹0/month`) with **Neon Free** (`₹0/month`) PostgreSQL + `pgvector`, while preserving Flask, Tree-sitter, `all-MiniLM-L6-v2` (384 dimensions), and Gemini RAG.

---

## 1. Vercel Files Added on `vercel-deploy`

- `api/index.py`: WSGI entrypoint exporting `backend.app.app`.
- `vercel.json`:
  - Explicitly sets `"framework": "flask"` so `@vercel/python` routes all paths cleanly to `api/index.py` with their original `request.path` (without a catch-all `rewrites` rule overwriting paths to `/api/index.py`).
  - Sets `maxDuration: 300` (Vercel Hobby Fluid Compute max).
  - Excludes non-runtime directories and local-only manifests (`tests/**`, `docs/**`, `deploy/**`, `data/**`, `venv/**`, `*.md`, `*.zip`, `render.yaml`, `requirements-local.txt`, `requirements-vercel.txt`) from the runtime bundle.
- `requirements.txt` & `requirements-vercel.txt`: Slim Vercel manifest (`onnxruntime`, `tokenizers`, `numpy`, `huggingface-hub` instead of CUDA `torch` + `sentence-transformers`), keeping total zipped Linux wheels at `~54 MB` (`~160–185 MB` uncompressed, safely under Vercel's `500 MB` limit).
- `requirements-local.txt`: Preserves the full local stack (`torch`, `sentence-transformers`, `gunicorn`, `pytest`).
- `backend/services/rag_service.py`: Adds `OnnxMiniLMEmbeddingProvider` (`sentence-transformers/all-MiniLM-L6-v2` `onnx/model.onnx` + `tokenizer.json`, mean pooling + L2 normalization), producing `384`-dimensional vectors matching local PyTorch `all-MiniLM-L6-v2`. Used automatically when `VERCEL=1` or `sentence_transformers` is absent (or when `REPONEXUS_EMBEDDING_BACKEND=onnx`).
- `backend/config.py`: Detects `VERCEL` environment, sets `is_production = True` (locking `.env` writes with `403`), and routes `HF_HOME`, `SENTENCE_TRANSFORMERS_HOME`, `TORCH_HOME`, and `REPONEXUS_DATA_DIR` to `/tmp/reponexus_cache`.
- `backend/services/database_service.py` & `rag_service.py`: Configured `connect_timeout=10`, `prepare_threshold=None` (compatible with Neon `-pooler` PgBouncer connections), and lazy serverless schema initialization so cold imports do not fail at build time.

---

## 2. Free PostgreSQL + `pgvector` Setup (Neon Free Tier)

Vercel Hobby does not include a built-in PostgreSQL database. **Neon Free** provides:
- `1 GB` database storage per project
- `100 CU-hours/month` compute (scales to zero when idle without permanent project pausing)
- Native `pgvector` support

### Steps (Do Not Execute Until Approved)
1. Create a free Neon project at [neon.tech](https://neon.tech/).
2. Copy the **Pooled connection string** (`postgresql://...pooler...?sslmode=require`) as `DATABASE_URL` for Vercel.
3. Copy the **Direct connection string** (`postgresql://...?sslmode=require`, without `-pooler`) for running one-time migrations.
4. Enable `pgvector` in Neon SQL Editor:
   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;
   ```

---

## 3. Backup & Database Migration Instructions (Safe, Non-Destructive)

Your existing local PostgreSQL database remains untouched. Verified local backups are stored at:
- `E:\RepoNexusCache\backups\reponexus_local_backup.sql`
- `E:\RepoNexusCache\backups\reponexus_portable_migration.sql` (portable across PostgreSQL 16/17/18/19)

### Create a Fresh Local Backup Anytime
```powershell
& "E:\desc\PostgreSQL\16\bin\pg_dump.exe" --dbname "$env:DATABASE_URL" --clean --if-exists --no-owner --no-privileges -f E:\RepoNexusCache\backups\reponexus_manual_backup.sql
```

### Migrate Existing Data to Neon (Optional — Run Only When Ready)
Use the **Direct** (non-pooler) Neon connection string:
```powershell
& "E:\desc\PostgreSQL\16\bin\psql.exe" "<NEON_DIRECT_DATABASE_URL>" -c "CREATE EXTENSION IF NOT EXISTS vector;"
& "E:\desc\PostgreSQL\16\bin\psql.exe" "<NEON_DIRECT_DATABASE_URL>" -f E:\RepoNexusCache\backups\reponexus_portable_migration.sql
```

### Verify Migrated Data
```powershell
& "E:\desc\PostgreSQL\16\bin\psql.exe" "<NEON_DIRECT_DATABASE_URL>" -c "SELECT repo_slug, indexed_chunks_count, vector_status FROM repositories; SELECT repo_slug, COUNT(*) FROM reponexus_code_chunks GROUP BY repo_slug;"
```

---

## 4. Vercel Environment Variables

Configure these in **Vercel Project → Settings → Environment Variables**:

| Variable | Value |
|---|---|
| `DATABASE_URL` | Neon pooled PostgreSQL URI (`sslmode=require`) |
| `OPENAI_API_KEY` | Your Gemini API key |
| `OPENAI_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai/` |
| `OPENAI_MODEL` | `gemini-3.5-flash` |
| `GITHUB_TOKEN` | Optional GitHub PAT |
| `FLASK_ENV` | `production` |
| `FLASK_DEBUG` | `0` |

---

## 5. Runtime Behavior Notes

- **Bundle Size**: Replacing `torch` (`~4.8 GB` Linux CUDA wheels) + `sentence-transformers` with `onnxruntime` + `tokenizers` + `numpy` + `huggingface-hub` keeps the Vercel function bundle well below Vercel Hobby's `500 MB` limit without needing `VERCEL_SUPPORT_LARGE_FUNCTIONS`.
- **Cold-Start Model Download**: On each cold serverless container, `onnx/model.onnx` (`~90.4 MB`) and `tokenizer.json` download lazily from HuggingFace (public, no HF token required) into `/tmp/reponexus_cache/huggingface` on the first `/api/analyze` or `/api/chat` call.
- **Local Development**: Keep using your existing local `venv` (with `requirements-local.txt`). To test the Vercel ONNX path locally, set `REPONEXUS_EMBEDDING_BACKEND=onnx`.
