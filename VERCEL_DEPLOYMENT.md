# RepoNexus — Vercel Hobby (`₹0`) Deployment & Neon PostgreSQL Guide

This branch (`vercel-deploy`) prepares RepoNexus for **Vercel Hobby** (`₹0/month`) with **Neon Free** (`₹0/month`) PostgreSQL + `pgvector`, while preserving Flask, Tree-sitter, `all-MiniLM-L6-v2` (384 dimensions), and Gemini RAG.

---

## 1. Vercel Files Added on `vercel-deploy`

- `api/index.py`: WSGI entrypoint exporting `backend.app.app`.
- `vercel.json`:
  - Rewrites all paths (`/(.*)`) to `/api/index.py`.
  - Sets `maxDuration: 300` (Vercel Hobby Fluid Compute max).
  - Excludes non-runtime directories (`tests/**`, `docs/**`, `deploy/**`, `data/**`, `venv/**`, `*.md`, `render.yaml`) from the bundle.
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
| `VERCEL_SUPPORT_LARGE_FUNCTIONS` | `1` *(required for `torch` + `sentence-transformers` > 500 MB)* |
| `DATABASE_URL` | Neon pooled PostgreSQL URI (`sslmode=require`) |
| `OPENAI_API_KEY` | Your Gemini API key |
| `OPENAI_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai/` |
| `OPENAI_MODEL` | `gemini-3.5-flash` |
| `GITHUB_TOKEN` | Optional GitHub PAT |
| `FLASK_ENV` | `production` |
| `FLASK_DEBUG` | `0` |

---

## 5. Known Vercel Hobby Risks to Watch During Stage 5

- **Bundle Size**: `torch` + `sentence-transformers` + `transformers` + `scipy` + `sklearn` exceed Vercel's standard `500 MB` limit. Deployment relies on `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` (Fluid Compute Large Functions beta). If Vercel rejects the bundle size on build, we can evaluate the HuggingFace Inference API for `all-MiniLM-L6-v2` (same 384-dim vectors) or OCI Always Free (`deploy/oci/`).
- **Cold-Start Model Download**: On each cold serverless container, `all-MiniLM-L6-v2` (`~97 MB`) downloads into `/tmp/reponexus_cache`, adding cold-start latency on the first `/api/analyze` or `/api/chat` call.
