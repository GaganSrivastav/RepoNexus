# RepoNexus Testing Guide

## 1. Automated Test Suite (`pytest`)

Run the full automated test suite from the project root:

```powershell
.\venv\Scripts\pytest.exe -v
```

### What Is Tested

- `tests/test_code_intelligence.py`:
  - GitHub URL validation and rejection of invalid/malformed/non-GitHub URLs
  - Filtering of generated directories (`node_modules`, `.git`, `venv`, `dist`) and binary files
  - Tree-sitter AST parsing across Python, C, C++, Java, and JavaScript
  - Cross-file internal dependency edge resolution and entry-point identification
- `tests/test_rag_and_db.py`:
  - PostgreSQL schema initialization, repository persistence, and chat history CRUD
  - pgvector extension verification and 384-dimensional embedding enforcement
  - `CodeChunker` AST-annotated chunk generation and pgvector cosine similarity retrieval
  - Mocked LangChain Gemini RAG synthesis, retrieval-only fallback, and LLM timeout handling
- `tests/test_api.py`:
  - Flask app startup, `GET /` (JSON & HTML content negotiation), `GET /health`, and CORS headers
  - `POST /api/analyze` validation, 404 private/missing repo, 429 rate limit, and full analysis payload
  - `POST /api/chat`, `GET /api/history`, `DELETE /api/history`, and `GET /api/config/status`
  - `GET /api/config/settings` and `POST /api/config/settings` secret masking, local-only enforcement, blank-secret preservation, and production lockdown

*(Automated tests use deterministic offline embeddings and mocked GitHub/Gemini calls so they never consume paid API quotas.)*

## 2. Live End-to-End Integration Check

1. Ensure local PostgreSQL is running with `pgvector` enabled and `.env` configured.
2. Start the backend:
   ```powershell
   .\venv\Scripts\python.exe backend\app.py
   ```
3. Open `http://127.0.0.1:5000` (or `http://127.0.0.1:5500/frontend/index.html`) in a browser.
4. Submit `https://github.com/GaganSrivastav/AI-Resume-Analyzer` and verify:
   - Real repository metadata, file counts, Python language breakdown, directory tree, and Tree-sitter symbols render.
   - Vector chunks are stored in `reponexus_code_chunks` (`384` dimensions).
   - Asking a question in **Code Intelligence Chat** returns a Gemini RAG answer with clickable cited source references and persists to PostgreSQL **Chat History**.

## 3. Frontend Static Checks

```powershell
node --check frontend/script.js
```
