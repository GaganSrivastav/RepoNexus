# RepoNexus — AI-Powered GitHub Code Intelligence Platform

RepoNexus allows developers to submit any public GitHub repository URL and understand its architecture, symbols, dependencies, and implementation details through **Tree-sitter AST parsing**, **Sentence-Transformers local embeddings**, **PostgreSQL + pgvector semantic search**, and **Google Gemini RAG** via LangChain.

## Key Features

- **GitHub Repository Ingestion (`POST /api/analyze`)**: Validates GitHub URLs, fetches repository metadata and recursive file trees, filters binary/generated directories (`node_modules`, `.git`, `venv`, `build`, `dist`, lockfiles), and enforces configurable size and file limits.
- **Multi-Language Tree-sitter AST Analysis**: Extracts classes, structs, interfaces, functions, methods, imports/includes, cross-file internal dependencies, and entry points across **Python**, **C**, **C++**, **Java**, and **JavaScript**.
- **PostgreSQL + pgvector Semantic Indexing**: Splits indexed source files into AST-annotated overlapping chunks, generates 384-dimensional local embeddings (`all-MiniLM-L6-v2`), and stores them in PostgreSQL (`reponexus_code_chunks`) with an HNSW cosine index.
- **Context-Aware RAG Chat (`POST /api/chat`)**: Retrieves top-matching code chunks via pgvector cosine distance and generates cited answers via **Google Gemini** (`OpenAI-compatible` LangChain `ChatOpenAI`), with an automatic retrieval-only fallback if no LLM key is configured.
- **Persistent Chat History & Code Explorer**: Saves multi-turn sessions in PostgreSQL (`chat_sessions`, `chat_messages`), lets users click cited source chips to jump straight to files in Code Explorer, and keeps a clearly labelled **Demo Mode** separate from **Live Mode**.
- **Secure Settings Management**: Saves `.env` settings locally via `POST /api/config/settings` without exposing secrets in responses, and locks browser-side writes in production where Render environment variables are used.

## Architecture

```text
Browser (Midnight Emerald HTML/CSS/JS)
  │
  ▼  Fetch API (/api/analyze, /api/chat, /api/history, /api/config/*)
Flask + Gunicorn Backend (backend/app.py)
  ├── GitHubService       ──▶ GitHub REST API (Metadata, Tree, Raw Files)
  ├── CodeParser          ──▶ Tree-sitter AST (Python, C, C++, Java, JS)
  ├── DependencyAnalyzer  ──▶ Cross-file Imports, Entry Points & Summary
  ├── RAGService          ──▶ Sentence-Transformers (384-d) + LangChain + Gemini
  └── DatabaseService     ──▶ PostgreSQL 19 + pgvector (Metadata, Vectors, History)
```

## Technology Stack

| Layer | Technology |
|---|---|
| Frontend | HTML5, CSS3 (Midnight Emerald), Vanilla JavaScript, Fetch API |
| Backend | Python 3.14, Flask, Flask-CORS, Gunicorn (production) |
| Code Analysis | Tree-sitter (`python`, `c`, `cpp`, `java`, `javascript`) |
| Embeddings | Sentence-Transformers (`all-MiniLM-L6-v2`, 384 dimensions) |
| Vector & App DB | PostgreSQL + `pgvector` (`psycopg` 3) |
| RAG & LLM | LangChain (`langchain-core`, `langchain-openai`) + Google Gemini |
| Testing | `pytest` |

## Folder Structure

```text
RepoNexus/
├── backend/
│   ├── app.py                     # Flask entry point & frontend static serving
│   ├── config.py                  # Environment & runtime configuration
│   ├── routes/
│   │   ├── repository_routes.py   # /api/analyze, /api/repositories
│   │   └── chat_routes.py         # /api/chat, /api/history, /api/config/*
│   ├── services/
│   │   ├── github_service.py      # GitHub REST API client
│   │   ├── ingestion_service.py   # Filtering, tree building & orchestration
│   │   ├── code_parser.py         # Tree-sitter AST extractor (5 languages)
│   │   ├── dependency_analyzer.py # Cross-file dependency & entry-point analyzer
│   │   ├── database_service.py    # PostgreSQL repository & chat persistence
│   │   └── rag_service.py         # Chunking, pgvector storage & Gemini RAG
│   └── utils/
│       └── validators.py          # GitHub URL validator
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── tests/
│   ├── conftest.py
│   ├── test_api.py
│   ├── test_code_intelligence.py
│   └── test_rag_and_db.py
├── .env.example
├── .gitignore
├── DEPLOYMENT.md
├── TESTING.md
├── render.yaml
├── requirements.txt
└── README.md
```

## Local Setup & Installation

### 1. System Requirements
- Python 3.11+ (tested on Python 3.14.2)
- PostgreSQL 13+ (tested on PostgreSQL 19.0) with `pgvector` extension installed

### 2. PostgreSQL & pgvector Setup
```sql
CREATE DATABASE reponexus;
\c reponexus
CREATE EXTENSION IF NOT EXISTS vector;
```

### 3. Virtual Environment & Dependencies
```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 4. Environment Configuration
Copy `.env.example` to `.env` and fill in your local PostgreSQL password and Gemini API key:
```powershell
Copy-Item .env.example .env
```

### 5. Run Locally
Start the Flask backend (`http://127.0.0.1:5000`):
```powershell
.\venv\Scripts\python.exe backend\app.py
```
Then open `http://127.0.0.1:5000` directly in your browser (or use VS Code Live Server at `http://127.0.0.1:5500/frontend/index.html`).

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Health check (`{"status": "healthy"}`) |
| `POST` | `/api/analyze` | Ingest GitHub repo, run Tree-sitter AST, store pgvector chunks |
| `GET` | `/api/repositories` | List analyzed repositories stored in PostgreSQL |
| `POST` | `/api/chat` | Run pgvector semantic retrieval + Gemini RAG answer |
| `GET` | `/api/history` | Retrieve persisted PostgreSQL chat history |
| `DELETE` | `/api/history` | Clear persisted PostgreSQL chat sessions/messages |
| `GET` | `/api/config/status` | Check PostgreSQL, pgvector, embeddings, and LLM status |
| `GET` / `POST` | `/api/config/settings` | Read/save `.env` settings locally (writes disabled in production) |

## Render Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) and [render.yaml](render.yaml) for one-click Blueprint deployment with a managed Render PostgreSQL database and Gunicorn.

## Testing

See [TESTING.md](TESTING.md). Quick run:
```powershell
.\venv\Scripts\pytest.exe -v
```

## Screenshots (Placeholders)

- `[Dashboard — Midnight Emerald Overview & GitHub URL Submission]`
- `[Repository Analysis — Language Breakdown, Symbols & Dependencies]`
- `[Code Explorer & RAG Chat with Cited Source References]`

## Known Limitations & Future Improvements

- **Private Repositories**: Require a configured `GITHUB_TOKEN` with `repo` scope.
- **File Limits**: Large repositories are bounded (`REPONEXUS_MAX_FILES`, `REPONEXUS_MAX_FILE_BYTES`) to stay responsive on consumer hardware and free-tier cloud RAM.
- **Future Improvements**: Asynchronous background ingestion queue for massive monorepos, TypeScript/Go/Rust Tree-sitter grammars, and interactive dependency graph visualization.
