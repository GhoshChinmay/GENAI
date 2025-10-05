# Text-to-SQL Anomaly Detection

Quickstart for local dev:

Backend (FastAPI):

```bash
cd backend
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Set environment variables:

```bash
export OPENAI_API_KEY=sk-...
export OPENAI_MODEL=gpt-4o-mini
```

Frontend (Vite + React + Tailwind):

```bash
cd web
npm i
npm run dev
```

Set API base in `.env` if needed:

```
VITE_API_BASE=http://localhost:8000
```

Features:
- CSV upload, validation for string-based fields
- Cleaned column names
- LLM text-to-SQL
- Query execution via DuckDB over in-memory Pandas
- Optional anomaly highlighting (z-score or IsolationForest)
- Download results as CSV

Edge cases handled:
- Empty uploads, non-CSV content types
- Numeric-only datasets rejected
- Graceful SQL errors
