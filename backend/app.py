import io
import os
import csv
import json
import uuid
import duckdb
import pandas as pd
import numpy as np
from typing import List, Optional
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from sklearn.ensemble import IsolationForest

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

try:
    from openai import OpenAI
    openai_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None
except Exception:
    openai_client = None

app = FastAPI(title="Text-to-SQL Anomaly API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATASETS: dict[str, pd.DataFrame] = {}
SCHEMAS: dict[str, List[dict]] = {}

class QueryRequest(BaseModel):
    dataset_id: str
    natural_language: str
    anomaly_method: Optional[str] = None  # "zscore" or "isoforest"
    anomaly_column: Optional[str] = None


def clean_column_name(name: str) -> str:
    cleaned = ''.join(ch if ch.isalnum() or ch == '_' else '_' for ch in name)
    # Ensure doesn't start with digit
    if cleaned and cleaned[0].isdigit():
        cleaned = f"col_{cleaned}"
    return cleaned


def detect_string_columns(df: pd.DataFrame) -> List[str]:
    string_cols = [c for c in df.columns if df[c].dtype == 'object' or pd.api.types.is_string_dtype(df[c])]
    return string_cols


def is_numeric_only(df: pd.DataFrame) -> bool:
    non_numeric = [c for c in df.columns if not (pd.api.types.is_numeric_dtype(df[c]))]
    return len(non_numeric) == 0


def dataframe_to_duckdb(df: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=':memory:')
    con.register('data', df)
    return con


def prompt_for_sql(nl: str, schema_fields: List[dict]) -> str:
    if openai_client is None:
        # Fallback naive promptless behavior - unsafe; require API key
        raise HTTPException(status_code=500, detail="LLM not configured. Set OPENAI_API_KEY.")
    schema_desc = "\n".join([f"- {c['name']} ({c['dtype']})" for c in schema_fields])
    system = (
        "You convert natural language to ANSI SQL for a single table named data. "
        "Only use columns that exist. Prefer simple SELECT ... WHERE ... GROUP BY patterns. "
        "If the request mentions anomalies, use the 'anomaly_score' column only if present; otherwise select needed columns, not computing anomalies. "
        "Return ONLY the SQL query without markdown."
    )
    user = (
        f"Table: data\nColumns:\n{schema_desc}\n\n"
        f"User request: {nl}\n"
        "Output: SQL only"
    )
    resp = openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.2,
    )
    sql = resp.choices[0].message.content.strip()
    # Basic safety filter: enforce single statement and select-only
    if ';' in sql:
        sql = sql.split(';')[0]
    lowered = sql.strip().lower()
    if not lowered.startswith('select'):
        raise HTTPException(status_code=400, detail="Generated SQL is not a SELECT query")
    return sql


@app.post("/upload")
async def upload_csv(file: UploadFile = File(...)):
    if file.content_type not in ("text/csv", "application/vnd.ms-excel", "application/csv"):
        raise HTTPException(status_code=400, detail="Please upload a CSV file")
    content = await file.read()
    if not content or len(content.strip()) == 0:
        raise HTTPException(status_code=400, detail="Empty CSV upload is not allowed")
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {e}")
    if df.empty or df.shape[1] == 0:
        raise HTTPException(status_code=400, detail="CSV has no data or no columns")

    # Clean columns
    new_columns = []
    for c in df.columns:
        new_columns.append(clean_column_name(str(c)))
    df.columns = new_columns

    # Validation
    if is_numeric_only(df):
        raise HTTPException(status_code=400, detail="This feature only works on datasets with string-based fields.")

    string_cols = detect_string_columns(df)
    schema = [{"name": c, "dtype": str(df[c].dtype)} for c in df.columns]

    dataset_id = str(uuid.uuid4())
    DATASETS[dataset_id] = df
    SCHEMAS[dataset_id] = schema

    return {"dataset_id": dataset_id, "schema": schema, "string_columns": string_cols}


@app.post("/query")
async def query(req: QueryRequest):
    if req.dataset_id not in DATASETS:
        raise HTTPException(status_code=404, detail="Dataset not found")
    df = DATASETS[req.dataset_id]
    schema = SCHEMAS[req.dataset_id]

    sql = prompt_for_sql(req.natural_language, schema)

    con = dataframe_to_duckdb(df)
    try:
        result_df = con.execute(sql).df()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid or unsupported SQL: {e}")

    # Optional anomaly layer
    highlighted = []
    if req.anomaly_method:
        if req.anomaly_method not in ("zscore", "isoforest"):
            raise HTTPException(status_code=400, detail="anomaly_method must be 'zscore' or 'isoforest'")
        if not req.anomaly_column or req.anomaly_column not in result_df.columns:
            raise HTTPException(status_code=400, detail="Provide a valid anomaly_column present in query results")

        col = result_df[req.anomaly_column]
        if not pd.api.types.is_numeric_dtype(col):
            raise HTTPException(status_code=400, detail="Anomaly column must be numeric")

        if req.anomaly_method == "zscore":
            mean = col.mean()
            std = col.std(ddof=0) if col.std(ddof=0) != 0 else 1e-9
            z = (col - mean) / std
            result_df["anomaly_score"] = z.abs()
            highlighted = result_df.index[result_df["anomaly_score"] > 3.0].tolist()
        else:
            model = IsolationForest(n_estimators=200, contamination="auto", random_state=42)
            scores = -model.fit_predict(col.to_frame())
            # Convert to anomaly probability-like score (0 normal, 1 anomaly rough)
            result_df["anomaly_score"] = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
            # Mark top 5% as highlighted
            threshold = np.quantile(result_df["anomaly_score"], 0.95)
            highlighted = result_df.index[result_df["anomaly_score"] >= threshold].tolist()

    # Serialize
    records = json.loads(result_df.to_json(orient="records"))
    return {"sql": sql, "rows": records, "highlighted_row_indices": highlighted}


@app.get("/download/{dataset_id}")
async def download(dataset_id: str, sql: Optional[str] = None):
    if dataset_id not in DATASETS:
        raise HTTPException(status_code=404, detail="Dataset not found")
    df = DATASETS[dataset_id]

    con = dataframe_to_duckdb(df)
    out_df = df
    if sql:
        lowered = sql.strip().lower()
        if not lowered.startswith('select'):
            raise HTTPException(status_code=400, detail="Only SELECT queries are supported for download")
        try:
            out_df = con.execute(sql).df()
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid SQL for download: {e}")

    csv_bytes = out_df.to_csv(index=False).encode('utf-8')
    return StreamingResponse(io.BytesIO(csv_bytes), media_type='text/csv', headers={
        'Content-Disposition': f'attachment; filename="results_{dataset_id}.csv"'
    })


@app.get("/")
async def root():
    return {"status": "ok"}
