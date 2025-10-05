import React, { useMemo, useState } from 'react'

const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000'

interface SchemaField { name: string; dtype: string }

interface UploadResponse {
  dataset_id: string
  schema: SchemaField[]
  string_columns: string[]
}

interface QueryResponse {
  sql: string
  rows: any[]
  highlighted_row_indices: number[]
}

export default function App() {
  const [dataset, setDataset] = useState<UploadResponse | null>(null)
  const [nlQuery, setNlQuery] = useState('Find anomalies in transaction amounts grouped by user')
  const [anomalyMethod, setAnomalyMethod] = useState<'zscore'|'isoforest'|''>('')
  const [anomalyColumn, setAnomalyColumn] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<QueryResponse | null>(null)

  async function handleUpload(ev: React.FormEvent<HTMLFormElement>) {
    ev.preventDefault()
    const form = ev.currentTarget
    const fileInput = form.querySelector<HTMLInputElement>('input[type=file]')
    if (!fileInput || !fileInput.files || fileInput.files.length === 0) {
      setError('Please select a CSV file to upload')
      return
    }
    const file = fileInput.files[0]
    const formData = new FormData()
    formData.append('file', file)
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const resp = await fetch(`${API_BASE}/upload`, {
        method: 'POST',
        body: formData
      })
      if (!resp.ok) {
        const j = await resp.json().catch(() => ({}))
        throw new Error(j.detail || `Upload failed: ${resp.status}`)
      }
      const json = await resp.json() as UploadResponse
      setDataset(json)
    } catch (e:any) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  async function handleQuery() {
    if (!dataset) return
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const resp = await fetch(`${API_BASE}/query`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset_id: dataset.dataset_id,
          natural_language: nlQuery,
          anomaly_method: anomalyMethod || undefined,
          anomaly_column: anomalyColumn || undefined
        })
      })
      if (!resp.ok) {
        const j = await resp.json().catch(() => ({}))
        throw new Error(j.detail || `Query failed: ${resp.status}`)
      }
      const json = await resp.json() as QueryResponse
      setResult(json)
    } catch (e:any) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  const columns = useMemo(() => {
    if (!result || !result.rows || result.rows.length === 0) return [] as string[]
    return Object.keys(result.rows[0])
  }, [result])

  return (
    <div className="min-h-screen bg-gray-50 text-gray-900 p-6">
      <div className="max-w-6xl mx-auto">
        <h1 className="text-2xl font-semibold mb-4">Text-to-SQL Anomaly Detection</h1>

        <form onSubmit={handleUpload} className="bg-white rounded border p-4 flex items-center gap-3 mb-4">
          <input type="file" accept=".csv,text/csv" className="border rounded p-2" />
          <button type="submit" className="bg-blue-600 text-white px-4 py-2 rounded disabled:opacity-50" disabled={loading}>Upload</button>
          {dataset && (
            <a className="underline text-sm" href={`${API_BASE}/download/${dataset.dataset_id}`} target="_blank">Download original CSV</a>
          )}
        </form>

        {dataset && (
          <div className="bg-white rounded border p-4 mb-4">
            <div className="mb-2 text-sm text-gray-600">Detected string columns: {dataset.string_columns.length > 0 ? dataset.string_columns.join(', ') : 'None'}</div>
            <label className="block font-medium mb-1">Natural language query</label>
            <textarea value={nlQuery} onChange={e=>setNlQuery(e.target.value)} className="w-full border rounded p-2 mb-3" rows={3} />

            <div className="flex items-center gap-3 mb-3">
              <label className="text-sm">Anomaly method</label>
              <select value={anomalyMethod} onChange={e=>setAnomalyMethod(e.target.value as any)} className="border rounded p-2">
                <option value="">None</option>
                <option value="zscore">Z-score</option>
                <option value="isoforest">Isolation Forest</option>
              </select>

              <input value={anomalyColumn} onChange={e=>setAnomalyColumn(e.target.value)} placeholder="anomaly column (numeric)" className="border rounded p-2 flex-1" />

              <button type="button" onClick={handleQuery} className="bg-green-600 text-white px-4 py-2 rounded disabled:opacity-50" disabled={loading}>Run</button>
            </div>

            {result && (
              <div className="text-xs text-gray-600 mb-2">SQL: {result.sql}</div>
            )}

            {error && (
              <div className="text-red-600 mb-2">{error}</div>
            )}

            <div className="overflow-auto">
              <table className="min-w-full text-sm">
                <thead>
                  <tr>
                    {columns.map(c => (
                      <th key={c} className="text-left border-b p-2 bg-gray-100">{c}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {result?.rows?.map((row, idx) => (
                    <tr key={idx} className={result.highlighted_row_indices.includes(idx) ? 'bg-red-100' : ''}>
                      {columns.map(c => (
                        <td key={c} className="border-b p-2">{String(row[c])}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {result && (
              <div className="mt-3">
                <a className="underline" href={`${API_BASE}/download/${dataset.dataset_id}?sql=${encodeURIComponent(result.sql)}`} target="_blank">Download results as CSV</a>
              </div>
            )}
          </div>
        )}

        {loading && <div>Loading...</div>}

      </div>
    </div>
  )
}
