#!/bin/bash
set -euo pipefail

echo "Starting Agentic RAG services..."

# Start FastAPI in background with limited workers for small containers
uvicorn api:app --host 0.0.0.0 --port 8000 --workers 1 --limit-concurrency 10 &
API_PID=$!

cleanup() {
    kill "$API_PID" 2>/dev/null || true
    wait "$API_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Start Streamlit in foreground
streamlit run app.py \
    --server.port 8501 \
    --server.address 0.0.0.0 \
    --server.headless true \
    --server.maxUploadSize 20 \
    --browser.gatherUsageStats false
