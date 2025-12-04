#!/bin/bash
# Start Financial LLM App with Streamlit

cd "$(dirname "$0")"
echo "Starting Financial LLM with RAG..."
streamlit run src/serve_streamlit.py
