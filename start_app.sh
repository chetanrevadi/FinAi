#!/bin/bash
# Streamlit app launcher for Financial LLM

cd "$(dirname "$0")"
python -m streamlit run src/serve_streamlit.py --logger.level=error
