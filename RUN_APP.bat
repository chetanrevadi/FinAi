@echo off
REM Start Financial LLM App with Streamlit
cd /d %~dp0
echo Starting Financial LLM with RAG...
echo.
python -m streamlit run src/serve_streamlit.py
pause
