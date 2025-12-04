# PowerShell script to start the Streamlit app
Set-Location $PSScriptRoot
Write-Host "Starting Streamlit app..."
Write-Host "The app will be available at: http://localhost:8501"
Write-Host ""
streamlit run src/serve_streamlit.py

