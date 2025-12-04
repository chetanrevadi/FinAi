# PowerShell script to stop Streamlit processes
Get-Process | Where-Object {$_.ProcessName -like "*streamlit*"} | Stop-Process -Force
Write-Host "Streamlit processes stopped."

