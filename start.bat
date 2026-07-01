@echo off
title Maruti AI Copilot
color 0B
cd /d "%~dp0"
echo ============================================
echo    MARUTI AI COPILOT
echo    Qwen2.5-7B + GPU Accelerated
echo ============================================
echo.
echo  Access: http://localhost:8501
echo  LAN:    http://[THIS-PC-IP]:8501
echo.
echo  Press Ctrl+C to stop
echo.
set ANONYMIZED_TELEMETRY=False
set CHROMA_ANONYMIZED_TELEMETRY=False
set STREAMLIT_SERVER_FILE_WATCHER_TYPE=none
streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true --server.fileWatcherType none
pause
