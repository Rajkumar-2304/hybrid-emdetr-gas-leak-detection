@echo off
title HybridEMDETR - Infrared Gas Leak Detection GUI
cd /d "%~dp0"
echo ========================================================
echo   Starting HybridEMDETR Gas Leak Detection System GUI
echo   Model: ResNet-50 + Hex-DWSP + LCNR Head + SCASM
echo ========================================================
echo.
python -m streamlit run app_gui.py --server.port 8501 --server.headless false
pause
