@echo off
cd /d "%~dp0"
echo ============================================================
echo   [3-RRR] Starting CS2 Live Shared-Control Assist Runner
echo   Hotkeys:
echo     F8  - 1.3s Online Self-Calib around active neutral
echo     F9  - Toggle ASSIST_ON / SHADOW_REFEREE_ONLY
echo     F4  - Toggle Double-Blind A/B Evaluation Mode
echo     F10 - Smooth Neutral Return ^& Pause
echo     END - Safe Neutral Exit ^& Save Report
echo ============================================================
"E:\anaconda\envs\pytorch\python.exe" shared_control_hil\run_live_game.py
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] CS2 Shared-Control Runner exited with error code %ERRORLEVEL%
    pause
)
