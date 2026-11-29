@echo off
cd /d "%~dp0"
echo ============================================================
echo   [3-RRR] Starting CS2 Assist (Wireless/BT Mouse Mode)
echo   Stage Mouse : VID_24AE^&PID_2015 (~992 DPI)
echo   Config      : shared_control_hil\config_hil_bt.json
echo   Hotkeys     : F8 Calib ^| F9 Assist ^| F4 Blind A/B ^| F10 Pause ^| END Exit
echo ============================================================
"E:\anaconda\envs\pytorch\python.exe" shared_control_hil\run_live_game.py --config shared_control_hil\config_hil_bt.json --stage-mouse "VID_24AE&PID_2015"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] CS2 BT/Wireless Runner exited with error code %ERRORLEVEL%
    pause
)
