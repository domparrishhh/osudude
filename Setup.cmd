@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.14 -m venv .venv
    if errorlevel 1 goto missing_python
)
".venv\Scripts\python.exe" -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto install_failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto install_failed
".venv\Scripts\python.exe" -c "import tkinter, torch, numpy, requests, rosu_pp_py"
if errorlevel 1 goto install_failed
echo.
echo Setup complete. Open Live Companion.cmd or Make Replay.cmd.
goto finish

:missing_python
echo Install 64-bit Python 3.14 from python.org with the Python launcher and Tcl/Tk enabled.
pause
exit /b 1

:install_failed
echo Setup failed. Check the error above and run Setup.cmd again.
pause
exit /b 1

:finish
pause
