@echo off
setlocal
set "ROOT=%~dp0"
set "VENV_PY=%ROOT%build\.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo [coPPeR] Error: Virtual environment not found at "%VENV_PY%"
    exit /b 1
)

set "COPPER_LAUNCH_ROOT=%ROOT%"
set "POWERSHELL_EXE=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if not exist "%POWERSHELL_EXE%" (
    echo [coPPeR] Error: Windows PowerShell not found at "%POWERSHELL_EXE%"
    exit /b 1
)

echo [coPPeR] Launching WebView2 workspace via PowerShell...
"%POWERSHELL_EXE%" -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath $env:VENV_PY -ArgumentList 'app/workspace_app.py' -WorkingDirectory $env:COPPER_LAUNCH_ROOT"

echo [coPPeR] Workspace launched. Backend at http://127.0.0.1:8088 | WebView2 window opened.

