@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
title Automation Execution Engine - F9 Stop

set "AGENT_PYTHON=%AUTOMATION_AGENT_PYTHON%"
if not defined AGENT_PYTHON set "AGENT_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "!AGENT_PYTHON!" (
    echo ERROR: The Python environment is missing.
    echo Expected: "!AGENT_PYTHON!"
    echo Create .venv and install requirements.txt, or set AUTOMATION_AGENT_PYTHON.
    if /i not "%~1"=="9" if /i not "%~1"=="--check" if /i not "%~1"=="--observe" pause
    exit /b 1
)
if exist "!AGENT_PYTHON!\NUL" (
    echo ERROR: Expected a Python executable, not a directory: "!AGENT_PYTHON!"
    if /i not "%~1"=="9" if /i not "%~1"=="--check" if /i not "%~1"=="--observe" pause
    exit /b 1
)

"!AGENT_PYTHON!" -B -u "%~dp0execution_engine.py" %*
set "AGENT_EXIT_CODE=%ERRORLEVEL%"
if not "%AGENT_EXIT_CODE%"=="0" (
    echo.
    echo Automation stopped. Read the reason above. No automatic retry will be made.
)
if /i not "%~1"=="9" if /i not "%~1"=="--check" if /i not "%~1"=="--observe" pause
exit /b %AGENT_EXIT_CODE%
