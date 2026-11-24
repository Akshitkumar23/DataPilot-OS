@echo off
setlocal
title DataPilot OS - Desktop Launcher
echo ===================================================
echo   Starting DataPilot OS Standalone Desktop App
echo ===================================================
echo.

:: 1. Determine project directory
set "PROJECT_DIR=C:\Users\Mr\Desktop\DataPilot OS"
if not exist "%PROJECT_DIR%\package.json" (
    if exist "%~dp0package.json" (
        set "PROJECT_DIR=%~dp0"
    ) else if exist "%~dp0DataPilot OS\package.json" (
        set "PROJECT_DIR=%~dp0DataPilot OS"
    ) else (
        echo [ERROR] DataPilot OS directory could not be located.
        pause
        exit /b 1
    )
)

cd /d "%PROJECT_DIR%"

:: 2. Auto-start Ollama in background if not already running
tasklist /FI "IMAGENAME eq ollama.exe" 2>NUL | find /I /N "ollama.exe" >NUL
if errorlevel 1 (
    echo [Launcher] Starting Ollama local neural service in background...
    start /min "" ollama serve
    timeout /t 2 /nobreak >NUL
) else (
    echo [Launcher] Ollama is already running.
)

:: 3. Check Prerequisites
where npm >NUL 2>NUL
if errorlevel 1 (
    echo [ERROR] npm was not found. Install Node.js and reopen this launcher.
    pause
    exit /b 1
)

if not exist "%PROJECT_DIR%\node_modules\electron\dist\electron.exe" (
    echo [ERROR] Project dependencies are missing. Run: npm install
    pause
    exit /b 1
)

if not exist "%PROJECT_DIR%\.venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment missing: .venv\Scripts\python.exe
    pause
    exit /b 1
)

:: 4. Clean up any stale packaged instances
tasklist /FI "IMAGENAME eq DataPilot OS.exe" 2>NUL | find /I "DataPilot OS.exe" >NUL
if not errorlevel 1 (
    echo [Launcher] Closing stale packaged DataPilot OS instance...
    taskkill /F /IM "DataPilot OS.exe" >NUL 2>NUL
    timeout /t 1 /nobreak >NUL
)

:: 5. Build current workspace UI
echo [Launcher] Building the latest workspace UI...
call npm run build
if errorlevel 1 (
    echo.
    echo [ERROR] The current DataPilot OS UI could not be built.
    pause
    exit /b 1
)

:: 6. Launch current workspace UI and Python backend via npm start
echo [Launcher] Starting DataPilot OS Desktop Workstation...
echo [Launcher] Keep this console window open while using DataPilot OS.
echo ===================================================
echo.
call npm start
if errorlevel 1 (
    echo.
    echo [ERROR] DataPilot OS exited or failed to start. Review errors above.
    pause
    exit /b 1
)
