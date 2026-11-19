@echo off
setlocal enabledelayedexpansion
title DataPilot OS - Desktop Launcher
echo ===================================================
echo   Starting DataPilot OS Standalone Desktop App
echo ===================================================
echo.

:: Determine project directory
if exist "%~dp0package.json" (
    set "PROJECT_DIR=%~dp0"
) else if exist "%~dp0DataPilot OS\package.json" (
    set "PROJECT_DIR=%~dp0DataPilot OS"
) else (
    echo [ERROR] DataPilot OS directory could not be located.
    pause
    exit /b 1
)

cd /d "%PROJECT_DIR%"

:: 1. Auto-start Ollama in background if not already running
tasklist /FI "IMAGENAME eq ollama.exe" 2>NUL | find /I /N "ollama.exe" >NUL
if errorlevel 1 (
    echo [Launcher] Starting Ollama local neural service in background...
    start /min "" ollama serve
    timeout /t 2 /nobreak >NUL
) else (
    echo [Launcher] Ollama is already running.
)

:: 2. Launch the current workspace source, never a stale packaged executable.
where npm >NUL 2>NUL
if errorlevel 1 (
    echo [ERROR] npm was not found. Install Node.js and reopen this launcher.
    pause
    exit /b 1
)

if not exist "%PROJECT_DIR%\node_modules\electron\dist\electron.exe" (
    echo [ERROR] Project dependencies are missing.
    echo Run: npm install
    pause
    exit /b 1
)

:: A packaged instance owns the same Electron single-instance lock and would
:: otherwise keep showing its old bundled UI.
tasklist /FI "IMAGENAME eq DataPilot OS.exe" 2>NUL | find /I "DataPilot OS.exe" >NUL
if not errorlevel 1 (
    echo [Launcher] Closing the stale packaged DataPilot OS instance...
    taskkill /F /IM "DataPilot OS.exe" >NUL 2>NUL
    timeout /t 1 /nobreak >NUL
)

echo [Launcher] Building the current workspace UI...
call npm run build
if errorlevel 1 (
    echo.
    echo [ERROR] The current DataPilot OS UI could not be built.
    pause
    exit /b 1
)

echo [Launcher] Starting the current workspace UI and backend...
echo [Launcher] Keep this window open while DataPilot OS is running.
echo.
set "NODE_ENV=development"
call npx --no-install concurrently --kill-others "npm run preview -- --port 5173 --strictPort" "wait-on http://localhost:5173 && electron ."
if errorlevel 1 (
    echo.
    echo [ERROR] DataPilot OS failed to start. Review the error above.
    pause
    exit /b 1
)
