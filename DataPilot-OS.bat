@echo off
setlocal
title DataPilot OS - Desktop Launcher
echo ===================================================
echo   Starting DataPilot OS Standalone Desktop App
echo ===================================================
echo.

:: 1. Determine project directory (portable: script location first)
set "PROJECT_DIR=%~dp0"
set "PROJECT_DIR=%PROJECT_DIR:~0,-1%"
if not exist "%PROJECT_DIR%\package.json" (
    if exist "%~dp0DataPilot OS\package.json" (
        set "PROJECT_DIR=%~dp0DataPilot OS"
    ) else (
        echo [ERROR] DataPilot OS directory could not be located.
        pause
        exit /b 1
    )
)

cd /d "%PROJECT_DIR%"

:: 2. Auto-start Ollama only when active provider is empty or ollama
set "DP_ACTIVE_PROVIDER=ollama"
set "DP_ENV_PROVIDER="
if defined DATAPILOT_LLM_PROVIDER set "DP_ENV_PROVIDER=%DATAPILOT_LLM_PROVIDER:"=%"
if defined DP_ENV_PROVIDER set "DP_ENV_PROVIDER=%DP_ENV_PROVIDER: =%"
if not defined DP_ENV_PROVIDER goto :check_llm_config_file
if /I "%DP_ENV_PROVIDER%"=="ollama" goto :check_llm_config_file
set "DP_ACTIVE_PROVIDER=%DP_ENV_PROVIDER%"
goto :skip_ollama_autostart

:check_llm_config_file
set "DP_LLM_CFG="
set "DP_DATA_DIR="
if defined DATAPILOT_DATA_DIR set "DP_DATA_DIR=%DATAPILOT_DATA_DIR:"=%"
if defined DP_DATA_DIR if exist "%DP_DATA_DIR%\llm_config.json" set "DP_LLM_CFG=%DP_DATA_DIR%\llm_config.json"
if not defined DP_LLM_CFG if exist "%PROJECT_DIR%\.datapilot\llm_config.json" set "DP_LLM_CFG=%PROJECT_DIR%\.datapilot\llm_config.json"
if not defined DP_LLM_CFG if defined APPDATA if exist "%APPDATA%\DataPilot OS\backend-data\llm_config.json" set "DP_LLM_CFG=%APPDATA%\DataPilot OS\backend-data\llm_config.json"
if not defined DP_LLM_CFG if defined APPDATA if exist "%APPDATA%\datapilot-os\backend-data\llm_config.json" set "DP_LLM_CFG=%APPDATA%\datapilot-os\backend-data\llm_config.json"
if not defined DP_LLM_CFG goto :maybe_start_ollama

if not exist ".venv\Scripts\python.exe" goto :check_llm_cfg_ps
for /f "usebackq delims=" %%P in (`.venv\Scripts\python.exe -S -c "import json,os; fh=open(os.environ['DP_LLM_CFG'],encoding='utf-8-sig'); d=json.load(fh); fh.close(); print((isinstance(d,dict) and isinstance(d.get('active_provider'),str) and d.get('active_provider').strip().lower()) or 'ollama')" 2^>NUL`) do set "DP_ACTIVE_PROVIDER=%%P"
goto :maybe_start_ollama

:check_llm_cfg_ps
for /f "usebackq delims=" %%P in (`powershell -NoProfile -Command "try { $c = Get-Content -LiteralPath $env:DP_LLM_CFG -Raw | ConvertFrom-Json; $p = ($c.active_provider -as [string]); if ($p -and $p.Trim()) { $p.Trim().ToLower() } else { 'ollama' } } catch { 'ollama' }" 2^>NUL`) do set "DP_ACTIVE_PROVIDER=%%P"

:maybe_start_ollama
if /I not "%DP_ACTIVE_PROVIDER%"=="ollama" goto :skip_ollama_autostart
tasklist /FI "IMAGENAME eq ollama.exe" 2>NUL | find /I /N "ollama.exe" >NUL
if errorlevel 1 (
    echo [Launcher] Starting Ollama local neural service in background...
    start /min "" ollama serve
    timeout /t 2 /nobreak >NUL
) else (
    echo [Launcher] Ollama is already running.
)
goto :after_ollama_autostart

:skip_ollama_autostart
echo [Launcher] Skipping Ollama auto-start (active provider: %DP_ACTIVE_PROVIDER%).

:after_ollama_autostart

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

:: 5. Build workspace UI only if missing or --build is passed
if /I "%~1"=="--build" goto :run_ui_build
if exist "%PROJECT_DIR%\dist\index.html" (
    echo [Launcher] Using existing UI build ^(pass --build to rebuild^).
    goto :after_ui_build
)
:run_ui_build
echo [Launcher] Building the latest workspace UI...
call npm run build
if errorlevel 1 (
    echo.
    echo [ERROR] The current DataPilot OS UI could not be built.
    pause
    exit /b 1
)
:after_ui_build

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
