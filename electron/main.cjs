'use strict';

const { app, BrowserWindow, ipcMain, shell, dialog, screen, desktopCapturer, Menu } = require('electron');
const path = require('path');
const { fileURLToPath } = require('url');
const http = require('http');
const crypto = require('crypto');
const fs = require('fs');
const { pipeline } = require('stream/promises');
const { spawn, execSync } = require('child_process');

// `electron .` does not automatically set NODE_ENV. app.isPackaged is the
// authoritative distinction, otherwise the local developer launcher was
// incorrectly treated like the detached production service.
const isDev = !app.isPackaged || process.env.NODE_ENV === 'development';
const configuredPort = Number.parseInt(process.env.DATAPILOT_BACKEND_PORT || '8011', 10);
const BACKEND_PORT = Number.isInteger(configuredPort) && configuredPort > 0 && configuredPort < 65536
  ? configuredPort
  : 8011;
const BACKEND_BASE_URL = `http://127.0.0.1:${BACKEND_PORT}`;
const DEV_UI_URL = 'http://localhost:5173';
const MAX_RESTARTS = 5;
// The desktop shell owns exactly one backend child for its own lifetime.
// Keeping a detached process alive seemed faster, but it made a later window
// attach to an unknown/stale server on the shared port.  A short predictable
// boot is safer than incorrect state, duplicate startup, or a false "ready"
// indicator.  Do not make this configurable from user environment variables.
const KEEP_BACKEND_WARM = false;

// Enforce single application instance lock
const gotTheLock = app.requestSingleInstanceLock();
if (!gotTheLock) {
  console.log('[Electron] Another instance of DataPilot OS is already running. Exiting.');
  app.quit();
}

function getOrCreateApiToken() {
  // app.asar is read-only. Persist the per-user token outside the package so
  // a warm backend and a subsequently opened Electron window share one token.
  let tokenDir;
  try {
    tokenDir = app.getPath('userData');
    fs.mkdirSync(tokenDir, { recursive: true });
  } catch (e) {
    tokenDir = process.env.APPDATA || process.cwd();
  }
  const tokenPath = path.join(tokenDir, '.env_token');
  if (process.env.DATAPILOT_API_TOKEN) {
    return process.env.DATAPILOT_API_TOKEN;
  }
  if (fs.existsSync(tokenPath)) {
    try {
      const existing = fs.readFileSync(tokenPath, 'utf8').trim();
      if (existing) return existing;
    } catch (e) {}
  }
  const token = crypto.randomBytes(32).toString('hex');
  try {
    fs.writeFileSync(tokenPath, token, 'utf8');
  } catch (e) {}
  return token;
}

const API_TOKEN = getOrCreateApiToken();
process.env.DATAPILOT_API_TOKEN = API_TOKEN;

function getBackendLogPath() {
  let logsDir;
  try {
    logsDir = path.join(app.getPath('userData'), 'logs');
  } catch (e) {
    logsDir = path.join(process.env.APPDATA || process.cwd(), 'DataPilot OS', 'logs');
  }
  fs.mkdirSync(logsDir, { recursive: true });
  return path.join(logsDir, 'backend.log');
}

const BACKEND_LOG_PATH = getBackendLogPath();
const DESKTOP_LOG_PATH = path.join(path.dirname(BACKEND_LOG_PATH), 'desktop.log');
const SESSION_LOG_PATH = path.join(path.dirname(BACKEND_LOG_PATH), 'session.log');
const CAPTURE_DIR = path.join(app.getPath('userData'), 'captures');
process.env.DATAPILOT_SESSION_LOG = SESSION_LOG_PATH;
process.env.DATAPILOT_CAPTURE_DIR = CAPTURE_DIR;

function writeSessionLog(line) {
  try { fs.appendFileSync(SESSION_LOG_PATH, line.trimEnd() + '\n', 'utf8'); } catch (e) {}
}

function writeDesktopLog(level, message) {
  const ts = new Date().toISOString().replace('T', ' ').slice(0, 19);
  const line = `${new Date().toISOString()} - Electron - ${level} - ${message}\n`;
  try { fs.appendFileSync(DESKTOP_LOG_PATH, line, 'utf8'); } catch (e) {}
  writeSessionLog(`[${ts}] [SYSTEM] Electron ${level}: ${message}`);
  if (level === 'ERROR' || level === 'WARN') console.warn(`[Electron] ${message}`);
  else console.log(`[Electron] ${message}`);
}

// Disable GPU disk cache & http cache locking errors on Windows
app.commandLine.appendSwitch('disable-gpu-shader-disk-cache');
app.commandLine.appendSwitch('disable-http-cache');

let mainWindow = null;
let pythonProcess = null;
let restartCount = 0;
let isQuitting = false;
let backendStopRequested = false;
let backendStartupPromise = null;
let restartScheduled = false;
let backendState = 'starting';

function publishBackendState(state) {
  backendState = state;
  writeDesktopLog('INFO', `backend_state=${state}`);
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send('backend-state-change', state);
  }
}

function resetManagedBackendLog() {
  try {
    // The launcher tails this exact file.  Reusing a historical log caused
    // previous failed plans to look like failures from the active query.
    fs.writeFileSync(BACKEND_LOG_PATH, '', 'utf8');
  } catch (e) {
    writeDesktopLog('WARN', `could not reset backend session log: ${e.message}`);
  }
}

// ──────────────────────────────────────────────
// Python backend lifecycle
// ──────────────────────────────────────────────
function getPythonExecutable() {
  const isWin = process.platform === 'win32';

  // Production: bundled server binary or project virtual environment.
  const bundledBinaryInSubdir = path.join(process.resourcesPath, 'python', isWin ? 'server.exe' : 'server');
  const bundledBinaryDirect = path.join(process.resourcesPath, isWin ? 'server.exe' : 'server');
  const bundledVenvPython = isWin
    ? path.join(process.resourcesPath, 'python', 'Scripts', 'python.exe')
    : path.join(process.resourcesPath, 'python', 'bin', 'python');

  if (fs.existsSync(bundledBinaryInSubdir)) return bundledBinaryInSubdir;
  if (fs.existsSync(bundledBinaryDirect)) return bundledBinaryDirect;
  if (fs.existsSync(bundledVenvPython)) return bundledVenvPython;

  // Resolve ASAR vs unpacked directory path
  const baseDir = __dirname.includes('app.asar')
    ? __dirname.replace('app.asar', 'app.asar.unpacked')
    : __dirname;

  const venvPython = isWin
    ? path.join(baseDir, '..', '.venv', 'Scripts', 'python.exe')
    : path.join(baseDir, '..', '.venv', 'bin', 'python');

  if (fs.existsSync(venvPython)) {
    try {
      execSync(`"${venvPython}" -c "import requests, fastapi, multipart"`, { stdio: 'ignore' });
      return venvPython;
    } catch (e) {
      console.warn('[Python] .venv incomplete, falling back to system python');
    }
  }

  // System fallback
  return isWin ? 'python' : 'python3';
}

function getBackendReleaseId() {
  // A packaged backend is an immutable PyInstaller binary. Its content hash
  // is an opaque release identity, preventing a new desktop shell from
  // silently attaching to a warm backend left behind by an older package.
  // Development mode deliberately has one stable identity because its Python
  // process is sourced from this checkout rather than a bundled binary.
  if (isDev) return 'development';
  const pythonExe = getPythonExecutable();
  try {
    if (fs.existsSync(pythonExe)) {
      return crypto.createHash('sha256').update(fs.readFileSync(pythonExe)).digest('hex').slice(0, 20);
    }
  } catch (e) {
    writeDesktopLog('WARN', `could not fingerprint bundled backend: ${e.message}`);
  }
  return null;
}

const BACKEND_RELEASE_ID = getBackendReleaseId();

function readBackendLiveness() {
  return new Promise((resolve) => {
    const req = http.get(`${BACKEND_BASE_URL}/livez`, (res) => {
      let body = '';
      res.setEncoding('utf8');
      res.on('data', (chunk) => { body += chunk; });
      res.on('end', () => {
        if (res.statusCode < 200 || res.statusCode >= 400) return resolve(null);
        try {
          const status = JSON.parse(body);
          resolve(status);
        } catch (e) {
          resolve(null);
        }
      });
    });
    req.on('error', () => resolve(null));
    req.setTimeout(500, () => {
      req.destroy();
      resolve(null);
    });
  });
}

function isCompatibleBackend(status) {
  if (status?.backend !== 'DataPilot OS' || status?.status !== 'live') return false;
  // A backend with no release_id is a legacy package and is intentionally not
  // reusable. Never accept it just because it happens to own the public port.
  return Boolean(BACKEND_RELEASE_ID) && status.release_id === BACKEND_RELEASE_ID;
}

async function checkBackendHealthy() {
  return isCompatibleBackend(await readBackendLiveness());
}

function getListeningPidForBackendPort() {
  if (process.platform !== 'win32') return null;
  try {
    const lines = execSync('netstat -aon -p tcp', {
      encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'],
    }).split(/\r?\n/);
    for (const line of lines) {
      const parts = line.trim().split(/\s+/);
      if (parts.length < 5 || parts[3] !== 'LISTENING') continue;
      const localAddress = parts[1];
      if (!localAddress.endsWith(`:${BACKEND_PORT}`)) continue;
      const pid = Number.parseInt(parts[4], 10);
      return Number.isInteger(pid) && pid > 0 ? pid : null;
    }
  } catch (e) {}
  return null;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitForBackendPortRelease(previousPid, maxAttempts = 40, intervalMs = 125) {
  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    const currentPid = getListeningPidForBackendPort();
    if (!currentPid || currentPid !== previousPid) return !currentPid;
    await sleep(intervalMs);
  }
  return false;
}

async function replaceVerifiedIncompatibleBackend(livenessStatus) {
  // /livez is intentionally lightweight and unauthenticated. It is the only
  // identity probe used during an upgrade: /health may wait on Ollama and was
  // the source of an upgrade race in earlier releases. We terminate a process
  // only after this liveness payload proves it is DataPilot OS.
  if (livenessStatus?.backend !== 'DataPilot OS' || livenessStatus?.status !== 'live') return false;
  const ownerPid = getListeningPidForBackendPort();
  if (!ownerPid || ownerPid === process.pid) return false;
  try {
    execSync(`taskkill /pid ${ownerPid} /f /t`, { stdio: 'ignore' });
    const released = await waitForBackendPortRelease(ownerPid);
    if (!released) {
      writeDesktopLog('WARN', `verified incompatible backend pid=${ownerPid} did not release port ${BACKEND_PORT}`);
      return false;
    }
    writeDesktopLog('INFO', `replaced verified incompatible DataPilot backend pid=${ownerPid} during upgrade`);
    return true;
  } catch (e) {
    writeDesktopLog('WARN', `could not replace verified incompatible backend on port ${BACKEND_PORT}: ${e.message}`);
    return false;
  }
}

function getLlmConfigCandidatePaths() {
  const candidates = [];
  const envDataDir = String(process.env.DATAPILOT_DATA_DIR || '').trim();
  if (envDataDir) {
    candidates.push(path.join(envDataDir, 'llm_config.json'));
  }
  try {
    const userDataDir = app.getPath('userData');
    if (userDataDir) {
      candidates.push(path.join(userDataDir, 'backend-data', 'llm_config.json'));
      candidates.push(path.join(userDataDir, 'llm_config.json'));
    }
  } catch (e) {}
  candidates.push(path.join(process.cwd(), '.datapilot', 'llm_config.json'));
  candidates.push(path.join(__dirname, '..', '.datapilot', 'llm_config.json'));
  return [...new Set(candidates)];
}

function resolveConfiguredLlmProvider() {
  const envProvider = String(process.env.DATAPILOT_LLM_PROVIDER || '').trim().toLowerCase();
  if (envProvider) {
    return envProvider;
  }
  for (const cfgPath of getLlmConfigCandidatePaths()) {
    try {
      if (!fs.existsSync(cfgPath)) continue;
      const raw = fs.readFileSync(cfgPath, 'utf8');
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === 'object' && typeof parsed.active_provider === 'string') {
        const provider = parsed.active_provider.trim().toLowerCase();
        if (provider) return provider;
      }
    } catch (e) {
      writeDesktopLog('WARN', `could not parse llm_config.json at ${cfgPath}: ${e.message}`);
    }
  }
  return 'ollama';
}

function ensureOllamaRunning() {
  const activeProvider = resolveConfiguredLlmProvider();
  if (activeProvider !== 'ollama') {
    writeDesktopLog('INFO', `skipping Ollama startup (active_provider=${activeProvider})`);
    return false;
  }
  if (process.platform === 'win32') {
    try {
      const tasklist = execSync('tasklist /FI "IMAGENAME eq ollama.exe"', { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] });
      if (!tasklist || !tasklist.includes('ollama.exe')) {
        console.log('[Electron] Ollama daemon is not running. Launching ollama serve in background...');
        spawn('ollama', ['serve'], { detached: true, stdio: 'ignore' }).unref();
      }
    } catch (e) {
      try {
        spawn('ollama', ['serve'], { detached: true, stdio: 'ignore' }).unref();
      } catch (err) {}
    }
  }
  return true;
}

async function startPythonBackend() {
  // All callers (initial boot and crash recovery) share one atomic startup
  // attempt.  Without this guard, two async callers could both observe a free
  // port and race to spawn bundled server.exe.
  if (backendStartupPromise) return backendStartupPromise;
  backendStartupPromise = startPythonBackendOnce();
  try {
    return await backendStartupPromise;
  } finally {
    backendStartupPromise = null;
  }
}

async function startPythonBackendOnce() {
  const activeProvider = resolveConfiguredLlmProvider();
  if (activeProvider === 'ollama') {
    ensureOllamaRunning();
  } else {
    writeDesktopLog('INFO', `Ollama remains secondary; active provider is '${activeProvider}'`);
  }
  const liveness = await readBackendLiveness();
  const isManagedChild = isCompatibleBackend(liveness) && pythonProcess && !pythonProcess.killed;
  if (isManagedChild) {
    writeDesktopLog('INFO', `managed compatible backend already live on port ${BACKEND_PORT}`);
    publishBackendState('ready');
    return;
  }

  if (liveness?.backend === 'DataPilot OS') {
    writeDesktopLog(
      'INFO',
      `recycling unmanaged DataPilot backend on port ${BACKEND_PORT} for release ${BACKEND_RELEASE_ID || 'unknown'}`,
    );
  }

  if (liveness?.backend === 'DataPilot OS') {
    const replaced = await replaceVerifiedIncompatibleBackend(liveness);
    if (!replaced) {
      writeDesktopLog('ERROR', `refusing to start over an incompatible DataPilot backend on port ${BACKEND_PORT}`);
      publishBackendState('failed');
      return;
    }
  } else if (getListeningPidForBackendPort()) {
    // A non-DataPilot process may legitimately use the configured port. Do
    // not kill or attach to it; surface a deterministic lifecycle failure.
    writeDesktopLog('ERROR', `port ${BACKEND_PORT} is occupied by an unverified process; backend was not started`);
    publishBackendState('failed');
    return;
  }

  backendStopRequested = false;
  resetManagedBackendLog();
  publishBackendState('starting');

  const pythonExe = getPythonExecutable();
  const isStandaloneBinary = pythonExe.endsWith('server.exe') || pythonExe.endsWith('server');
  const spawnArgs = isStandaloneBinary ? [] : ['-m', 'uvicorn', 'backend.main:app', '--host', '127.0.0.1', '--port', String(BACKEND_PORT)];
  // In a packaged Electron build ``__dirname`` resides inside app.asar.
  // app.asar is a file, not a real Windows working directory, so using it as
  // cwd makes spawn fail before the bundled backend can bind its API port.
  // The PyInstaller executable is self-contained; its own on-disk directory
  // is the correct production cwd. Development Python still uses the project
  // directory as before.
  const spawnCwd = isStandaloneBinary ? path.dirname(pythonExe) : path.join(__dirname, '..');

  try {
    const spawnedProcess = spawn(pythonExe, spawnArgs, {
      cwd: spawnCwd,
      detached: false,
      stdio: ['ignore', 'pipe', 'pipe'],
      env: {
        ...process.env,
        PYTHONUNBUFFERED: '1',
        DATAPILOT_API_TOKEN: API_TOKEN,
        DATAPILOT_RELEASE_ID: BACKEND_RELEASE_ID || 'unfingerprinted',
        DATAPILOT_DATA_DIR: String(process.env.DATAPILOT_DATA_DIR || '').trim() || path.join(app.getPath('userData'), 'backend-data'),
        DATAPILOT_LOG_FILE: BACKEND_LOG_PATH,
        DATAPILOT_SESSION_LOG: SESSION_LOG_PATH,
      },
    });
    pythonProcess = spawnedProcess;

    setTimeout(() => {
      if (pythonProcess === spawnedProcess) {
        restartCount = 0;
      }
    }, 3000);

    spawnedProcess.on('error', (err) => {
      writeDesktopLog('ERROR', `backend spawn error: ${err.message}`);
    });

    const logPythonLines = (chunk) => {
      for (const rawLine of chunk.toString().split(/\r?\n/)) {
        const line = rawLine.trim();
        if (line) {
          console.log('[Python]', line);
        }
      }
    };

    spawnedProcess.stdout.on('data', logPythonLines);
    spawnedProcess.stderr.on('data', logPythonLines);
    spawnedProcess.on('exit', (code) => {
      writeDesktopLog('WARN', `backend process exited with code ${code}`);
      // A previous child may finish after a replacement started.  It must
      // never mark the replacement's healthy UI as failed.
      if (pythonProcess !== spawnedProcess) return;
      pythonProcess = null;

      if (isQuitting || backendStopRequested) return;
      if (code === 3) {
        // Exit code 3 is a bind conflict from Uvicorn/PyInstaller. A ready
        // state is never published from an arbitrary HTTP response; retries
        // would only obscure the owning process, so fail explicitly.
        writeDesktopLog('ERROR', `bundled backend could not bind port ${BACKEND_PORT}`);
        publishBackendState('failed');
        return;
      }

      if (!restartScheduled && restartCount < MAX_RESTARTS) {
        restartScheduled = true;
        restartCount++;
        writeDesktopLog('WARN', `backend auto-restart ${restartCount}/${MAX_RESTARTS} scheduled`);
        setTimeout(() => {
          restartScheduled = false;
          if (!pythonProcess && !isQuitting && !backendStopRequested) {
            startPythonBackend();
          }
        }, 1000);
      } else {
        writeDesktopLog('ERROR', `backend auto-restart limit ${MAX_RESTARTS} reached`);
        publishBackendState('failed');
      }
    });

    // PyInstaller self-extraction and ML package imports on Windows can
    // take 20-35s on cold boot. Allow up to 240 attempts (60s), but fast-fail
    // immediately if the spawned process crashes or exits.
    const ready = await waitForCompatibleBackend(240, 250);
    if (pythonProcess === spawnedProcess) {
      publishBackendState(ready ? 'ready' : 'failed');
    }
  } catch (err) {
    writeDesktopLog('ERROR', `failed to start backend: ${err.message}`);
    publishBackendState('failed');
  }
}

function stopPythonBackend() {
  backendStopRequested = true;
  restartScheduled = false;
  if (pythonProcess && pythonProcess.pid) {
    if (process.platform === 'win32') {
      try {
        execSync(`taskkill /pid ${pythonProcess.pid} /f /t`, { stdio: 'ignore' });
      } catch (e) {}
    } else {
      try {
        pythonProcess.kill('SIGTERM');
      } catch (e) {}
    }
    pythonProcess = null;
  }
}

async function waitForCompatibleBackend(maxAttempts = 240, intervalMs = 250) {
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    if (isCompatibleBackend(await readBackendLiveness())) {
      restartCount = 0;
      return true;
    }
    // If the child process died while waiting, fail fast without stalling
    if (pythonProcess === null) {
      writeDesktopLog('WARN', `compatible backend probe aborted: backend process exited early at attempt ${attempt}`);
      return false;
    }
    await sleep(intervalMs);
  }
  writeDesktopLog('WARN', `compatible backend startup probe timed out after ${maxAttempts} attempts (${(maxAttempts * intervalMs) / 1000}s)`);
  return false;
}

// ──────────────────────────────────────────────
// Window creation — Gemini Floating Side Panel
// ──────────────────────────────────────────────
function isTrustedRendererUrl(rawUrl) {
  try {
    const parsed = new URL(rawUrl);
    if (isDev) {
      const expected = new URL(DEV_UI_URL);
      return parsed.protocol === expected.protocol
        && parsed.hostname === expected.hostname
        && parsed.port === expected.port;
    }
    if (app.isPackaged && parsed.protocol === 'file:') {
      const expectedPath = path.resolve(__dirname, '..', 'dist', 'index.html');
      return path.resolve(fileURLToPath(parsed)) === expectedPath;
    }
    return parsed.origin === BACKEND_BASE_URL;
  } catch (_error) {
    return false;
  }
}

function isSafeExternalUrl(rawUrl) {
  try {
    const { protocol } = new URL(rawUrl);
    return protocol === 'http:' || protocol === 'https:' || protocol === 'mailto:';
  } catch (_error) {
    return false;
  }
}

function isAllowedSubframeNavigation(rawUrl) {
  if (rawUrl === 'about:blank' || rawUrl === 'about:srcdoc') return true;
  return isTrustedRendererUrl(rawUrl);
}

function isAllowedChildFrameResource(rawUrl, resourceType) {
  try {
    const { protocol } = new URL(rawUrl);
    return (protocol === 'data:' || protocol === 'blob:')
      && (resourceType === 'image' || resourceType === 'font');
  } catch (_error) {
    return false;
  }
}

function createWindow() {
  const primaryDisplay = screen.getPrimaryDisplay();
  const { width: screenWidth, height: screenHeight } = primaryDisplay.workAreaSize;
  const winWidth = Math.min(1440, Math.max(1024, Math.round(screenWidth * 0.88)));
  const winHeight = Math.min(900, Math.max(680, Math.round(screenHeight * 0.88)));
  const xPos = Math.max(0, Math.round((screenWidth - winWidth) / 2));
  const yPos = Math.max(0, Math.round((screenHeight - winHeight) / 2));

  mainWindow = new BrowserWindow({
    width: winWidth,
    height: winHeight,
    x: xPos,
    y: yPos,
    minWidth: 800,
    minHeight: 550,
    alwaysOnTop: false,
    frame: false,
    titleBarStyle: 'hidden',
    backgroundColor: '#0a0d14',
    show: true,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      webSecurity: true,
    },
  });

  // Remove default application menu
  mainWindow.setMenu(null);

  // Sandboxed srcdoc widgets must not create a second network path around
  // their CSP. Main-frame requests remain untouched; child frames may only
  // load data/blob images or fonts and trusted local frame documents.
  mainWindow.webContents.session.webRequest.onBeforeRequest(
    { urls: ['<all_urls>'] },
    (details, callback) => {
      const resourceType = String(details.resourceType || '');
      if (resourceType === 'subFrame') {
        callback({ cancel: !isAllowedSubframeNavigation(details.url) });
        return;
      }
      const frame = details.frame;
      const isChildFrame = frame ? frame !== frame.top : resourceType !== 'mainFrame';
      callback({
        cancel: isChildFrame && !isAllowedChildFrameResource(details.url, resourceType),
      });
    }
  );

  const distHtml = path.join(__dirname, '..', 'dist', 'index.html');

  if (isDev) {
    mainWindow.loadURL(DEV_UI_URL);
  } else if (fs.existsSync(distHtml)) {
    mainWindow.loadFile(distHtml);
  } else {
    mainWindow.loadURL(`http://127.0.0.1:${BACKEND_PORT}`);
  }

  mainWindow.once('ready-to-show', () => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.show();
      mainWindow.focus();
    }
  });

  mainWindow.webContents.on('did-fail-load', (event, errorCode, errorDescription) => {
    console.log(`[Browser Fail Load]: Code ${errorCode} - ${errorDescription}`);
    if (mainWindow && !mainWindow.isDestroyed() && !mainWindow.isVisible()) {
      mainWindow.show();
    }
  });

  mainWindow.webContents.on('render-process-gone', (event, details) => {
    console.error(`[Electron] Renderer process gone: ${details.reason} (exitCode: ${details.exitCode})`);
  });

  mainWindow.webContents.on('console-message', ({ level, message, lineNumber, sourceId }) => {
    console.log(`[Renderer Console] [${level}] ${message} (${sourceId}:${lineNumber})`);
  });

  // IPC / Window state update events
  mainWindow.on('maximize', () => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.webContents.send('window-state-change', { maximized: true });
    }
  });

  mainWindow.on('unmaximize', () => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.webContents.send('window-state-change', { maximized: false });
    }
  });

  mainWindow.on('closed', () => {
    mainWindow = null;
  });

  // Security: Intercept external navigation and window creation
  mainWindow.webContents.setWindowOpenHandler(({ url, referrer }) => {
    const referrerUrl = referrer && referrer.url;
    if (isSafeExternalUrl(url) && isTrustedRendererUrl(referrerUrl)) {
      shell.openExternal(url).catch((error) => {
        console.warn('[Electron] Failed to open external URL:', error.message);
      });
    }
    return { action: 'deny' };
  });

  mainWindow.webContents.on('will-frame-navigate', (event) => {
    if (!event.isMainFrame && !isAllowedSubframeNavigation(event.url)) {
      event.preventDefault();
    }
  });

  mainWindow.webContents.on('will-navigate', (event) => {
    if (!isTrustedRendererUrl(event.url)) {
      event.preventDefault();
      if (isSafeExternalUrl(event.url)) {
        shell.openExternal(event.url).catch((error) => {
          console.warn('[Electron] Failed to open external navigation:', error.message);
        });
      }
    }
  });
}

// ──────────────────────────────────────────────
// App lifecycle
// ──────────────────────────────────────────────
if (gotTheLock) {
  app.on('second-instance', () => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.show();
      mainWindow.focus();
    }
  });

  app.whenReady().then(async () => {
    // Disable application menu globally
    Menu.setApplicationMenu(null);

    // 1. Create window immediately so screen appears instantly without delay
    createWindow();

    // 2. Start Python backend in parallel
    startPythonBackend();

    app.on('activate', () => {
      if (BrowserWindow.getAllWindows().length === 0) createWindow();
    });
  });

  app.on('window-all-closed', () => {
    stopPythonBackend();
    if (process.platform !== 'darwin') app.quit();
  });

  app.on('before-quit', () => {
    isQuitting = true;
    stopPythonBackend();
  });

  app.on('will-quit', () => {
    stopPythonBackend();
  });

  process.on('SIGINT', () => {
    stopPythonBackend();
    process.exit(0);
  });

  process.on('SIGTERM', () => {
    stopPythonBackend();
    process.exit(0);
  });
}

// ──────────────────────────────────────────────
// IPC handlers — window controls & pin state
// ──────────────────────────────────────────────
function assertTrustedIpcSender(event) {
  if (!event || !event.sender || !event.senderFrame || !mainWindow || mainWindow.isDestroyed()) {
    throw new Error('IPC sender is unavailable');
  }
  if (event.sender !== mainWindow.webContents || event.senderFrame !== event.sender.mainFrame) {
    throw new Error('IPC request rejected from non-main or unknown frame');
  }
  if (!isTrustedRendererUrl(event.senderFrame.url)) {
    throw new Error('IPC request rejected from untrusted origin');
  }
}

// Synchronous token handler for immediate access on startup
ipcMain.on('get-api-token-sync', (event) => {
  assertTrustedIpcSender(event);
  event.returnValue = API_TOKEN;
});

ipcMain.on('get-api-base-url-sync', (event) => {
  assertTrustedIpcSender(event);
  event.returnValue = BACKEND_BASE_URL;
});

// Asynchronous token handler
ipcMain.handle('get-api-token', (event) => { assertTrustedIpcSender(event); return API_TOKEN; });
ipcMain.handle('get-backend-status', (event) => { assertTrustedIpcSender(event); return backendState; });

// Structured UI Telemetry & Observability
ipcMain.on('log:ui-action', (event, action, details) => {
  assertTrustedIpcSender(event);
  const ts = new Date().toISOString().replace('T', ' ').slice(0, 19);
  let detailStr = '';
  if (details) {
    if (typeof details === 'string') {
      detailStr = details;
    } else {
      try {
        detailStr = Object.entries(details)
          .filter(([_, v]) => v !== undefined && v !== null && v !== '')
          .map(([k, v]) => `${k}=${typeof v === 'object' ? JSON.stringify(v) : v}`)
          .join(' | ');
      } catch (e) {
        detailStr = String(details);
      }
    }
  }
  writeSessionLog(`[${ts}] [UI_ACTION] ${action}${detailStr ? ' -> ' + detailStr : ''}`);
});

function getTargetWindow(event) {
  if (event && event.sender) {
    const win = BrowserWindow.fromWebContents(event.sender);
    if (win && !win.isDestroyed()) return win;
  }
  return (mainWindow && !mainWindow.isDestroyed()) ? mainWindow : null;
}

ipcMain.on('win:minimize', (event) => {
  assertTrustedIpcSender(event);
  const win = getTargetWindow(event);
  if (win) win.minimize();
});

ipcMain.on('win:maximize', (event) => {
  assertTrustedIpcSender(event);
  const win = getTargetWindow(event);
  if (win) {
    if (win.isMaximized()) win.unmaximize();
    else win.maximize();
  }
});

ipcMain.on('win:close', (event) => {
  assertTrustedIpcSender(event);
  const win = getTargetWindow(event);
  if (win) win.close();
});

ipcMain.handle('win:isMaximized', (event) => {
  assertTrustedIpcSender(event);
  const win = getTargetWindow(event);
  return win ? win.isMaximized() : false;
});

ipcMain.handle('win:toggleAlwaysOnTop', (event) => {
  assertTrustedIpcSender(event);
  const win = getTargetWindow(event);
  if (!win) return false;
  const current = win.isAlwaysOnTop();
  win.setAlwaysOnTop(!current);
  return !current;
});

ipcMain.handle('win:isAlwaysOnTop', (event) => {
  assertTrustedIpcSender(event);
  const win = getTargetWindow(event);
  return win ? win.isAlwaysOnTop() : true;
});

// Exact target-window capture. There is deliberately no primary-screen fallback.
const consumedCaptureGrants = new Set();
ipcMain.handle('screen:captureTarget', async (event, options = {}) => {
  assertTrustedIpcSender(event);
  try {
    const grant = options && options.grant;
    if (!grant || typeof grant.grant_id !== 'string' || !grant.target || consumedCaptureGrants.has(grant.grant_id)) {
      throw new Error('capture_unavailable: valid one-use target grant required');
    }
    if (Number(grant.expires_at) <= Date.now() / 1000) throw new Error('capture_unavailable: grant expired');

    const inspectResponse = await fetch(`${BACKEND_BASE_URL}/api/desktop/inspect`, {
      method: 'POST',
      headers: { 'Authorization': `Bearer ${API_TOKEN}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ target: grant.target }),
    });
    if (!inspectResponse.ok) throw new Error('capture_unavailable: target identity could not be revalidated');
    const inspected = await inspectResponse.json();
    const current = inspected && inspected.observation;
    const expected = grant.target;
    if (!current || current.window.hwnd !== expected.hwnd || current.window.pid !== expected.pid ||
        current.window.process_started_at !== expected.process_started_at || current.window.executable_path !== expected.executable_path) {
      throw new Error('capture_unavailable: target identity changed');
    }

    const consumeResponse = await fetch(`${BACKEND_BASE_URL}/api/desktop/capture-grant/consume`, {
      method: 'POST',
      headers: { 'Authorization': `Bearer ${API_TOKEN}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ grant_id: grant.grant_id, observation: current }),
    });
    if (!consumeResponse.ok) throw new Error('capture_unavailable: grant validation failed');
    consumedCaptureGrants.add(grant.grant_id);

    const width = Number(expected.bounds && expected.bounds.right) - Number(expected.bounds && expected.bounds.left);
    const height = Number(expected.bounds && expected.bounds.bottom) - Number(expected.bounds && expected.bounds.top);
    if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
      throw new Error('capture_unavailable: invalid physical target bounds');
    }
    const sources = await desktopCapturer.getSources({ types: ['window'], thumbnailSize: { width, height } });
    const expectedHwnd = Number(expected.hwnd);
    const source = sources.find((item) => {
      const match = /^window:(\d+):/.exec(String(item.id || ''));
      return match && Number(match[1]) === expectedHwnd;
    });
    if (!source || source.thumbnail.isEmpty()) throw new Error('capture_unavailable: exact window source not found');

    fs.mkdirSync(CAPTURE_DIR, { recursive: true });
    const artifactPath = path.join(CAPTURE_DIR, `${grant.grant_id}.png`);
    const bytes = source.thumbnail.toPNG();
    fs.writeFileSync(artifactPath, bytes, { flag: 'wx' });
    setTimeout(() => { try { fs.unlinkSync(artifactPath); } catch (_) {} }, 10 * 60 * 1000).unref();
    return {
      success: true,
      artifactPath,
      sha256: crypto.createHash('sha256').update(bytes).digest('hex'),
      mimeType: 'image/png',
      targetTitle: current.window.title_snapshot,
      expiresInSeconds: 600,
    };
  } catch (err) {
    console.error('[Electron] Target capture failed:', err);
    return { success: false, error: err.message || 'capture_unavailable' };
  }
});

// Native artifact actions deliberately accept only opaque backend capabilities.
// The renderer never supplies a filesystem path to a privileged IPC handler.
const ARTIFACT_ACTIONS = new Set(['open', 'reveal', 'save_copy']);
const OPAQUE_ARTIFACT_ID = /^[A-Za-z0-9._~:-]{16,512}$/;
const ARTIFACT_RESPONSE_LIMIT = 64 * 1024;

function validateArtifactGrantPayload(payload, action) {
  if (!ARTIFACT_ACTIONS.has(action)) throw new Error('artifact_action_invalid');
  const source = payload && typeof payload === 'object' && payload.grant
    ? payload.grant
    : payload;
  if (!source || typeof source !== 'object' || Array.isArray(source)) {
    throw new Error('artifact_grant_invalid');
  }
  const grantId = typeof source.grant_id === 'string' ? source.grant_id.trim() : '';
  const fileToken = typeof source.file_token === 'string' ? source.file_token.trim() : '';
  if ((grantId && fileToken) || (!grantId && !fileToken)) {
    throw new Error('artifact_grant_invalid');
  }
  const opaque = grantId || fileToken;
  if (!OPAQUE_ARTIFACT_ID.test(opaque)) throw new Error('artifact_grant_invalid');
  return Object.freeze(grantId ? { grant_id: grantId } : { file_token: fileToken });
}

async function postArtifactAction(endpoint, body) {
  const targetUrl = `${BACKEND_BASE_URL}${endpoint}`;
  const response = await fetch(targetUrl, {
    method: 'POST',
    redirect: 'error',
    headers: {
      'Authorization': `Bearer ${API_TOKEN}`,
      'Content-Type': 'application/json',
      'Accept': 'application/json',
    },
    body: JSON.stringify(body),
  });
  if (response.redirected || response.url !== targetUrl) throw new Error('artifact_backend_redirect_blocked');
  const raw = await response.text();
  if (raw.length > ARTIFACT_RESPONSE_LIMIT) throw new Error('artifact_backend_response_too_large');
  let parsed;
  try {
    parsed = raw ? JSON.parse(raw) : {};
  } catch (_error) {
    throw new Error('artifact_backend_response_invalid');
  }
  if (!response.ok) {
    const detail = parsed && parsed.detail;
    const code = (detail && typeof detail === 'object' && detail.code) || parsed.code || 'artifact_grant_rejected';
    throw new Error(/^[A-Z0-9_:-]{2,80}$/i.test(String(code)) ? String(code) : 'artifact_grant_rejected');
  }
  return parsed;
}

function isLocalAbsoluteFilePath(rawPath) {
  if (typeof rawPath !== 'string' || !rawPath || rawPath.includes('\0')) return false;
  if (/^(?:\\\\|\/\/|\\\\[?.]\\)/.test(rawPath)) return false;
  if (/^(?:https?|file|ftp):/i.test(rawPath)) return false;
  return path.isAbsolute(rawPath);
}

function validateConsumedArtifact(consumed, action) {
  if (!consumed || typeof consumed !== 'object' || consumed.action && consumed.action !== action) {
    throw new Error('artifact_grant_mismatch');
  }
  const rawPath = consumed.path;
  if (!isLocalAbsoluteFilePath(rawPath)) throw new Error('artifact_path_invalid');
  const requested = path.resolve(rawPath);
  const stat = fs.lstatSync(requested);
  if (stat.isSymbolicLink() || !stat.isFile()) throw new Error('artifact_path_not_regular_file');
  const canonical = fs.realpathSync.native(requested);
  const samePath = process.platform === 'win32'
    ? canonical.toLowerCase() === requested.toLowerCase()
    : canonical === requested;
  if (!samePath) throw new Error('artifact_path_alias_rejected');
  const sizeBytes = Number(consumed.size_bytes);
  if (Number.isFinite(sizeBytes) && sizeBytes >= 0 && sizeBytes !== stat.size) {
    throw new Error('artifact_size_changed');
  }
  return {
    path: canonical,
    filename: path.basename(String(consumed.filename || canonical)),
    size_bytes: stat.size,
    fingerprint: consumed.fingerprint && typeof consumed.fingerprint === 'object'
      ? consumed.fingerprint
      : null,
  };
}

async function consumeArtifactAccess(payload, action) {
  const opaque = validateArtifactGrantPayload(payload, action);
  let grantId = opaque.grant_id;
  if (!grantId) {
    const issued = await postArtifactAction('/api/chat/artifact-file-action/issue', {
      file_token: opaque.file_token,
      action,
    });
    if (!issued || issued.action !== action || typeof issued.grant_id !== 'string') {
      throw new Error('artifact_grant_issue_invalid');
    }
    grantId = issued.grant_id;
  }
  const consumed = await postArtifactAction('/api/chat/artifact-file-action/consume', {
    grant_id: grantId,
    action,
  });
  return validateConsumedArtifact(consumed, action);
}

function expectedArtifactHash(expected) {
  if (!expected || typeof expected !== 'object') return '';
  if (typeof expected.sha256 === 'string') return expected.sha256.toLowerCase();
  if (expected.kind === 'sha256' && typeof expected.value === 'string') return expected.value.toLowerCase();
  return '';
}

async function copyArtifactFileAtomic(sourcePath, destinationPath, expected = {}, options = {}) {
  if (!isLocalAbsoluteFilePath(sourcePath) || !isLocalAbsoluteFilePath(destinationPath)) {
    throw new Error('artifact_copy_path_invalid');
  }
  const source = fs.realpathSync.native(path.resolve(sourcePath));
  const destination = path.resolve(destinationPath);
  const destinationParent = path.dirname(destination);
  const canonicalParent = fs.realpathSync.native(destinationParent);
  const sameParent = process.platform === 'win32'
    ? canonicalParent.toLowerCase() === path.resolve(destinationParent).toLowerCase()
    : canonicalParent === path.resolve(destinationParent);
  if (!sameParent || !isLocalAbsoluteFilePath(canonicalParent)) throw new Error('artifact_destination_alias_rejected');
  const partial = `${destination}.partial`;
  if (fs.existsSync(destination)) throw new Error('artifact_destination_exists');
  if (fs.existsSync(partial)) throw new Error('artifact_partial_exists');

  const sourceBefore = fs.statSync(source);
  if (!sourceBefore.isFile()) throw new Error('artifact_source_not_regular_file');
  const expectedSize = Number(expected && expected.size_bytes);
  if (Number.isFinite(expectedSize) && expectedSize >= 0 && expectedSize !== sourceBefore.size) {
    throw new Error('artifact_source_size_changed');
  }

  let ownsPartial = false;
  let partialHandle = null;
  try {
    const hasher = crypto.createHash('sha256');
    const reader = fs.createReadStream(source);
    reader.on('data', (chunk) => hasher.update(chunk));
    partialHandle = await fs.promises.open(partial, 'wx');
    ownsPartial = true;
    const writer = fs.createWriteStream(partial, { fd: partialHandle.fd, autoClose: false });
    if (options && options.signal) await pipeline(reader, writer, { signal: options.signal });
    else await pipeline(reader, writer);

    await partialHandle.sync();
    await partialHandle.close();
    partialHandle = null;

    const sourceAfter = fs.statSync(source);
    const copied = fs.statSync(partial);
    if (sourceAfter.size !== sourceBefore.size || sourceAfter.mtimeMs !== sourceBefore.mtimeMs || copied.size !== sourceBefore.size) {
      throw new Error('artifact_source_changed_during_copy');
    }
    const sha256 = hasher.digest('hex');
    const expectedHash = expectedArtifactHash(expected && expected.fingerprint ? expected.fingerprint : expected);
    if (expectedHash && expectedHash !== sha256) throw new Error('artifact_fingerprint_mismatch');

    await fs.promises.rename(partial, destination);
    ownsPartial = false;
    return { filename: path.basename(destination), size_bytes: copied.size, sha256 };
  } catch (error) {
    if (partialHandle) {
      try { await partialHandle.close(); } catch (_closeError) {}
    }
    if (ownsPartial) {
      try { await fs.promises.rm(partial, { force: true }); } catch (_cleanupError) {}
    }
    throw error;
  }
}

function artifactActionResult(error) {
  const message = error && error.message ? error.message : 'artifact_action_failed';
  writeDesktopLog('WARN', `artifact_action_failed=${String(message).slice(0, 240)}`);
  const safeCode = /^[A-Za-z0-9_:-]{2,120}$/.test(String(message))
    ? String(message)
    : 'artifact_action_failed';
  return { success: false, error: safeCode };
}

ipcMain.handle('artifact:open', async (event, payload = {}) => {
  assertTrustedIpcSender(event);
  try {
    const artifact = await consumeArtifactAccess(payload, 'open');
    const openError = await shell.openPath(artifact.path);
    if (openError) throw new Error(`artifact_open_failed: ${openError}`);
    return { success: true, filename: artifact.filename };
  } catch (error) {
    return artifactActionResult(error);
  }
});

ipcMain.handle('artifact:reveal', async (event, payload = {}) => {
  assertTrustedIpcSender(event);
  try {
    const artifact = await consumeArtifactAccess(payload, 'reveal');
    shell.showItemInFolder(artifact.path);
    return { success: true, filename: artifact.filename };
  } catch (error) {
    return artifactActionResult(error);
  }
});

ipcMain.handle('artifact:saveCopy', async (event, payload = {}) => {
  assertTrustedIpcSender(event);
  try {
    validateArtifactGrantPayload(payload, 'save_copy');
    const suggested = path.basename(String(payload.suggested_name || 'artifact-copy')) || 'artifact-copy';
    const win = getTargetWindow(event);
    const chosen = await dialog.showSaveDialog(win, {
      title: 'Save Artifact Copy',
      defaultPath: suggested,
      buttonLabel: 'Save Copy',
      properties: ['showOverwriteConfirmation'],
    });
    if (chosen.canceled || !chosen.filePath) return { success: false, canceled: true };
    if (!isLocalAbsoluteFilePath(chosen.filePath)) throw new Error('artifact_destination_invalid');
    if (fs.existsSync(chosen.filePath)) throw new Error('artifact_destination_exists_choose_new_name');

    const artifact = await consumeArtifactAccess(payload, 'save_copy');
    const copied = await copyArtifactFileAtomic(artifact.path, chosen.filePath, artifact);
    return { success: true, ...copied };
  } catch (error) {
    return artifactActionResult(error);
  }
});

// Native File Open Dialog
ipcMain.handle('dialog:openFile', async (event, options = {}) => {
  assertTrustedIpcSender(event);
  try {
    const win = getTargetWindow(event);
    const defaultFilters = [
      {
        name: 'Data Files',
        extensions: ['csv', 'xlsx', 'xls', 'parquet', 'json', 'sqlite', 'db', 'tsv', 'feather', 'arrow', 'txt'],
      },
      { name: 'All Files', extensions: ['*'] },
    ];

    const dialogOptions = {
      properties: ['openFile'],
      filters: defaultFilters,
      ...options,
    };

    const result = await dialog.showOpenDialog(win, dialogOptions);

    if (result.canceled || !result.filePaths || result.filePaths.length === 0) {
      return null;
    }

    const normalizedPaths = result.filePaths.map(p => path.normalize(p).replace(/\\/g, '/'));
    return normalizedPaths;
  } catch (err) {
    console.error('[Electron] Error executing dialog:openFile:', err);
    return null;
  }
});

// Native Directory Open Dialog for Workspace Agent
ipcMain.handle('dialog:openDirectory', async (event, options = {}) => {
  assertTrustedIpcSender(event);
  try {
    const win = getTargetWindow(event);
    const dialogOptions = {
      properties: ['openDirectory', 'createDirectory'],
      title: options.title || 'Select Workspace Directory for DataPilot Agent',
      defaultPath: options.defaultPath,
      ...options,
    };

    const result = await dialog.showOpenDialog(win, dialogOptions);
    if (result.canceled || !result.filePaths || result.filePaths.length === 0) {
      return null;
    }

    const normalizedPath = path.normalize(result.filePaths[0]).replace(/\\/g, '/');
    return normalizedPath;
  } catch (err) {
    console.error('[Electron] Error executing dialog:openDirectory:', err);
    return null;
  }
});

// Open external URL in default browser safely
const handleOpenExternal = (event, rawUrl) => {
  try {
    assertTrustedIpcSender(event);
    if (!rawUrl || typeof rawUrl !== 'string') return;
    const parsed = new URL(rawUrl);
    if (parsed.protocol === 'http:' || parsed.protocol === 'https:' || parsed.protocol === 'mailto:') {
      shell.openExternal(rawUrl);
    } else {
      console.warn(`[Electron] Blocked opening untrusted URL protocol: ${parsed.protocol}`);
    }
  } catch (err) {
    console.error(`[Electron] Invalid URL for open-external: ${rawUrl}`, err);
  }
};

ipcMain.on('open-external', handleOpenExternal);
ipcMain.on('shell:openExternal', handleOpenExternal);
ipcMain.handle('open-external', (event, url) => {
  handleOpenExternal(event, url);
  return true;
});

module.exports.__artifactTest = Object.freeze({
  validateArtifactGrantPayload,
  copyArtifactFileAtomic,
  isLocalAbsoluteFilePath,
  validateConsumedArtifact,
});

module.exports.__llmStartupTest = Object.freeze({
  getLlmConfigCandidatePaths,
  resolveConfiguredLlmProvider,
  ensureOllamaRunning,
});
