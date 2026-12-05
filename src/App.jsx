import React, { useState, useEffect, useCallback, useRef } from 'react';
import {
  FolderOpen, Terminal, Database, Brain, Lock,
  Code as CodeIcon, BarChart2, Layers, GitBranch, History, Play, Activity,
  PlugZap, Eraser, Shuffle, LineChart, BrainCircuit, BarChart3, Code2, Table,
  FileSpreadsheet, UploadCloud, CheckCircle2, ArrowRight, RefreshCw, Plus,
  AlertTriangle, Info, X, PanelRightOpen
} from 'lucide-react';

import './index.css';

// Components
import TitleBar from './components/TitleBar';
import TerminalHUD from './components/TerminalHUD';
import AICoPilot from './components/AICoPilot';
import Ribbon from './components/Ribbon';
import Sidebar from './components/Sidebar';
import DatasetManager from './components/DatasetManager';
import AnalysisGraph from './components/AnalysisGraph';
import CodePanel from './components/CodePanel';
import ResultPanel from './components/ResultPanel';
import ProductionPanel from './components/ProductionPanel';
import WorkflowHistory from './components/WorkflowHistory';
import DBConnectionModal from './components/DBConnectionModal';
import PlotZoomModal from './components/PlotZoomModal';
import DataPreview from './components/DataPreview';
import OperationPanel from './components/OperationPanel';
import DataScienceStudio from './components/DataScienceStudio';
import SqlStudio from './components/SqlStudio';
import ReportingStudio from './components/ReportingStudio';
import ReceiptsModal from './components/ReceiptsModal';
import { AppProvider, useWorkflow, useDatasets } from './state/AppContext';
import { API, getAuthHeaders, fetchApiToken, formatApiError } from './apiConfig';
import { logUserAction } from './utils/telemetry';
import { normalizeResponseContract, STATUS_TYPES, DECISION_TYPES } from './utils/responseContract';
import { createQueryPresentation } from './utils/queryResultPresentation';
import { streamCopilotRun, artifactDocToPresentation } from './utils/runStreamClient';
import { extractDatasetFilePathFromQuery } from './utils/datasetPathExtractor';

const DEFAULT_COPILOT_WIDTH = 440;
const MIN_COPILOT_WIDTH = 320;
const MAX_COPILOT_WIDTH = 900;

const clampCopilotWidth = (rawWidth) => {
  const viewportMax = typeof window !== 'undefined' && window.innerWidth
    ? Math.floor(window.innerWidth * 0.65)
    : MAX_COPILOT_WIDTH;
  const upperBound = Math.max(MIN_COPILOT_WIDTH, Math.min(MAX_COPILOT_WIDTH, viewportMax));
  const parsed = Number(rawWidth);
  if (!Number.isFinite(parsed) || parsed <= 0) {
    return Math.min(DEFAULT_COPILOT_WIDTH, upperBound);
  }
  return Math.round(Math.min(upperBound, Math.max(MIN_COPILOT_WIDTH, parsed)));
};

function AppContent() {
  const { state: workflowState, dispatch: workflowDispatch } = useWorkflow();
  const { state: datasetState, dispatch: datasetDispatch } = useDatasets();

  // Top navigation active module: 'home' | 'preview' | 'connect' | 'clean' | 'transform' | 'stats' | 'ml' | 'reports' | 'code'
  const [activeModule, setActiveModule] = useState('home');

  // Legacy state bridges
  const [activeDataset, setActiveDataset] = useState(null);
  const [schema, setSchema] = useState(null);
  const [rowCount, setRowCount] = useState(0);
  const [tableData, setTableData] = useState([]);
  const [datasetProfile, setDatasetProfile] = useState(null);
  // The desktop shell starts the local Python service after the renderer.  Keep
  // the initial state distinct from a real outage so the UI does not report a
  // false "Ollama Offline" error while that service is booting.
  const [engineStatus, setEngineStatus] = useState('starting');
  const [backendLifecycle, setBackendLifecycle] = useState(() => (
    typeof window !== 'undefined' && window.electron?.getBackendStatus ? 'starting' : 'unknown'
  ));
  const backendLifecycleRef = useRef(backendLifecycle);
  useEffect(() => {
    backendLifecycleRef.current = backendLifecycle;
  }, [backendLifecycle]);
  const [isSaving, setIsSaving] = useState(false);
  const [canUndo, setCanUndo] = useState(false);
  const [canRedo, setCanRedo] = useState(false);
  const [pipelineSteps, setPipelineSteps] = useState([]);
  const [theme, setTheme] = useState(() => localStorage.getItem('datapilot_theme') || 'dark');
  const [isRibbonCollapsed, setIsRibbonCollapsed] = useState(false);

  // Tab & Panel States
  const [leftTab, setLeftTab] = useState('datasets'); // 'datasets' | 'graph' | 'history'
  const [centerBottomTab, setCenterBottomTab] = useState('results'); // 'results' | 'terminal' | 'production'
  const [externalCodeToRun, setExternalCodeToRun] = useState(null);
  const [zoomedImage, setZoomedImage] = useState(null);
  const [isDbModalOpen, setIsDbModalOpen] = useState(false);
  const [folderPathPromptOpen, setFolderPathPromptOpen] = useState(false);
  const [manualFolderPath, setManualFolderPath] = useState('');
  const [folderPathError, setFolderPathError] = useState(null);
  const [isReceiptModalOpen, setIsReceiptModalOpen] = useState(false);
  const [activeReceipt, setActiveReceipt] = useState(null);
  const [appNotice, setAppNotice] = useState(null); // { type: 'error' | 'info', message: string }

  const handleOpenReceiptModal = (receiptData = null) => {
    setActiveReceipt(receiptData);
    setIsReceiptModalOpen(true);
  };

  const handleCloseReceiptModal = () => {
    setIsReceiptModalOpen(false);
  };
  const [workflows, setWorkflows] = useState([]);
  const [productionCheck, setProductionCheck] = useState(null);
  const [isProductionChecking, setIsProductionChecking] = useState(false);
  const [isProductionExecuting, setIsProductionExecuting] = useState(false);

  const [isLeftSidebarCollapsed, setIsLeftSidebarCollapsed] = useState(() => {
    return localStorage.getItem('datapilot_left_sidebar_collapsed') === 'true';
  });

  const toggleLeftSidebar = () => {
    setIsLeftSidebarCollapsed(prev => {
      const next = !prev;
      localStorage.setItem('datapilot_left_sidebar_collapsed', String(next));
      return next;
    });
  };

  const [copilotWidth, setCopilotWidth] = useState(() => {
    const saved = localStorage.getItem('datapilot_copilot_width');
    return saved ? clampCopilotWidth(saved) : clampCopilotWidth(DEFAULT_COPILOT_WIDTH);
  });
  const [isCopilotCollapsed, setIsCopilotCollapsed] = useState(() => {
    return localStorage.getItem('datapilot_copilot_collapsed') === 'true';
  });
  const [isResizingCopilot, setIsResizingCopilot] = useState(false);
  const copilotResizeCleanupRef = useRef(null);
  const activeStreamTokenRef = useRef(0);

  const toggleCopilotCollapsed = useCallback(() => {
    setIsCopilotCollapsed(prev => {
      const next = !prev;
      localStorage.setItem('datapilot_copilot_collapsed', String(next));
      return next;
    });
  }, []);

  useEffect(() => {
    localStorage.setItem('datapilot_copilot_width', String(copilotWidth));
  }, [copilotWidth]);

  useEffect(() => {
    const handleWindowResize = () => {
      setCopilotWidth(prev => clampCopilotWidth(prev));
    };
    window.addEventListener('resize', handleWindowResize);
    return () => {
      window.removeEventListener('resize', handleWindowResize);
      copilotResizeCleanupRef.current?.();
    };
  }, []);

  const handleCopilotResizeStart = useCallback((e) => {
    if (isCopilotCollapsed) return;
    if (e.button !== undefined && e.button !== 0) return;
    e.preventDefault();
    copilotResizeCleanupRef.current?.();

    const startX = e.clientX;
    const startWidth = copilotWidth;
    setIsResizingCopilot(true);
    const prevCursor = document.body.style.cursor;
    const prevUserSelect = document.body.style.userSelect;
    document.body.style.cursor = 'col-resize';
    document.body.style.userSelect = 'none';

    const onPointerMove = (moveEv) => {
      const delta = startX - moveEv.clientX;
      setCopilotWidth(clampCopilotWidth(startWidth + delta));
    };

    const stopResizing = () => {
      setIsResizingCopilot(false);
      document.body.style.cursor = prevCursor;
      document.body.style.userSelect = prevUserSelect;
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', stopResizing);
      window.removeEventListener('pointercancel', stopResizing);
      copilotResizeCleanupRef.current = null;
    };

    copilotResizeCleanupRef.current = stopResizing;
    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', stopResizing);
    window.addEventListener('pointercancel', stopResizing);
  }, [isCopilotCollapsed, copilotWidth]);

  // Theme Sync
  useEffect(() => {
    localStorage.setItem('datapilot_theme', theme);
  }, [theme]);
  const toggleTheme = () => setTheme(prev => (prev === 'dark' ? 'light' : 'dark'));

  // Auto-clear app notification toast
  useEffect(() => {
    if (!appNotice) return undefined;
    const timerId = setTimeout(() => setAppNotice(null), 7000);
    return () => clearTimeout(timerId);
  }, [appNotice]);

  // Global Keyboard Shortcuts
  useEffect(() => {
    const handleKeyDown = (e) => {
      // Allow Esc to close modals even if focused on an input
      if (e.key === 'Escape') {
        setIsDbModalOpen(false);
        setZoomedImage(null);
        setFolderPathPromptOpen(false);
        setFolderPathError(null);
        setAppNotice(null);
      }

      // Do not interfere with typing in input/textarea elements
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) {
        return;
      }

      if (e.ctrlKey && e.shiftKey) {
        switch (e.key.toLowerCase()) {
          case 'h':
            e.preventDefault();
            setActiveModule('home');
            break;
          case 'g':
            e.preventDefault();
            setActiveModule('preview');
            break;
          case 'c':
            e.preventDefault();
            setActiveModule('connect');
            break;
          case 'k':
            e.preventDefault();
            const chatInput = document.querySelector('input[placeholder*="Ask AI Data Scientist"]');
            if (chatInput) {
              chatInput.focus();
            }
            break;
          default:
            break;
        }
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  // Electron, rather than a guessed wall-clock timeout, owns the local
  // backend lifecycle. This keeps a real cold start distinct from a failure.
  useEffect(() => {
    const bridge = window.electron;
    if (!bridge?.getBackendStatus || !bridge?.onBackendStatusChange) return undefined;
    let active = true;
    const applyLifecycle = (status) => {
      if (!active || !status) return;
      backendLifecycleRef.current = status;
      setBackendLifecycle(status);
    };
    bridge.getBackendStatus()
      .then((status) => applyLifecycle(status))
      .catch(() => applyLifecycle('failed'));
    const unsubscribe = bridge.onBackendStatusChange((status) => {
      applyLifecycle(status);
    });
    return () => {
      active = false;
      unsubscribe();
    };
  }, []);

  // 1. Health Check Polling (Adaptive interval for fast startup detection)
  useEffect(() => {
    let isMounted = true;
    let timerId = null;
    let isChecking = false;
    let nextDelayMs = 800;

    const scheduleNext = (delayMs) => {
      nextDelayMs = delayMs;
      if (!isMounted) return;
      if (timerId) clearTimeout(timerId);
      timerId = setTimeout(checkHealth, delayMs);
    };

    const reportUnavailable = (statusCode = 'offline') => {
      const isStarting = backendLifecycleRef.current === 'starting';
      setEngineStatus(isStarting ? 'starting' : statusCode);
      workflowDispatch({
        type: 'SET_OLLAMA_STATUS',
        payload: {
          available: false,
          status: {
            online: false,
            phase: isStarting ? 'starting' : 'unavailable',
            model: isStarting ? '' : 'unavailable'
          }
        }
      });
    };

    const checkHealth = async () => {
      if (!isMounted || isChecking) return;
      if (typeof document !== 'undefined' && document.hidden) {
        scheduleNext(nextDelayMs);
        return;
      }
      isChecking = true;
      try {
        const headers = getAuthHeaders();
        const r = await fetch(`${API}/health`, { headers });
        if (!isMounted) return;
        if (r.ok) {
          const data = await r.json();
          if (!isMounted) return;
          setEngineStatus('connected');
          backendLifecycleRef.current = 'ready';
          setBackendLifecycle('ready');
          const isPlannerReady = Boolean(data.status === 'online' || data.intent_planner_ready || data.model_ready || data.model_gateway_status?.is_available);
          workflowDispatch({
            type: 'SET_OLLAMA_STATUS',
            payload: {
              available: isPlannerReady,
              status: {
                online: isPlannerReady,
                phase: isPlannerReady ? 'ready' : 'unavailable',
                model: data.configured_model || data.ollama_status?.model || 'qwen2.5:7b-instruct'
              }
            }
          });
          scheduleNext(15000);
        } else {
          reportUnavailable('disconnected');
          scheduleNext(800);
        }
      } catch {
        if (!isMounted) return;
        reportUnavailable('offline');
        scheduleNext(800);
      } finally {
        isChecking = false;
      }
    };

    const handleVisibilityChange = () => {
      if (typeof document !== 'undefined' && !document.hidden && isMounted) {
        if (timerId) {
          clearTimeout(timerId);
          timerId = null;
        }
        checkHealth();
      }
    };

    if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
      document.addEventListener('visibilitychange', handleVisibilityChange);
    }

    checkHealth();
    return () => {
      isMounted = false;
      if (timerId) clearTimeout(timerId);
      if (typeof document !== 'undefined' && typeof document.removeEventListener === 'function') {
        document.removeEventListener('visibilitychange', handleVisibilityChange);
      }
    };
  }, [workflowDispatch]);

  // Fetch Table Preview Data
  const fetchTableData = useCallback(async (datasetId = null) => {
    try {
      const query = datasetId ? `?limit=100&dataset_id=${encodeURIComponent(datasetId)}` : '?limit=100';
      const res = await fetch(`${API}/api/datasets/data${query}`, { headers: getAuthHeaders() });
      if (res.ok) {
        const data = await res.json();
        const rows = data.rows || data.data || [];
        setTableData(rows);
        if (data.profile) {
          setDatasetProfile(data.profile);
        }
      }
    } catch (err) {
      console.warn('Could not fetch table preview data:', err);
    }
  }, []);

  // Fetch Dataset Profile
  const fetchDatasetProfile = useCallback(async (datasetId = null) => {
    try {
      const query = datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : '';
      const res = await fetch(`${API}/api/datasets/profile${query}`, { headers: getAuthHeaders() });
      if (res.ok) {
        const prof = await res.json();
        setDatasetProfile(prof);
        return prof;
      }
    } catch (err) {
      console.warn('Could not fetch dataset profile:', err);
    }
    return null;
  }, []);

  // 2. Initial Dataset Hydration & Refresh
  const fetchDatasets = useCallback(async () => {
    try {
      const res = await fetch(`${API}/api/datasets`, { headers: getAuthHeaders() });
      if (res.ok) {
        const list = await res.json();
        if (Array.isArray(list) && list.length > 0) {
          datasetDispatch({ type: 'SET_DATASETS', payload: list });
          const activeEntry = list.find(d => d.is_active) || list[0];
          if (activeEntry) {
            const id = activeEntry.dataset_id || activeEntry.id;
            let fullCols = activeEntry.columns || [];
            let fullRowCount = activeEntry.row_count ?? activeEntry.rowCount ?? 0;
            try {
              const fullDsRes = await fetch(`${API}/api/datasets/${id}`, { headers: getAuthHeaders() });
              if (fullDsRes.ok) {
                const fullDs = await fullDsRes.json();
                fullCols = fullDs.columns || fullCols;
                fullRowCount = fullDs.row_count ?? fullRowCount;
              }
            } catch (fetchErr) {}

            const ds = {
              id,
              name: activeEntry.name,
              rowCount: fullRowCount,
              colCount: Array.isArray(fullCols) ? fullCols.length : Object.keys(fullCols || {}).length,
              columns: fullCols,
              loadedAt: activeEntry.loaded_at
            };
            setActiveDataset(ds);
            setSchema(fullCols);
            setRowCount(fullRowCount);
            fetchTableData(id);
            fetchDatasetProfile(id);
          }
        }
      }
    } catch (e) {
      console.warn('Dataset hydration skipped/failed:', e);
    }
  }, [datasetDispatch, fetchTableData, fetchDatasetProfile]);

  const fetchWorkflows = useCallback(async () => {
    try {
      const res = await fetch(`${API}/api/workflows`, { headers: getAuthHeaders() });
      if (!res.ok) return;
      const data = await res.json();
      setWorkflows(Array.isArray(data) ? data : []);
    } catch (err) {
      console.warn('Workflow history could not be loaded:', err);
    }
  }, []);

  useEffect(() => {
    if (engineStatus === 'connected') {
      fetchDatasets();
      fetchWorkflows();
    }
  }, [engineStatus, fetchDatasets, fetchWorkflows]);

  // 3. Dataset Hydration & Connection Handler
  const hydrateConnectedDataset = useCallback((data, { fallbackName = 'Dataset', fallbackFormat = 'csv' } = {}) => {
    if (!data) return null;
    const rowCnt = data.total_rows ?? data.row_count ?? data.rows ?? data.rowCount ?? 0;
    const colList = data.schema || data.columns || [];
    const colCount = data.column_count ?? data.col_count ?? data.colCount ?? (Array.isArray(colList) ? colList.length : Object.keys(colList || {}).length);
    const dsId = data.dataset_id || data.id || `ds_${Date.now()}`;

    const ds = {
      id: dsId,
      dataset_id: dsId,
      name: data.name || fallbackName,
      rowCount: rowCnt,
      colCount,
      columns: colList,
      schema: colList,
      domain: data.estimated_domain || data.domain || null,
      format: data.format || fallbackFormat,
      loadedAt: Date.now()
    };

    logUserAction('DATASET_LOADED', { name: ds.name, rows: rowCnt, columns: colCount, format: ds.format });

    setAppNotice(null);
    datasetDispatch({ type: 'ADD_DATASET', payload: ds });
    datasetDispatch({ type: 'SET_ACTIVE', payload: ds.id });
    setActiveDataset(ds);
    setSchema(colList);
    setRowCount(rowCnt);
    if (data.profile_summary) {
      setDatasetProfile(data.profile_summary);
    } else {
      fetchDatasetProfile(dsId);
    }
    fetchTableData(dsId);
    return ds;
  }, [datasetDispatch, fetchDatasetProfile, fetchTableData]);

  const handleConnect = async (rawInput) => {
    if (engineStatus !== 'connected') {
      const isStarting = engineStatus === 'starting';
      const stateMessage = isStarting
        ? 'DataPilot local service is still starting. Please wait until the AI Brain shows Online, then connect the dataset.'
        : 'DataPilot local service is unavailable. Restart the desktop app and wait for the AI Brain to show Online before connecting a dataset.';
      setAppNotice({ type: isStarting ? 'info' : 'error', message: stateMessage });
      return;
    }
    setAppNotice(null);
    try {
      await fetchApiToken();

      // Defensive unwrapping if rawInput is array or string
      const fileInput = Array.isArray(rawInput) ? rawInput[0] : rawInput;
      if (!fileInput) return;

      let data = null;
      let lastErrMsg = '';
      const isString = typeof fileInput === 'string';
      const filePath = isString ? fileInput : (fileInput?.path || null);
      const isFakePath = filePath && filePath.includes('fakepath');
      const isDesktopRuntime = Boolean(window.electron?.openFile);

      // Dynamically infer source_type from extension
      const pathOrName = filePath || fileInput?.name || '';
      const ext = pathOrName.split('.').pop()?.toLowerCase();
      const sourceTypeMap = {
        csv: 'csv', xlsx: 'excel', xls: 'excel', json: 'json',
        parquet: 'parquet', pq: 'parquet', sqlite: 'sqlite', db: 'sqlite'
      };
      const sourceType = sourceTypeMap[ext] || 'csv';

      // 1. Try file_path connection if it's a real desktop string path and not fakepath
      let resolvedFileName = '';
      if (filePath && !isFakePath) {
        try {
          const authorizationRes = await fetch(`${API}/api/datasets/authorize-source`, {
            method: 'POST',
            headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
            body: JSON.stringify({ file_path: filePath }),
          });
          if (!authorizationRes.ok) {
            const errJson = await authorizationRes.json().catch(() => null);
            throw new Error(formatApiError(errJson, authorizationRes.status) || 'Source authorization failed');
          }
          const authorization = await authorizationRes.json();
          const targetPath = authorization.resolved_file_path || filePath;
          resolvedFileName = authorization.safe_display_path || targetPath.split(/[/\\]/).pop();
          const targetExt = targetPath.split('.').pop()?.toLowerCase();
          const targetSourceType = sourceTypeMap[targetExt] || sourceType;

          const res = await fetch(`${API}/api/datasets/connect`, {
            method: 'POST',
            headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
            body: JSON.stringify({
              file_path: targetPath,
              source_type: targetSourceType,
              source_authorization: authorization.source_authorization,
            }),
          });
          if (res.ok) {
            data = await res.json();
          } else {
            const errJson = await res.json().catch(() => null);
            lastErrMsg = formatApiError(errJson, res.status) || lastErrMsg;
          }
        } catch (pathErr) {
          lastErrMsg = pathErr?.message || 'Source-native path connection failed';
        }
      }

      // Browser clients can explicitly upload a File; desktop selections always stay source-native.
      if (!data && !isDesktopRuntime && !isString && fileInput) {
        try {
          const formData = new FormData();
          formData.append('file', fileInput);
          const res = await fetch(`${API}/api/datasets/upload`, {
            method: 'POST',
            headers: getAuthHeaders(),
            body: formData,
          });
          if (res.ok) {
            data = await res.json();
          } else {
            const errJson = await res.json().catch(() => null);
            lastErrMsg = formatApiError(errJson, res.status) || lastErrMsg;
          }
        } catch (uploadErr) {
          lastErrMsg = uploadErr?.message || 'Network error during file upload';
        }
      }

      if (!data) {
        throw new Error(lastErrMsg || 'Dataset file could not be read or found on backend. Please try selecting a valid CSV/Excel file.');
      }

      const fileName = typeof fileInput === 'string'
        ? (resolvedFileName || fileInput.split(/[/\\]/).pop())
        : (fileInput?.name || data.name || 'Dataset');
      hydrateConnectedDataset(data, { fallbackName: fileName, fallbackFormat: sourceType });
    } catch (err) {
      logUserAction('DATASET_LOAD_FAILED', { error: err.message });
      setAppNotice({ type: 'error', message: `Dataset Connection Failed: ${err.message}` });
    }
  };

  const handleDisconnect = async (id) => {
    logUserAction('DATASET_DISCONNECTED', { id });
    datasetDispatch({ type: 'REMOVE_DATASET', payload: id });
    try {
      await fetch(`${API}/api/datasets/${id}`, {
        method: 'DELETE',
        headers: getAuthHeaders()
      });
    } catch (e) {}

    const remaining = datasetState.datasets.filter(d => d.id !== id && d.dataset_id !== id);
    if (datasetState.activeDatasetId === id) {
      if (remaining.length > 0) {
        const nextDs = remaining[0];
        const nextId = nextDs.id || nextDs.dataset_id;
        handleSetActive(nextId);
      } else {
        datasetDispatch({ type: 'SET_ACTIVE', payload: null });
        setActiveDataset(null);
        setSchema(null);
        setRowCount(0);
        setTableData([]);
        setDatasetProfile(null);
      }
    }
  };

  const handleSetActive = async (id) => {
    datasetDispatch({ type: 'SET_ACTIVE', payload: id });
    const ds = datasetState.datasets.find(d => d.id === id || d.dataset_id === id);
    if (ds) {
      logUserAction('DATASET_ACTIVATED', { id, name: ds.name, rows: ds.rowCount ?? ds.row_count });
      let cols = ds.columns || ds.schema || [];
      if ((!cols || cols.length === 0) && id) {
        try {
          const res = await fetch(`${API}/api/datasets/${id}`, { headers: getAuthHeaders() });
          if (res.ok) {
            const data = await res.json();
            cols = data.columns || [];
            ds.columns = cols;
          }
        } catch (err) {}
      }
      setActiveDataset(ds);
      setSchema(cols);
      setRowCount(ds.rowCount ?? ds.row_count ?? 0);
      setDatasetProfile(null);
      fetchTableData(id);
      fetchDatasetProfile(id);
    }

    try {
      await fetch(`${API}/api/datasets/${id}/activate`, {
        method: 'POST',
        headers: getAuthHeaders()
      });
    } catch (e) {}
  };

  // Operations Lifecycle Handlers
  const handleOperationApplied = async (result) => {
    if (result) {
      if (result.row_count !== undefined) setRowCount(result.row_count);
      if (result.schema) setSchema(result.schema);
      if (result.columns) setSchema(result.columns);
      if (result.pipeline_steps) setPipelineSteps(result.pipeline_steps);
      setCanUndo(true);
      setCanRedo(false);
      const activeId = result.dataset_id || datasetState.activeDatasetId;
      await fetchTableData(activeId);
      if (result.profile_summary) {
        setDatasetProfile(result.profile_summary);
      } else {
        await fetchDatasetProfile(activeId);
      }
      try {
        await fetchDatasets();
      } catch (e) {}
    }
  };

  const handleUndo = () => {
    console.info('Undo is quarantined until Phase 8 workflow state rollback.');
  };

  const handleRedo = () => {
    console.info('Redo is quarantined until Phase 8 workflow state rollback.');
  };

  const handleSaveFile = async () => {
    if (!activeDataset) return;
    logUserAction('EXPORT_CSV_CLICKED', { dataset: activeDataset.name });
    setAppNotice(null);
    setIsSaving(true);
    try {
      const activeId = datasetState.activeDatasetId;
      const datasetQuery = activeId ? `?limit=10000&dataset_id=${encodeURIComponent(activeId)}` : '?limit=10000';
      const expRes = await fetch(`${API}/api/datasets/data${datasetQuery}`, { headers: getAuthHeaders() });
      if (expRes.ok) {
        const d = await expRes.json();
        const rows = d.rows || d.data || [];
        if (rows.length > 0) {
          const cols = Object.keys(rows[0]).filter(c => c !== '_row_idx');
          const csvContent = [
            cols.join(','),
            ...rows.map(r => cols.map(c => `"${String(r[c] ?? '').replace(/"/g, '""')}"`).join(','))
          ].join('\n');
          const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
          const url = URL.createObjectURL(blob);
          const a = document.createElement('a');
          a.href = url;
          a.download = `datapilot_${activeDataset.name || 'export.csv'}`;
          document.body.appendChild(a);
          a.click();
          document.body.removeChild(a);
          URL.revokeObjectURL(url);
        } else {
          setAppNotice({ type: 'info', message: 'No rows available to export.' });
        }
      } else {
        const errJson = await expRes.json().catch(() => null);
        setAppNotice({
          type: 'error',
          message: formatApiError(errJson, expRes.status) || `Dataset export failed (HTTP ${expRes.status}).`
        });
      }
    } catch (err) {
      console.error('Export failed:', err);
      setAppNotice({ type: 'error', message: `Dataset export failed: ${err.message}` });
    } finally {
      setIsSaving(false);
    }
  };

  const handleRunCodeSnippet = (code) => {
    if (!code) return;
    logUserAction('RUN_CODE_SNIPPET', { code_length: code.length });
    setExternalCodeToRun({ code, timestamp: Date.now() });
    setCenterBottomTab('terminal');
  };

  // 4. Workflow Graph Polling & Execution Loop
  const startGraphPolling = useCallback((workflowId) => {
    const poll = async () => {
      try {
        const res = await fetch(`${API}/api/graph/${workflowId}/state`, { headers: getAuthHeaders() });
        if (res.ok) {
          const data = await res.json();
          workflowDispatch({ type: 'SET_GRAPH', payload: data });
          if (data.phase === 'SUCCEEDED' || data.phase === 'CODE_GENERATION') {
            workflowDispatch({ type: 'SET_PHASE', payload: 'coding' });
            handleGenerateCode(workflowId);
          } else if (data.phase === 'EXECUTING' || data.phase === 'PENDING') {
            setTimeout(poll, 2000);
          }
        }
      } catch (err) {
        console.error('Graph polling error:', err);
      }
    };
    poll();
  }, [workflowDispatch]);

  const handleAddMessage = useCallback((msg) => {
    workflowDispatch({ type: 'ADD_MESSAGE', payload: msg });
  }, [workflowDispatch]);

  const handlePatchMessage = useCallback((idOrIndex, patch) => {
    const payload = typeof idOrIndex === 'number' ? { index: idOrIndex, patch } : { id: idOrIndex, patch };
    workflowDispatch({ type: 'PATCH_MESSAGE', payload });
  }, [workflowDispatch]);

  const handleReplaceMessages = useCallback((msgs) => {
    workflowDispatch({ type: 'SET_MESSAGES', payload: Array.isArray(msgs) ? msgs : [] });
  }, [workflowDispatch]);

  const hasRichPresentation = (pres) => Boolean(
    pres && (
      (Array.isArray(pres.output_tables) && pres.output_tables.length > 0) ||
      pres.plot_image ||
      pres.plotly_spec ||
      pres.echarts_option ||
      pres.html_sandbox ||
      pres.diff ||
      pres.document_preview ||
      pres.web_search ||
      pres.web_page ||
      pres.command_output ||
      pres.python_result ||
      pres.system_info ||
      pres.reconciliation_report ||
      (Array.isArray(pres.display_bundle) && pres.display_bundle.length > 0) ||
      pres.download_url ||
      Object.keys(pres.metrics || {}).length > 0 ||
      pres.unsupported
    )
  );

  const handleOpenArtifact = async (
    artifactId,
    { autoSwitch = true, expectedStreamToken = null, canvasOrder = null } = {}
  ) => {
    if (!artifactId) return null;
    const isStaleStream = () => (
      expectedStreamToken !== null && activeStreamTokenRef.current !== expectedStreamToken
    );
    if (isStaleStream()) return null;
    try {
      const res = await fetch(`${API}/api/artifacts/${encodeURIComponent(artifactId)}`, {
        headers: getAuthHeaders()
      });
      if (isStaleStream()) return null;
      if (!res.ok) {
        const existingLocal = (workflowState.artifacts || []).find(
          (item) => item && (item.artifact_id === artifactId || item.request_id === artifactId)
        ) || (workflowState.executionRecord?.request_id === artifactId ? workflowState.executionRecord : null);
        if (existingLocal) {
          workflowDispatch({ type: 'SET_EXECUTION', payload: existingLocal });
          if (autoSwitch) setCenterBottomTab('results');
          return existingLocal;
        }
        return null;
      }
      const doc = await res.json();
      if (isStaleStream()) return null;
      const rawPresentation = artifactDocToPresentation(doc);
      const numericCanvasOrder = Number(canvasOrder);
      const pres = rawPresentation && Number.isFinite(numericCanvasOrder)
        ? { ...rawPresentation, canvas_order: numericCanvasOrder }
        : rawPresentation;
      if (!pres) return null;

      // Governed reports live in the Reporting Studio module, not the Results panel.
      if (pres.artifact_type === 'report' || pres.report || pres.report_url) {
        if (autoSwitch) setActiveModule('reports');
        return pres;
      }

      // Receipt artifacts open the cryptographic Receipts modal (fetch canonical receipt by id).
      if (pres.artifact_type === 'receipt' && pres.receipt_id) {
        const rres = await fetch(`${API}/api/receipts/${encodeURIComponent(pres.receipt_id)}`, {
          headers: getAuthHeaders()
        });
        if (isStaleStream()) return null;
        if (rres.ok) {
          const receipt = await rres.json();
          if (autoSwitch) handleOpenReceiptModal(receipt);
          return pres;
        }
      }

      if (pres.reproducible_code && (autoSwitch || centerBottomTab === 'code')) {
        workflowDispatch({ type: 'SET_CODE', payload: { code: pres.reproducible_code } });
      }
      if (hasRichPresentation(pres)) {
        workflowDispatch({ type: 'APPEND_ARTIFACT', payload: pres });
        workflowDispatch({ type: 'SET_EXECUTION', payload: pres });
        if (autoSwitch) setCenterBottomTab('results');
      }
      return pres;
    } catch (err) {
      console.warn('Failed to fetch artifact:', err);
      return null;
    }
  };

  const [datasetVersionState, setDatasetVersionState] = useState(null);

  const fetchDatasetVersions = async (dsId) => {
    if (!dsId) {
      setDatasetVersionState(null);
      return null;
    }
    try {
      const res = await fetch(`${API}/api/datasets/${encodeURIComponent(dsId)}/versions`, { headers: getAuthHeaders() });
      if (!res.ok) return null;
      const data = await res.json();
      setDatasetVersionState(data);
      return data;
    } catch {
      return null;
    }
  };

  const handleUndoDataset = async () => {
    const dsId = datasetState?.activeDatasetId || activeDataset?.dataset_id || activeDataset?.id;
    if (!dsId) return null;
    const res = await fetch(`${API}/api/datasets/${encodeURIComponent(dsId)}/undo`, {
      method: 'POST',
      headers: getAuthHeaders({ 'Content-Type': 'application/json' })
    });
    if (res.ok) {
      const data = await res.json();
      setDatasetVersionState(data);
      fetchTableData(dsId);
      fetchDatasetProfile(dsId);
      return data;
    }
    return null;
  };

  const handleRedoDataset = async () => {
    const dsId = datasetState?.activeDatasetId || activeDataset?.dataset_id || activeDataset?.id;
    if (!dsId) return null;
    const res = await fetch(`${API}/api/datasets/${encodeURIComponent(dsId)}/redo`, {
      method: 'POST',
      headers: getAuthHeaders({ 'Content-Type': 'application/json' })
    });
    if (res.ok) {
      const data = await res.json();
      setDatasetVersionState(data);
      fetchTableData(dsId);
      fetchDatasetProfile(dsId);
      return data;
    }
    return null;
  };

  const handleCancelRun = async (runId) => {
    if (!runId) return null;
    const res = await fetch(`${API}/api/runs/${encodeURIComponent(runId)}/cancel`, {
      method: 'POST',
      headers: getAuthHeaders({ 'Content-Type': 'application/json' })
    });
    return res.ok ? res.json() : null;
  };

  const handleSubmitQuery = async (queryOrPayload, requestedMode = 'act') => {
    const submissionStreamToken = activeStreamTokenRef.current + 1;
    activeStreamTokenRef.current = submissionStreamToken;
    const structuredPayload = queryOrPayload && typeof queryOrPayload === 'object' ? queryOrPayload : null;
    const query = structuredPayload?.query ?? queryOrPayload;
    const mode = structuredPayload?.mode ?? requestedMode;
    const activeDsId = datasetState?.activeDatasetId || activeDataset?.dataset_id || activeDataset?.id || null;
    logUserAction('USER_QUERY_SUBMITTED', { query, mode, active_dataset: activeDataset?.name, dataset_id: activeDsId, active_module: activeModule });
    workflowDispatch({ type: 'SET_QUERY', payload: query });
    workflowDispatch({ type: 'SET_PHASE', payload: 'PLANNING' });

    const recentHistory = (workflowState?.messages || [])
      .slice(-6)
      .map(m => ({ role: m.sender === 'user' ? 'user' : 'assistant', content: m.text || m.content || '' }));

    const contextPayload = {
      active_module: activeModule || 'home',
      dataset_id: activeDsId,
      selected_columns: datasetState?.selectedColumns || [],
      filters: datasetState?.activeFilters || []
    };

    let sourceAuth = structuredPayload?.source_authorization || null;
    const candidateDatasetPath = !sourceAuth ? extractDatasetFilePathFromQuery(query) : null;
    if (candidateDatasetPath) {
      try {
        const authRes = await fetch(`${API}/api/datasets/authorize-source`, {
          method: 'POST',
          headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
          body: JSON.stringify({ file_path: candidateDatasetPath })
        });
        if (authRes.ok) {
          const authData = await authRes.json();
          sourceAuth = authData.source_authorization;
        }
      } catch (err) {
        console.warn('Auto source authorization failed:', err);
      }
    }

    try {
      if (!structuredPayload?.plan_id && typeof structuredPayload?.onStreamEvent === 'function') {
        const streamBody = {
          query,
          mode,
          ...(sourceAuth ? { source_authorization: sourceAuth } : {}),
          ...(structuredPayload?.model ? { model: structuredPayload.model } : {}),
          ...(structuredPayload?.approval_id ? { approval_id: structuredPayload.approval_id } : {}),
          ...(Array.isArray(structuredPayload?.approved_tool_calls) && structuredPayload.approved_tool_calls.length > 0
            ? { approved_tool_calls: structuredPayload.approved_tool_calls }
            : {}),
          ...(Array.isArray(structuredPayload?.context_references) && structuredPayload.context_references.length > 0
            ? { context_references: structuredPayload.context_references }
            : {}),
          dataset_id: activeDsId,
          conversation_history: structuredPayload?.conversation_history || recentHistory,
          context: contextPayload
        };
        const finalStreamPayload = await streamCopilotRun({
          apiBase: API,
          headers: getAuthHeaders(),
          body: streamBody,
          signal: structuredPayload.signal,
          onEvent: (ev) => {
            if (ev.type === 'run_started') {
              workflowDispatch({ type: 'CLEAR_ARTIFACTS' });
              workflowDispatch({ type: 'SET_PHASE', payload: 'PLANNING' });
            } else if (ev.type === 'tool_call_started') workflowDispatch({ type: 'SET_PHASE', payload: 'EXECUTING' });
            else if (ev.type === 'artifact_created' && ev.artifact_id) {
              handleOpenArtifact(ev.artifact_id, {
                autoSwitch: activeModule === 'home' && centerBottomTab === 'results',
                expectedStreamToken: submissionStreamToken,
                canvasOrder: ev.seq ?? ev.payload?.seq ?? null,
              });
            } else if (ev.type === 'run_completed') {
              workflowDispatch({ type: 'SET_ERROR', payload: null });
              workflowDispatch({ type: 'SET_PHASE', payload: 'SUCCEEDED' });
              if (ev.payload?.version_history) {
                setDatasetVersionState(ev.payload.version_history);
                if (ev.payload?.mutated_dataset_id) {
                  fetchTableData(ev.payload.mutated_dataset_id);
                  fetchDatasetProfile(ev.payload.mutated_dataset_id);
                }
              } else if (activeDsId) {
                fetchDatasetVersions(activeDsId);
              }
            } else if (ev.type === 'run_cancelled') {
              workflowDispatch({ type: 'SET_PHASE', payload: 'CANCELLED' });
            } else if (ev.type === 'step_failed') {
              workflowDispatch({ type: 'SET_ERROR', payload: ev.payload?.error_message || ev.payload?.error || 'Execution failed' });
              workflowDispatch({ type: 'SET_PHASE', payload: 'FAILED' });
            }
            structuredPayload.onStreamEvent(ev);
          }
        });
        return finalStreamPayload;
      }

      const res = await fetch(`${API}/api/chat`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({
          query,
          mode,
          ...(sourceAuth ? { source_authorization: sourceAuth } : {}),
          ...(structuredPayload?.plan_id ? { plan_id: structuredPayload.plan_id } : {}),
          ...(structuredPayload?.plan_version ? { plan_version: structuredPayload.plan_version } : {}),
          ...(structuredPayload?.approval ? { approval: true } : {}),
          ...(structuredPayload?.model ? { model: structuredPayload.model } : {}),
          ...(structuredPayload?.approval_id ? { approval_id: structuredPayload.approval_id } : {}),
          ...(Array.isArray(structuredPayload?.approved_tool_calls) && structuredPayload.approved_tool_calls.length > 0
            ? { approved_tool_calls: structuredPayload.approved_tool_calls }
            : {}),
          ...(Array.isArray(structuredPayload?.context_references) && structuredPayload.context_references.length > 0
            ? { context_references: structuredPayload.context_references }
            : {}),
          dataset_id: activeDsId,
          conversation_history: structuredPayload?.conversation_history || recentHistory,
          context: contextPayload
        })
      });

      const rawBody = await res.json().catch(() => null);
      const payload = (rawBody && typeof rawBody.detail === 'object' && rawBody.detail !== null)
        ? rawBody.detail
        : ((rawBody && typeof rawBody.message === 'object' && rawBody.message !== null)
          ? rawBody.message
          : (rawBody || {}));

      const normalized = normalizeResponseContract(payload);
      const statusVal = normalized.status || (res.ok ? STATUS_TYPES.SUCCEEDED : STATUS_TYPES.FAILED);
      const decisionVal = normalized.decision || (statusVal === STATUS_TYPES.SUCCEEDED ? DECISION_TYPES.EXECUTE : DECISION_TYPES.FAILED);

      if (
        statusVal === STATUS_TYPES.NEEDS_CLARIFICATION ||
        decisionVal === DECISION_TYPES.CLARIFY ||
        payload.status === 'NEEDS_CLARIFICATION' ||
        payload.decision === 'clarify' ||
        payload.error?.code === 'CLARIFICATION_REQUIRED' ||
        payload.error?.code === 'AMBIGUOUS_INTENT' ||
        payload.error?.code === 'AMBIGUOUS_COLUMN'
      ) {
        const clarificationError = normalized.error || payload.error || {
          code: 'CLARIFICATION_REQUIRED',
          message: normalized.clarification || payload.clarification || 'More information is required before this analysis can run.',
          phase: payload.phase || 'PLAN_VALIDATION',
          stage: 'PLAN_VALIDATION'
        };
        const clarificationMessage = normalized.clarification || payload.clarification || clarificationError.message || 'More information is required.';
        const candidateCols = normalized.candidateColumns || payload.candidate_columns || clarificationError.candidate_columns || [];

        workflowDispatch({ type: 'SET_CLARIFICATION', payload: {
          message: clarificationMessage,
          candidate_columns: candidateCols,
          options: clarificationError.suggested_options || payload.suggested_options || []
        }});
        workflowDispatch({ type: 'SET_ERROR', payload: clarificationMessage });
        workflowDispatch({ type: 'SET_PHASE', payload: payload.phase || 'PLAN_VALIDATION' });
        workflowDispatch({
          type: 'SET_EXECUTION',
          payload: {
            status: STATUS_TYPES.NEEDS_CLARIFICATION,
            decision: DECISION_TYPES.CLARIFY,
            output: null,
            error: clarificationError,
            artifacts: { clarification: clarificationMessage }
          }
        });
        return {
          ...payload,
          status: STATUS_TYPES.NEEDS_CLARIFICATION,
          decision: DECISION_TYPES.CLARIFY,
          clarification: clarificationMessage,
          candidate_columns: candidateCols,
          slot_filling: payload.slot_filling || normalized.slotFilling || null
        };
      }

      if (decisionVal === DECISION_TYPES.CONVERSE || decisionVal === 'converse') {
        workflowDispatch({ type: 'SET_ERROR', payload: null });
        workflowDispatch({ type: 'SET_PHASE', payload: 'SUCCEEDED' });
        return payload;
      }

      if (
        decisionVal === DECISION_TYPES.PLAN ||
        statusVal === STATUS_TYPES.PLANNED ||
        statusVal === STATUS_TYPES.NEEDS_REVIEW
      ) {
        workflowDispatch({ type: 'SET_ERROR', payload: null });
        workflowDispatch({ type: 'SET_PHASE', payload: payload.phase || 'PLAN_VALIDATION' });
        workflowDispatch({
          type: 'SET_EXECUTION',
          payload: {
            status: statusVal,
            decision: DECISION_TYPES.PLAN,
            output: null,
            error: null,
            artifacts: { plan: normalized.plan || payload.plan || null }
          }
        });
        return payload;
      }

      if (statusVal === STATUS_TYPES.UNSUPPORTED || decisionVal === DECISION_TYPES.UNSUPPORTED || statusVal === STATUS_TYPES.UNSAFE || decisionVal === DECISION_TYPES.UNSAFE) {
        const nonExecError = normalized.error || {
          code: statusVal === STATUS_TYPES.UNSUPPORTED ? 'UNSUPPORTED_OPERATION' : 'UNSAFE_PLAN',
          message: normalized.error?.message || (statusVal === STATUS_TYPES.UNSUPPORTED ? 'This analytical request is currently unsupported.' : 'This analytical request is scientifically invalid or unsafe.'),
          phase: payload.phase || 'PLAN_VALIDATION',
          required_action: normalized.error?.required_action || 'Modify the request or verify dataset assumptions.'
        };
        workflowDispatch({ type: 'SET_ERROR', payload: nonExecError.message });
        workflowDispatch({ type: 'SET_PHASE', payload: payload.phase || 'PLAN_VALIDATION' });
        workflowDispatch({
          type: 'SET_EXECUTION',
          payload: {
            status: statusVal,
            decision: decisionVal,
            output: null,
            error: nonExecError,
            artifacts: { error: nonExecError }
          }
        });
        return payload;
      }

      if (!res.ok || statusVal === STATUS_TYPES.FAILED || decisionVal === DECISION_TYPES.FAILED) {
        const errorDetail = normalized.error || {
          code: payload?.error?.code || 'QUERY_FAILED',
          message: payload?.error?.message || `HTTP ${res.status}: Query processing failed`,
          phase: payload?.phase || 'FAILED',
          required_action: payload?.error?.required_action || 'Check parameters and retry.'
        };

        const failedPhase = errorDetail.phase || 'FAILED';
        workflowDispatch({ type: 'SET_ERROR', payload: errorDetail.message });
        workflowDispatch({ type: 'SET_PHASE', payload: failedPhase });
        workflowDispatch({
          type: 'SET_EXECUTION',
          payload: {
            status: 'FAILED',
            decision: 'failed',
            output: null,
            error: errorDetail,
            plot_image: null,
            artifacts: { error: errorDetail }
          }
        });

        if (errorDetail.code === 'AMBIGUOUS_INTENT' || errorDetail.code === 'AMBIGUOUS_COLUMN') {
          const candidateCols = errorDetail.candidate_columns || payload?.candidate_columns || [];
          workflowDispatch({
            type: 'SET_CLARIFICATION',
            payload: {
              message: errorDetail.message,
              candidate_columns: candidateCols
            }
          });
          workflowDispatch({ type: 'SET_PHASE', payload: 'PLAN_VALIDATION' });
        }

        throw new Error(`[${errorDetail.code}] ${errorDetail.message}`);
      }

      // Normalize the authoritative typed DS-OS result once. Every result tab
      // now reads the same tables, metrics, manifest and rendered artifacts.
      const basePresentation = createQueryPresentation(payload);
      const rawRes = payload?.result && typeof payload.result === 'object' ? payload.result : null;
      const presentation = rawRes
        ? {
            ...basePresentation,
            ...(Array.isArray(rawRes.display_bundle) ? { display_bundle: rawRes.display_bundle } : {}),
            ...(rawRes.echarts_option || rawRes.chart?.echarts_option
              ? { echarts_option: rawRes.echarts_option || rawRes.chart?.echarts_option }
              : {}),
            ...(rawRes.html_sandbox || rawRes.mcp_app
              ? { html_sandbox: rawRes.html_sandbox || rawRes.mcp_app }
              : {}),
            ...(rawRes.diff ? { diff: rawRes.diff } : {}),
            ...(rawRes.document_preview ? { document_preview: rawRes.document_preview } : {}),
            ...(rawRes.web_search ? { web_search: rawRes.web_search } : {}),
            ...(rawRes.web_page ? { web_page: rawRes.web_page } : {}),
            ...(rawRes.command_output ? { command_output: rawRes.command_output } : {}),
            ...(rawRes.python_result ? { python_result: rawRes.python_result } : {}),
            ...(rawRes.system_info ? { system_info: rawRes.system_info } : {}),
            ...(rawRes.reconciliation_report ? { reconciliation_report: rawRes.reconciliation_report } : {}),
            ...(rawRes.download_url ? { download_url: rawRes.download_url } : {}),
            ...(rawRes.artifact_id ? { artifact_id: rawRes.artifact_id } : {}),
          }
        : basePresentation;

      const rawArtifactList = Array.isArray(payload?.artifacts)
        ? payload.artifacts
        : (Array.isArray(rawRes?.artifacts) ? rawRes.artifacts : null);
      const normalizedArtifacts = rawArtifactList
        ? rawArtifactList
            .map((item) => (item && typeof item === 'object' && item.content && item.artifact_id ? artifactDocToPresentation(item) : item))
            .filter(Boolean)
        : (hasRichPresentation(presentation) ? [presentation] : []);

      if (presentation.reproducible_code) {
        workflowDispatch({
          type: 'SET_CODE',
          payload: { code: presentation.reproducible_code, expected_outputs: presentation.artifacts?.expected_outputs }
        });
      }

      workflowDispatch({
        type: 'SET_EXECUTION',
        payload: presentation
      });
      workflowDispatch({ type: 'SET_VALIDATION', payload: presentation.validationReport });
      workflowDispatch({ type: 'SET_ARTIFACTS', payload: normalizedArtifacts });

      // ALWAYS switch to results tab so the user sees results immediately
      setCenterBottomTab('results');

      if (payload.dataset_id) {
        datasetDispatch({
          type: 'SET_ACTIVE_DATASET',
          payload: { dataset_id: payload.dataset_id, name: payload.dataset_name }
        });
        fetchDatasets();
        fetchTableData(payload.dataset_id);
        fetchDatasetProfile(payload.dataset_id);
      }

      if (payload.workflow_id) {
        workflowDispatch({ type: 'SET_WORKFLOW_ID', payload: payload.workflow_id });
        fetchWorkflows();
      }

      workflowDispatch({ type: 'SET_PHASE', payload: 'SUCCEEDED' });
      return payload;
    } catch (err) {
      console.error('Canonical Query Pipeline Failure:', err);
      let code = 'QUERY_ERROR';
      let msg = err.message;
      const match = err.message.match(/^\[(.*?)\] (.*)/);
      if (match) {
        code = match[1];
        msg = match[2];
      }
      workflowDispatch({ type: 'SET_ERROR', payload: msg });
      workflowDispatch({ type: 'SET_PHASE', payload: 'FAILED' });
      workflowDispatch({
        type: 'SET_EXECUTION',
        payload: {
          status: 'FAILED',
          output: null,
          error: { code, message: msg }
        }
      });
      throw err;
    }
  };
  const handleGenerateCode = async (workflowId) => {
    try {
      const res = await fetch(`${API}/api/code/generate`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({
          workflow_id: workflowId,
          node_id: 'node_1',
          capability: 'data_analysis',
          intent: workflowState.intent || {},
          dataset_id: datasetState.activeDatasetId || ''
        })
      });
      if (res.ok) {
        const data = await res.json();
        workflowDispatch({ type: 'SET_CODE', payload: data });
      }
    } catch (err) {
      console.error('Code generation error:', err);
    }
  };

  const handleValidateCode = async (codeToValidate = workflowState.codeVersion?.code) => {
    if (!codeToValidate) return;
    try {
      const res = await fetch(`${API}/api/code/validate`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({
          code: codeToValidate,
          dataset_id: datasetState.activeDatasetId || ''
        })
      });
      if (res.ok) {
        const data = await res.json();
        workflowDispatch({ type: 'SET_VALIDATION', payload: data });
      }
    } catch (err) {
      console.error('Validation error:', err);
    }
  };

  const handleRunCode = async (codeToRun = workflowState.codeVersion?.code) => {
    if (!codeToRun?.trim()) return;
    workflowDispatch({ type: 'SET_PHASE', payload: 'executing' });
    workflowDispatch({ type: 'SET_EXECUTION', payload: { status: 'RUNNING', execution_mode: 'manual_python' } });
    setCenterBottomTab('terminal');
    // One owner, one run: TerminalHUD invokes the sandbox exactly once.
    setExternalCodeToRun({ code: codeToRun, timestamp: Date.now() });
  };

  const handleRequestInsights = async (workflowId = workflowState.graphState?.workflow_id) => {
    if (!workflowId) return;
    try {
      const res = await fetch(`${API}/api/results/interpret`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({
          execution_id: workflowId,
          user_query: workflowState.userQuery,
          intent: workflowState.intent || {}
        })
      });
      if (res.ok) {
        const data = await res.json();
        workflowDispatch({ type: 'SET_INSIGHT', payload: data });
      }
    } catch (err) {
      console.error('Insights error:', err);
    }
  };

  const handleOpenFilePrompt = () => {
    if (window.electron?.openFile) {
      window.electron.openFile().then(filePaths => {
        if (filePaths && filePaths.length > 0) {
          handleConnect(filePaths[0]);
        }
      }).catch(err => {
        console.warn('Native openFile failed:', err);
      });
    } else {
      const input = document.createElement('input');
      input.type = 'file';
      input.accept = '.csv,.xlsx,.xls,.json,.parquet,.sqlite,.db';
      input.onchange = (e) => {
        const file = e.target.files?.[0];
        if (file) handleConnect(file);
      };
      input.click();
    }
  };

  const handleOpenFolderPrompt = () => {
    if (window.electron?.openDirectoryDialog) {
      window.electron.openDirectoryDialog().then(dirPath => {
        if (dirPath) {
          setManualFolderPath(dirPath);
          setFolderPathError(null);
          setFolderPathPromptOpen(true);
        }
      }).catch(err => {
        console.warn('Native openDirectory failed:', err);
      });
    } else {
      setManualFolderPath('');
      setFolderPathError(null);
      setFolderPathPromptOpen(true);
    }
  };

  const handleConfirmManualFolder = async (e, intent = 'workspace') => {
    if (e && e.preventDefault) e.preventDefault();
    const trimmed = manualFolderPath.trim();
    if (!trimmed) {
      setFolderPathError('Please enter a local folder path.');
      return;
    }
    setFolderPathError(null);
    if (intent === 'reconcile') {
      setFolderPathPromptOpen(false);
      handleConnect(trimmed);
      return;
    }
    try {
      const res = await fetch(`${API}/api/agent/workspaces/authorize`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ path: trimmed }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data?.detail?.message || data?.detail?.error || `Authorization failed (${res.status})`);
      setFolderPathPromptOpen(false);
      setAppNotice({ type: 'info', message: `Workspace authorized: ${trimmed}` });
    } catch (err) {
      setFolderPathError(err?.message || 'Workspace authorization failed.');
    }
  };

  const handleLoadWorkflow = async (workflowId) => {
    setAppNotice(null);
    try {
      const res = await fetch(`${API}/api/workflows/${workflowId}`, { headers: getAuthHeaders() });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const workflow = await res.json();
      workflowDispatch({ type: 'SET_WORKFLOW_ID', payload: workflow.workflow_id });
      workflowDispatch({ type: 'SET_QUERY', payload: workflow.user_query || '' });
      workflowDispatch({ type: 'SET_PHASE', payload: workflow.status || 'idle' });
      if (workflow.intent) workflowDispatch({ type: 'SET_INTENT', payload: workflow.intent });
      if (workflow.code) workflowDispatch({ type: 'SET_CODE', payload: { code: workflow.code } });
      setProductionCheck(null);
      setLeftTab('graph');
    } catch (err) {
      setAppNotice({ type: 'error', message: `Workflow could not be loaded: ${err.message}` });
    }
  };

  const handleDeleteWorkflow = async (workflowId) => {
    setAppNotice(null);
    try {
      const res = await fetch(`${API}/api/workflows/${workflowId}`, {
        method: 'DELETE', headers: getAuthHeaders()
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      await fetchWorkflows();
      if (workflowState.workflowId === workflowId) {
        workflowDispatch({ type: 'SET_WORKFLOW_ID', payload: null });
      }
    } catch (err) {
      setAppNotice({ type: 'error', message: `Workflow could not be deleted: ${err.message}` });
    }
  };

  const handleProductionValidate = async (productionDatasetId) => {
    if (!workflowState.workflowId) return;
    setIsProductionChecking(true);
    setProductionCheck(null);
    try {
      const res = await fetch(`${API}/api/production/validate`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ workflow_id: workflowState.workflowId, production_dataset_id: productionDatasetId })
      });
      const data = await res.json().catch(() => null);
      if (!res.ok) throw new Error(formatApiError(data, res.status));
      setProductionCheck(data);
    } catch (err) {
      setProductionCheck({ is_compatible: false, checks: [], warnings: [err.message] });
    } finally {
      setIsProductionChecking(false);
    }
  };

  const handleProductionExecute = async (productionDatasetId) => {
    if (!workflowState.workflowId) return;
    setIsProductionExecuting(true);
    try {
      const res = await fetch(`${API}/api/production/execute`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({
          workflow_id: workflowState.workflowId,
          production_dataset_id: productionDatasetId,
          user_approved: true
        })
      });
      const data = await res.json().catch(() => null);
      if (!res.ok) throw new Error(formatApiError(data, res.status));
      workflowDispatch({ type: 'SET_EXECUTION', payload: data });
      workflowDispatch({ type: 'SET_PHASE', payload: 'SUCCEEDED' });
      await fetchWorkflows();
    } catch (err) {
      workflowDispatch({ type: 'SET_ERROR', payload: err.message });
      workflowDispatch({ type: 'SET_PHASE', payload: 'FAILED' });
    } finally {
      setIsProductionExecuting(false);
    }
  };


  return (
    <div className={`app-shell ${theme === 'dark' ? 'dark-theme' : ''}`} style={{
      display: 'flex', flexDirection: 'column', height: '100vh', width: '100vw',
      overflow: 'hidden', background: '#050811', color: '#f1f5f9'
    }}>
      {/* 1. Header & Navigation Ribbon */}
      <TitleBar
        datasetName={activeDataset?.name}
        rowCount={rowCount}
        colCount={schema ? (Array.isArray(schema) ? schema.length : Object.keys(schema).length) : 0}
        onOpenFile={handleOpenFilePrompt}
        onSaveFile={handleSaveFile}
        isSaving={isSaving}
        theme={theme}
        onToggleTheme={toggleTheme}
        onNavigateHome={() => setActiveModule('home')}
      />

      <Ribbon
        activeModule={activeModule}
        onModuleChange={(mod) => {
          logUserAction('TAB_SWITCHED', { from: activeModule, to: mod });
          if (mod === 'workflows' || mod === 'governance') {
            setActiveModule('home');
            return;
          }
          setActiveModule(mod);
          if (mod === 'preview') {
            fetchTableData();
          }
        }}
        datasetLoaded={!!activeDataset}
        onOpenFile={handleOpenFilePrompt}
        onOpenFolder={handleOpenFolderPrompt}
        onOpenDbModal={() => setIsDbModalOpen(true)}
        onOpenReceiptModal={() => handleOpenReceiptModal()}
        onSaveFile={handleSaveFile}
        onUndo={handleUndo}
        onRedo={handleRedo}
        canUndo={canUndo}
        canRedo={canRedo}
        isSaving={isSaving}
        onOpenCodeInspector={() => setActiveModule('code')}
        isCollapsed={isRibbonCollapsed}
        onToggleCollapse={() => setIsRibbonCollapsed(!isRibbonCollapsed)}
      />

      {/* Floating Workstation Notification Toast */}
      {appNotice && (
        <div
          role={appNotice.type === 'error' ? 'alert' : 'status'}
          aria-live="polite"
          style={{
            position: 'fixed',
            top: 58,
            right: 20,
            zIndex: 9998,
            maxWidth: 460,
            minWidth: 280,
            background: appNotice.type === 'error' ? '#450a0a' : '#0f172a',
            border: `1px solid ${appNotice.type === 'error' ? '#991b1b' : '#0284c7'}`,
            color: appNotice.type === 'error' ? '#fecaca' : '#bae6fd',
            borderRadius: 8,
            padding: '10px 14px',
            boxShadow: '0 12px 32px rgba(0, 0, 0, 0.55)',
            display: 'flex',
            alignItems: 'flex-start',
            gap: 10,
            fontSize: 12,
            lineHeight: 1.45,
          }}
        >
          {appNotice.type === 'error' ? (
            <AlertTriangle size={16} color="#f87171" style={{ flexShrink: 0, marginTop: 1 }} />
          ) : (
            <Info size={16} color="#38bdf8" style={{ flexShrink: 0, marginTop: 1 }} />
          )}
          <span style={{ flex: 1, wordBreak: 'break-word' }}>{appNotice.message}</span>
          <button
            type="button"
            onClick={() => setAppNotice(null)}
            aria-label="Dismiss notification"
            style={{
              background: 'transparent',
              border: 'none',
              color: 'inherit',
              cursor: 'pointer',
              padding: 2,
              display: 'flex',
              alignItems: 'center',
              opacity: 0.85,
            }}
          >
            <X size={14} />
          </button>
        </div>
      )}

      {/* 2. Main Dynamic Workspace Body */}
      <div style={{ display: 'flex', flex: 1, overflow: 'hidden', background: '#050811' }}>

        {/* VIEW 1: HOME (3-Column AI Data Science Workspace) */}
        {activeModule === 'home' && (
          <div style={{ display: 'flex', flex: 1, overflow: 'hidden', width: '100%' }}>
            {/* LEFT SIDEBAR (Width 260px or 48px collapsed) */}
            <Sidebar
              activeTab={leftTab}
              onTabChange={setLeftTab}
              datasets={datasetState.datasets}
              activeDatasetId={datasetState.activeDatasetId}
              onConnect={handleConnect}
              onDisconnect={handleDisconnect}
              onSetActive={handleSetActive}
              onRefresh={fetchDatasets}
              engineStatus={engineStatus}
              workflowState={workflowState}
              onRefreshGraph={() => startGraphPolling(workflowState.graphState?.workflow_id)}
              workflows={workflows}
              onLoadWorkflow={handleLoadWorkflow}
              onDeleteWorkflow={handleDeleteWorkflow}
              isCollapsed={isLeftSidebarCollapsed}
              onToggleCollapse={toggleLeftSidebar}
            />

            {/* CENTER COLUMN (Flex 1) */}
            <div style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', overflow: 'hidden', background: '#070a12' }}>
              {/* Top Half: Code Panel */}
              <div style={{ flex: 1, minHeight: 180, borderBottom: '1px solid #1e293b', overflow: 'hidden' }}>
                <CodePanel
                  codeVersion={workflowState.codeVersion}
                  validationResult={workflowState.validationReport}
                  onValidate={handleValidateCode}
                  onRun={handleRunCode}
                  executionEnabled={false}
                  onSaveUserEdit={(newCode) => workflowDispatch({
                    type: 'SET_CODE', payload: { ...workflowState.codeVersion, code: newCode }
                  })}
                  isRunning={workflowState.executionRecord?.status === 'RUNNING'}
                  isValidating={false}
                />
              </div>

              {/* Bottom Half: Results, Terminal, Production Tabs */}
              <div style={{ height: 'clamp(280px, 46vh, 480px)', minHeight: 240, display: 'flex', flexDirection: 'column', background: '#090d16', flexShrink: 0 }}>
                <div style={{
                  display: 'flex', borderBottom: '1px solid #1e293b', background: '#0f172a',
                  padding: '0 12px', flexShrink: 0, alignItems: 'center', justifyContent: 'space-between'
                }}>
                  <div style={{ display: 'flex', gap: 2 }}>
                    {[
                      { id: 'results', label: 'Results & Output', icon: BarChart2 }
                    ].map(tab => {
                      const Icon = tab.icon;
                      const isActive = centerBottomTab === tab.id;
                      return (
                        <button
                          key={tab.id}
                          onClick={() => setCenterBottomTab(tab.id)}
                          style={{
                            padding: '8px 14px', background: isActive ? '#090d16' : 'transparent',
                            border: 'none', borderBottom: isActive ? '2px solid #8b5cf6' : '2px solid transparent',
                            color: isActive ? '#a78bfa' : '#64748b', fontSize: 12, fontWeight: 700,
                            cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 6
                          }}
                        >
                          <Icon size={14} /> {tab.label}
                        </button>
                      );
                    })}
                  </div>

                  {workflowState.phase && (
                    <div style={{ fontSize: 11, color: '#64748b', display: 'flex', alignItems: 'center', gap: 6 }}>
                      <Activity size={12} style={{ color: '#38bdf8' }} />
                      <span>Phase: <strong style={{ color: '#38bdf8' }}>{workflowState.phase}</strong></span>
                    </div>
                  )}
                </div>

                <div style={{ flex: 1, overflow: 'auto' }}>
                  {centerBottomTab === 'results' && (
                    <ResultPanel
                      key={workflowState.executionRecord?.request_id || workflowState.executionRecord?.timing || workflowState.executionRecord?.status || 'empty'}
                      executionRecord={workflowState.executionRecord}
                      artifacts={workflowState.artifacts}
                      validationReport={workflowState.validationReport}
                      onRequestInsights={() => handleRequestInsights()}
                      onZoomImage={setZoomedImage}
                    />
                  )}

                  {centerBottomTab === 'terminal' && (
                    <TerminalHUD
                      schema={schema}
                      rowCount={rowCount}
                      pipelineSteps={pipelineSteps}
                      onRefresh={fetchTableData}
                      externalCodeToRun={externalCodeToRun}
                      onPlotGenerated={(plotB64) => {
                        workflowDispatch({
                          type: 'SET_EXECUTION',
                          payload: {
                            ...(workflowState.executionRecord || {}),
                            status: 'SUCCEEDED',
                            plot_image: plotB64
                          }
                        });
                      }}
                      onExecutionComplete={(terminalResult, code) => {
                        const presentation = createManualExecutionPresentation(terminalResult, code);
                        workflowDispatch({ type: 'SET_EXECUTION', payload: presentation });
                        workflowDispatch({ type: 'SET_VALIDATION', payload: null });
                        workflowDispatch({ type: 'SET_PHASE', payload: presentation.status === 'SUCCEEDED' ? 'SUCCEEDED' : 'FAILED' });
                      }}
                      onZoomImage={setZoomedImage}
                      onViewReceipt={handleOpenReceiptModal}
                    />
                  )}

                  {centerBottomTab === 'production' && (
                    <ProductionPanel
                      workflowId={workflowState.workflowId}
                      datasets={datasetState.datasets}
                      activeDatasetId={datasetState.activeDatasetId}
                      onValidate={handleProductionValidate}
                      onExecuteProduction={handleProductionExecute}
                      onDatasetChange={() => setProductionCheck(null)}
                      validationResult={productionCheck}
                      isChecking={isProductionChecking}
                      isExecuting={isProductionExecuting}
                    />
                  )}
                </div>
              </div>
            </div>

            {/* RIGHT COPILOT SPLITTER & RESIZABLE COLLAPSIBLE PANEL */}
            {!isCopilotCollapsed && (
              <div
                role="separator"
                aria-orientation="vertical"
                aria-label="Resize Copilot panel"
                title="Drag to resize Copilot panel (double-click to reset to 440px)"
                className={`copilot-resize-splitter${isResizingCopilot ? ' is-resizing' : ''}`}
                onPointerDown={handleCopilotResizeStart}
                onDoubleClick={() => setCopilotWidth(clampCopilotWidth(DEFAULT_COPILOT_WIDTH))}
              />
            )}
            <div style={{
              width: isCopilotCollapsed ? 44 : copilotWidth,
              minWidth: isCopilotCollapsed ? 44 : 320,
              maxWidth: isCopilotCollapsed ? 44 : 'min(900px, 65vw)',
              borderLeft: isCopilotCollapsed ? '1px solid #1a2921' : 'none',
              background: '#060907',
              display: 'flex',
              flexDirection: 'column',
              flexShrink: 0,
              overflow: 'hidden',
              height: '100%',
              transition: isResizingCopilot ? 'none' : 'width 0.18s ease'
            }}>
              {isCopilotCollapsed && (
                <div style={{
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  paddingTop: 10,
                  gap: 14,
                  height: '100%',
                  background: '#0a0e0c'
                }}>
                  <button
                    type="button"
                    onClick={toggleCopilotCollapsed}
                    title="Expand Copilot panel"
                    aria-label="Expand Copilot panel"
                    style={{
                      background: '#0d1511',
                      border: '1px solid #1f3529',
                      color: '#6ee7b7',
                      borderRadius: 6,
                      width: 28,
                      height: 28,
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      cursor: 'pointer'
                    }}
                  >
                    <PanelRightOpen size={15} />
                  </button>
                  <span style={{
                    writingMode: 'vertical-rl',
                    transform: 'rotate(180deg)',
                    fontSize: 10,
                    fontWeight: 700,
                    letterSpacing: '0.08em',
                    textTransform: 'uppercase',
                    color: '#64748b',
                    userSelect: 'none'
                  }}>
                    Copilot
                  </span>
                </div>
              )}
              <div style={{
                flex: 1,
                minHeight: 0,
                overflow: 'hidden',
                display: isCopilotCollapsed ? 'none' : 'flex',
                flexDirection: 'column'
              }}>
                <AICoPilot
                  activeDataset={activeDataset}
                  datasetLoaded={!!activeDataset}
                  onSaveFile={handleSaveFile}
                  isSaving={isSaving}
                  onRunCodeInTerminal={(code) => {
                    setCenterBottomTab('terminal');
                    setExternalCodeToRun({ code, timestamp: Date.now() });
                  }}
                  onRefresh={fetchTableData}
                  onZoomImage={setZoomedImage}
                  ollamaStatus={workflowState.ollamaStatus}
                  onSubmitQuery={handleSubmitQuery}
                  onCancelRun={handleCancelRun}
                  onOpenArtifact={(artId) => handleOpenArtifact(artId, { autoSwitch: true })}
                  datasetVersionState={datasetVersionState}
                  onUndoDataset={handleUndoDataset}
                  onRedoDataset={handleRedoDataset}
                  onAddMessage={handleAddMessage}
                  appendMessage={handleAddMessage}
                  patchMessage={handlePatchMessage}
                  onReplaceMessages={handleReplaceMessages}
                  messages={workflowState.messages || []}
                  workflowPhase={workflowState.phase}
                  isCopilotCollapsed={isCopilotCollapsed}
                  onToggleCopilotCollapse={toggleCopilotCollapsed}
                  onSelectTab={(tab) => {
                    setCenterBottomTab(tab);
                    if (tab === 'code') {
                      // Scroll to top of center column to focus code editor
                      window.scrollTo({ top: 0, behavior: 'smooth' });
                    }
                  }}
                  onOpenCodePanel={() => {
                    // Switch to code editor view
                    setActiveModule('code');
                  }}
                />
              </div>
            </div>
          </div>
        )}

        {/* VIEW 2: DATA GRID PREVIEW */}
        {activeModule === 'preview' && (
          <div style={{ flex: 1, overflow: 'hidden', display: 'flex', flexDirection: 'column', height: '100%' }}>
            {activeDataset ? (
              <DataPreview
                tableData={tableData}
                schema={schema}
                rowCount={rowCount}
                activeDataset={activeDataset}
                profile={datasetProfile}
                onRefresh={() => {
                  const dsId = activeDataset?.id || activeDataset?.dataset_id;
                  fetchTableData(dsId);
                  fetchDatasetProfile(dsId);
                }}
              />
            ) : (
              <div style={{
                flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
                gap: 16, background: '#090d16', color: '#94a3b8'
              }}>
                <Table size={48} color="#334155" />
                <h3 style={{ color: '#f8fafc', fontSize: 18, margin: 0 }}>No Active Dataset Loaded</h3>
                <p style={{ fontSize: 13, maxWidth: 400, textAlign: 'center', margin: 0 }}>
                  Connect a CSV, Excel, or Parquet dataset to explore columns, inspect data types, and review data quality.
                </p>
                <div style={{ display: 'flex', gap: 12 }}>
                  <button
                    className="btn btn--primary"
                    onClick={handleOpenFilePrompt}
                    style={{ padding: '8px 16px', fontWeight: 700 }}
                  >
                    <FolderOpen size={16} /> Open File
                  </button>
                </div>
              </div>
            )}
          </div>
        )}

        {/* VIEW 3: CONNECT HUB */}
        {activeModule === 'connect' && (
          <div style={{
            flex: 1, overflowY: 'auto', padding: 28, background: '#090d16', display: 'flex', flexDirection: 'column', gap: 24
          }}>
            {/* Header Banner */}
            <div style={{
              background: '#0f172a', border: '1px solid #1e293b', borderRadius: 12, padding: '20px 24px',
              display: 'flex', alignItems: 'center', justifyContent: 'space-between'
            }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
                <div style={{
                  background: 'linear-gradient(135deg, #10b981, #0ea5e9)', padding: 12, borderRadius: 10, display: 'flex'
                }}>
                  <PlugZap size={24} color="#ffffff" />
                </div>
                <div>
                  <h2 style={{ margin: 0, fontSize: 18, fontWeight: 800, color: '#f8fafc' }}>
                    Dataset & Data Source Connection Hub
                  </h2>
                  <p style={{ margin: '4px 0 0 0', fontSize: 12, color: '#94a3b8' }}>
                    Connect local files or import databases via SQL.
                  </p>
                </div>
              </div>

              {activeDataset && (
                <div style={{
                  background: '#1e293b', border: '1px solid #334155', borderRadius: 20, padding: '6px 14px',
                  display: 'flex', alignItems: 'center', gap: 8, fontSize: 12, color: '#34d399', fontWeight: 700
                }}>
                  <CheckCircle2 size={15} />
                  <span>Active: {activeDataset.name}</span>
                </div>
              )}
            </div>

            {/* Quick Connection Action Cards */}
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: 16 }}>
              {/* Card 1: Local Files */}
              <div style={{
                background: '#0f172a', border: '1px solid #1e293b', borderRadius: 10, padding: 20,
                display: 'flex', flexDirection: 'column', justifyContent: 'space-between'
              }}>
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: '#38bdf8', marginBottom: 10 }}>
                    <FolderOpen size={20} />
                    <h3 style={{ margin: 0, fontSize: 15, fontWeight: 700 }}>Local Files</h3>
                  </div>
                  <p style={{ fontSize: 12, color: '#94a3b8', lineHeight: 1.5, margin: '0 0 16px 0' }}>
                    Load CSV, Excel (.xlsx, .xls), JSON, Parquet, or SQLite database files directly from your computer.
                  </p>
                </div>
                <button
                  onClick={handleOpenFilePrompt}
                  className="btn btn--primary"
                  style={{ width: '100%', justifyContent: 'center', padding: '10px 14px', fontWeight: 700 }}
                >
                  <FolderOpen size={15} /> Browse & Open Local File
                </button>
              </div>

              {/* Card 2: Database Connection */}
              <div style={{
                background: '#0f172a', border: '1px solid #1e293b', borderRadius: 10, padding: 20,
                display: 'flex', flexDirection: 'column', justifyContent: 'space-between'
              }}>
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: '#a78bfa', marginBottom: 10 }}>
                    <Database size={20} />
                    <h3 style={{ margin: 0, fontSize: 15, fontWeight: 700 }}>Database & SQL</h3>
                  </div>
                  <p style={{ fontSize: 12, color: '#94a3b8', lineHeight: 1.5, margin: '0 0 16px 0' }}>
                    Connect to PostgreSQL, MySQL, SQLite, Snowflake, or SQL Server to query and import tables.
                  </p>
                </div>
                <button
                  onClick={() => setIsDbModalOpen(true)}
                  style={{
                    width: '100%', background: '#8b5cf6', color: '#fff', border: 'none', borderRadius: 6,
                    padding: '10px 14px', fontWeight: 700, cursor: 'pointer', display: 'flex', alignItems: 'center',
                    justifyContent: 'center', gap: 8, fontSize: 13
                  }}
                >
                  <Database size={15} /> Connect Database (SQL Modal)
                </button>
              </div>

            </div>

            {/* Currently Connected Datasets Table */}
            <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 10, padding: 20 }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 14 }}>
                <h3 style={{ margin: 0, fontSize: 15, fontWeight: 700, color: '#f8fafc', display: 'flex', alignItems: 'center', gap: 8 }}>
                  <Layers size={16} color="#38bdf8" /> Connected Datasets Registry ({datasetState.datasets.length})
                </h3>
                <button
                  onClick={fetchDatasets}
                  className="btn btn--ghost btn--sm"
                  style={{ color: '#94a3b8' }}
                >
                  <RefreshCw size={13} /> Refresh List
                </button>
              </div>

              {datasetState.datasets.length === 0 ? (
                <p style={{ color: '#64748b', fontSize: 13, textAlign: 'center', padding: '24px 0' }}>
                  No datasets connected. Open a file or connect a database above!
                </p>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                  {datasetState.datasets.map(ds => {
                    const dsId = ds.dataset_id || ds.id;
                    const isActive = datasetState.activeDatasetId === dsId || activeDataset?.id === dsId;
                    return (
                      <div
                        key={dsId}
                        style={{
                          display: 'flex', alignItems: 'center', justifyContent: 'space-between',
                          background: isActive ? '#1e293b' : '#0a0f1d', border: isActive ? '1px solid #0ea5e9' : '1px solid #1e293b',
                          borderRadius: 8, padding: '10px 16px'
                        }}
                      >
                        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                          <FileSpreadsheet size={18} color={isActive ? '#38bdf8' : '#64748b'} />
                          <div>
                            <strong style={{ fontSize: 13, color: '#f8fafc' }}>{ds.name}</strong>
                            <div style={{ fontSize: 11, color: '#94a3b8' }}>
                              {(ds.rowCount ?? ds.row_count ?? 0).toLocaleString()} rows • {ds.colCount ?? (ds.columns?.length || 0)} cols
                            </div>
                          </div>
                        </div>

                        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                          {isActive ? (
                            <span style={{ fontSize: 11, background: '#0369a1', color: '#fff', padding: '3px 10px', borderRadius: 12, fontWeight: 700 }}>
                              Active
                            </span>
                          ) : (
                            <button
                              onClick={() => handleSetActive(dsId)}
                              className="btn btn--ghost btn--sm"
                              style={{ color: '#38bdf8', border: '1px solid #334155' }}
                            >
                              Set Active
                            </button>
                          )}
                          <button
                            onClick={() => handleDisconnect(dsId)}
                            className="btn btn--danger btn--sm"
                            style={{ padding: '3px 8px', fontSize: 11 }}
                          >
                            Disconnect
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </div>
        )}

        {/* VIEW 4: CLEAN */}
        {activeModule === 'clean' && (
          <div style={{ flex: 1, overflow: 'hidden', display: 'flex', flexDirection: 'column', height: '100%' }}>
            {activeDataset ? (
              <OperationPanel mode="clean" schema={schema} datasetId={activeDataset?.id || activeDataset?.dataset_id} onApplied={handleOperationApplied} />
            ) : (
              <div style={{
                flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
                gap: 16, background: '#090d16', color: '#94a3b8'
              }}>
                <Eraser size={48} color="#334155" />
                <h3 style={{ color: '#f8fafc', fontSize: 18, margin: 0 }}>No Dataset Loaded to Clean</h3>
                <p style={{ fontSize: 13, maxWidth: 400, textAlign: 'center', margin: 0 }}>
                  Load a dataset first to impute missing values, cap outliers using IQR, drop nulls, and deduplicate rows.
                </p>
                <button
                  className="btn btn--primary"
                  onClick={handleOpenFilePrompt}
                  style={{ padding: '8px 16px', fontWeight: 700 }}
                >
                  <FolderOpen size={16} /> Open Dataset File
                </button>
              </div>
            )}
          </div>
        )}

        {/* VIEW 5: TRANSFORM */}
        {activeModule === 'transform' && (
          <div style={{ flex: 1, overflow: 'hidden', display: 'flex', flexDirection: 'column', height: '100%' }}>
            {activeDataset ? (
              <OperationPanel mode="transform" schema={schema} datasetId={activeDataset?.id || activeDataset?.dataset_id} onApplied={handleOperationApplied} />
            ) : (
              <div style={{
                flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
                gap: 16, background: '#090d16', color: '#94a3b8'
              }}>
                <Shuffle size={48} color="#334155" />
                <h3 style={{ color: '#f8fafc', fontSize: 18, margin: 0 }}>No Dataset Loaded to Transform</h3>
                <p style={{ fontSize: 13, maxWidth: 400, textAlign: 'center', margin: 0 }}>
                  Load a dataset first to apply One-Hot encoding, Yeo-Johnson power transforms, Min-Max scaling, and row filters.
                </p>
                <button
                  className="btn btn--primary"
                  onClick={handleOpenFilePrompt}
                  style={{ padding: '8px 16px', fontWeight: 700 }}
                >
                  <FolderOpen size={16} /> Open Dataset File
                </button>
              </div>
            )}
          </div>
        )}

        {/* VIEW 6: EDA & STATS */}
        {activeModule === 'stats' && (
          <div style={{ flex: 1, overflow: 'hidden', display: 'flex', flexDirection: 'column', height: '100%' }}>
            {activeDataset ? (
              <DataScienceStudio
                schema={schema}
                rowCount={rowCount}
                activeDataset={activeDataset}
                datasetId={activeDataset?.id || activeDataset?.dataset_id}
                pipelineSteps={pipelineSteps}
                onRunCode={handleRunCodeSnippet}
                onRefresh={fetchTableData}
                defaultTab="eda"
              />
            ) : (
              <div style={{
                flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
                gap: 16, background: '#090d16', color: '#94a3b8'
              }}>
                <LineChart size={48} color="#334155" />
                <h3 style={{ color: '#f8fafc', fontSize: 18, margin: 0 }}>No Dataset Loaded for EDA</h3>
                <p style={{ fontSize: 13, maxWidth: 400, textAlign: 'center', margin: 0 }}>
                  Load a dataset first to generate Seaborn correlation heatmaps, compute VIF multicollinearity, and test skewness.
                </p>
                <button
                  className="btn btn--primary"
                  onClick={handleOpenFilePrompt}
                  style={{ padding: '8px 16px', fontWeight: 700 }}
                >
                  <FolderOpen size={16} /> Open Dataset File
                </button>
              </div>
            )}
          </div>
        )}

        {/* VIEW 7: ML STUDIO */}
        {activeModule === 'ml' && (
          <div style={{ flex: 1, overflow: 'hidden', display: 'flex', flexDirection: 'column', height: '100%' }}>
            {activeDataset ? (
              <DataScienceStudio
                schema={schema}
                rowCount={rowCount}
                activeDataset={activeDataset}
                datasetId={activeDataset?.id || activeDataset?.dataset_id}
                pipelineSteps={pipelineSteps}
                onRunCode={handleRunCodeSnippet}
                onRefresh={fetchTableData}
                defaultTab="ml"
              />
            ) : (
              <div style={{
                flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
                gap: 16, background: '#090d16', color: '#94a3b8'
              }}>
                <BrainCircuit size={48} color="#334155" />
                <h3 style={{ color: '#f8fafc', fontSize: 18, margin: 0 }}>No Dataset Loaded for ML Studio</h3>
                <p style={{ fontSize: 13, maxWidth: 400, textAlign: 'center', margin: 0 }}>
                  Load a dataset to train supervised machine learning models (Random Forest, Gradient Boosting, Extra Trees) with AutoML.
                </p>
                <button
                  className="btn btn--primary"
                  onClick={handleOpenFilePrompt}
                  style={{ padding: '8px 16px', fontWeight: 700 }}
                >
                  <FolderOpen size={16} /> Open Dataset File
                </button>
              </div>
            )}
          </div>
        )}

        {/* VIEW 8: REPORTS */}
        {(activeModule === 'reports' || activeModule === 'report') && (
          <div style={{ flex: 1, overflow: 'hidden', display: 'flex', flexDirection: 'column', height: '100%' }}>
            <ReportingStudio activeDataset={activeDataset} />
          </div>
        )}

        {/* VIEW 9: CODE & SQL INSPECTOR */}
        {activeModule === 'code' && (
          <div style={{ flex: 1, overflow: 'hidden', display: 'flex', flexDirection: 'column', height: '100%' }}>
            <SqlStudio activeDataset={activeDataset} />
          </div>
        )}

      </div>

      {/* Modals */}
      <PlotZoomModal imageSrc={zoomedImage} onClose={() => setZoomedImage(null)} />
      <DBConnectionModal
        isOpen={isDbModalOpen}
        onClose={() => setIsDbModalOpen(false)}
        onImportSuccess={(d) => {
          if (d) hydrateConnectedDataset(d, { fallbackName: d?.name || 'Database Table', fallbackFormat: 'sqlite' });
          setIsDbModalOpen(false);
        }}
      />
      <ReceiptsModal
        isOpen={isReceiptModalOpen}
        receipt={activeReceipt}
        onClose={handleCloseReceiptModal}
      />
      {folderPathPromptOpen && (
        <div
          style={{
            position: 'fixed',
            inset: 0,
            zIndex: 9999,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            backgroundColor: 'rgba(9, 13, 22, 0.82)',
            backdropFilter: 'blur(6px)',
            padding: 16
          }}
          onClick={(e) => {
            if (e.target === e.currentTarget) {
              setFolderPathPromptOpen(false);
              setFolderPathError(null);
            }
          }}
        >
          <form
            onSubmit={(e) => handleConfirmManualFolder(e, 'workspace')}
            style={{
              width: '100%',
              maxWidth: 480,
              backgroundColor: '#0f172a',
              border: '1px solid #1e293b',
              borderRadius: 10,
              boxShadow: '0 20px 45px rgba(0, 0, 0, 0.7)',
              overflow: 'hidden',
              color: '#f8fafc'
            }}
          >
            <div style={{
              padding: '14px 18px',
              borderBottom: '1px solid #1e293b',
              background: '#13192b',
              display: 'flex',
              alignItems: 'center',
              gap: 10
            }}>
              <FolderOpen size={18} color="#38bdf8" />
              <div style={{ fontSize: 14, fontWeight: 700 }}>Open Local Folder</div>
            </div>
            <div style={{ padding: '16px 18px', display: 'flex', flexDirection: 'column', gap: 10 }}>
              <label htmlFor="manual-folder-path-input" style={{ fontSize: 12, color: '#94a3b8' }}>
                Choose the folder, then explicitly authorize it as a workspace or reconcile its supported data files:
              </label>
              <input
                id="manual-folder-path-input"
                type="text"
                autoFocus
                value={manualFolderPath}
                onChange={(e) => {
                  setManualFolderPath(e.target.value);
                  if (folderPathError) setFolderPathError(null);
                }}
                placeholder="C:/data/monthly_reports"
                style={{
                  width: '100%',
                  boxSizing: 'border-box',
                  background: '#090d16',
                  border: '1px solid #334155',
                  borderRadius: 6,
                  padding: '8px 10px',
                  fontSize: 13,
                  color: '#f8fafc',
                  outline: 'none'
                }}
              />
              {folderPathError && (
                <div style={{
                  fontSize: 12,
                  color: '#fca5a5',
                  background: 'rgba(127, 29, 29, 0.35)',
                  border: '1px solid #991b1b',
                  borderRadius: 6,
                  padding: '6px 10px'
                }}>
                  {folderPathError}
                </div>
              )}
            </div>
            <div style={{
              padding: '12px 18px',
              borderTop: '1px solid #1e293b',
              background: '#0b1120',
              display: 'flex',
              justifyContent: 'flex-end',
              gap: 8
            }}>
              <button
                type="button"
                onClick={() => {
                  setFolderPathPromptOpen(false);
                  setFolderPathError(null);
                }}
                style={{
                  background: '#1e293b',
                  color: '#cbd5e1',
                  border: '1px solid #334155',
                  borderRadius: 6,
                  padding: '6px 12px',
                  fontSize: 12,
                  fontWeight: 600,
                  cursor: 'pointer'
                }}
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={(e) => handleConfirmManualFolder(e, 'reconcile')}
                style={{
                  background: '#1e293b',
                  color: '#cbd5e1',
                  border: '1px solid #475569',
                  borderRadius: 6,
                  padding: '6px 12px',
                  fontSize: 12,
                  fontWeight: 700,
                  cursor: 'pointer'
                }}
              >
                Reconcile data files
              </button>
              <button
                type="submit"
                style={{
                  background: '#059669',
                  color: '#ecfdf5',
                  border: '1px solid #10b981',
                  borderRadius: 6,
                  padding: '6px 14px',
                  fontSize: 12,
                  fontWeight: 700,
                  cursor: 'pointer'
                }}
              >
                Use as workspace
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}

export default function App() {
  return (
    <AppProvider>
      <AppContent />
    </AppProvider>
  );
}

