import { useState, useEffect, useRef, useCallback } from 'react';
import {
  Sparkles,
  Play,
  Send,
  Square,
  User,
  CheckCircle2,
  Cpu,
  Save,
  Copy,
  Activity,
  Server,
  ServerCrash,
  AlertTriangle,
  ListTree,
  ChevronDown,
  ChevronRight,
  Check,
  FileText,
  Maximize2,
  X,
  RefreshCw,
  Terminal,
  Zap,
  Loader2,
  XCircle,
  PanelRightClose,
  History,
  Plus,
  Trash2,
  Download,
  FileCode
} from 'lucide-react';

import { API, getAuthHeaders } from '../apiConfig';
import copilotLogo from '../assets/copilot-logo.jpg';
import PlotZoomModal from './PlotZoomModal';
import RemoteLlmModal from './RemoteLlmModal';
import ClarificationPrompt from './ClarificationPrompt';
import { logUserAction } from '../utils/telemetry';
import { streamCopilotRun, artifactDocToPresentation } from '../utils/runStreamClient';
import { detectAtMention, filterCatalogItems, formatReferenceTag } from '../utils/contextPicker';
import {
  groupToolCallsByTurn,
  normalizeImageSrc,
  parseFilePreviewTarget,
} from './copilot/copilotHelpers';
import { createFormattedTextRenderer } from './copilot/formattedText';
import { DisplayBundleRenderer } from './output/UniversalBlockRenderers';

const AGENT_POLICY_OPTIONS = [
  { value: 'review', label: 'Review' },
  { value: 'auto_edit', label: 'Auto-Edit' },
  { value: 'autonomous', label: 'Autonomous' },
];

const MAX_INLINE_ARTIFACT_CACHE = 32;

const createThreadId = () => `thread-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;

const deriveThreadTitle = (msgs) => {
  if (!Array.isArray(msgs)) return '';
  for (const m of msgs) {
    if (!m || typeof m !== 'object') continue;
    const isUser = m.sender === 'user' || m.role === 'user';
    if (!isUser) continue;
    const raw = typeof m.text === 'string' ? m.text : (typeof m.content === 'string' ? m.content : '');
    const cleaned = raw.replaceAll('\0', '').replace(/\s+/g, ' ').trim();
    if (cleaned) {
      return cleaned.length > 64 ? `${cleaned.slice(0, 61).trimEnd()}…` : cleaned;
    }
  }
  return '';
};

const formatThreadTimestamp = (isoStr) => {
  if (!isoStr) return '';
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return '';
  return d.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
};


export default function AICoPilot({
  activeDataset,
  onRunCodeInTerminal,
  onRefresh,
  onSaveFile,
  isSaving,
  datasetLoaded,
  onZoomImage,
  onSubmitQuery,
  onAddMessage,
  appendMessage,
  patchMessage,
  onReplaceMessages,
  messages = [],
  ollamaStatus = { online: false, model: 'unknown' },
  workflowPhase = 'idle', // idle, analyzing, planning, executing, validated, complete, error
  onSelectTab,
  onOpenCodePanel,
  onCancelRun,
  onOpenArtifact,
  datasetVersionState = null,
  onUndoDataset,
  onRedoDataset,
  onToggleCopilotCollapse
}) {
  const appendMessageRef = useRef(appendMessage);
  const onAddMessageRef = useRef(onAddMessage);
  appendMessageRef.current = appendMessage;
  onAddMessageRef.current = onAddMessage;

  const addMessage = useCallback((msg) => {
    if (typeof appendMessageRef.current === 'function') {
      appendMessageRef.current(msg);
    } else if (typeof onAddMessageRef.current === 'function') {
      onAddMessageRef.current(msg);
    }
  }, []);

  const [inputPrompt, setInputPrompt] = useState('');
  const [copilotMode, setCopilotMode] = useState('act');
  const [showModeDropdown, setShowModeDropdown] = useState(false);
  const [showAccessMenu, setShowAccessMenu] = useState(false);
  const [availableModels, setAvailableModels] = useState([]);
  const [activeModel, setActiveModel] = useState('');
  const [activeRunId, setActiveRunId] = useState(null);
  const [lastTerminalRunId, setLastTerminalRunId] = useState(null);
  const [lastUndoAvailable, setLastUndoAvailable] = useState(false);
  const [isCancelling, setIsCancelling] = useState(false);
  const [retryingStepKey, setRetryingStepKey] = useState(null);
  const [editingStepKey, setEditingStepKey] = useState(null);
  const [editedStepArgsJson, setEditedStepArgsJson] = useState('');
  const [stepEditorError, setStepEditorError] = useState(null);
  const [contextCatalog, setContextCatalog] = useState({ datasets: [], columns: [], sheets: [], files: [], suggestions: [] });
  const [pinnedRefs, setPinnedRefs] = useState([]);
  const [atMention, setAtMention] = useState(null);
  const [atScopeFilter, setAtScopeFilter] = useState('all');
  const [editingApprovalId, setEditingApprovalId] = useState(null);
  const [editedArgsJson, setEditedArgsJson] = useState('');
  const [inspectData, setInspectData] = useState(null);
  const [feedbackSent, setFeedbackSent] = useState({});
  const [latestPlan, setLatestPlan] = useState(null);
  const [isThinking, setIsThinking] = useState(false);
  const [recommendations, setRecommendations] = useState([]);
  const [openToolGroups, setOpenToolGroups] = useState({});
  const [openToolCards, setOpenToolCards] = useState({});
  const [openCodeDrawers, setOpenCodeDrawers] = useState({});
  const [openPlotDrawers, setOpenPlotDrawers] = useState({});
  const [inlineArtifactCache, setInlineArtifactCache] = useState({});
  const [expandedInlineArtifacts, setExpandedInlineArtifacts] = useState({});
  const [copiedKey, setCopiedKey] = useState(null);
  const [previewImage, setPreviewImage] = useState(null);
  const [filePreview, setFilePreview] = useState(null);
  const [activeScreenContext, setActiveScreenContext] = useState(null);
  const [desktopTargetChoices, setDesktopTargetChoices] = useState([]);
  const [showExtensionsPopover, setShowExtensionsPopover] = useState(false);
  const [extensionsLoading, setExtensionsLoading] = useState(false);
  const [extensionsError, setExtensionsError] = useState(null);
  const [extensionsData, setExtensionsData] = useState({
    skills: [],
    plugins: [],
    mcpServers: [],
    tasks: [],
    networkAudit: [],
    networkPolicy: {
      air_gap_mode: true,
      allow_web_search: false,
      allow_network_mcp: false,
      allowed_domains: [],
      pii_redact_outbound: true,
    },
  });
  const [togglingPluginId, setTogglingPluginId] = useState(null);
  const [savingPolicy, setSavingPolicy] = useState(false);
  const [allowedDomainsDraft, setAllowedDomainsDraft] = useState('');
  const [showAddMcpForm, setShowAddMcpForm] = useState(false);
  const [mcpDraft, setMcpDraft] = useState({ name: '', transport: 'stdio', command: '', url: '' });
  const [mcpTestResult, setMcpTestResult] = useState({});
  const [testingMcpName, setTestingMcpName] = useState(null);
  const [stoppingTaskId, setStoppingTaskId] = useState(null);
  const [agentControl, setAgentControl] = useState({
    policy: 'review',
    full_access: false,
    active_workspace: null,
    authorized_workspaces: [],
    loading: true,
    saving: false,
  });
  const [workspacePathDraft, setWorkspacePathDraft] = useState('');
  const agentControlSavingRef = useRef(false);
  const accessMenuRef = useRef(null);
  const modeMenuRef = useRef(null);
  const [undoState, setUndoState] = useState({ saving: false, message: '', ok: null });
  const [activeThreadId, setActiveThreadId] = useState(() => createThreadId());
  const [savedThreads, setSavedThreads] = useState([]);
  const [showThreadsPopover, setShowThreadsPopover] = useState(false);
  const [threadsLoading, setThreadsLoading] = useState(false);
  const [threadsError, setThreadsError] = useState(null);
  const [loadingThreadId, setLoadingThreadId] = useState(null);
  const [deletingThreadId, setDeletingThreadId] = useState(null);
  useEffect(() => {
    setInlineArtifactCache({});
    setExpandedInlineArtifacts({});
  }, [activeThreadId]);
  const autoSaveTimerRef = useRef(null);
  const skipNextAutoSaveRef = useRef(false);
  const onReplaceMessagesRef = useRef(onReplaceMessages);
  onReplaceMessagesRef.current = onReplaceMessages;
  const activeDatasetRef = useRef(activeDataset);
  activeDatasetRef.current = activeDataset;
  const activeModelRef = useRef(activeModel);
  activeModelRef.current = activeModel;
  const activeWorkspaceRef = useRef(agentControl.active_workspace);
  activeWorkspaceRef.current = agentControl.active_workspace;
  const [showExportMenu, setShowExportMenu] = useState(false);
  const [exportingKey, setExportingKey] = useState(null);
  const [exportError, setExportError] = useState(null);
  const [runExportErrors, setRunExportErrors] = useState({});
  const [modelAdvisor, setModelAdvisor] = useState({
    memory: null,
    ram_tier: null,
    active_model: null,
    installed_models: [],
    recommendations: [],
  });
  const [pullingModelName, setPullingModelName] = useState(null);
  const [modelAdvisorFeedback, setModelAdvisorFeedback] = useState(null);
  const [showRemoteLlmModal, setShowRemoteLlmModal] = useState(false);
  const [modelGatewayStatus, setModelGatewayStatus] = useState({
    loaded: false,
    active_provider: 'ollama',
    active_model: '',
    is_available: false,
    endpoint_url: '',
  });
  const activeProviderRef = useRef('ollama');
  activeProviderRef.current = modelGatewayStatus.active_provider;

  const loadExtensionsData = useCallback(async () => {
    setExtensionsLoading(true);
    setExtensionsError(null);
    try {
      const headers = getAuthHeaders();
      const [skillsRes, pluginsRes, mcpRes, policyRes, auditRes, tasksRes, agentPolicyRes, modelRecsRes] = await Promise.all([
        fetch(`${API}/api/copilot/skills`, { headers }),
        fetch(`${API}/api/copilot/plugins`, { headers }),
        fetch(`${API}/api/copilot/mcp/servers`, { headers }),
        fetch(`${API}/api/copilot/network-policy`, { headers }),
        fetch(`${API}/api/copilot/network-audit?limit=10`, { headers }),
        fetch(`${API}/api/copilot/tasks`, { headers }),
        fetch(`${API}/api/agent/policy`, { headers }),
        fetch(`${API}/api/ollama/recommendations`, { headers }),
      ]);
      const errors = [];
      let skills = [];
      let plugins = [];
      let mcpServers = [];
      let tasks = [];
      let networkAudit = [];
      let networkPolicy = {
        air_gap_mode: true,
        allow_web_search: false,
        allow_network_mcp: false,
        allow_cloud_llm: false,
        allowed_domains: [],
        pii_redact_outbound: true,
      };

      if (skillsRes.ok) {
        const d = await skillsRes.json().catch(() => ({}));
        skills = Array.isArray(d?.skills) ? d.skills : [];
      } else {
        errors.push(`Skills (${skillsRes.status})`);
      }

      if (pluginsRes.ok) {
        const d = await pluginsRes.json().catch(() => ({}));
        plugins = Array.isArray(d?.plugins) ? d.plugins : [];
      } else {
        errors.push(`Plugins (${pluginsRes.status})`);
      }

      if (mcpRes.ok) {
        const d = await mcpRes.json().catch(() => ({}));
        mcpServers = Array.isArray(d?.servers) ? d.servers : [];
      } else {
        errors.push(`MCP (${mcpRes.status})`);
      }

      if (policyRes.ok) {
        const d = await policyRes.json().catch(() => null);
        if (d && typeof d === 'object') {
          networkPolicy = d;
          setAllowedDomainsDraft(Array.isArray(d.allowed_domains) ? d.allowed_domains.join(', ') : '');
        }
      }

      if (auditRes.ok) {
        const d = await auditRes.json().catch(() => ({}));
        networkAudit = Array.isArray(d?.entries) ? d.entries : [];
      }

      if (tasksRes.ok) {
        const d = await tasksRes.json().catch(() => ({}));
        tasks = Array.isArray(d?.tasks) ? d.tasks : [];
      }

      if (agentPolicyRes.ok) {
        const d = await agentPolicyRes.json().catch(() => ({}));
        setAgentControl(prev => ({
          ...prev,
          policy: AGENT_POLICY_OPTIONS.some(o => o.value === d?.policy) ? d.policy : prev.policy,
          full_access: typeof d?.full_access === 'boolean' ? d.full_access : prev.full_access,
          active_workspace: typeof d?.active_workspace === 'string' && d.active_workspace ? d.active_workspace : null,
          authorized_workspaces: Array.isArray(d?.authorized_workspaces) ? d.authorized_workspaces : [],
          loading: false,
        }));
      } else {
        errors.push(`Agent Control (${agentPolicyRes.status})`);
        setAgentControl(prev => ({ ...prev, loading: false }));
      }

      if (modelRecsRes.ok) {
        const d = await modelRecsRes.json().catch(() => null);
        if (d && typeof d === 'object') {
          setModelAdvisor({
            memory: d.memory || null,
            ram_tier: d.ram_tier || null,
            active_model: d.active_model || null,
            installed_models: Array.isArray(d.installed_models) ? d.installed_models : [],
            recommendations: Array.isArray(d.recommendations) ? d.recommendations : [],
          });
          if (activeProviderRef.current === 'ollama' && typeof d.active_model === 'string' && d.active_model.trim()) {
            setActiveModel(d.active_model.trim());
          }
        }
      } else {
        errors.push(`Model Advisor (${modelRecsRes.status})`);
      }

      setExtensionsData({ skills, plugins, mcpServers, tasks, networkAudit, networkPolicy });
      if (errors.length > 0) {
        setExtensionsError(`Failed to load: ${errors.join(', ')}`);
      }
    } catch (err) {
      setExtensionsError(err?.message || 'Failed to load Skills & MCP extensions.');
      setAgentControl(prev => ({ ...prev, loading: false }));
    } finally {
      setExtensionsLoading(false);
    }
  }, []);

  const handleUpdateNetworkPolicy = useCallback(async (patch) => {
    if (savingPolicy) return;
    setSavingPolicy(true);
    setExtensionsError(null);
    try {
      const res = await fetch(`${API}/api/copilot/network-policy`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(patch),
      });
      const data = await res.json().catch(() => null);
      if (!res.ok) {
        const msg = data?.detail?.error || data?.detail?.message || data?.error || `Policy update failed (${res.status})`;
        setExtensionsError(msg);
        return;
      }
      setExtensionsData(prev => ({ ...prev, networkPolicy: data || prev.networkPolicy }));
      window.dispatchEvent(new Event('datapilot:network-policy-updated'));
    } catch (err) {
      setExtensionsError(err?.message || 'Failed to update network policy.');
    } finally {
      setSavingPolicy(false);
    }
  }, [savingPolicy]);

  const handleUpdateAgentPolicy = useCallback(async ({ policy, full_access } = {}) => {
    if (agentControlSavingRef.current) return false;
    agentControlSavingRef.current = true;
    setAgentControl(prev => ({ ...prev, saving: true }));
    setExtensionsError(null);
    try {
      const payload = {};
      if (policy) payload.policy = policy;
      if (typeof full_access === 'boolean') payload.full_access = full_access;
      const res = await fetch(`${API}/api/agent/policy`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(payload),
      });
      const data = await res.json().catch(() => null);
      if (!res.ok) {
        const msg = data?.detail?.error || data?.detail?.message || data?.error?.message || data?.error;
        setExtensionsError(typeof msg === 'string' && msg ? msg : `Agent policy update failed (${res.status})`);
        return false;
      }
      setAgentControl(prev => ({
        ...prev,
        policy: AGENT_POLICY_OPTIONS.some(o => o.value === data?.policy)
          ? data.policy
          : (policy || prev.policy),
        full_access: typeof data?.full_access === 'boolean'
          ? data.full_access
          : (typeof full_access === 'boolean' ? full_access : prev.full_access),
        active_workspace: typeof data?.active_workspace === 'string' && data.active_workspace
          ? data.active_workspace
          : prev.active_workspace,
        authorized_workspaces: Array.isArray(data?.authorized_workspaces)
          ? data.authorized_workspaces
          : prev.authorized_workspaces,
      }));
      return true;
    } catch (err) {
      setExtensionsError(err?.message || 'Failed to update agent policy.');
      return false;
    } finally {
      agentControlSavingRef.current = false;
      setAgentControl(prev => ({ ...prev, saving: false }));
    }
  }, []);

  const handleUndoCopilotRun = useCallback(async (requestedRunId = null) => {
    const runId = typeof requestedRunId === 'string' ? requestedRunId : lastTerminalRunId;
    if (!runId || undoState.saving) return;
    setUndoState({ saving: true, message: '', ok: null });
    try {
      const res = await fetch(`${API}/api/copilot/undo`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ run_id: runId }),
      });
      const data = await res.json().catch(() => null);
      if (!res.ok) {
        const msg = data?.detail?.message || data?.detail?.code || data?.error;
        setUndoState({ saving: false, message: typeof msg === 'string' && msg ? msg : `Undo failed (${res.status})`, ok: false });
        return;
      }
      const restored = Array.isArray(data?.restored) ? data.restored.length : 0;
      const removed = Array.isArray(data?.removed) ? data.removed.length : 0;
      const skipped = Array.isArray(data?.skipped) ? data.skipped.length : 0;
      const failed = Array.isArray(data?.failed) ? data.failed.length : 0;
      setUndoState({
        saving: false,
        ok: data?.ok !== false,
        message: `Restored ${restored}, removed ${removed}${skipped ? `, skipped ${skipped}` : ''}${failed ? `, failed ${failed}` : ''}`,
      });
    } catch (err) {
      setUndoState({ saving: false, message: err?.message || 'Undo failed.', ok: false });
    }
  }, [lastTerminalRunId, undoState.saving]);

  const handleResumeRun = useCallback(async (message) => {
    const runId = message?.runId;
    const resume = message?.resumeCheckpoint;
    if (!runId || !resume?.checkpoint_id) return;
    setActiveRunId(runId);
    setIsThinking(true);
    if (typeof patchMessage === 'function') patchMessage(message.id, { isStreaming: true, liveFocus: 'Resuming safely…' });
    try {
      const result = await streamCopilotRun({
        apiBase: API,
        headers: getAuthHeaders(),
        path: `/api/runs/${encodeURIComponent(runId)}/resume`,
        body: {
          checkpoint_id: resume.checkpoint_id,
          expected_dataset_version: resume.dataset_version || undefined,
          idempotency_key: globalThis.crypto?.randomUUID?.() || `resume-${Date.now()}`,
        },
        onEvent: (ev) => {
          if (typeof patchMessage === 'function' && (ev.event_type === 'focus_updated' || ev.type === 'focus_updated')) {
            patchMessage(message.id, { liveFocus: ev.payload?.focus || ev.focus || 'Resuming safely…' });
          }
        },
      });
      const terminalId = result?.run_id || runId;
      setLastTerminalRunId(terminalId);
      setLastUndoAvailable(Boolean(result?.undo_available));
      if (typeof patchMessage === 'function') patchMessage(message.id, {
        text: result?.response || message.text,
        status: result?.status,
        isStreaming: false,
        liveFocus: null,
        runId: terminalId,
        resumeCheckpoint: result?.resume_checkpoint || null,
        undoAvailable: Boolean(result?.undo_available),
        undoSummary: result?.undo_summary || null,
      });
    } catch (err) {
      if (typeof patchMessage === 'function') patchMessage(message.id, { isStreaming: false, liveFocus: null, resumeError: err?.message || 'Resume failed.' });
    } finally {
      setActiveRunId(null);
      setIsThinking(false);
    }
  }, [patchMessage]);

  const handleBrowseWorkspace = useCallback(async () => {
    const path = await window.electron?.openDirectoryDialog?.({ title: 'Choose a workspace folder' });
    if (path) setWorkspacePathDraft(path);
  }, []);

  const handleAttachScreen = useCallback(async () => {
    try {
      const windowsRes = await fetch(`${API}/api/desktop/windows`, { headers: getAuthHeaders() });
      if (!windowsRes.ok) throw new Error('Desktop window list is unavailable.');
      const windowsData = await windowsRes.json();
      const targets = Array.isArray(windowsData?.windows) ? windowsData.windows : [];
      if (!targets.length) throw new Error('No controllable desktop windows were found.');
      setDesktopTargetChoices(targets.slice(0, 20));
    } catch (err) {
      setActiveScreenContext({ contentType: 'screen', activeTitle: 'Capture unavailable', summary: err?.message || 'capture_unavailable', modelCanInspect: false, error: true });
    }
  }, []);

  const handleCaptureSelectedTarget = useCallback(async (target) => {
    try {
      setDesktopTargetChoices([]);
      const inspectRes = await fetch(`${API}/api/desktop/inspect`, {
        method: 'POST', headers: getAuthHeaders({ 'Content-Type': 'application/json' }), body: JSON.stringify({ target })
      });
      if (!inspectRes.ok) throw new Error('The selected window changed before inspection.');
      const inspected = await inspectRes.json();
      const grantRes = await fetch(`${API}/api/desktop/capture-grant`, {
        method: 'POST', headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ observation: inspected.observation, approval_id: `manual-window-selection:${Date.now()}` })
      });
      if (!grantRes.ok) throw new Error('Target capture approval could not be created.');
      const grant = await grantRes.json();
      const captured = await window.electron?.captureTargetWindow?.(grant);
      if (!captured?.success) throw new Error(captured?.error || 'capture_unavailable');
      const visionRes = await fetch(`${API}/api/desktop/model-vision${activeModel ? `?model=${encodeURIComponent(activeModel)}` : ''}`, { headers: getAuthHeaders() });
      const vision = visionRes.ok ? await visionRes.json().catch(() => ({})) : {};
      setActiveScreenContext({
        contentType: 'screen', activeTitle: captured.targetTitle || target.title_snapshot,
        summary: `Screen capture: ${captured.targetTitle || target.title_snapshot}`,
        artifactPath: captured.artifactPath, sha256: captured.sha256,
        modelCanInspect: Boolean(vision?.vision_supported),
      });
    } catch (err) {
      setActiveScreenContext({ contentType: 'screen', activeTitle: 'Capture unavailable', summary: err?.message || 'capture_unavailable', modelCanInspect: false, error: true });
    }
  }, [activeModel]);

  const handleAuthorizeWorkspace = useCallback(async () => {
    const path = workspacePathDraft.trim();
    if (!path || agentControlSavingRef.current) return;
    agentControlSavingRef.current = true;
    setAgentControl(prev => ({ ...prev, saving: true }));
    setExtensionsError(null);
    try {
      const res = await fetch(`${API}/api/agent/workspaces/authorize`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ path }),
      });
      const data = await res.json().catch(() => null);
      if (!res.ok) {
        const msg = data?.detail?.error || data?.detail?.message || data?.error?.message || data?.error;
        setExtensionsError(typeof msg === 'string' && msg ? msg : `Authorize workspace failed (${res.status})`);
        return;
      }
      setWorkspacePathDraft('');
      setAgentControl(prev => ({
        ...prev,
        active_workspace: typeof data?.active_workspace === 'string' && data.active_workspace
          ? data.active_workspace
          : (prev.active_workspace || path),
        authorized_workspaces: Array.isArray(data?.authorized_workspaces)
          ? data.authorized_workspaces
          : (prev.authorized_workspaces.includes(path)
            ? prev.authorized_workspaces
            : [...prev.authorized_workspaces, path]),
      }));
    } catch (err) {
      setExtensionsError(err?.message || 'Failed to authorize workspace.');
    } finally {
      agentControlSavingRef.current = false;
      setAgentControl(prev => ({ ...prev, saving: false }));
    }
  }, [workspacePathDraft]);

  const handleAddMcpServer = useCallback(async (e) => {
    e?.preventDefault?.();
    const name = mcpDraft.name.trim();
    if (!name) {
      setExtensionsError('MCP server name is required.');
      return;
    }
    setExtensionsError(null);
    try {
      const payload = {
        name,
        transport: mcpDraft.transport,
        ...(mcpDraft.transport === 'stdio'
          ? { command: mcpDraft.command.trim() }
          : { url: mcpDraft.url.trim(), allow_network: true }),
      };
      const res = await fetch(`${API}/api/copilot/mcp/servers`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(payload),
      });
      const data = await res.json().catch(() => null);
      if (!res.ok) {
        const msg = data?.detail?.error || data?.detail?.message || data?.error || `Add MCP failed (${res.status})`;
        setExtensionsError(msg);
        return;
      }
      setMcpDraft({ name: '', transport: 'stdio', command: '', url: '' });
      setShowAddMcpForm(false);
      await loadExtensionsData();
    } catch (err) {
      setExtensionsError(err?.message || 'Failed to add MCP server.');
    }
  }, [mcpDraft, loadExtensionsData]);

  const handleTestMcpServer = useCallback(async (serverName) => {
    if (!serverName || testingMcpName) return;
    setTestingMcpName(serverName);
    try {
      const res = await fetch(`${API}/api/copilot/mcp/servers/${encodeURIComponent(serverName)}/test`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
      });
      const data = await res.json().catch(() => ({}));
      setMcpTestResult(prev => ({
        ...prev,
        [serverName]: res.ok && data?.ok
          ? { ok: true, msg: `${data.tool_count ?? 0} tool(s)` }
          : { ok: false, msg: data?.error || data?.detail?.error || `Error (${res.status})` },
      }));
    } catch (err) {
      setMcpTestResult(prev => ({ ...prev, [serverName]: { ok: false, msg: err?.message || 'Test failed' } }));
    } finally {
      setTestingMcpName(null);
    }
  }, [testingMcpName]);

  const handleRemoveMcpServer = useCallback(async (serverName) => {
    if (!serverName) return;
    try {
      const res = await fetch(`${API}/api/copilot/mcp/servers/${encodeURIComponent(serverName)}`, {
        method: 'DELETE',
        headers: getAuthHeaders(),
      });
      if (res.ok) {
        await loadExtensionsData();
      }
    } catch {
      // ignore
    }
  }, [loadExtensionsData]);

  const handleStopBackgroundTask = useCallback(async (taskId) => {
    if (!taskId || stoppingTaskId) return;
    setStoppingTaskId(taskId);
    try {
      await fetch(`${API}/api/copilot/tasks/${encodeURIComponent(taskId)}/stop`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
      });
      await loadExtensionsData();
    } finally {
      setStoppingTaskId(null);
    }
  }, [stoppingTaskId, loadExtensionsData]);

  const handleToggleExtensionsPopover = useCallback(() => {
    const next = !showExtensionsPopover;
    setShowExtensionsPopover(next);
    if (next) {
      setShowThreadsPopover(false);
      setShowExportMenu(false);
      loadExtensionsData();
    }
  }, [showExtensionsPopover, loadExtensionsData]);

  const handleTogglePlugin = useCallback(async (pluginId, nextEnabled) => {
    if (!pluginId || togglingPluginId) return;
    setTogglingPluginId(pluginId);
    setExtensionsError(null);
    try {
      const res = await fetch(`${API}/api/copilot/plugins/${encodeURIComponent(pluginId)}/toggle`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ enabled: Boolean(nextEnabled) }),
      });
      const data = await res.json().catch(() => null);
      if (!res.ok) {
        const msg = data?.detail?.error || data?.detail?.message || data?.error || `Toggle failed (${res.status})`;
        setExtensionsError(msg);
        return;
      }
      setExtensionsData((prev) => ({
        ...prev,
        plugins: prev.plugins.map((p) => (p.id === pluginId ? { ...p, enabled: Boolean(nextEnabled) } : p)),
      }));
      await loadExtensionsData();
    } catch (err) {
      setExtensionsError(err?.message || 'Failed to toggle plugin.');
    } finally {
      setTogglingPluginId(null);
    }
  }, [togglingPluginId, loadExtensionsData]);

  const toggleCodeDrawer = (key) => {
    setOpenCodeDrawers(prev => ({ ...prev, [key]: !prev[key] }));
  };

  const togglePlotDrawer = (key) => {
    setOpenPlotDrawers(prev => ({ ...prev, [key]: !prev[key] }));
  };

  const toggleToolCard = useCallback((key) => {
    setOpenToolCards(prev => ({ ...prev, [key]: !prev[key] }));
  }, []);

  const toggleToolGroup = useCallback((key, defaultOpen = false) => {
    setOpenToolGroups(prev => {
      const current = prev[key] !== undefined ? prev[key] : defaultOpen;
      return { ...prev, [key]: !current };
    });
  }, []);

  const chatFeedRef = useRef(null);
  const composerRef = useRef(null);
  const abortControllerRef = useRef(null);
  const streamingTimerRef = useRef(null);
  const filePreviewAbortRef = useRef(null);
  const lastNotifiedDatasetRef = useRef(null);

  useEffect(() => {
    const el = composerRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(Math.max(el.scrollHeight, 54), 160)}px`;
  }, [inputPrompt]);

  const refreshAvailableModels = useCallback(async () => {
    try {
      const headers = getAuthHeaders();
      const [activeRes, ollamaRes] = await Promise.allSettled([
        fetch(`${API}/api/models/active`, { headers }),
        fetch(`${API}/api/ollama/models`, { headers }),
      ]);

      let resolvedProvider = activeProviderRef.current || 'ollama';
      let resolvedActiveModel = '';

      if (activeRes.status === 'fulfilled' && activeRes.value.ok) {
        const activeData = await activeRes.value.json().catch(() => null);
        if (activeData && typeof activeData === 'object') {
          resolvedProvider = activeData.active_provider || 'ollama';
          resolvedActiveModel = typeof activeData.active_model === 'string' ? activeData.active_model.trim() : '';
          setModelGatewayStatus({
            loaded: true,
            active_provider: resolvedProvider,
            active_model: resolvedActiveModel,
            is_available: Boolean(activeData.is_available),
            endpoint_url: activeData.endpoint_url || '',
          });
          if (resolvedProvider !== 'ollama' && resolvedActiveModel) {
            setActiveModel(resolvedActiveModel);
          }
        }
      }

      if (ollamaRes.status === 'fulfilled' && ollamaRes.value.ok) {
        const data = await ollamaRes.value.json().catch(() => null);
        if (data) {
          const rawModels = Array.isArray(data) ? data : (Array.isArray(data.models) ? data.models : []);
          const chatModels = rawModels.filter(m => m?.name && !String(m.name).toLowerCase().includes('embed'));
          const models = chatModels.length > 0 ? chatModels : rawModels;
          setAvailableModels(models);
          if (resolvedProvider === 'ollama') {
            if (data.active_model) {
              setActiveModel(data.active_model);
            } else if (resolvedActiveModel) {
              setActiveModel(resolvedActiveModel);
            } else if (models.length > 0) {
              setActiveModel((prev) => prev || models[0].name);
            }
          }
        }
      }
    } catch {
      // Ignore transient model poll errors when provider is offline
    }
  }, []);

  useEffect(() => {
    refreshAvailableModels();
  }, [refreshAvailableModels, ollamaStatus?.online, ollamaStatus?.model]);

  const handleRemoteLlmSaved = useCallback((savedStatus) => {
    if (savedStatus && typeof savedStatus === 'object') {
      const nextProvider = savedStatus.active_provider || 'ollama';
      const nextModel = typeof savedStatus.active_model === 'string' ? savedStatus.active_model.trim() : '';
      setModelGatewayStatus({
        loaded: true,
        active_provider: nextProvider,
        active_model: nextModel,
        is_available: Boolean(savedStatus.is_available),
        endpoint_url: savedStatus.endpoint_url || '',
      });
      if (nextModel) {
        setActiveModel(nextModel);
      }
    }
    refreshAvailableModels();
  }, [refreshAvailableModels]);

  useEffect(() => {
    let cancelled = false;
    const dsId = activeDataset?.dataset_id || activeDataset?.id || '';
    const qs = dsId ? `?dataset_id=${encodeURIComponent(dsId)}` : '';
    fetch(`${API}/api/copilot/context-catalog${qs}`, { headers: getAuthHeaders() })
      .then(r => (r.ok ? r.json() : null))
      .then(data => {
        if (!cancelled && data && typeof data === 'object') {
          setContextCatalog({
            datasets: Array.isArray(data.datasets) ? data.datasets : [],
            columns: Array.isArray(data.columns) ? data.columns : [],
            sheets: Array.isArray(data.sheets) ? data.sheets : [],
            files: Array.isArray(data.files) ? data.files : [],
            suggestions: Array.isArray(data.suggestions) ? data.suggestions : [],
          });
        }
      })
      .catch(() => {});
    return () => { cancelled = true; };
  }, [activeDataset?.dataset_id, activeDataset?.id, activeDataset?.name, activeDataset?.rowCount]);

  const handleModelChange = useCallback(async (newModel) => {
    if (!newModel) return;
    setActiveModel(newModel);
    setModelAdvisorFeedback(null);
    try {
      const res = await fetch(`${API}/api/ollama/model/select`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ model_name: newModel }),
      });
      const data = await res.json().catch(() => null);
      if (!res.ok) {
        const msg = data?.message || data?.detail?.message || `Model selection failed (${res.status})`;
        setModelAdvisorFeedback({ ok: false, code: data?.error_code || data?.code || '', message: msg });
        return;
      }
      setModelAdvisor((prev) => ({
        ...prev,
        active_model: newModel,
        recommendations: (prev.recommendations || []).map((rec) => ({
          ...rec,
          active: rec.model_name === newModel,
        })),
      }));
      setModelAdvisorFeedback({ ok: true, message: `Switched active model to ${newModel}.` });
    } catch (err) {
      setModelAdvisorFeedback({ ok: false, message: err?.message || 'Unable to select model.' });
    }
  }, []);

  const handlePullModel = useCallback(async (modelName) => {
    if (!modelName || pullingModelName) return;
    setPullingModelName(modelName);
    setModelAdvisorFeedback(null);
    try {
      const res = await fetch(`${API}/api/ollama/model/pull`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ model_name: modelName }),
      });
      const data = await res.json().catch(() => null);
      if (!res.ok || data?.error) {
        const errCode = data?.code || data?.error_code || data?.detail?.code || '';
        const baseMsg = data?.message || data?.detail?.message || `Failed to pull ${modelName} (${res.status}).`;
        const friendlyMsg = errCode === 'AIRGAP_BLOCKED'
          ? 'AIRGAP_BLOCKED: Enable Privacy Shield online access (Web Search / disable Air-Gapped mode) below before pulling models.'
          : baseMsg;
        setModelAdvisorFeedback({ ok: false, code: errCode, message: friendlyMsg });
        return;
      }
      setModelAdvisorFeedback({ ok: true, message: `Pulled ${modelName}. Click Switch to activate it.` });
      await Promise.all([refreshAvailableModels(), loadExtensionsData()]);
    } catch (err) {
      setModelAdvisorFeedback({ ok: false, message: err?.message || `Failed to pull ${modelName}.` });
    } finally {
      setPullingModelName(null);
    }
  }, [pullingModelName, refreshAvailableModels, loadExtensionsData]);

  const loadSavedThreads = useCallback(async () => {
    setThreadsLoading(true);
    setThreadsError(null);
    try {
      const res = await fetch(`${API}/api/chat/threads?limit=50`, { headers: getAuthHeaders() });
      const data = await res.json().catch(() => null);
      if (!res.ok) {
        const msg = data?.detail?.message || data?.message || `Failed to load threads (${res.status})`;
        setThreadsError(msg);
        return;
      }
      setSavedThreads(Array.isArray(data?.threads) ? data.threads : []);
    } catch (err) {
      setThreadsError(err?.message || 'Failed to load saved threads.');
    } finally {
      setThreadsLoading(false);
    }
  }, []);

  const handleToggleThreadsPopover = useCallback(() => {
    const next = !showThreadsPopover;
    setShowThreadsPopover(next);
    if (next) {
      setShowExtensionsPopover(false);
      setShowExportMenu(false);
      loadSavedThreads();
    }
  }, [showThreadsPopover, loadSavedThreads]);

  const persistThread = useCallback(async (threadId, threadMessages) => {
    const title = deriveThreadTitle(threadMessages);
    if (!threadId || !title) return null;
    try {
      const serializedMessages = (Array.isArray(threadMessages) ? threadMessages : [])
        .filter((m) => m && typeof m === 'object')
        .map((m) => ({
          ...m,
          role: m.role || (m.sender === 'user' ? 'user' : 'assistant'),
        }));
      const ds = activeDatasetRef.current;
      const res = await fetch(`${API}/api/chat/threads`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({
          thread_id: threadId,
          title,
          messages: serializedMessages,
          dataset_id: ds?.dataset_id || ds?.id || null,
          dataset_name: ds?.name || null,
          workspace_path: activeWorkspaceRef.current || null,
          model: activeModelRef.current || null,
        }),
      });
      if (!res.ok) return null;
      const data = await res.json().catch(() => null);
      if (data?.summary && typeof data.summary === 'object') {
        setSavedThreads((prev) => [
          data.summary,
          ...prev.filter((t) => t.thread_id !== data.summary.thread_id),
        ]);
      }
      return data?.summary || null;
    } catch (err) {
      console.warn('Auto-save chat thread failed:', err);
      return null;
    }
  }, []);

  useEffect(() => {
    if (autoSaveTimerRef.current) {
      clearTimeout(autoSaveTimerRef.current);
      autoSaveTimerRef.current = null;
    }
    if (skipNextAutoSaveRef.current) {
      skipNextAutoSaveRef.current = false;
      return undefined;
    }
    const hasUserMessage = Array.isArray(messages) && Boolean(deriveThreadTitle(messages));
    const hasStreamingMessage = Array.isArray(messages) && messages.some((m) => Boolean(m?.isStreaming));
    if (!hasUserMessage || hasStreamingMessage) {
      return undefined;
    }
    const targetThreadId = activeThreadId;
    const snapshotMessages = messages;
    autoSaveTimerRef.current = setTimeout(() => {
      autoSaveTimerRef.current = null;
      persistThread(targetThreadId, snapshotMessages);
    }, 650);
    return () => {
      if (autoSaveTimerRef.current) {
        clearTimeout(autoSaveTimerRef.current);
        autoSaveTimerRef.current = null;
      }
    };
  }, [messages, activeThreadId, persistThread]);

  const handleLoadThread = useCallback(async (threadId) => {
    if (!threadId || loadingThreadId) return;
    setLoadingThreadId(threadId);
    setThreadsError(null);
    try {
      const res = await fetch(`${API}/api/chat/threads/${encodeURIComponent(threadId)}`, {
        headers: getAuthHeaders(),
      });
      const data = await res.json().catch(() => null);
      if (!res.ok) {
        const msg = data?.detail?.message || data?.message || `Failed to load thread (${res.status})`;
        setThreadsError(msg);
        return;
      }
      if (typeof onReplaceMessagesRef.current !== 'function') {
        setThreadsError('Thread switching is unavailable in standalone mode.');
        return;
      }
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
        abortControllerRef.current = null;
      }
      if (streamingTimerRef.current) {
        clearInterval(streamingTimerRef.current);
        streamingTimerRef.current = null;
      }
      if (autoSaveTimerRef.current) {
        clearTimeout(autoSaveTimerRef.current);
        autoSaveTimerRef.current = null;
      }
      skipNextAutoSaveRef.current = true;
      setIsThinking(false);
      setActiveRunId(null);
      setIsCancelling(false);
      setLatestPlan(null);
      setExportError(null);
      setRunExportErrors({});

      const restored = (Array.isArray(data?.messages) ? data.messages : []).map((m, idx) => ({
        ...m,
        id: m.id || `loaded-${threadId}-${idx}`,
        sender: m.sender || (m.role === 'user' ? 'user' : 'ai'),
        text: typeof m.text === 'string' ? m.text : (typeof m.content === 'string' ? m.content : ''),
        isStreaming: false,
      }));
      setActiveThreadId(data?.thread_id || threadId);
      onReplaceMessagesRef.current(restored);
      setShowThreadsPopover(false);
    } catch (err) {
      setThreadsError(err?.message || 'Failed to load saved thread.');
    } finally {
      setLoadingThreadId(null);
    }
  }, [loadingThreadId]);

  const handleDeleteThread = useCallback(async (threadId) => {
    if (!threadId || deletingThreadId === threadId) return;
    setDeletingThreadId(threadId);
    setThreadsError(null);
    try {
      const res = await fetch(`${API}/api/chat/threads/${encodeURIComponent(threadId)}`, {
        method: 'DELETE',
        headers: getAuthHeaders(),
      });
      const data = await res.json().catch(() => null);
      if (!res.ok) {
        const msg = data?.detail?.message || data?.message || `Failed to delete thread (${res.status})`;
        setThreadsError(msg);
        return;
      }
      setSavedThreads((prev) => prev.filter((t) => t.thread_id !== threadId));
      if (activeThreadId === threadId) {
        if (autoSaveTimerRef.current) {
          clearTimeout(autoSaveTimerRef.current);
          autoSaveTimerRef.current = null;
        }
        skipNextAutoSaveRef.current = true;
        setActiveThreadId(createThreadId());
        if (typeof onReplaceMessagesRef.current === 'function') {
          onReplaceMessagesRef.current([]);
        }
      }
    } catch (err) {
      setThreadsError(err?.message || 'Failed to delete thread.');
    } finally {
      setDeletingThreadId(null);
    }
  }, [activeThreadId, deletingThreadId]);

  const handleNewChat = useCallback(() => {
    if (autoSaveTimerRef.current) {
      clearTimeout(autoSaveTimerRef.current);
      autoSaveTimerRef.current = null;
      if (Array.isArray(messages) && deriveThreadTitle(messages)) {
        persistThread(activeThreadId, messages);
      }
    }
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
    if (streamingTimerRef.current) {
      clearInterval(streamingTimerRef.current);
      streamingTimerRef.current = null;
    }
    skipNextAutoSaveRef.current = true;
    setIsThinking(false);
    setActiveRunId(null);
    setIsCancelling(false);
    setLatestPlan(null);
    setPinnedRefs([]);
    setExportError(null);
    setRunExportErrors({});
    setActiveThreadId(createThreadId());
    if (typeof onReplaceMessagesRef.current === 'function') {
      onReplaceMessagesRef.current([]);
    }
    setShowThreadsPopover(false);
  }, [activeThreadId, messages, persistThread]);

  const handleExportNotebook = useCallback(async ({ runId = null, format = 'ipynb', scopeKey = 'header' } = {}) => {
    if (exportingKey) return;
    setExportingKey(`${scopeKey}:${format}`);
    if (scopeKey === 'header') {
      setExportError(null);
    } else {
      setRunExportErrors((prev) => ({ ...prev, [scopeKey]: null }));
    }

    try {
      const normalizedMessages = (Array.isArray(messages) ? messages : [])
        .filter((m) => m && typeof m === 'object' && !m.isStreaming)
        .map((m) => ({
          ...m,
          role: m.role || (m.sender === 'user' ? 'user' : 'assistant'),
          content: m.content ?? m.text ?? '',
        }));
      const fallbackRunId = [...normalizedMessages].reverse().find((m) => m.runId)?.runId;
      const resolvedRunId = runId || (scopeKey === 'header' ? fallbackRunId : undefined);
      const res = await fetch(`${API}/api/chat/export-notebook`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({
          ...(resolvedRunId ? { run_id: resolvedRunId } : {}),
          messages: normalizedMessages,
          dataset_name: activeDataset?.name || undefined,
          title: deriveThreadTitle(normalizedMessages) || undefined,
          format,
        }),
      });
      const data = await res.json().catch(() => null);
      if (!res.ok) {
        const detail = data?.detail && typeof data.detail === 'object' ? data.detail : data;
        const errCode = detail?.code || data?.code || '';
        const errMsg = detail?.message || data?.message || data?.error || `Export failed (${res.status})`;
        const displayMsg = errCode === 'NO_EXPORTABLE_STEPS'
          ? `NO_EXPORTABLE_STEPS: ${errMsg}`
          : errMsg;
        if (scopeKey === 'header') {
          setExportError(displayMsg);
        } else {
          setRunExportErrors((prev) => ({ ...prev, [scopeKey]: displayMsg }));
        }
        return;
      }

      const contentText = format === 'py'
        ? (typeof data?.script === 'string' ? data.script : '')
        : JSON.stringify(data?.notebook || data, null, 2);
      const mimeType = format === 'py'
        ? 'text/x-python;charset=utf-8'
        : 'application/x-ipynb+json;charset=utf-8';
      const defaultName = format === 'py' ? 'datapilot-pipeline.py' : 'datapilot-pipeline.ipynb';
      const filename = typeof data?.filename === 'string' && data.filename.trim() ? data.filename.trim() : defaultName;

      const blob = new Blob([contentText], { type: mimeType });
      const blobUrl = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = blobUrl;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
      if (scopeKey === 'header') {
        setShowExportMenu(false);
      }
    } catch (err) {
      const netMsg = err?.message || 'Unable to export reproducible pipeline.';
      if (scopeKey === 'header') {
        setExportError(netMsg);
      } else {
        setRunExportErrors((prev) => ({ ...prev, [scopeKey]: netMsg }));
      }
    } finally {
      setExportingKey(null);
    }
  }, [exportingKey, messages, activeDataset?.name]);

  useEffect(() => {
    if (!showThreadsPopover && !showExtensionsPopover && !showExportMenu && !showAccessMenu && !showModeDropdown) return undefined;
    const onKeyDown = (ev) => {
      if (ev.key === 'Escape') {
        setShowThreadsPopover(false);
        setShowExtensionsPopover(false);
        setShowExportMenu(false);
        setShowAccessMenu(false);
        setShowModeDropdown(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [showThreadsPopover, showExtensionsPopover, showExportMenu, showAccessMenu, showModeDropdown]);

  useEffect(() => {
    if (!showAccessMenu && !showModeDropdown) return undefined;
    const onPointerDown = (ev) => {
      if (showAccessMenu && !accessMenuRef.current?.contains(ev.target)) setShowAccessMenu(false);
      if (showModeDropdown && !modeMenuRef.current?.contains(ev.target)) setShowModeDropdown(false);
    };
    document.addEventListener('pointerdown', onPointerDown);
    return () => document.removeEventListener('pointerdown', onPointerDown);
  }, [showAccessMenu, showModeDropdown]);

  // Dataset connection is shown in TitleBar/StatusBar; avoid injecting hardcoded chat spam.
  useEffect(() => {
    if (activeDataset?.name) {
      lastNotifiedDatasetRef.current = `${activeDataset.name}-${activeDataset.rowCount || 0}-${activeDataset.loadedAt || ''}`;
    }
  }, [activeDataset?.name, activeDataset?.rowCount, activeDataset?.loadedAt]);

  // Auto-scroll chat feed whenever messages update or thinking state changes
  const scrollToBottom = useCallback(() => {
    setTimeout(() => {
      if (chatFeedRef.current) {
        chatFeedRef.current.scrollTop = chatFeedRef.current.scrollHeight;
      }
    }, 50);
  }, []);

  useEffect(() => {
    scrollToBottom();
  }, [messages, isThinking, scrollToBottom]);

  // Cleanup streaming timer & file preview fetch on unmount
  useEffect(() => {
    return () => {
      if (streamingTimerRef.current) clearInterval(streamingTimerRef.current);
      if (filePreviewAbortRef.current) filePreviewAbortRef.current.abort();
    };
  }, []);

  const closeFilePreview = useCallback(() => {
    if (filePreviewAbortRef.current) {
      filePreviewAbortRef.current.abort();
      filePreviewAbortRef.current = null;
    }
    setFilePreview(null);
  }, []);

  useEffect(() => {
    if (!filePreview) return undefined;
    const onKeyDown = (ev) => {
      if (ev.key === 'Escape') {
        closeFilePreview();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [filePreview, closeFilePreview]);

  const handleOpenFilePreview = useCallback(async (rawRef) => {
    if (rawRef && typeof rawRef === 'object') {
      const targetPath = rawRef.path || rawRef.file_path;
      if (!targetPath) {
        if (typeof onSelectTab === 'function') onSelectTab('results');
        return;
      }
      rawRef = targetPath;
    }
    const { cleanPath, displayPath, targetStart, targetEnd } = parseFilePreviewTarget(rawRef);
    if (!cleanPath) return;

    if (filePreviewAbortRef.current) {
      filePreviewAbortRef.current.abort();
    }
    const controller = new AbortController();
    filePreviewAbortRef.current = controller;

    setFilePreview({
      path: cleanPath,
      displayPath: displayPath || cleanPath,
      targetStart,
      targetEnd,
      loading: true,
      error: null,
      content: '',
      lines: [],
      lineStart: 1,
      totalLines: null,
      truncated: false,
      language: '',
      sizeBytes: null,
      isBinary: false
    });

    try {
      const res = await fetch(`${API}/api/chat/file-preview?path=${encodeURIComponent(cleanPath)}`, {
        headers: getAuthHeaders(),
        signal: controller.signal
      });
      const data = await res.json().catch(() => null);
      if (controller.signal.aborted) return;

      if (!res.ok) {
        const detail = data?.detail;
        const errMsg =
          (typeof detail === 'object' && detail !== null ? (detail.message || detail.error) : detail) ||
          data?.error?.message ||
          data?.message ||
          `Failed to load file preview (${res.status})`;
        setFilePreview(prev => prev ? { ...prev, loading: false, error: String(errMsg) } : null);
        return;
      }

      if (!data || typeof data !== 'object') {
        setFilePreview(prev => prev ? { ...prev, loading: false, error: 'Invalid response from file preview service.' } : null);
        return;
      }

      const rawContent = typeof data.content === 'string'
        ? data.content
        : (typeof data.text === 'string' ? data.text : null);
      const lineArr = Array.isArray(data.lines)
        ? data.lines.map(l => (l && typeof l === 'object' ? String(l.text ?? l.content ?? l.line ?? '') : String(l ?? '')))
        : (rawContent !== null ? rawContent.split(/\r?\n/) : []);
      const lineStart = Number(data.line_start ?? data.start_line ?? 1) || 1;
      const totalLines = data.total_lines ?? lineArr.length;

      setFilePreview(prev => prev ? {
        ...prev,
        path: data.path || data.resolved_path || cleanPath,
        loading: false,
        error: null,
        content: rawContent ?? lineArr.join('\n'),
        lines: lineArr,
        lineStart,
        totalLines,
        truncated: Boolean(data.truncated),
        language: data.language || data.extension || '',
        sizeBytes: data.size_bytes ?? null,
        isBinary: Boolean(data.is_binary)
      } : null);
    } catch (err) {
      if (err?.name === 'AbortError' || controller.signal.aborted) return;
      setFilePreview(prev => prev ? {
        ...prev,
        loading: false,
        error: err?.message || 'Unable to load file preview.'
      } : null);
    }
  }, [onSelectTab]);

  // ── Copy Code to Clipboard Handler with Visual State ──
  const handleCopyCode = useCallback(async (code, key) => {
    if (!code) return;
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(code);
      } else {
        // Fallback for non-secure contexts
        const textarea = document.createElement('textarea');
        textarea.value = code;
        textarea.style.position = 'fixed';
        textarea.style.opacity = '0';
        document.body.appendChild(textarea);
        textarea.select();
        document.execCommand('copy');
        document.body.removeChild(textarea);
      }
      setCopiedKey(key);
      setTimeout(() => setCopiedKey(null), 2000);
    } catch (err) {
      console.error('Failed to copy code to clipboard:', err);
    }
  }, []);

  // ── Run Code in Terminal Handler ───────────────────────
  const handleRunCode = useCallback((code) => {
    if (!code) return;
    if (typeof onRunCodeInTerminal === 'function') {
      onRunCodeInTerminal(code);
    }
    if (typeof onRefresh === 'function') {
      onRefresh();
    }
  }, [onRunCodeInTerminal, onRefresh]);

  // ── Image Zoom Handler (Parent callback or internal fallback) ─
  const handleZoomImage = useCallback((imageSrc) => {
    if (!imageSrc) return;
    if (typeof onZoomImage === 'function') {
      onZoomImage(imageSrc);
    } else {
      setPreviewImage(imageSrc);
    }
  }, [onZoomImage]);

  // ── Detach Active Screen Context ───────────────────────
  const handleDetachContext = () => {
    setActiveScreenContext(null);
  };

  const handleToggleInlineArtifact = useCallback(async (art, previewKey, currentlyExpanded) => {
    if (!art) return;
    const nextExpanded = !currentlyExpanded;
    setExpandedInlineArtifacts((prev) => ({ ...prev, [previewKey]: nextExpanded }));

    const hasInline = Boolean(
      art.inlinePresentation ||
      (Array.isArray(art.display_bundle) && art.display_bundle.length > 0)
    );
    const artId = art.artifact_id;
    if (!nextExpanded || hasInline || !artId) return;
    const existing = inlineArtifactCache[artId];
    if (existing?.loading || existing?.presentation) return;

    setInlineArtifactCache((prev) => {
      const next = { ...prev };
      delete next[artId];
      const oldestKeys = Object.keys(next);
      while (oldestKeys.length >= MAX_INLINE_ARTIFACT_CACHE) {
        delete next[oldestKeys.shift()];
      }
      next[artId] = { loading: true, presentation: null, error: null };
      return next;
    });
    try {
      const res = await fetch(`${API}/api/artifacts/${encodeURIComponent(artId)}`, {
        headers: getAuthHeaders(),
      });
      if (!res.ok) {
        throw new Error(`Artifact preview unavailable (${res.status})`);
      }
      const doc = await res.json();
      const presentation = artifactDocToPresentation(doc);
      setInlineArtifactCache((prev) => ({
        ...prev,
        [artId]: { loading: false, presentation, error: null },
      }));
    } catch (err) {
      setInlineArtifactCache((prev) => ({
        ...prev,
        [artId]: {
          loading: false,
          presentation: null,
          error: err?.message || 'Failed to load artifact preview.',
        },
      }));
    }
  }, [inlineArtifactCache]);

  // ── Helper to parse markdown headings, lists, code blocks, links, bold & inline code ───
  const renderFormattedText = createFormattedTextRenderer({
    handleZoomImage,
    handleOpenFilePreview,
    handleCopyCode,
    copiedKey,
  });

  // ── Smooth Message Streamer ───────────────────────────
  const streamAiResponse = (fullMessageObj) => {
    const fullText = fullMessageObj.text || '';
    const messageId = fullMessageObj.id;

    if (!fullText || fullText.length < 20) {
      // Very short text: append immediately
      addMessage(fullMessageObj);
      setIsThinking(false);
      return;
    }

    // Initial placeholder with streaming cursor
    const initialObj = {
      ...fullMessageObj,
      text: '',
      isStreaming: true
    };

    addMessage(initialObj);
    setIsThinking(false);

    let currentIndex = 0;
    const chunkSize = Math.max(2, Math.floor(fullText.length / 40));

    if (streamingTimerRef.current) clearInterval(streamingTimerRef.current);

    streamingTimerRef.current = setInterval(() => {
      currentIndex += chunkSize;
      if (currentIndex >= fullText.length) {
        currentIndex = fullText.length;
        clearInterval(streamingTimerRef.current);
        streamingTimerRef.current = null;

        const finalizedMsg = { ...fullMessageObj, text: fullText, isStreaming: false };
        if (typeof patchMessage === 'function') {
          patchMessage(messageId, finalizedMsg);
        }
      } else {
        const streamedSlice = fullText.slice(0, currentIndex);
        if (typeof patchMessage === 'function') {
          patchMessage(messageId, { text: streamedSlice, isStreaming: true });
        }
      }
    }, 18);
  };

  // ── Send Custom Data Science Query ─────────────────────
  const handleSendQuery = async (e, directQuery = null, requestOverrides = null) => {
    if (e && e.preventDefault) e.preventDefault();

    const rawQuery = typeof directQuery === 'string' ? directQuery : inputPrompt;
    if (!rawQuery || !rawQuery.trim()) return;

    const trimmedInput = rawQuery.trim();
    const slashPlanMatch = trimmedInput.match(/^\/plan(?:\s+([\s\S]+))?$/i);
    if (slashPlanMatch && !slashPlanMatch[1]?.trim()) {
      setCopilotMode('plan');
      if (!directQuery) setInputPrompt('');
      return;
    }
    const userText = slashPlanMatch ? slashPlanMatch[1].trim() : trimmedInput;
    const submissionMode = requestOverrides?.mode || (slashPlanMatch ? 'plan' : copilotMode);
    if (slashPlanMatch && !requestOverrides?.mode) {
      setCopilotMode('plan');
    }
    if (!directQuery) setInputPrompt('');

    // Cancel any previous in-flight request if user hits send again
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
    abortControllerRef.current = new AbortController();
    const currentController = abortControllerRef.current;

    const userMsgId = `user-${Date.now()}`;
    addMessage({ id: userMsgId, sender: 'user', text: userText });
    setIsThinking(true);

    // Build context-augmented payload if screen context is attached
    let queryPayload = userText;
    if (activeScreenContext && activeScreenContext.extractedText) {
      queryPayload = `[Attached extracted text: "${activeScreenContext.activeTitle}"]:\n${activeScreenContext.extractedText.slice(0, 8000)}\n\n[User Request]:\n${userText}`;
    }

    let activeStreamMsgId = null;
    try {
      // 1. Unified Live Streaming Execution (both App.jsx onSubmitQuery and standalone)
      let data = null;
      const historyPayload = (messages || [])
        .filter(m => m && typeof m.text === 'string' && m.text.trim() && (m.sender === 'user' || m.sender === 'ai'))
        .slice(-10)
        .map(m => ({ role: m.sender === 'user' ? 'user' : 'assistant', content: m.text.trim() }));
      const requestBody = {
        query: queryPayload,
        mode: submissionMode,
        conversation_history: historyPayload,
        ...(activeScreenContext ? { context: { screen_capture: {
          artifact_path: activeScreenContext.artifactPath || null,
          sha256: activeScreenContext.sha256 || null,
          target_title: activeScreenContext.activeTitle || null,
          model_can_inspect: Boolean(activeScreenContext.modelCanInspect),
        } } } : {}),
        ...(pinnedRefs.length > 0 ? { context_references: pinnedRefs } : {}),
        ...(activeModel ? { model: activeModel } : {}),
        ...requestOverrides,
      };
      if (!directQuery) {
        setPinnedRefs([]);
        setAtMention(null);
      }

      const shouldStream = (!requestOverrides?.plan_id || Boolean(requestOverrides?.approval_id) || Boolean(requestOverrides?.approved_tool_calls)) && !requestOverrides?.useBlocking;
      if (shouldStream) {
        const streamMsgId = `ai-${Date.now()}`;
        activeStreamMsgId = streamMsgId;
        let streamText = '';
        let liveFocus = 'Understanding objective…';
        let streamRunId = null;
        let streamDatasetVersion = null;
        let currentTurn = null;
        const liveTurnByStepId = {};
        let liveVerificationWarning = null;
        const liveTools = [];
        const liveTimeline = [];
        const liveArtifacts = [];
        let liveSteps = [];
        const liveSubagents = [];
        let liveClarification = null;
        let runTerminal = false;
        setIsCancelling(false);
        addMessage({
          id: streamMsgId,
          sender: 'ai',
          text: '',
          liveFocus,
          isStreaming: true,
          toolCalls: [],
          timeline: [{ label: 'Understanding objective', status: 'running' }],
          artifactRefs: [],
          steps: [],
          subagents: []
        });

        const handleLiveEvent = (ev) => {
          const evType = ev.event_type || ev.type;
          if (ev.run_id) streamRunId = ev.run_id;

          if (evType === 'run_started' || evType === 'run_resumed') {
            if (ev.payload?.dataset_version) streamDatasetVersion = ev.payload.dataset_version;
            setActiveRunId(ev.run_id || null);
            setIsCancelling(false);
            setIsThinking(true);
            liveFocus = ev.focus || ev.payload?.focus || 'Analyzing request…';
            liveTimeline.push({ label: 'Understanding objective', status: 'done' });
          } else if (evType === 'phase' || evType === 'step_started') {
            const evTurn = ev.turn ?? ev.payload?.turn ?? null;
            if (evTurn !== null && evTurn !== undefined) {
              currentTurn = evTurn;
              if (ev.step_id) {
                liveTurnByStepId[ev.step_id] = evTurn;
              }
            }
          } else if (evType === 'plan_created') {
            liveFocus = ev.focus || ev.payload?.focus || 'Planning capabilities…';
            liveTimeline.push({ label: 'Planning capabilities', status: 'done' });
          } else if (evType === 'focus_updated') {
            const nextFocus =
              ev.focus ??
              ev.payload?.focus ??
              ev.label ??
              ev.payload?.label ??
              ev.message ??
              ev.payload?.message ??
              null;
            if (nextFocus !== null && nextFocus !== undefined && String(nextFocus).trim()) {
              liveFocus = String(nextFocus).trim();
            }
          } else if (evType === 'thought_delta' || evType === 'thought') {
            const chunk =
              ev.delta ??
              ev.thought ??
              ev.text ??
              ev.payload?.delta ??
              ev.payload?.thought ??
              ev.payload?.text ??
              '';
            if (chunk && (!liveFocus || liveFocus === 'Understanding objective…')) {
              liveFocus = 'Reasoning…';
            }
          } else if (evType === 'steps_updated') {
            const rawSteps = Array.isArray(ev.payload?.steps)
              ? ev.payload.steps
              : (Array.isArray(ev.steps) ? ev.steps : null);
            if (rawSteps) {
              liveSteps = rawSteps
                .filter((s) => s && typeof s === 'object')
                .map((s, idx) => ({
                  title: String(s.title || s.label || s.step_name || `Step ${idx + 1}`),
                  status: String(s.status || 'pending').toLowerCase(),
                }));
              const activeStep = liveSteps.find((s) => s.status === 'in_progress' || s.status === 'running');
              if (activeStep) {
                liveFocus = activeStep.title;
              }
            }
          } else if (
            evType === 'subagent_started' ||
            evType === 'subagent_completed' ||
            evType === 'subagent_failed'
          ) {
            const p = (ev.payload && typeof ev.payload === 'object') ? ev.payload : {};
            const workerId = ev.worker_id || p.worker_id || ev.id || null;
            const workerRole = ev.role || p.role || workerId || `worker-${liveSubagents.length + 1}`;
            const mappedStatus =
              evType === 'subagent_started'
                ? 'running'
                : (evType === 'subagent_completed' ? 'completed' : 'failed');
            if (evType === 'subagent_started') {
              liveFocus = `Running ${workerRole}…`;
            }
            const existingIdx = liveSubagents.findIndex((w) =>
              (workerId && w.worker_id === workerId) ||
              (!workerId && w.role === workerRole && w.status === 'running')
            );
            const nextEntry = {
              ...(existingIdx !== -1 ? liveSubagents[existingIdx] : {}),
              worker_id: workerId || `${workerRole}-${liveSubagents.length}`,
              role: workerRole,
              status: mappedStatus,
              objective: ev.objective || p.objective || (existingIdx !== -1 ? liveSubagents[existingIdx].objective : undefined),
              latencyMs: ev.latency_ms ?? p.latency_ms ?? (existingIdx !== -1 ? liveSubagents[existingIdx].latencyMs : null),
              error: ev.error || p.error || (existingIdx !== -1 ? liveSubagents[existingIdx].error : null),
            };
            if (existingIdx !== -1) {
              liveSubagents[existingIdx] = nextEntry;
            } else {
              liveSubagents.push(nextEntry);
            }
          } else if (evType === 'clarification_required') {
            const p = (ev.payload && typeof ev.payload === 'object') ? ev.payload : {};
            const rawClar =
              ev.clarification ??
              p.clarification ??
              ev.message ??
              p.message ??
              ev.prompt ??
              p.prompt ??
              'More information is required before this analysis can proceed.';
            const clarObj = rawClar && typeof rawClar === 'object' ? rawClar : null;
            const clarText = clarObj
              ? (clarObj.prompt || clarObj.message || clarObj.question || 'More information is required before this analysis can proceed.')
              : String(rawClar);
            const candCols = Array.isArray(ev.candidate_columns)
              ? ev.candidate_columns
              : (Array.isArray(ev.candidateColumns)
                  ? ev.candidateColumns
                  : (Array.isArray(p.candidate_columns)
                      ? p.candidate_columns
                      : (Array.isArray(p.candidateColumns)
                          ? p.candidateColumns
                          : (Array.isArray(clarObj?.candidate_columns) ? clarObj.candidate_columns : []))));
            const slotFilling = ev.slot_filling ?? ev.slotFilling ?? p.slot_filling ?? p.slotFilling ?? null;
            liveClarification = {
              clarification: clarText,
              candidateColumns: candCols,
              slotFilling,
              decision: 'clarify',
              status: 'NEEDS_CLARIFICATION',
            };
          } else if (evType === 'tool_call_started' || evType === 'tool_call') {
            const p = (ev.payload && typeof ev.payload === 'object') ? ev.payload : {};
            const tName = ev.tool_id || ev.tool || p.tool_id || p.tool || 'tool';
            const stepId = ev.step_id || p.step_id || null;
            const stepArgs = p.arguments ?? ev.arguments ?? p.args ?? ev.args ?? null;
            const toolTurn = ev.turn ?? p.turn ?? (stepId ? liveTurnByStepId[stepId] : undefined) ?? currentTurn ?? null;
            liveFocus = ev.focus || p.focus || `Running ${tName}…`;
            liveTools.push({
              id: stepId || ev.id || `${tName}-${liveTools.length}`,
              tool: tName,
              turn: toolTurn,
              ok: null,
              arguments: stepArgs,
              output: null,
              error: null,
              durationMs: null,
              rowCount: null,
            });
            liveTimeline.push({
              label: `Running ${tName}`,
              status: 'running',
              tool: tName,
              ...(stepId ? { stepId } : {}),
              ...(tName ? { toolId: tName } : {}),
              ...(stepArgs && typeof stepArgs === 'object' ? { arguments: stepArgs } : {}),
            });
          } else if (evType === 'tool_call_completed' || evType === 'tool_result') {
            const p = (ev.payload && typeof ev.payload === 'object') ? ev.payload : ev;
            const tName = ev.tool_id || ev.tool || p.tool_id || p.tool;
            const stepId = ev.step_id || p.step_id || null;
            const toolTurn = ev.turn ?? p.turn ?? (stepId ? liveTurnByStepId[stepId] : undefined) ?? currentTurn ?? null;
            const toolOk = p.ok !== undefined ? Boolean(p.ok) : !(p.error || p.error_message || ev.error || ev.error_message);
            const toolOutput = p.output ?? p.result ?? p.observation ?? p.summary ?? ev.output ?? ev.result ?? null;
            const toolError = p.error_message ?? p.error ?? ev.error_message ?? ev.error ?? (!toolOk ? 'Tool execution failed' : null);
            const target = [...liveTools].reverse().find(t =>
              (stepId && t.id === stepId) || (t.tool === tName && t.ok === null)
            );
            if (target) {
              if (target.turn == null && toolTurn != null) target.turn = toolTurn;
              target.ok = toolOk;
              target.durationMs = p.duration_ms ?? p.latency_ms ?? null;
              target.rowCount = p.row_count ?? null;
              if (target.arguments == null && (p.arguments !== undefined || ev.arguments !== undefined)) {
                target.arguments = p.arguments ?? ev.arguments;
              }
              target.output = toolOutput;
              target.error = toolError;
            } else {
              liveTools.push({
                id: stepId || ev.id || `${tName || 'tool'}-${liveTools.length}`,
                tool: tName || 'tool',
                turn: toolTurn,
                ok: toolOk,
                arguments: p.arguments ?? ev.arguments ?? null,
                output: toolOutput,
                error: toolError,
                durationMs: p.duration_ms ?? p.latency_ms ?? null,
                rowCount: p.row_count ?? null,
              });
            }
            const tlIdx = liveTimeline.findIndex(item =>
              item.status === 'running' && ((stepId && item.stepId === stepId) || item.tool === tName)
            );
            if (tlIdx !== -1) {
              const prevItem = liveTimeline[tlIdx];
              const failedMeta = !toolOk
                ? {
                    stepId: stepId || prevItem.stepId || null,
                    toolId: tName || prevItem.toolId || prevItem.tool || null,
                    arguments: (p.arguments && typeof p.arguments === 'object') ? p.arguments : prevItem.arguments,
                    error: toolError || prevItem.error || 'Step failed',
                    datasetVersion: p.dataset_version || prevItem.datasetVersion || streamDatasetVersion || null,
                  }
                : {};
              liveTimeline[tlIdx] = {
                ...prevItem,
                status: toolOk ? 'done' : 'failed',
                durationMs: p.duration_ms ?? p.latency_ms ?? null,
                rowCount: p.row_count ?? null,
                ...failedMeta,
              };
            }
          } else if (evType === 'artifact_created' && ev.artifact_id) {
            const meta = ev.payload || {};
            liveArtifacts.push({
              artifact_id: ev.artifact_id,
              artifact_type: meta.artifact_type || 'result',
              title: meta.title || 'Analysis Artifact'
            });
            liveTimeline.push({ label: `Created ${meta.artifact_type || 'artifact'}`, status: 'done', artifactId: ev.artifact_id });
          } else if (evType === 'token' && ev.text) {
            streamText += ev.text;
            liveFocus = 'Drafting response…';
          } else if (evType === 'approval_required') {
            const p = ev.payload || {};
            liveFocus = 'Awaiting user approval…';
            liveTimeline.push({ label: 'Awaiting user approval', status: 'running' });
            if (typeof patchMessage === 'function') {
              patchMessage(streamMsgId, {
                pendingApproval: {
                  approval_id: p.approval_id,
                  plan_hash: p.plan_hash,
                  dataset_version: p.dataset_version,
                  expires_at: p.expires_at,
                  impact_preview: p.impact_preview || {},
                  proposed_tool_calls: p.proposed_tool_calls || [],
                  selected_calls: (p.proposed_tool_calls || []).map((c, i) => (c.id != null ? c.id : `call-${i}`)),
                  message: p.message || 'Approval required before execution.',
                  runId: ev.run_id || streamRunId,
                  originalQuery: userText,
                  status: 'pending'
                }
              });
            }
          } else if (evType === 'run_paused') {
            runTerminal = true;
            liveFocus = null;
            setLastTerminalRunId(ev.run_id || streamRunId || null);
            setLastUndoAvailable(false);
            setActiveRunId(null);
            setIsCancelling(false);
            setIsThinking(false);
            if (!liveTimeline.some(item => item.status === 'paused')) {
              liveTimeline.push({
                label: 'Paused at safe checkpoint',
                status: 'paused',
                ...(ev.payload?.checkpoint ? { checkpoint: ev.payload.checkpoint } : {}),
              });
            }
            if (typeof patchMessage === 'function') {
              patchMessage(streamMsgId, {
                runId: ev.run_id || streamRunId,
                resumeCheckpoint: ev.payload?.resume_checkpoint || null,
                status: 'PAUSED',
              });
            }
          } else if (evType === 'run_cancelled') {
            runTerminal = true;
            liveFocus = null;
            setActiveRunId(null);
            setIsCancelling(false);
            setIsThinking(false);
            liveTimeline.push({ label: 'Cancelled by user', status: 'cancelled' });
          } else if (evType === 'step_failed') {
            const p = ev.payload || {};
            const stepId = ev.step_id || p.step_id || null;
            const toolId = ev.tool_id || ev.tool || p.tool_id || p.tool || null;
            const errMsg = p.error_message || p.error || ev.error || 'Step failed';
            const stepArgs = p.arguments !== undefined ? p.arguments : ev.arguments;
            const dsVer = p.dataset_version || ev.dataset_version || streamDatasetVersion || null;
            const durationMs = p.duration_ms ?? p.latency_ms ?? null;
            const isRunLevelFailure = !stepId || ev.task_status === 'failed';

            if (isRunLevelFailure) {
              runTerminal = true;
              liveFocus = null;
              setActiveRunId(null);
              setIsCancelling(false);
              setIsThinking(false);
            }

            const targetTool = [...liveTools].reverse().find(t =>
              (stepId && t.id === stepId) || (toolId && t.tool === toolId && t.ok === null)
            );
            if (targetTool) {
              targetTool.ok = false;
              targetTool.durationMs = durationMs;
              targetTool.error = errMsg;
              if (targetTool.arguments == null && stepArgs !== undefined) {
                targetTool.arguments = stepArgs;
              }
              if (p.output !== undefined || ev.output !== undefined) {
                targetTool.output = p.output ?? ev.output;
              }
            }

            const tlIdx = liveTimeline.findIndex(item =>
              item.status === 'running' && ((stepId && item.stepId === stepId) || (toolId && item.tool === toolId))
            );
            if (tlIdx !== -1) {
              const prevItem = liveTimeline[tlIdx];
              liveTimeline[tlIdx] = {
                ...prevItem,
                label: `Failed: ${errMsg}`,
                status: 'failed',
                ...(stepId || prevItem.stepId ? { stepId: stepId || prevItem.stepId } : {}),
                ...(toolId || prevItem.toolId || prevItem.tool ? { toolId: toolId || prevItem.toolId || prevItem.tool, tool: toolId || prevItem.tool } : {}),
                ...(stepArgs && typeof stepArgs === 'object' ? { arguments: stepArgs } : prevItem.arguments ? { arguments: prevItem.arguments } : {}),
                error: errMsg,
                ...(dsVer ? { datasetVersion: dsVer } : {}),
                ...(durationMs != null ? { durationMs } : {}),
              };
            } else {
              liveTimeline.push({
                label: `Failed: ${errMsg}`,
                status: 'failed',
                ...(stepId ? { stepId } : {}),
                ...(toolId ? { toolId, tool: toolId } : {}),
                ...(stepArgs && typeof stepArgs === 'object' ? { arguments: stepArgs } : {}),
                error: errMsg,
                ...(dsVer ? { datasetVersion: dsVer } : {}),
                ...(durationMs != null ? { durationMs } : {}),
              });
            }
          } else if (evType === 'run_completed') {
            runTerminal = true;
            liveFocus = null;
            setLastTerminalRunId(ev.run_id || streamRunId || null);
            setLastUndoAvailable(Boolean(ev.payload?.undo_available));
            setActiveRunId(null);
            setIsCancelling(false);
            setIsThinking(false);
            const vw = ev.verification_warning ?? ev.verificationWarning ?? ev.payload?.verification_warning ?? ev.payload?.verificationWarning ?? null;
            if (vw) liveVerificationWarning = String(vw);
            liveTimeline.push({ label: 'Completed', status: 'done' });
          } else if (evType === 'final') {
            runTerminal = true;
            liveFocus = null;
            setActiveRunId(null);
            setIsCancelling(false);
            setIsThinking(false);
            const vw = ev.verification_warning ?? ev.verificationWarning ?? ev.payload?.verification_warning ?? ev.payload?.verificationWarning ?? null;
            if (vw) liveVerificationWarning = String(vw);
            if (String(ev.status || '').toUpperCase() === 'PAUSED') {
              if (!liveTimeline.some(item => item.status === 'paused')) {
                liveTimeline.push({
                  label: 'Paused at safe checkpoint',
                  status: 'paused',
                  ...(ev.checkpoint ? { checkpoint: ev.checkpoint } : {}),
                });
              }
            }
            if (ev.decision === 'clarify' || String(ev.status || '').toUpperCase() === 'NEEDS_CLARIFICATION') {
              const p = (ev.payload && typeof ev.payload === 'object') ? ev.payload : {};
              const rawClar = ev.clarification ?? p.clarification ?? liveClarification?.clarification ?? ev.response ?? ev.answer ?? null;
              const clarObj = rawClar && typeof rawClar === 'object' ? rawClar : null;
              const clarText = clarObj
                ? (clarObj.prompt || clarObj.message || clarObj.question || null)
                : rawClar;
              const candCols =
                (Array.isArray(ev.candidate_columns) && ev.candidate_columns) ||
                (Array.isArray(ev.candidateColumns) && ev.candidateColumns) ||
                (Array.isArray(p.candidate_columns) && p.candidate_columns) ||
                (Array.isArray(clarObj?.candidate_columns) && clarObj.candidate_columns) ||
                liveClarification?.candidateColumns ||
                [];
              const slotFilling = ev.slot_filling ?? ev.slotFilling ?? p.slot_filling ?? p.slotFilling ?? liveClarification?.slotFilling ?? null;
              liveClarification = {
                clarification: clarText,
                candidateColumns: candCols,
                slotFilling,
                decision: 'clarify',
                status: 'NEEDS_CLARIFICATION',
              };
            }
          }

          if (typeof patchMessage === 'function') {
            patchMessage(streamMsgId, {
              text: streamText,
              liveFocus: runTerminal ? null : liveFocus,
              isStreaming: !runTerminal,
              toolCalls: [...liveTools],
              timeline: [...liveTimeline],
              artifactRefs: [...liveArtifacts],
              steps: [...liveSteps],
              subagents: liveSubagents.map((w) => ({ ...w })),
              ...(liveClarification ? liveClarification : {}),
              ...(liveVerificationWarning ? { verificationWarning: liveVerificationWarning } : {}),
              runId: streamRunId || ev.run_id || undefined
            });
          }
        };

        const finalPayload = onSubmitQuery
          ? await onSubmitQuery({ ...requestBody, signal: currentController.signal, onStreamEvent: handleLiveEvent })
          : await streamCopilotRun({
              apiBase: API,
              headers: getAuthHeaders(),
              body: requestBody,
              signal: currentController.signal,
              onEvent: handleLiveEvent
            });

        setActiveRunId(null);
        setIsCancelling(false);
        setIsThinking(false);
        if (typeof patchMessage === 'function') {
          const isPausedFinal = String(finalPayload?.status || '').toUpperCase() === 'PAUSED';
          const finalSteps = Array.isArray(finalPayload?.steps) && finalPayload.steps.length > 0
            ? finalPayload.steps
            : liveSteps;
          const finalSubagents = Array.isArray(finalPayload?.subagents) && finalPayload.subagents.length > 0
            ? finalPayload.subagents
            : liveSubagents;
          const finalTools = Array.isArray(finalPayload?.tool_calls) && finalPayload.tool_calls.length > 0
            ? finalPayload.tool_calls.map((fc, idx) => {
                const fcName = fc.tool || fc.tool_name || fc.name;
                const byIdx = liveTools[idx];
                const matched =
                  liveTools.find((lt) => fc.id && lt.id === fc.id) ||
                  (byIdx && (!fcName || byIdx.tool === fcName) ? byIdx : null) ||
                  liveTools.find((lt) => fcName && lt.tool === fcName) ||
                  null;
                return matched
                  ? {
                      ...matched,
                      ...fc,
                      turn: fc.turn ?? fc.batch ?? fc.batch_id ?? matched.turn ?? null,
                      arguments: fc.arguments ?? matched.arguments,
                      output: fc.output ?? matched.output,
                      error: fc.error ?? matched.error
                    }
                  : fc;
              })
            : liveTools;
          const finalVerificationWarning =
            finalPayload?.verification_warning ??
            finalPayload?.verificationWarning ??
            finalPayload?.payload?.verification_warning ??
            finalPayload?.result?.verification_warning ??
            liveVerificationWarning ??
            null;
          const finalDecision = finalPayload?.decision || liveClarification?.decision;
          const finalStatus = finalPayload?.status || liveClarification?.status;
          const isClarifyFinal = finalDecision === 'clarify' || String(finalStatus || '').toUpperCase() === 'NEEDS_CLARIFICATION';
          const finalClarification =
            finalPayload?.clarification ??
            finalPayload?.payload?.clarification ??
            liveClarification?.clarification ??
            (isClarifyFinal ? (finalPayload?.response || finalPayload?.answer || streamText || null) : null);
          const finalCandidateColumns =
            (Array.isArray(finalPayload?.candidate_columns) && finalPayload.candidate_columns.length > 0
              ? finalPayload.candidate_columns
              : null) ??
            (Array.isArray(finalPayload?.candidateColumns) && finalPayload.candidateColumns.length > 0
              ? finalPayload.candidateColumns
              : null) ??
            (Array.isArray(finalPayload?.payload?.candidate_columns) && finalPayload.payload.candidate_columns.length > 0
              ? finalPayload.payload.candidate_columns
              : null) ??
            liveClarification?.candidateColumns ??
            finalPayload?.candidate_columns ??
            [];
          const finalSlotFilling =
            finalPayload?.slot_filling ??
            finalPayload?.slotFilling ??
            finalPayload?.payload?.slot_filling ??
            liveClarification?.slotFilling ??
            null;
          const fallbackText = isPausedFinal
            ? 'Execution paused at safe checkpoint.'
            : (finalClarification || 'Completed.');
          patchMessage(streamMsgId, {
            text: finalPayload?.response || streamText || fallbackText,
            liveFocus: null,
            isStreaming: false,
            toolCalls: finalTools,
            timeline: [...liveTimeline],
            artifactRefs: finalPayload?.artifact_refs || liveArtifacts,
            steps: [...finalSteps],
            subagents: finalSubagents.map((w) => ({ ...w })),
            decision: finalDecision,
            status: finalStatus,
            ...(finalVerificationWarning ? { verificationWarning: String(finalVerificationWarning) } : {}),
            ...(finalClarification ? { clarification: finalClarification } : {}),
            ...(Array.isArray(finalCandidateColumns) && finalCandidateColumns.length > 0 ? { candidateColumns: finalCandidateColumns } : {}),
            ...(finalSlotFilling ? { slotFilling: finalSlotFilling } : {}),
            modelUsed: finalPayload?.model_used || activeModel || null,
            runId: finalPayload?.run_id || streamRunId || undefined,
            resumeCheckpoint: finalPayload?.resume_checkpoint || null,
            undoAvailable: Boolean(finalPayload?.undo_available),
            undoSummary: finalPayload?.undo_summary || null
          });
        }
        return;
      }

      if (onSubmitQuery) {
        data = await onSubmitQuery(requestBody);
      } else {
        const res = await fetch(`${API}/api/chat`, {
          method: 'POST',
          headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
          body: JSON.stringify(requestBody),
          signal: abortControllerRef.current.signal
        });
        if (!res.ok) {
          const rawErr = await res.json().catch(() => null);
          const errDetail = (rawErr && typeof rawErr.detail === 'object' && rawErr.detail !== null)
            ? rawErr.detail
            : ((rawErr && typeof rawErr.message === 'object' && rawErr.message !== null)
              ? rawErr.message
              : (rawErr || {}));
          if (errDetail && (errDetail.status === 'NEEDS_CLARIFICATION' || errDetail.decision === 'clarify' || errDetail.clarification)) {
            data = errDetail;
          } else {
            const errCode = errDetail?.code || errDetail?.error?.code || 'QUERY_FAILED';
            const errMsg = errDetail?.message || errDetail?.error?.message || `Chat query failed (${res.status})`;
            throw new Error(`[${errCode}] ${errMsg}`);
          }
        } else {
          data = await res.json();
        }
      }

      if (!data) {
        throw new Error('Empty response from reasoning engine');
      }

      const resObj = data.result || data;
      const planData = data.plan || resObj.plan || null;
      const isPlanResponse = Boolean(
        data.decision === 'plan' ||
        data.status === 'PLANNED' ||
        data.status === 'NEEDS_REVIEW'
      );
      const planReview = isPlanResponse && planData
        ? {
            ...planData,
            original_query: queryPayload,
            response_status: data.status,
            clarification: data.clarification || planData.clarification || null,
            error: data.error || planData.error || null
          }
        : null;
      if (planReview?.plan_id) {
        setLatestPlan(planReview);
      } else if (submissionMode === 'act' && data.status === 'SUCCEEDED') {
        setLatestPlan(null);
      }
      const isClarification = Boolean(
        data.clarification ||
        data.status === 'NEEDS_CLARIFICATION' ||
        data.decision === 'clarify' ||
        resObj.clarification ||
        resObj.status === 'NEEDS_CLARIFICATION' ||
        resObj.decision === 'clarify' ||
        data.error?.code === 'CLARIFICATION_REQUIRED' ||
        data.error?.code === 'AMBIGUOUS_INTENT' ||
        data.error?.code === 'AMBIGUOUS_COLUMN' ||
        resObj.error?.code === 'CLARIFICATION_REQUIRED' ||
        resObj.error?.code === 'AMBIGUOUS_INTENT' ||
        resObj.error?.code === 'AMBIGUOUS_COLUMN' ||
        (data.candidate_columns && data.candidate_columns.length > 0) ||
        (data.candidateColumns && data.candidateColumns.length > 0) ||
        (resObj.candidate_columns && resObj.candidate_columns.length > 0) ||
        (resObj.candidateColumns && resObj.candidateColumns.length > 0) ||
        (data.slot_filling && Object.keys(data.slot_filling).length > 0) ||
        (resObj.slot_filling && Object.keys(resObj.slot_filling).length > 0)
      );

      const candidateCols =
        data.candidate_columns ||
        data.candidateColumns ||
        data.error?.candidate_columns ||
        resObj.candidate_columns ||
        resObj.candidateColumns ||
        resObj.error?.candidate_columns ||
        [];

      const slotFilling =
        data.slot_filling ||
        data.slotFilling ||
        data.error?.slot_filling ||
        resObj.slot_filling ||
        resObj.slotFilling ||
        resObj.error?.slot_filling ||
        null;

      const clarificationText =
        data.clarification ||
        resObj.clarification ||
        (isClarification ? (data.error?.message || resObj.error?.message || resObj.response || resObj.answer || 'More information is required before this analysis can proceed.') : null);

      const responseMsg = isClarification
        ? (clarificationText || 'More information is required before this analysis can run.')
        : (resObj.response ||
          resObj.answer ||
          resObj.reply ||
          data.clarification ||
          (resObj.artifacts?.reports ? resObj.artifacts.reports[0] : null) ||
          '');

      const codeSnippet =
        resObj.code ||
        (resObj.artifacts?.code && resObj.artifacts.code.length > 0
          ? resObj.artifacts.code.join('\n\n')
          : null);
      const rawPlotImg =
        resObj.plot_image ||
        resObj.plot ||
        (resObj.artifacts?.plots && resObj.artifacts.plots.length > 0 ? resObj.artifacts.plots[0] : null);
      const plotImg = normalizeImageSrc(rawPlotImg);
      const multiResults = resObj.multi_results || resObj.artifacts?.multi_results || null;
      if (Array.isArray(multiResults)) {
        multiResults.forEach(sub => {
          if (sub.plot_image) {
            sub.plot_image = normalizeImageSrc(sub.plot_image);
          }
        });
      }
      const intentData = data.plan || data.intentData || data.intent || null;
      let errorState = data.error || data.errorState || (data.success === false && data.artifacts?.error ? { code: 'EXEC_ERROR', message: data.artifacts.error } : null);
      if (errorState && !errorState.action) {
        if (errorState.code === 'CLARIFICATION_REQUIRED') {
          errorState.message = data.clarification || errorState.message || 'More information is required before this analysis can run.';
          errorState.action = 'Reply with the requested parameter or choose one of the listed columns.';
        } else if (errorState.code === 'TARGET_LEAKAGE_RISK') {
          errorState.message = data.clarification || errorState.message || 'A selected predictor may reveal the target after the outcome occurs.';
          errorState.action = 'Rerun with only features available before the outcome, or explicitly request a retrospective explanation.';
        } else if (errorState.code === 'INTENT_PLAN_INVALID') {
          errorState.message = errorState.message || 'The generated analysis plan was invalid or ambiguous.';
          errorState.action = 'Please rephrase your query with more specific metrics or column names.';
        } else if (errorState.code === 'INTENT_PLANNER_UNAVAILABLE') {
          errorState.message = errorState.message || 'The planning engine is currently offline or unreachable.';
          errorState.action = activeProviderRef.current !== 'ollama'
            ? 'Verify your Remote LLM server is reachable in LLM Settings.'
            : 'Configure a Remote Qwen server in LLM Settings, or verify your local Ollama service is running.';
        }
      }

      if (data.recommendations && Array.isArray(data.recommendations)) {
        setRecommendations(data.recommendations);
      }

      const validationBadge = data.validation_badge || data.validationBadge || resObj.validation_badge || null;
      const verificationWarning =
        data.verification_warning ||
        data.verificationWarning ||
        resObj.verification_warning ||
        resObj.verificationWarning ||
        null;

      const hasRichInlineResult = Boolean(
        resObj &&
        typeof resObj === 'object' &&
        (
          (Array.isArray(resObj.display_bundle) && resObj.display_bundle.length > 0) ||
          resObj.echarts_option ||
          resObj.html_sandbox ||
          resObj.mcp_app ||
          resObj.diff ||
          resObj.document_preview ||
          resObj.web_search ||
          resObj.web_page ||
          resObj.command_output ||
          resObj.python_result ||
          resObj.system_info ||
          resObj.reconciliation_report ||
          resObj.download_url
        )
      );
      const chatArtifactRefs = Array.isArray(data.artifact_refs) && data.artifact_refs.length > 0
        ? data.artifact_refs
        : (hasRichInlineResult
            ? [{
                artifact_id: resObj.artifact_id || data.request_id || `chat-${Date.now()}`,
                artifact_type: resObj.artifact_type || (resObj.echarts_option ? 'echarts_option' : 'result'),
                title: data.plan?.primary_intent || resObj.title || 'Analysis Result',
                display_bundle: Array.isArray(resObj.display_bundle) ? resObj.display_bundle : undefined,
                inlinePresentation: {
                  ...resObj,
                  title: data.plan?.primary_intent || resObj.title || 'Analysis Result',
                  ...(Array.isArray(resObj.display_bundle) ? { display_bundle: resObj.display_bundle } : {}),
                  ...(resObj.echarts_option ? { echarts_option: resObj.echarts_option } : {}),
                  ...(plotImg ? { plot_image: plotImg } : {}),
                },
              }]
            : []);

      const aiMsgObj = {
        id: `ai-${Date.now()}`,
        sender: 'ai',
        text: responseMsg,
        code: codeSnippet,
        actionCode: codeSnippet,
        plotImage: plotImg,
        validationBadge: validationBadge,
        verificationWarning: verificationWarning ? String(verificationWarning) : null,
        multiResults: multiResults,
        artifactRefs: chatArtifactRefs,
        intentData: isPlanResponse ? null : intentData,
        planReview: planReview,
        errorState: errorState,
        candidateColumns: candidateCols,
        clarification: clarificationText,
        slotFilling: slotFilling,
        inferredBindings: data.inferred_bindings || data.inferredBindings || resObj.inferred_bindings || [],
        isDatasetWide: Boolean(data.is_dataset_wide || data.isDatasetWide || resObj.is_dataset_wide),
        decision: data.decision || resObj.decision || (isClarification ? 'clarify' : null),
        status: data.status || resObj.status || (isClarification ? 'NEEDS_CLARIFICATION' : null),
        toolCalls: resObj.tool_calls || data.tool_calls || [],
        modelUsed: resObj.model_used || data.model_used || null
      };

      if (isClarification) {
        addMessage(aiMsgObj);
        setIsThinking(false);
      } else {
        streamAiResponse(aiMsgObj);
      }
    } catch (err) {
      if (activeStreamMsgId && typeof patchMessage === 'function') {
        patchMessage(activeStreamMsgId, { isStreaming: false });
      }
      if (err.name === 'AbortError') return;

      let errorCode = 'UNKNOWN_ERROR';
      let errorMsg = err.message;
      let errorAction = 'Please try again or check the system logs.';
      const canonicalCode = err.message.match(/\[([A-Z][A-Z0-9_]+)\]/)?.[1];
      if (canonicalCode) {
        errorCode = canonicalCode;
      }

      if (errorCode === 'TARGET_LEAKAGE_RISK') {
        errorMsg = 'The proposed predictive model contains a feature that appears to reveal the target after the outcome.';
        errorAction = 'Rerun with features available before the outcome, or request a retrospective explanation.';
      } else if (err.message.includes('INTENT_PLAN_INVALID')) {
        errorCode = 'INTENT_PLAN_INVALID';
        errorMsg = 'The generated analysis plan was invalid or ambiguous.';
        errorAction = 'Please rephrase your query with more specific metrics or column names.';
      } else if (err.message.includes('INTENT_PLANNER_UNAVAILABLE')) {
        errorCode = 'INTENT_PLANNER_UNAVAILABLE';
        errorMsg = 'The planning engine is currently offline or unreachable.';
        errorAction = activeProviderRef.current !== 'ollama'
          ? 'Verify your Remote LLM server is reachable in LLM Settings.'
          : 'Configure a Remote Qwen server in LLM Settings, or verify your local Ollama service is running.';
      }

      addMessage({
        id: `err-${Date.now()}`,
        sender: 'ai',
        text: `Reasoning Engine Notice: ${err.message}`,
        errorState: { code: errorCode, message: errorMsg, action: errorAction }
      });
      setIsThinking(false);
    } finally {
      if (!abortControllerRef.current || abortControllerRef.current === currentController) {
        setIsThinking(false);
        setIsCancelling(false);
        setActiveRunId(null);
      }
    }
  };

  const handleStopExecution = async () => {
    if (isCancelling) return;
    if (!activeRunId) {
      abortControllerRef.current?.abort();
      setIsThinking(false);
      setIsCancelling(false);
      return;
    }
    setIsCancelling(true);
    try {
      if (onCancelRun) {
        const res = await onCancelRun(activeRunId);
        if (res === null) {
          setIsCancelling(false);
        }
      } else {
        const res = await fetch(`${API}/api/runs/${encodeURIComponent(activeRunId)}/cancel`, {
          method: 'POST',
          headers: getAuthHeaders({ 'Content-Type': 'application/json' })
        });
        if (!res.ok) {
          setIsCancelling(false);
        }
      }
    } catch {
      setIsCancelling(false);
    }
  };

  const handleRetryTimelineStep = async (msgTarget, msg, step, sIdx, customArguments = undefined) => {
    if (!msg?.runId || !step?.stepId) return;
    const stepKey = `${msg.id ?? msgTarget}:${step.stepId}`;
    if (retryingStepKey === stepKey) return;

    const patchStepItem = (itemPatch, extraMsgPatch = {}) => {
      if (typeof patchMessage !== 'function') return;
      const nextTimeline = (msg.timeline || []).map((it, idx2) =>
        idx2 === sIdx ? { ...it, ...itemPatch } : it
      );
      patchMessage(msgTarget, { timeline: nextTimeline, ...extraMsgPatch });
    };

    setRetryingStepKey(stepKey);
    setStepEditorError(null);
    const idempotencyKey = `retry-${msg.runId}-${step.stepId}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    const retryDatasetVersion = step.datasetVersion ?? datasetVersionState?.active_version ?? null;

    try {
      const reqBody = {
        step_id: step.stepId,
        idempotency_key: idempotencyKey,
        dataset_version: retryDatasetVersion,
        ...(customArguments !== undefined ? { arguments: customArguments } : {}),
      };

      const res = await fetch(`${API}/api/runs/${encodeURIComponent(msg.runId)}/retry-step`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(reqBody),
      });
      const data = await res.json().catch(() => null);

      if (!res.ok) {
        const detail = (data && typeof data.detail === 'object' && data.detail !== null) ? data.detail : (data || {});
        const code = detail.code || (res.status === 409 ? 'DATASET_VERSION_MISMATCH' : 'STEP_RETRY_FAILED');
        const errMsg = detail.message || detail.error || `Step retry failed (${res.status})`;
        const formattedErr = res.status === 409
          ? `Dataset version conflict (${code}): ${errMsg}`
          : `[${code}] ${errMsg}`;
        patchStepItem({ retryError: formattedErr });
        if (editingStepKey === stepKey) setStepEditorError(formattedErr);
        return;
      }

      if (!data?.ok) {
        const toolErr = data?.result?.error || data?.result?.error_message || data?.error || 'Retried step failed';
        patchStepItem({
          status: 'failed',
          error: toolErr,
          retryError: toolErr,
          ...(customArguments !== undefined ? { arguments: customArguments } : {}),
        });
        if (editingStepKey === stepKey) setStepEditorError(toolErr);
        return;
      }

      const existingArts = Array.isArray(msg.artifactRefs) ? msg.artifactRefs : [];
      const newArtId = data.result?.artifact_id;
      const nextArtifacts =
        newArtId && !existingArts.some(a => a.artifact_id === newArtId)
          ? [
              ...existingArts,
              {
                artifact_id: newArtId,
                artifact_type: data.result?.artifacts?.type || 'result',
                title: data.result?.artifacts?.title || `${data.tool_id || step.toolId || 'Step'} Result`,
              },
            ]
          : undefined;

      const nextToolCalls = Array.isArray(msg.toolCalls)
        ? msg.toolCalls.map(tc =>
            (tc.id === step.stepId || (tc.tool === (step.toolId || step.tool) && tc.ok === false))
              ? {
                  ...tc,
                  ok: true,
                  durationMs: data.result?.duration_ms ?? tc.durationMs,
                  rowCount: data.result?.row_count ?? tc.rowCount,
                }
              : tc
          )
        : undefined;

      patchStepItem(
        {
          status: 'completed',
          label: `${step.toolId || step.tool || step.stepId} retried & completed`,
          error: null,
          retryError: null,
          ...(customArguments !== undefined ? { arguments: customArguments } : {}),
          ...(data.result?.duration_ms != null ? { durationMs: data.result.duration_ms } : {}),
          ...(data.result?.row_count != null ? { rowCount: data.result.row_count } : {}),
          deduplicated: Boolean(data.deduplicated),
        },
        {
          ...(nextArtifacts ? { artifactRefs: nextArtifacts } : {}),
          ...(nextToolCalls ? { toolCalls: nextToolCalls } : {}),
        }
      );

      if (editingStepKey === stepKey) {
        setEditingStepKey(null);
        setStepEditorError(null);
      }
      if (newArtId && typeof onOpenArtifact === 'function') {
        onOpenArtifact(newArtId);
      }
      if (typeof onRefresh === 'function' && datasetLoaded && (data.result?.mutated_dataset_id || data.result?.rows_affected != null || data.result?.updated_rows != null)) {
        onRefresh();
      }
    } catch (err) {
      const netErr = err?.message || 'Network error while retrying step';
      patchStepItem({ retryError: netErr });
      if (editingStepKey === stepKey) setStepEditorError(netErr);
    } finally {
      setRetryingStepKey(null);
    }
  };

  const isPlanExecutionBlocked = (plan) => {
    const steps = plan?.steps || plan?.execution_plan || [];
    return !steps.length || Boolean(plan?.needs_review || plan?.is_ambiguous || plan?.clarification || plan?.error_code || plan?.error);
  };

  const handleRunPlan = (plan) => {
    if (!plan?.plan_id || !plan?.original_query || isPlanExecutionBlocked(plan)) return;
    setCopilotMode('act');
    handleSendQuery(null, plan.original_query, {
      mode: 'act',
      plan_id: plan.plan_id,
      plan_version: plan.plan_version || 1,
      approval: true
    });
  };

  const safeOllamaStatus =
    ollamaStatus && typeof ollamaStatus === 'object'
      ? ollamaStatus
      : { online: false, model: 'qwen2.5:7b-instruct' };
  const activeProvider = modelGatewayStatus.loaded
    ? modelGatewayStatus.active_provider
    : 'ollama';
  const isRemoteProvider = activeProvider !== 'ollama';
  const activeProviderLabel =
    activeProvider === 'openai_compatible'
      ? 'Remote Qwen'
      : activeProvider === 'anthropic'
        ? 'Anthropic'
        : activeProvider === 'llama_cpp'
          ? 'llama.cpp'
          : 'AI';
  const activeDisplayModel =
    (modelGatewayStatus.loaded && modelGatewayStatus.active_model)
    || activeModel
    || (safeOllamaStatus.model && safeOllamaStatus.model !== 'unavailable' && safeOllamaStatus.model !== 'unknown'
      ? safeOllamaStatus.model
      : '');
  const isAiReady = modelGatewayStatus.loaded
    ? (isRemoteProvider
      ? Boolean(modelGatewayStatus.is_available)
      : Boolean(modelGatewayStatus.is_available || safeOllamaStatus.online))
    : Boolean(safeOllamaStatus.online);
  const isStartingLocalEngine = !isAiReady && !isRemoteProvider && safeOllamaStatus.phase === 'starting';
  const normalizedWorkflowPhase = String(workflowPhase || 'idle').toLowerCase();
  const activeStreamingMsg = Array.isArray(messages) ? messages.find((m) => m && m.isStreaming) : null;
  const currentLiveFocus = activeStreamingMsg?.liveFocus || (isThinking ? 'Thinking…' : null);
  const activeAccessLevel = agentControl.full_access
    ? 'full_access'
    : agentControl.policy === 'review'
      ? 'review'
      : 'auto_edit';
  const activeAccessLabel = activeAccessLevel === 'full_access'
    ? 'Full access'
    : activeAccessLevel === 'auto_edit'
      ? 'Approve for me'
      : 'Ask for approval';

  return (
    <div
      style={{
        display: 'flex',
        flexDirection: 'column',
        height: '100%',
        background: '#060907',
        color: '#f8fafc',
        fontFamily: 'var(--font-ui)',
        position: 'relative'
      }}
    >
      {/* Dynamic Keyframe & Style Injection */}
      <style>{`
        @keyframes spin { 100% { transform: rotate(360deg); } }
        @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.5; } }
        @keyframes cursorBlink { 0%, 100% { opacity: 1; } 50% { opacity: 0; } }
        .spin { animation: spin 1s linear infinite; }
        .pulse-subtle { animation: pulse 2s cubic-bezier(0.4, 0, 0.6, 1) infinite; }
        .streaming-cursor {
          display: inline-block;
          margin-left: 2px;
          color: #34d399;
          font-weight: 900;
          animation: cursorBlink 0.7s infinite;
        }
      `}</style>

      {/* Top Controls: Save File & Read Screen Header */}
      <div
        style={{
          padding: '6px 10px',
          background: '#0a0e0c',
          borderBottom: '1px solid #1a2921',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 6,
          flexWrap: 'wrap',
          flexShrink: 0
        }}
      >
        {/* LLM Provider Status Bar */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11, fontWeight: 600, minWidth: 0 }}>
          <div
            title={
              isAiReady
                ? `${isRemoteProvider ? activeProviderLabel : 'Local Ollama'}${activeDisplayModel ? ` · ${activeDisplayModel}` : ''}`
                : isRemoteProvider
                  ? `${activeProviderLabel} offline${modelGatewayStatus.endpoint_url ? ` (${modelGatewayStatus.endpoint_url})` : ''}`
                  : 'No active LLM connected. Configure Remote Qwen or local Ollama.'
            }
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 5,
              whiteSpace: 'nowrap',
              maxWidth: '100%',
              minWidth: 0,
              color: isAiReady ? '#34d399' : isStartingLocalEngine ? '#fbbf24' : '#f43f5e',
              background: isAiReady
                ? 'rgba(52, 211, 153, 0.1)'
                : isStartingLocalEngine ? 'rgba(251, 191, 36, 0.1)' : 'rgba(244, 63, 94, 0.1)',
              padding: '3px 8px',
              borderRadius: 12,
              border: `1px solid ${
                isAiReady
                  ? 'rgba(52, 211, 153, 0.3)'
                  : isStartingLocalEngine ? 'rgba(251, 191, 36, 0.3)' : 'rgba(244, 63, 94, 0.3)'
              }`
            }}
          >
            <span className={isStartingLocalEngine ? 'pulse-subtle' : ''} style={{ fontSize: 10, lineHeight: 1, flexShrink: 0 }}>●</span>
            {isAiReady ? (
              <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {isRemoteProvider
                  ? `${activeProviderLabel} Ready${activeDisplayModel ? ` · ${activeDisplayModel}` : ''}`
                  : 'AI Ready'}
              </span>
            ) : isStartingLocalEngine ? (
              'Starting AI…'
            ) : (
              <span>{isRemoteProvider ? `${activeProviderLabel} Offline` : 'Offline'}</span>
            )}
          </div>
          {!isAiReady && !isStartingLocalEngine && (
            <details style={{ color: '#94a3b8', cursor: 'pointer' }}>
              <summary>Setup</summary>
              <div
                style={{
                  position: 'absolute',
                  background: '#0a0e0c',
                  border: '1px solid #1a2921',
                  padding: 10,
                  borderRadius: 8,
                  zIndex: 50,
                  marginTop: 4,
                  fontSize: 11,
                  lineHeight: 1.45,
                  maxWidth: 260,
                  boxShadow: '0 4px 14px rgba(0,0,0,0.55)'
                }}
              >
                <div style={{ marginBottom: 6 }}>
                  Connect your <strong>Remote Qwen</strong> (Python / vLLM) server in LLM Settings, or optionally run <code>ollama serve</code> for local fallback.
                </div>
                <button
                  type="button"
                  onClick={() => setShowRemoteLlmModal(true)}
                  style={{
                    background: '#064e3b',
                    color: '#6ee7b7',
                    border: '1px solid #047857',
                    borderRadius: 5,
                    padding: '3px 8px',
                    fontSize: 10.5,
                    fontWeight: 700,
                    cursor: 'pointer'
                  }}
                >
                  Open LLM Settings
                </button>
              </div>
            </details>
          )}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 5, flexWrap: 'wrap', justifyContent: 'flex-end' }}>
          {datasetLoaded && onSaveFile && (
            <button
              onClick={onSaveFile}
              disabled={isSaving}
              style={{
                background: '#16a34a',
                color: '#ffffff',
                border: 'none',
                borderRadius: 6,
                padding: '4px 8px',
                fontSize: 11,
                fontWeight: 700,
                cursor: isSaving ? 'not-allowed' : 'pointer',
                display: 'inline-flex',
                alignItems: 'center',
                gap: 4,
                whiteSpace: 'nowrap',
                boxShadow: '0 2px 6px rgba(22,163,74,0.3)',
                transition: 'all 0.15s ease',
                opacity: isSaving ? 0.6 : 1
              }}
              title="Save changes back to dataset"
            >
              <Save size={12} />
              {isSaving ? 'Saving…' : 'Save'}
            </button>
          )}

          {!isRemoteProvider && availableModels.length > 0 && (
            <select
              aria-label="Select Ollama model"
              value={activeModel || availableModels[0]?.name || ''}
              onChange={(e) => handleModelChange(e.target.value)}
              title="Switch local Ollama LLM model"
              style={{
                background: '#0d1511',
                color: '#a7f3d0',
                border: '1px solid #1f3529',
                borderRadius: 6,
                padding: '3px 6px',
                fontSize: 10,
                fontWeight: 600,
                maxWidth: 118,
                cursor: 'pointer'
              }}
            >
              {availableModels.map((m) => (
                <option key={m.name} value={m.name}>{m.name}</option>
              ))}
            </select>
          )}
          <button
            type="button"
            onClick={() => {
              setShowThreadsPopover(false);
              setShowExportMenu(false);
              setShowExtensionsPopover(false);
              setShowRemoteLlmModal(true);
            }}
            aria-label="LLM Settings"
            title={
              isRemoteProvider
                ? `Configure Remote LLM (${activeDisplayModel || activeProviderLabel})`
                : 'Configure Remote Qwen (Python / vLLM) or Local Ollama'
            }
            style={{
              background: showRemoteLlmModal ? '#0d2319' : '#0d1511',
              color: showRemoteLlmModal || (isRemoteProvider && isAiReady) ? '#6ee7b7' : '#94a3b8',
              border: `1px solid ${showRemoteLlmModal || (isRemoteProvider && isAiReady) ? '#10b981' : '#1f3529'}`,
              borderRadius: 6,
              padding: '4px 8px',
              fontSize: 10.5,
              fontWeight: 700,
              cursor: 'pointer',
              display: 'inline-flex',
              alignItems: 'center',
              gap: 4,
              whiteSpace: 'nowrap',
            }}
          >
            <Server size={12} />
            <span>{isRemoteProvider ? 'Remote Qwen' : 'LLM Settings'}</span>
          </button>
          <button
            type="button"
            onClick={handleToggleThreadsPopover}
            aria-expanded={showThreadsPopover}
            aria-label="Saved Chat Threads"
            title="Switch saved chat threads or start a new chat"
            style={{
              background: showThreadsPopover ? '#0d2319' : '#0d1511',
              color: showThreadsPopover ? '#6ee7b7' : '#94a3b8',
              border: `1px solid ${showThreadsPopover ? '#10b981' : '#1f3529'}`,
              borderRadius: 6,
              padding: '4px 8px',
              fontSize: 10.5,
              fontWeight: 700,
              cursor: 'pointer',
              display: 'inline-flex',
              alignItems: 'center',
              gap: 4,
              whiteSpace: 'nowrap',
            }}
          >
            <History size={12} />
            <span>Threads</span>
          </button>

          <button
            type="button"
            onClick={() => {
              const next = !showExportMenu;
              setShowExportMenu(next);
              if (next) {
                setShowThreadsPopover(false);
                setShowExtensionsPopover(false);
              }
            }}
            aria-expanded={showExportMenu}
            aria-label="Export Reproducible Pipeline"
            title="Export chat pipeline as Jupyter Notebook (.ipynb) or Python (.py)"
            style={{
              background: showExportMenu ? '#0d2319' : '#0d1511',
              color: showExportMenu ? '#6ee7b7' : '#94a3b8',
              border: `1px solid ${showExportMenu ? '#10b981' : '#1f3529'}`,
              borderRadius: 6,
              padding: '4px 8px',
              fontSize: 10.5,
              fontWeight: 700,
              cursor: 'pointer',
              display: 'inline-flex',
              alignItems: 'center',
              gap: 4,
              whiteSpace: 'nowrap',
            }}
          >
            <Download size={12} />
            <span>Export</span>
          </button>

          {typeof onToggleCopilotCollapse === 'function' && (
            <button
              type="button"
              onClick={onToggleCopilotCollapse}
              aria-label="Collapse Copilot panel"
              title="Collapse Copilot panel"
              style={{
                background: '#0d1511',
                color: '#94a3b8',
                border: '1px solid #1f3529',
                borderRadius: 6,
                padding: '4px 6px',
                cursor: 'pointer',
                display: 'inline-flex',
                alignItems: 'center',
                justifyContent: 'center',
              }}
            >
              <PanelRightClose size={13} />
            </button>
          )}
        </div>
      </div>

      {/* Lazy Saved Chat Threads Popover (zero clutter when closed) */}
      {showThreadsPopover && (
        <div
          role="dialog"
          aria-label="Saved Chat Threads"
          className="dark-scrollbar"
          style={{
            position: 'absolute',
            top: 42,
            right: 10,
            width: 'min(340px, calc(100% - 20px))',
            maxHeight: 420,
            overflowY: 'auto',
            background: '#080d0b',
            border: '1px solid #1f3a2c',
            borderRadius: 10,
            padding: 10,
            zIndex: 62,
            boxShadow: '0 14px 36px rgba(0, 0, 0, 0.65)',
            display: 'flex',
            flexDirection: 'column',
            gap: 8,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', borderBottom: '1px solid #16281e', paddingBottom: 6 }}>
            <span style={{ fontSize: 11, fontWeight: 700, color: '#6ee7b7', display: 'inline-flex', alignItems: 'center', gap: 5 }}>
              <History size={12} />
              <span>Chat Threads</span>
            </span>
            <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
              <button
                type="button"
                onClick={handleNewChat}
                style={{
                  background: '#064e3b',
                  color: '#6ee7b7',
                  border: '1px solid #047857',
                  borderRadius: 5,
                  padding: '2px 7px',
                  fontSize: 10,
                  fontWeight: 700,
                  cursor: 'pointer',
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 3,
                }}
              >
                <Plus size={11} />
                <span>+ New Chat</span>
              </button>
              <button
                type="button"
                onClick={loadSavedThreads}
                disabled={threadsLoading}
                title="Refresh threads"
                style={{
                  background: 'transparent',
                  border: '1px solid #1f3529',
                  borderRadius: 5,
                  color: '#94a3b8',
                  cursor: threadsLoading ? 'not-allowed' : 'pointer',
                  padding: '2px 5px',
                  display: 'inline-flex',
                  alignItems: 'center',
                }}
              >
                <RefreshCw size={11} className={threadsLoading ? 'spin' : ''} />
              </button>
              <button
                type="button"
                onClick={() => setShowThreadsPopover(false)}
                title="Close threads"
                style={{
                  background: 'transparent',
                  border: 'none',
                  color: '#94a3b8',
                  cursor: 'pointer',
                  padding: 2,
                  display: 'inline-flex',
                  alignItems: 'center',
                }}
              >
                <X size={13} />
              </button>
            </div>
          </div>

          {threadsError && (
            <div style={{ fontSize: 10, color: '#fda4af', background: 'rgba(244, 63, 94, 0.12)', border: '1px solid rgba(244, 63, 94, 0.35)', borderRadius: 6, padding: '5px 8px' }}>
              {threadsError}
            </div>
          )}

          {threadsLoading && savedThreads.length === 0 ? (
            <div style={{ fontSize: 11, color: '#94a3b8', padding: '8px 4px' }}>Loading saved threads…</div>
          ) : savedThreads.length === 0 ? (
            <div style={{ fontSize: 10.5, color: '#64748b', padding: '8px 4px' }}>
              No saved threads yet. Start chatting to auto-save conversations locally.
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
              {savedThreads.map((th) => {
                const isCurrent = th.thread_id === activeThreadId;
                const isLoadingRow = loadingThreadId === th.thread_id;
                const isDeletingRow = deletingThreadId === th.thread_id;
                const timeLabel = formatThreadTimestamp(th.updated_at || th.created_at);
                return (
                  <div
                    key={th.thread_id}
                    role="button"
                    tabIndex={0}
                    onClick={() => handleLoadThread(th.thread_id)}
                    onKeyDown={(ev) => {
                      if (ev.key === 'Enter' || ev.key === ' ') {
                        ev.preventDefault();
                        handleLoadThread(th.thread_id);
                      }
                    }}
                    style={{
                      display: 'flex',
                      alignItems: 'flex-start',
                      justifyContent: 'space-between',
                      gap: 8,
                      padding: '6px 8px',
                      background: isCurrent ? '#0d2319' : '#0d1511',
                      border: `1px solid ${isCurrent ? '#10b981' : '#182b20'}`,
                      borderRadius: 6,
                      cursor: isLoadingRow ? 'wait' : 'pointer',
                    }}
                  >
                    <div style={{ minWidth: 0, flex: 1 }}>
                      <div style={{ fontSize: 11, fontWeight: 600, color: isCurrent ? '#6ee7b7' : '#e2e8f0', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {isLoadingRow ? 'Loading… ' : ''}{th.title || 'Untitled Chat'}
                      </div>
                      <div style={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 6, marginTop: 2, fontSize: 9.5, color: '#64748b' }}>
                        <span>{th.message_count ?? 0} msgs</span>
                        {timeLabel && <span>· {timeLabel}</span>}
                        {th.dataset_name && (
                          <span style={{ color: '#93c5fd', background: '#0f172a', border: '1px solid #1e293b', borderRadius: 4, padding: '0 4px', maxWidth: 120, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                            {th.dataset_name}
                          </span>
                        )}
                      </div>
                    </div>
                    <button
                      type="button"
                      disabled={isDeletingRow}
                      onClick={(e) => {
                        e.stopPropagation();
                        handleDeleteThread(th.thread_id);
                      }}
                      aria-label={`Delete thread ${th.title || th.thread_id}`}
                      title="Delete thread"
                      style={{
                        flexShrink: 0,
                        background: 'transparent',
                        border: '1px solid #3f1d24',
                        borderRadius: 4,
                        color: '#fda4af',
                        padding: '3px 5px',
                        cursor: isDeletingRow ? 'not-allowed' : 'pointer',
                        display: 'inline-flex',
                        alignItems: 'center',
                        opacity: isDeletingRow ? 0.5 : 1,
                      }}
                    >
                      <Trash2 size={11} />
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* Compact Reproducible Notebook & Script Export Menu */}
      {showExportMenu && (
        <div
          role="dialog"
          aria-label="Export Reproducible Pipeline"
          style={{
            position: 'absolute',
            top: 42,
            right: 10,
            width: 'min(260px, calc(100% - 20px))',
            background: '#080d0b',
            border: '1px solid #1f3a2c',
            borderRadius: 10,
            padding: 10,
            zIndex: 62,
            boxShadow: '0 14px 36px rgba(0, 0, 0, 0.65)',
            display: 'flex',
            flexDirection: 'column',
            gap: 6,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', borderBottom: '1px solid #16281e', paddingBottom: 5 }}>
            <span style={{ fontSize: 11, fontWeight: 700, color: '#6ee7b7' }}>
              Export Reproducible Pipeline
            </span>
            <button
              type="button"
              onClick={() => setShowExportMenu(false)}
              title="Close export menu"
              style={{ background: 'transparent', border: 'none', color: '#94a3b8', cursor: 'pointer', padding: 2, display: 'inline-flex', alignItems: 'center' }}
            >
              <X size={13} />
            </button>
          </div>

          <button
            type="button"
            disabled={Boolean(exportingKey)}
            onClick={() => handleExportNotebook({ format: 'ipynb', scopeKey: 'header' })}
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              padding: '6px 8px',
              borderRadius: 6,
              border: '1px solid #182b20',
              background: '#0d1511',
              color: '#e2e8f0',
              fontSize: 11,
              fontWeight: 600,
              cursor: exportingKey ? 'not-allowed' : 'pointer',
            }}
          >
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              <FileText size={12} color="#34d399" />
              <span>Export .ipynb</span>
            </span>
            <span style={{ fontSize: 9.5, color: '#64748b' }}>
              {exportingKey === 'header:ipynb' ? 'Exporting…' : 'Jupyter'}
            </span>
          </button>

          <button
            type="button"
            disabled={Boolean(exportingKey)}
            onClick={() => handleExportNotebook({ format: 'py', scopeKey: 'header' })}
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              padding: '6px 8px',
              borderRadius: 6,
              border: '1px solid #182b20',
              background: '#0d1511',
              color: '#e2e8f0',
              fontSize: 11,
              fontWeight: 600,
              cursor: exportingKey ? 'not-allowed' : 'pointer',
            }}
          >
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              <FileCode size={12} color="#38bdf8" />
              <span>Export .py</span>
            </span>
            <span style={{ fontSize: 9.5, color: '#64748b' }}>
              {exportingKey === 'header:py' ? 'Exporting…' : 'Script'}
            </span>
          </button>

          {exportError && (
            <div
              role="alert"
              style={{
                fontSize: 10,
                color: '#fda4af',
                background: 'rgba(244, 63, 94, 0.12)',
                border: '1px solid rgba(244, 63, 94, 0.35)',
                borderRadius: 6,
                padding: '5px 8px',
                lineHeight: 1.35,
              }}
            >
              {exportError}
            </div>
          )}
        </div>
      )}

      {/* Lazy Skills, Plugins & MCP Inspector Popover (zero clutter when closed) */}
      {false && showExtensionsPopover && (
        <div
          role="dialog"
          aria-label="Skills and MCP Inspector"
          className="dark-scrollbar"
          style={{
            position: 'absolute',
            top: 42,
            right: 10,
            width: 'min(360px, calc(100% - 20px))',
            maxHeight: 'min(540px, 75vh)',
            overflowY: 'auto',
            background: '#080d0b',
            border: '1px solid #1f3a2c',
            borderRadius: 10,
            padding: 10,
            zIndex: 60,
            boxShadow: '0 14px 36px rgba(0, 0, 0, 0.65)',
            display: 'flex',
            flexDirection: 'column',
            gap: 10,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', borderBottom: '1px solid #16281e', paddingBottom: 6 }}>
            <span style={{ fontSize: 11, fontWeight: 700, color: '#6ee7b7' }}>
              ⚡ Skills, Plugins &amp; MCP
            </span>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <button
                type="button"
                onClick={loadExtensionsData}
                disabled={extensionsLoading}
                title="Refresh extensions"
                style={{
                  background: 'transparent',
                  border: '1px solid #1f3529',
                  borderRadius: 5,
                  color: '#94a3b8',
                  cursor: extensionsLoading ? 'not-allowed' : 'pointer',
                  padding: '2px 5px',
                  display: 'inline-flex',
                  alignItems: 'center',
                }}
              >
                <RefreshCw size={11} className={extensionsLoading ? 'spin' : ''} />
              </button>
              <button
                type="button"
                onClick={() => setShowExtensionsPopover(false)}
                title="Close extensions inspector"
                style={{
                  background: 'transparent',
                  border: 'none',
                  color: '#94a3b8',
                  cursor: 'pointer',
                  padding: 2,
                  display: 'inline-flex',
                  alignItems: 'center',
                }}
              >
                <X size={13} />
              </button>
            </div>
          </div>

          {extensionsError && (
            <div style={{ fontSize: 10, color: '#fda4af', background: 'rgba(244, 63, 94, 0.12)', border: '1px solid rgba(244, 63, 94, 0.35)', borderRadius: 6, padding: '5px 8px' }}>
              {extensionsError}
            </div>
          )}

          {extensionsLoading && extensionsData.skills.length === 0 && extensionsData.plugins.length === 0 && extensionsData.mcpServers.length === 0 && modelAdvisor.recommendations.length === 0 ? (
            <div style={{ fontSize: 11, color: '#94a3b8', padding: '8px 4px' }}>Loading Skills &amp; MCP status…</div>
          ) : (
            <>
              <div>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 4 }}>
                  <span style={{ fontSize: 10, fontWeight: 700, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                    Agent Control
                  </span>
                  <span style={{ fontSize: 9.5, fontWeight: 700, color: agentControl.full_access ? '#fbbf24' : '#38bdf8' }}>
                    {agentControl.saving ? 'Saving…' : (agentControl.full_access ? 'Expanded scope' : 'Workspace scope')}
                  </span>
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6, padding: '6px 8px', background: '#0d1511', border: '1px solid #182b20', borderRadius: 6 }}>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                    <span style={{ fontSize: 10.5, color: '#cbd5e1' }}>Permission Policy</span>
                    <div style={{ display: 'flex', gap: 3 }}>
                      {AGENT_POLICY_OPTIONS.map((opt) => {
                        const active = agentControl.policy === opt.value;
                        return (
                          <button
                            key={opt.value}
                            type="button"
                            disabled={agentControl.saving}
                            onClick={() => handleUpdateAgentPolicy({ policy: opt.value })}
                            style={{
                              padding: '2px 6px',
                              borderRadius: 999,
                              border: `1px solid ${active ? '#047857' : '#334155'}`,
                              background: active ? '#064e3b' : '#1e293b',
                              color: active ? '#6ee7b7' : '#94a3b8',
                              fontSize: 9.5,
                              fontWeight: 700,
                              cursor: agentControl.saving ? 'not-allowed' : 'pointer',
                            }}
                          >
                            {opt.label}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                    <span style={{ fontSize: 10.5, color: '#cbd5e1' }}>Expanded filesystem scope</span>
                    <button
                      type="button"
                      disabled={agentControl.saving}
                      onClick={() => handleUpdateAgentPolicy({ full_access: !agentControl.full_access })}
                      style={{
                        padding: '2px 8px',
                        borderRadius: 999,
                        border: `1px solid ${agentControl.full_access ? '#d97706' : '#334155'}`,
                        background: agentControl.full_access ? '#451a03' : '#1e293b',
                        color: agentControl.full_access ? '#fde68a' : '#94a3b8',
                        fontSize: 10,
                        fontWeight: 700,
                        cursor: agentControl.saving ? 'not-allowed' : 'pointer',
                      }}
                    >
                      {agentControl.full_access ? 'Enabled' : 'Disabled'}
                    </button>
                  </div>
                  <div style={{ fontSize: 9.5, color: '#64748b', lineHeight: 1.35 }}>
                    {agentControl.full_access
                      ? 'Broader approved roots; sandboxing, confirmations and effect journal still apply'
                      : 'Access is limited to explicitly authorized workspaces'}
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                    <span style={{ flex: 1, minWidth: 0, fontSize: 9.5, color: '#64748b', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      Active workspace: {agentControl.active_workspace || 'none'} · Authorized: {agentControl.authorized_workspaces.length}
                    </span>
                    <button
                      type="button"
                      disabled={!lastTerminalRunId || !lastUndoAvailable || undoState.saving}
                      onClick={() => handleUndoCopilotRun(lastTerminalRunId)}
                      title={lastUndoAvailable ? `Undo reversible effects from ${lastTerminalRunId}` : 'The last run has no journal-proven reversible effects'}
                      style={{
                        flexShrink: 0,
                        padding: '1px 6px',
                        borderRadius: 4,
                        border: '1px solid #1f3529',
                        background: 'transparent',
                        color: lastUndoAvailable && !undoState.saving ? '#94a3b8' : '#475569',
                        fontSize: 9.5,
                        fontWeight: 600,
                        cursor: !lastUndoAvailable || undoState.saving ? 'not-allowed' : 'pointer',
                      }}
                    >
                      {undoState.saving ? 'Undoing…' : '↺ Undo run'}
                    </button>
                  </div>
                  {undoState.message && (
                    <div style={{ fontSize: 9.5, color: undoState.ok === false ? '#fda4af' : '#86efac', lineHeight: 1.35 }}>
                      {undoState.message}
                    </div>
                  )}
                  <div style={{ display: 'flex', gap: 4 }}>
                    <input
                      type="text"
                      value={workspacePathDraft}
                      onChange={(e) => setWorkspacePathDraft(e.target.value)}
                      onKeyDown={(e) => { if (e.key === 'Enter') handleAuthorizeWorkspace(); }}
                      placeholder="Absolute folder path…"
                      spellCheck={false}
                      style={{
                        flex: 1,
                        minWidth: 0,
                        background: '#070c09',
                        border: '1px solid #1f3529',
                        borderRadius: 5,
                        color: '#e2e8f0',
                        fontSize: 9.5,
                        padding: '3px 6px',
                        outline: 'none',
                      }}
                    />
                    <button
                      type="button"
                      disabled={agentControl.saving}
                      onClick={handleBrowseWorkspace}
                      style={{ flexShrink: 0, padding: '3px 7px', borderRadius: 5, border: '1px solid #334155', background: '#111827', color: '#cbd5e1', fontSize: 9.5, cursor: agentControl.saving ? 'not-allowed' : 'pointer' }}
                    >
                      Browse…
                    </button>
                    <button
                      type="button"
                      disabled={agentControl.saving || !workspacePathDraft.trim()}
                      onClick={handleAuthorizeWorkspace}
                      style={{
                        flexShrink: 0,
                        padding: '3px 8px',
                        borderRadius: 5,
                        border: '1px solid #1f3529',
                        background: '#0f1f17',
                        color: agentControl.saving || !workspacePathDraft.trim() ? '#64748b' : '#6ee7b7',
                        fontSize: 9.5,
                        fontWeight: 700,
                        cursor: agentControl.saving || !workspacePathDraft.trim() ? 'not-allowed' : 'pointer',
                      }}
                    >
                      Authorize
                    </button>
                  </div>
                </div>
              </div>

              <div>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 4 }}>
                  <span style={{ fontSize: 10, fontWeight: 700, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                    Model Scaling &amp; Hardware Advisor
                  </span>
                  <span style={{ fontSize: 9.5, fontWeight: 700, color: '#6ee7b7' }}>
                    {modelAdvisor.memory?.total_gb != null
                      ? `${modelAdvisor.memory.available_gb ?? '?'} / ${modelAdvisor.memory.total_gb} GB RAM`
                      : 'RAM telemetry N/A'}
                    {modelAdvisor.ram_tier ? ` · ${String(modelAdvisor.ram_tier).replace('_', ' ')}` : ''}
                  </span>
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 5, padding: '6px 8px', background: '#0d1511', border: '1px solid #182b20', borderRadius: 6 }}>
                  {modelAdvisorFeedback && (
                    <div
                      role="alert"
                      style={{
                        fontSize: 9.5,
                        lineHeight: 1.35,
                        color: modelAdvisorFeedback.ok ? '#86efac' : '#fda4af',
                        background: modelAdvisorFeedback.ok ? 'rgba(16, 185, 129, 0.1)' : 'rgba(244, 63, 94, 0.12)',
                        border: `1px solid ${modelAdvisorFeedback.ok ? 'rgba(16, 185, 129, 0.35)' : 'rgba(244, 63, 94, 0.35)'}`,
                        borderRadius: 5,
                        padding: '4px 7px',
                      }}
                    >
                      {modelAdvisorFeedback.message}
                    </div>
                  )}
                  {(!Array.isArray(modelAdvisor.recommendations) || modelAdvisor.recommendations.length === 0) ? (
                    <div style={{ fontSize: 10, color: '#64748b' }}>No model recommendations available yet.</div>
                  ) : (
                    modelAdvisor.recommendations.map((rec) => {
                      const isCurrent = Boolean(rec.active || (activeModel && activeModel === rec.model_name));
                      const isPulling = pullingModelName === rec.model_name;
                      return (
                        <div
                          key={rec.model_name}
                          style={{
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'space-between',
                            gap: 8,
                            padding: '5px 7px',
                            background: '#070c09',
                            border: `1px solid ${isCurrent ? '#10b981' : rec.recommended ? '#1f4e37' : '#16281e'}`,
                            borderRadius: 6,
                          }}
                        >
                          <div style={{ minWidth: 0, flex: 1 }}>
                            <div style={{ display: 'flex', alignItems: 'center', gap: 5, flexWrap: 'wrap' }}>
                              <span style={{ fontSize: 10.5, fontWeight: 700, color: '#e2e8f0' }}>
                                {rec.model_name}
                              </span>
                              {rec.recommended && (
                                <span style={{ fontSize: 8.5, fontWeight: 700, color: '#6ee7b7', background: '#064e3b', border: '1px solid #047857', borderRadius: 4, padding: '0 4px' }}>
                                  Recommended
                                </span>
                              )}
                              {isCurrent && (
                                <span style={{ fontSize: 8.5, fontWeight: 700, color: '#7dd3fc', background: '#082f49', border: '1px solid #0369a1', borderRadius: 4, padding: '0 4px' }}>
                                  Active
                                </span>
                              )}
                            </div>
                            <div style={{ fontSize: 9.5, color: '#94a3b8', marginTop: 1, lineHeight: 1.3 }}>
                              ~{rec.size_gb_approx} GB · min {rec.min_ram_gb} GB RAM — {rec.reason}
                            </div>
                          </div>
                          {rec.installed ? (
                            <button
                              type="button"
                              disabled={isCurrent}
                              onClick={() => handleModelChange(rec.model_name)}
                              style={{
                                flexShrink: 0,
                                padding: '2px 8px',
                                borderRadius: 999,
                                border: `1px solid ${isCurrent ? '#1e293b' : '#047857'}`,
                                background: isCurrent ? '#111827' : '#064e3b',
                                color: isCurrent ? '#64748b' : '#6ee7b7',
                                fontSize: 9.5,
                                fontWeight: 700,
                                cursor: isCurrent ? 'default' : 'pointer',
                              }}
                            >
                              {isCurrent ? 'In Use' : 'Switch'}
                            </button>
                          ) : (
                            <button
                              type="button"
                              disabled={Boolean(pullingModelName)}
                              onClick={() => handlePullModel(rec.model_name)}
                              style={{
                                flexShrink: 0,
                                padding: '2px 8px',
                                borderRadius: 999,
                                border: '1px solid #1d4ed8',
                                background: '#172554',
                                color: '#93c5fd',
                                fontSize: 9.5,
                                fontWeight: 700,
                                cursor: pullingModelName ? 'not-allowed' : 'pointer',
                                opacity: pullingModelName && !isPulling ? 0.55 : 1,
                              }}
                            >
                              {isPulling ? 'Pulling…' : 'Pull'}
                            </button>
                          )}
                        </div>
                      );
                    })
                  )}
                </div>
              </div>

              <div>
                <div style={{ fontSize: 10, fontWeight: 700, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.04em', marginBottom: 4 }}>
                  Plugins ({extensionsData.plugins.length})
                </div>
                {extensionsData.plugins.length === 0 ? (
                  <div style={{ fontSize: 10, color: '#64748b' }}>No local plugins discovered.</div>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                    {extensionsData.plugins.map((plg) => {
                      const isToggling = togglingPluginId === plg.id;
                      return (
                        <div
                          key={plg.id}
                          style={{
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'space-between',
                            gap: 8,
                            padding: '5px 8px',
                            background: '#0d1511',
                            border: '1px solid #182b20',
                            borderRadius: 6,
                          }}
                        >
                          <div style={{ minWidth: 0 }}>
                            <div style={{ fontSize: 11, fontWeight: 600, color: '#e2e8f0', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                              {plg.name || plg.id}
                              {plg.version ? <span style={{ color: '#64748b', fontSize: 10, marginLeft: 4 }}>v{plg.version}</span> : null}
                            </div>
                            {plg.description && (
                              <div style={{ fontSize: 10, color: '#94a3b8', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                                {plg.description}
                              </div>
                            )}
                          </div>
                          <button
                            type="button"
                            disabled={isToggling}
                            onClick={() => handleTogglePlugin(plg.id, !plg.enabled)}
                            style={{
                              flexShrink: 0,
                              padding: '2px 8px',
                              borderRadius: 999,
                              border: `1px solid ${plg.enabled ? '#047857' : '#334155'}`,
                              background: plg.enabled ? '#064e3b' : '#1e293b',
                              color: plg.enabled ? '#6ee7b7' : '#94a3b8',
                              fontSize: 10,
                              fontWeight: 700,
                              cursor: isToggling ? 'not-allowed' : 'pointer',
                            }}
                          >
                            {isToggling ? '…' : (plg.enabled ? 'Enabled' : 'Disabled')}
                          </button>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              <div>
                <div style={{ fontSize: 10, fontWeight: 700, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.04em', marginBottom: 4 }}>
                  Active Skills ({extensionsData.skills.length})
                </div>
                {extensionsData.skills.length === 0 ? (
                  <div style={{ fontSize: 10, color: '#64748b' }}>No active skills discovered.</div>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                    {extensionsData.skills.map((sk) => (
                      <div
                        key={`${sk.source || 'skill'}:${sk.name}`}
                        style={{
                          padding: '5px 8px',
                          background: '#0d1511',
                          border: '1px solid #182b20',
                          borderRadius: 6,
                        }}
                      >
                        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                          <span style={{ fontSize: 11, fontWeight: 600, color: '#a7f3d0' }}>{sk.name}</span>
                          <span style={{ fontSize: 9, color: '#64748b', textTransform: 'uppercase', background: '#070c09', padding: '1px 5px', borderRadius: 4, border: '1px solid #16281e' }}>
                            {sk.source || 'builtin'}
                          </span>
                        </div>
                        {sk.description && (
                          <div style={{ fontSize: 10, color: '#94a3b8', marginTop: 2, lineHeight: 1.35 }}>
                            {sk.description}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 4 }}>
                  <span style={{ fontSize: 10, fontWeight: 700, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                    Privacy &amp; Network Shield
                  </span>
                  <span style={{ fontSize: 9.5, fontWeight: 700, color: extensionsData.networkPolicy?.air_gap_mode ? '#38bdf8' : '#fbbf24' }}>
                    {extensionsData.networkPolicy?.air_gap_mode ? '100% Air-Gapped' : 'Controlled Online (PII-Redacted)'}
                  </span>
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 5, padding: '6px 8px', background: '#0d1511', border: '1px solid #182b20', borderRadius: 6 }}>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: 10.5, color: '#cbd5e1' }}>
                    <span>Web Search (PII-Redacted HTTPS)</span>
                    <button
                      type="button"
                      disabled={savingPolicy}
                      onClick={() => handleUpdateNetworkPolicy({ allow_web_search: !extensionsData.networkPolicy?.allow_web_search })}
                      style={{
                        padding: '2px 8px',
                        borderRadius: 999,
                        border: `1px solid ${extensionsData.networkPolicy?.allow_web_search ? '#d97706' : '#334155'}`,
                        background: extensionsData.networkPolicy?.allow_web_search ? '#451a03' : '#1e293b',
                        color: extensionsData.networkPolicy?.allow_web_search ? '#fde68a' : '#94a3b8',
                        fontSize: 10,
                        fontWeight: 700,
                        cursor: savingPolicy ? 'not-allowed' : 'pointer',
                      }}
                    >
                      {extensionsData.networkPolicy?.allow_web_search ? 'Enabled' : 'Blocked'}
                    </button>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: 10.5, color: '#cbd5e1' }}>
                    <span>Remote HTTP MCP Servers</span>
                    <button
                      type="button"
                      disabled={savingPolicy}
                      onClick={() => handleUpdateNetworkPolicy({ allow_network_mcp: !extensionsData.networkPolicy?.allow_network_mcp })}
                      style={{
                        padding: '2px 8px',
                        borderRadius: 999,
                        border: `1px solid ${extensionsData.networkPolicy?.allow_network_mcp ? '#d97706' : '#334155'}`,
                        background: extensionsData.networkPolicy?.allow_network_mcp ? '#451a03' : '#1e293b',
                        color: extensionsData.networkPolicy?.allow_network_mcp ? '#fde68a' : '#94a3b8',
                        fontSize: 10,
                        fontWeight: 700,
                        cursor: savingPolicy ? 'not-allowed' : 'pointer',
                      }}
                    >
                      {extensionsData.networkPolicy?.allow_network_mcp ? 'Enabled' : 'Blocked'}
                    </button>
                  </div>
                  <div style={{ display: 'flex', gap: 4, alignItems: 'center', marginTop: 2 }}>
                    <input
                      type="text"
                      value={allowedDomainsDraft}
                      onChange={(e) => setAllowedDomainsDraft(e.target.value)}
                      placeholder="Allowed domains (comma-separated, optional)"
                      style={{ flex: 1, minWidth: 0, background: '#070c09', color: '#e2e8f0', border: '1px solid #1f3529', borderRadius: 5, padding: '3px 6px', fontSize: 10 }}
                    />
                    <button
                      type="button"
                      disabled={savingPolicy}
                      onClick={() => handleUpdateNetworkPolicy({
                        allowed_domains: allowedDomainsDraft.split(',').map(s => s.trim()).filter(Boolean),
                      })}
                      style={{ padding: '3px 7px', borderRadius: 5, border: '1px solid #1f3529', background: '#112219', color: '#6ee7b7', fontSize: 10, fontWeight: 700, cursor: 'pointer' }}
                    >
                      Apply
                    </button>
                  </div>
                  <div style={{ fontSize: 9.5, color: '#6ee7b7' }}>
                    Outbound PII &amp; Secret Redaction: {extensionsData.networkPolicy?.pii_redact_outbound !== false ? 'ACTIVE' : 'OFF'}
                  </div>
                  {Array.isArray(extensionsData.networkAudit) && extensionsData.networkAudit.length > 0 && (
                    <details style={{ fontSize: 9.5, color: '#94a3b8', marginTop: 2 }}>
                      <summary style={{ cursor: 'pointer', color: '#93c5fd' }}>
                        Recent Outbound Audit ({extensionsData.networkAudit.length})
                      </summary>
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 2, marginTop: 4, maxHeight: 80, overflowY: 'auto' }}>
                        {extensionsData.networkAudit.slice(0, 6).map((a, idx) => (
                          <div key={idx} style={{ fontFamily: 'var(--font-mono)', fontSize: 9 }}>
                            [{a.status}] {a.kind} → {a.domain || a.target}
                          </div>
                        ))}
                      </div>
                    </details>
                  )}
                </div>
              </div>

              <div>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 4 }}>
                  <span style={{ fontSize: 10, fontWeight: 700, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                    MCP Servers ({extensionsData.mcpServers.length})
                  </span>
                  <button
                    type="button"
                    onClick={() => setShowAddMcpForm(prev => !prev)}
                    style={{ fontSize: 9.5, fontWeight: 700, padding: '1px 6px', borderRadius: 5, border: '1px solid #1f3529', background: '#0d1511', color: '#6ee7b7', cursor: 'pointer' }}
                  >
                    {showAddMcpForm ? 'Cancel' : '+ Add MCP'}
                  </button>
                </div>
                {showAddMcpForm && (
                  <form onSubmit={handleAddMcpServer} style={{ display: 'flex', flexDirection: 'column', gap: 5, padding: 7, marginBottom: 6, background: '#0d1511', border: '1px solid #1f3529', borderRadius: 6 }}>
                    <div style={{ display: 'flex', gap: 4 }}>
                      <input
                        type="text"
                        placeholder="Server name"
                        value={mcpDraft.name}
                        onChange={(e) => setMcpDraft(prev => ({ ...prev, name: e.target.value }))}
                        style={{ flex: 1, minWidth: 0, background: '#070c09', color: '#e2e8f0', border: '1px solid #1f3529', borderRadius: 5, padding: '3px 6px', fontSize: 10 }}
                      />
                      <select
                        value={mcpDraft.transport}
                        onChange={(e) => setMcpDraft(prev => ({ ...prev, transport: e.target.value }))}
                        style={{ background: '#070c09', color: '#e2e8f0', border: '1px solid #1f3529', borderRadius: 5, padding: '3px 6px', fontSize: 10 }}
                      >
                        <option value="stdio">stdio</option>
                        <option value="http">http</option>
                      </select>
                    </div>
                    {mcpDraft.transport === 'stdio' ? (
                      <input
                        type="text"
                        placeholder="Command (e.g. npx -y @modelcontextprotocol/server-filesystem .)"
                        value={mcpDraft.command}
                        onChange={(e) => setMcpDraft(prev => ({ ...prev, command: e.target.value }))}
                        style={{ background: '#070c09', color: '#e2e8f0', border: '1px solid #1f3529', borderRadius: 5, padding: '3px 6px', fontSize: 10 }}
                      />
                    ) : (
                      <input
                        type="text"
                        placeholder="HTTPS URL (e.g. https://mcp.example.com/rpc)"
                        value={mcpDraft.url}
                        onChange={(e) => setMcpDraft(prev => ({ ...prev, url: e.target.value }))}
                        style={{ background: '#070c09', color: '#e2e8f0', border: '1px solid #1f3529', borderRadius: 5, padding: '3px 6px', fontSize: 10 }}
                      />
                    )}
                    <button type="submit" style={{ alignSelf: 'flex-end', padding: '3px 9px', borderRadius: 5, border: 'none', background: '#059669', color: '#fff', fontSize: 10, fontWeight: 700, cursor: 'pointer' }}>
                      Save Server
                    </button>
                  </form>
                )}
                {extensionsData.mcpServers.length === 0 ? (
                  <div style={{ fontSize: 10, color: '#64748b' }}>No MCP servers configured.</div>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                    {extensionsData.mcpServers.map((srv) => {
                      const isBlocked = Boolean(srv.blocked_reason);
                      const statusLabel = isBlocked
                        ? srv.blocked_reason
                        : !srv.enabled
                        ? 'Disabled'
                        : srv.connected
                        ? 'Connected'
                        : 'Ready';
                      const testInfo = mcpTestResult[srv.name];
                      return (
                        <div
                          key={srv.name}
                          style={{
                            display: 'flex',
                            flexDirection: 'column',
                            gap: 4,
                            padding: '5px 8px',
                            background: '#0d1511',
                            border: '1px solid #182b20',
                            borderRadius: 6,
                          }}
                        >
                          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                            <div style={{ minWidth: 0 }}>
                              <div style={{ fontSize: 11, fontWeight: 600, color: '#e2e8f0' }}>
                                {srv.name}{' '}
                                <span style={{ fontSize: 9, color: '#64748b', fontFamily: 'var(--font-mono)' }}>
                                  ({srv.transport || 'stdio'})
                                </span>
                              </div>
                              {(srv.command || srv.url) && (
                                <div style={{ fontSize: 9.5, color: '#64748b', fontFamily: 'var(--font-mono)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                                  {srv.command || srv.url}
                                </div>
                              )}
                            </div>
                            <span
                              style={{
                                flexShrink: 0,
                                fontSize: 9.5,
                                fontWeight: 700,
                                padding: '1px 6px',
                                borderRadius: 999,
                                background: isBlocked ? '#2a1215' : srv.enabled ? '#0a1f16' : '#1e293b',
                                color: isBlocked ? '#fca5a5' : srv.enabled ? '#6ee7b7' : '#94a3b8',
                                border: `1px solid ${isBlocked ? '#7f1d1d' : srv.enabled ? '#1b4332' : '#334155'}`,
                              }}
                            >
                              {statusLabel}
                            </span>
                          </div>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 6, justifyContent: 'flex-end' }}>
                            {testInfo && (
                              <span style={{ fontSize: 9.5, color: testInfo.ok ? '#6ee7b7' : '#fda4af', marginRight: 'auto' }}>
                                {testInfo.ok ? `✓ ${testInfo.msg}` : `✕ ${testInfo.msg}`}
                              </span>
                            )}
                            <button
                              type="button"
                              disabled={testingMcpName === srv.name}
                              onClick={() => handleTestMcpServer(srv.name)}
                              style={{ fontSize: 9.5, padding: '1px 6px', borderRadius: 4, border: '1px solid #1f3529', background: '#070c09', color: '#93c5fd', cursor: 'pointer' }}
                            >
                              {testingMcpName === srv.name ? 'Testing…' : 'Test'}
                            </button>
                            <button
                              type="button"
                              onClick={() => handleRemoveMcpServer(srv.name)}
                              style={{ fontSize: 9.5, padding: '1px 6px', borderRadius: 4, border: '1px solid #3f1d24', background: '#1c0f13', color: '#fda4af', cursor: 'pointer' }}
                            >
                              Remove
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              <div>
                <div style={{ fontSize: 10, fontWeight: 700, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.04em', marginBottom: 4 }}>
                  Background Tasks ({Array.isArray(extensionsData.tasks) ? extensionsData.tasks.length : 0})
                </div>
                {!Array.isArray(extensionsData.tasks) || extensionsData.tasks.length === 0 ? (
                  <div style={{ fontSize: 10, color: '#64748b' }}>No background tasks active.</div>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                    {extensionsData.tasks.map((t) => (
                      <div
                        key={t.task_id}
                        style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6, padding: '4px 8px', background: '#0d1511', border: '1px solid #182b20', borderRadius: 6, fontSize: 10 }}
                      >
                        <div style={{ minWidth: 0 }}>
                          <div style={{ color: '#e2e8f0', fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                            {t.label || t.command || t.task_id}
                          </div>
                          <div style={{ color: '#64748b', fontSize: 9 }}>{t.status}</div>
                        </div>
                        {t.status === 'running' && (
                          <button
                            type="button"
                            disabled={stoppingTaskId === t.task_id}
                            onClick={() => handleStopBackgroundTask(t.task_id)}
                            style={{ padding: '1px 7px', borderRadius: 5, border: '1px solid #7f1d1d', background: '#450a0a', color: '#fecaca', fontSize: 9.5, fontWeight: 700, cursor: 'pointer' }}
                          >
                            {stoppingTaskId === t.task_id ? '…' : 'Stop'}
                          </button>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      )}

      {/* Live Focus Banner (Streaming Status Pill) */}
      {currentLiveFocus && (
        <div
          role="status"
          aria-live="polite"
          style={{
            padding: '6px 14px',
            background: 'rgba(8, 14, 11, 0.94)',
            borderBottom: '1px solid #16281e',
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            flexShrink: 0
          }}
        >
          <span
            className="pulse-subtle"
            title={currentLiveFocus}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              fontSize: 11,
              fontWeight: 600,
              color: '#6ee7b7',
              background: 'rgba(16, 185, 129, 0.1)',
              border: '1px solid rgba(52, 211, 153, 0.28)',
              borderRadius: 999,
              padding: '3px 10px',
              maxWidth: '100%',
              overflow: 'hidden',
              textOverflow: 'ellipsis',
              whiteSpace: 'nowrap'
            }}
          >
            <Loader2 size={12} className="spin" color="#34d399" style={{ flexShrink: 0 }} />
            <span style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>{currentLiveFocus}</span>
          </span>
        </div>
      )}

      {/* Chat Messages Feed */}
      <div
        ref={chatFeedRef}
        className="dark-scrollbar"
        style={{
          flex: 1,
          overflowY: 'auto',
          padding: '14px 16px',
          display: 'flex',
          flexDirection: 'column',
          gap: 16
        }}
      >
        {messages.length === 0 && (
          <div
            style={{
              textAlign: 'center',
              padding: '36px 20px',
              color: '#94a3b8',
              fontSize: 13
            }}
          >
            <img
              src={copilotLogo}
              alt="DataPilot Copilot"
              style={{
                width: 44,
                height: 44,
                borderRadius: 12,
                objectFit: 'cover',
                margin: '0 auto 12px auto',
                display: 'block'
              }}
            />
            <div style={{ fontWeight: 600, color: '#f1f5f9', fontSize: 14, marginBottom: 4 }}>
              DataPilot Copilot
            </div>
            <p style={{ maxWidth: 300, margin: '0 auto', lineHeight: 1.5, color: '#64748b', fontSize: 12.5 }}>
              Ask anything about your dataset, code, or workspace.
            </p>
          </div>
        )}

        {messages.map((msg, idx) => {
          const isUser = msg.sender === 'user';
          const msgKey = msg.id || `msg-${idx}`;
          const timelineArr = Array.isArray(msg.timeline) ? msg.timeline : [];
          const hasFailedOrPausedStep = timelineArr.some(
            s => s.status === 'failed' || s.status === 'cancelled' || s.status === 'paused'
          );
          const hasToolActivity =
            (Array.isArray(msg.toolCalls) && msg.toolCalls.length > 0) ||
            (Array.isArray(msg.artifactRefs) && msg.artifactRefs.length > 0) ||
            (Array.isArray(msg.steps) && msg.steps.length > 0) ||
            (Array.isArray(msg.subagents) && msg.subagents.length > 0) ||
            hasFailedOrPausedStep;
          const hasSubstantiveRun = Boolean(msg.isStreaming || hasToolActivity);

          return (
            <div
              key={msgKey}
              style={isUser ? {
                display: 'flex',
                flexDirection: 'column',
                alignSelf: 'flex-end',
                maxWidth: '88%',
                background: 'rgba(255, 255, 255, 0.05)',
                border: 'none',
                borderRadius: 12,
                padding: '9px 13px',
                fontFamily: 'Inter, "Segoe UI", system-ui, -apple-system, sans-serif',
                fontSize: 13.5,
                lineHeight: 1.55
              } : {
                display: 'flex',
                flexDirection: 'column',
                alignSelf: 'stretch',
                width: '100%',
                maxWidth: '100%',
                background: 'transparent',
                border: 'none',
                borderBottom: idx < messages.length - 1 ? '1px solid rgba(255, 255, 255, 0.06)' : 'none',
                borderRadius: 0,
                padding: '4px 0 16px 0',
                fontFamily: 'Inter, "Segoe UI", system-ui, -apple-system, sans-serif',
                fontSize: 13.5,
                lineHeight: 1.65
              }}
            >
              {/* Header Avatar Badge */}
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 7,
                  marginBottom: isUser ? 4 : 6,
                  fontSize: 11.5,
                  fontWeight: 600,
                  color: isUser ? '#6ee7b7' : '#94a3b8'
                }}
              >
                {isUser ? (
                  <div
                    style={{
                      width: 18,
                      height: 18,
                      borderRadius: '50%',
                      background: 'rgba(52, 211, 153, 0.14)',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      color: '#34d399'
                    }}
                  >
                    <User size={10} />
                  </div>
                ) : (
                  <img
                    src={copilotLogo}
                    alt="DataPilot"
                    style={{
                      width: 20,
                      height: 20,
                      borderRadius: 6,
                      objectFit: 'cover',
                      flexShrink: 0
                    }}
                  />
                )}
                <span style={{ letterSpacing: '0.01em', color: isUser ? '#6ee7b7' : '#e2e8f0' }}>
                  {isUser ? 'You' : 'DataPilot'}
                </span>
              </div>

              {/* Error State Display */}
              {msg.errorState && (
                <div
                  style={{
                    marginTop: 10,
                    marginBottom: 8,
                    background: '#1a0f14',
                    border: '1px solid #f43f5e',
                    borderRadius: 8,
                    padding: 12
                  }}
                >
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: 6,
                      color: '#f43f5e',
                      fontWeight: 700,
                      marginBottom: 6
                    }}
                  >
                    <ServerCrash size={16} />
                    <span>Error Code: {msg.errorState.code || 'UNKNOWN_ERROR'}</span>
                    {msg.errorState.recoverable && (
                      <span
                        style={{
                          fontSize: 9,
                          background: '#f43f5e',
                          color: '#fff',
                          padding: '2px 6px',
                          borderRadius: 4,
                          marginLeft: 'auto'
                        }}
                      >
                        RECOVERABLE
                      </span>
                    )}
                  </div>
                  <div style={{ color: '#f1f5f9', fontSize: 12, marginBottom: 6 }}>
                    {msg.errorState.message}
                  </div>
                  {msg.errorState.action && (
                    <div
                      style={{
                        background: 'rgba(244, 63, 94, 0.1)',
                        padding: 8,
                        borderRadius: 4,
                        color: '#fb7185',
                        fontSize: 11,
                        fontWeight: 600
                      }}
                    >
                      <AlertTriangle size={12} style={{ marginRight: 4, verticalAlign: 'middle' }} />
                      Required Action: {msg.errorState.action}
                    </div>
                  )}
                </div>
              )}

              {/* Intent Plan Display */}
              {msg.intentData && (
                <div
                  style={{
                    marginTop: 8,
                    marginBottom: 8,
                    background: '#0a0f12',
                    border: '1px solid #0369a1',
                    borderRadius: 8,
                    padding: 10
                  }}
                >
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: 6,
                      color: '#38bdf8',
                      fontSize: 12,
                      fontWeight: 700,
                      marginBottom: 6
                    }}
                  >
                    <ListTree size={14} />
                    <span>Analysis Plan ({msg.intentData.analysis_type || msg.intentData.intent_type || 'General DS'})</span>
                  </div>
                  {msg.intentData.metrics && msg.intentData.metrics.length > 0 && (
                    <div style={{ fontSize: 11, color: '#94a3b8', marginBottom: 4 }}>
                      <strong style={{ color: '#bae6fd' }}>Metrics:</strong>{' '}
                      {msg.intentData.metrics.join(', ')}
                    </div>
                  )}
                  {msg.intentData.operations && msg.intentData.operations.length > 0 && (
                    <div style={{ fontSize: 11, color: '#94a3b8', marginBottom: 4 }}>
                      <strong style={{ color: '#bae6fd' }}>Ops:</strong>{' '}
                      {msg.intentData.operations.join(' → ')}
                    </div>
                  )}
                  {msg.intentData.requires_clarification && (
                    <div
                      style={{
                        marginTop: 6,
                        color: '#fbbf24',
                        fontSize: 11,
                        fontWeight: 600,
                        display: 'flex',
                        alignItems: 'center',
                        gap: 4
                      }}
                    >
                      <AlertTriangle size={12} />
                      Clarification needed before proceeding
                    </div>
                  )}
                </div>
              )}

              {/* Reviewable Plan/Act handoff */}
              {msg.planReview && (() => {
                const plan = msg.planReview;
                const steps = plan.steps || plan.execution_plan || [];
                const approvals = Array.isArray(plan.approvals) ? plan.approvals : [];
                const artifacts = Array.isArray(plan.artifacts) ? plan.artifacts : [];
                const isLatest = latestPlan?.plan_id === plan.plan_id;
                const executionBlocked = isPlanExecutionBlocked(plan);
                return (
                  <div
                    style={{
                      margin: '8px 0',
                      background: '#08111f',
                      border: '1px solid #1d4ed8',
                      borderRadius: 8,
                      padding: 10
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, color: '#93c5fd', fontSize: 12, fontWeight: 700 }}>
                      <span><ListTree size={14} style={{ marginRight: 5, verticalAlign: 'middle' }} />Plan review</span>
                      <span style={{ color: plan.response_status === 'NEEDS_REVIEW' ? '#fbbf24' : '#6ee7b7', fontSize: 10 }}>
                        {plan.response_status === 'NEEDS_REVIEW' ? 'NEEDS REVIEW' : 'READY'} · v{plan.plan_version || 1}
                      </span>
                    </div>
                    {plan.plan_id && <div style={{ marginTop: 4, color: '#64748b', fontSize: 10 }}>{plan.plan_id}</div>}
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginTop: 8 }}>
                      {steps.map((step, index) => (
                        <div key={`${plan.plan_id || 'plan'}-${step.step_number || index}`} style={{ padding: 7, background: '#0b1728', borderRadius: 6 }}>
                          <div style={{ color: '#dbeafe', fontSize: 11, fontWeight: 700 }}>
                            {step.step_number || index + 1}. {step.step_name || step.action_type || step.tool || 'Analysis step'}
                          </div>
                          {step.description && <div style={{ marginTop: 2, color: '#94a3b8', fontSize: 10 }}>{step.description}</div>}
                          {step.parameters && Object.keys(step.parameters).length > 0 && (
                            <div style={{ marginTop: 3, color: '#93c5fd', fontSize: 10, wordBreak: 'break-word' }}>
                              Parameters: {JSON.stringify(step.parameters)}
                            </div>
                          )}
                          {Array.isArray(step.expected_artifacts) && step.expected_artifacts.length > 0 && (
                            <div style={{ marginTop: 3, color: '#6ee7b7', fontSize: 10 }}>
                              Outputs: {step.expected_artifacts.join(', ')}
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                    {artifacts.length > 0 && (
                      <div style={{ marginTop: 7, color: '#a7f3d0', fontSize: 10 }}>
                        Expected artifacts: {artifacts.join(', ')}
                      </div>
                    )}
                    {approvals.length > 0 && (
                      <div style={{ marginTop: 6, color: '#fbbf24', fontSize: 10 }}>
                        Approval required for {approvals.length} step{approvals.length === 1 ? '' : 's'}. Running confirms this plan version.
                      </div>
                    )}
                    {isLatest && (
                      <button
                        type="button"
                        disabled={executionBlocked || isThinking}
                        onClick={() => handleRunPlan(plan)}
                        aria-label="Run approved plan in Act mode"
                        style={{
                          marginTop: 9,
                          width: '100%',
                          border: '1px solid #047857',
                          borderRadius: 6,
                          padding: '7px 10px',
                          background: executionBlocked || isThinking ? '#172033' : '#047857',
                          color: executionBlocked || isThinking ? '#64748b' : '#ffffff',
                          cursor: executionBlocked || isThinking ? 'not-allowed' : 'pointer',
                          fontSize: 11,
                          fontWeight: 700
                        }}
                      >
                        {executionBlocked ? 'Resolve review items before Act' : approvals.length > 0 ? 'Approve & Run in Act' : 'Run in Act'}
                      </button>
                    )}
                  </div>
                );
              })()}

              {/* Dynamic Task Plan (1..N steps, collapses cleanly once run completes) */}
              {!isUser && Array.isArray(msg.steps) && msg.steps.length > 0 && (() => {
                const stepsList = msg.steps;
                const doneCount = stepsList.filter((s) => s.status === 'done' || s.status === 'completed').length;
                const hasFailedStep = stepsList.some((s) => s.status === 'failed');
                const showExpandedPlan = Boolean(msg.isStreaming || hasFailedStep);
                const planBody = (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 3, padding: '2px 0 2px 10px', margin: showExpandedPlan ? '6px 0' : '4px 0 0', background: 'transparent', borderLeft: '2px solid rgba(52, 211, 153, 0.28)' }}>
                    {showExpandedPlan && (
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: 10, fontWeight: 700, color: '#6ee7b7', marginBottom: 2 }}>
                        <span>Task Plan</span>
                        <span style={{ color: '#94a3b8', fontFamily: 'var(--font-mono)' }}>{doneCount}/{stepsList.length}</span>
                      </div>
                    )}
                    {stepsList.map((st, sIdx) => {
                      const stStatus = String(st.status || 'pending').toLowerCase();
                      const icon =
                        stStatus === 'done' || stStatus === 'completed'
                          ? '✓'
                          : stStatus === 'in_progress' || stStatus === 'running'
                          ? '⏳'
                          : stStatus === 'failed'
                          ? '✕'
                          : stStatus === 'skipped'
                          ? '−'
                          : '○';
                      const color =
                        stStatus === 'done' || stStatus === 'completed'
                          ? '#6ee7b7'
                          : stStatus === 'in_progress' || stStatus === 'running'
                          ? '#38bdf8'
                          : stStatus === 'failed'
                          ? '#fca5a5'
                          : stStatus === 'skipped'
                          ? '#64748b'
                          : '#cbd5e1';
                      return (
                        <div
                          key={`plan-step-${sIdx}`}
                          style={{
                            display: 'flex',
                            alignItems: 'center',
                            gap: 6,
                            fontSize: 11,
                            color,
                            textDecoration: stStatus === 'skipped' ? 'line-through' : 'none',
                          }}
                        >
                          <span style={{ width: 12, textAlign: 'center', flexShrink: 0 }}>{icon}</span>
                          <span style={{ wordBreak: 'break-word' }}>{sIdx + 1}. {st.title}</span>
                        </div>
                      );
                    })}
                  </div>
                );
                if (showExpandedPlan) {
                  return planBody;
                }
                return (
                  <details style={{ margin: '6px 0 2px' }}>
                    <summary style={{ cursor: 'pointer', listStyle: 'none', display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 10, color: '#6ee7b7', background: '#08110c', border: '1px solid #162b1e', borderRadius: 6, padding: '2px 8px' }}>
                      <span>✓ Task Plan ({doneCount}/{stepsList.length} steps)</span>
                    </summary>
                    {planBody}
                  </details>
                );
              })()}

              {/* Parallel Subagent Worker Chips */}
              {!isUser && Array.isArray(msg.subagents) && msg.subagents.length > 0 && (
                <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 5, margin: '6px 0' }}>
                  <span style={{ fontSize: 10, color: '#64748b', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                    Workers:
                  </span>
                  {msg.subagents.map((w, wIdx) => {
                    const st = String(w.status || 'running').toLowerCase();
                    const isFailed = st === 'failed' || st === 'error' || st === 'cancelled';
                    const isDone = st === 'completed' || st === 'done' || st === 'succeeded';
                    const icon = isDone ? '✓' : isFailed ? '✕' : '⏳';
                    const lat = w.latencyMs ?? w.latency_ms;
                    return (
                      <span
                        key={w.worker_id || `subagent-${wIdx}`}
                        title={w.error || w.objective || `${w.role} (${st})`}
                        style={{
                          fontSize: 10,
                          fontFamily: 'var(--font-mono)',
                          padding: '2px 7px',
                          borderRadius: 999,
                          background: isFailed ? '#2a1215' : isDone ? '#0a1f16' : '#0b1824',
                          border: `1px solid ${isFailed ? '#7f1d1d' : isDone ? '#1b4332' : '#1e3a5f'}`,
                          color: isFailed ? '#fca5a5' : isDone ? '#6ee7b7' : '#7dd3fc',
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: 4,
                        }}
                      >
                        <span>{icon}</span>
                        <span>{w.role || w.worker_id}</span>
                        {lat != null ? <span style={{ opacity: 0.75 }}>({Math.round(lat)}ms)</span> : null}
                      </span>
                    );
                  })}
                </div>
              )}

              {/* Text Body with Streaming Cursor */}
              <div
                style={{
                  color: '#e2e8f0',
                  whiteSpace: 'normal',
                  fontFamily: 'Inter, "Segoe UI", system-ui, -apple-system, sans-serif',
                  fontSize: 13.5,
                  lineHeight: 1.65
                }}
              >
                {renderFormattedText(msg.text)}
                {msg.isStreaming && <span className="streaming-cursor">▌</span>}
              </div>

              {/* Execution Timeline (hidden on pure conversational chat; collapsed once substantive run finishes cleanly) */}
              {!isUser && hasSubstantiveRun && timelineArr.length > 0 && (() => {
                const showExpandedTimeline = Boolean(msg.isStreaming || hasFailedOrPausedStep);
                const toolSteps = timelineArr.filter(s => s.durationMs != null || s.stepId);
                const totalDurationMs = toolSteps.reduce((acc, s) => acc + (Number(s.durationMs) || 0), 0);
                const summaryCount = Array.isArray(msg.toolCalls) && msg.toolCalls.length > 0
                  ? msg.toolCalls.length
                  : Math.max(1, toolSteps.length);
                const timelineBody = (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 4, padding: '2px 0 2px 10px', margin: showExpandedTimeline ? '6px 0' : '4px 0 0', background: 'transparent', borderLeft: '2px solid rgba(148, 163, 184, 0.24)' }}>
                    {timelineArr.map((step, sIdx) => {
                    const msgTarget = msg.id ?? idx;
                    const stepKey = step.stepId ? `${msgKey}:${step.stepId}` : null;
                    const canRetryStep = step.status === 'failed' && Boolean(step.stepId) && Boolean(msg.runId);
                    const isRetryingThis = Boolean(stepKey && retryingStepKey === stepKey);
                    const isEditingThis = Boolean(stepKey && editingStepKey === stepKey);
                    const statusColor =
                      step.status === 'failed'
                        ? '#fca5a5'
                        : step.status === 'cancelled' || step.status === 'paused'
                        ? '#fbbf24'
                        : step.status === 'completed' || step.status === 'done'
                        ? '#6ee7b7'
                        : '#94a3b8';
                    const statusIcon =
                      step.status === 'running'
                        ? '⏳'
                        : step.status === 'done' || step.status === 'completed'
                        ? '✓'
                        : step.status === 'paused'
                        ? '⏸'
                        : step.status === 'cancelled'
                        ? '⏹'
                        : '✕';

                    return (
                      <div key={`tl-${sIdx}`} style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6, fontSize: 10, color: statusColor }}>
                          <span style={{ wordBreak: 'break-word' }}>
                            {statusIcon} {step.label}
                          </span>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexShrink: 0 }}>
                            <span style={{ fontFamily: 'var(--font-mono)', color: '#64748b' }}>
                              {step.rowCount != null ? `${step.rowCount} rows ` : ''}
                              {step.durationMs != null ? `${Math.round(step.durationMs)}ms` : ''}
                            </span>
                            {canRetryStep && (
                              <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                                <button
                                  type="button"
                                  disabled={isRetryingThis}
                                  onClick={() => handleRetryTimelineStep(msgTarget, msg, step, sIdx)}
                                  title="Retry this failed step with original parameters"
                                  style={{
                                    padding: '2px 7px',
                                    borderRadius: 5,
                                    border: '1px solid #047857',
                                    background: isRetryingThis ? '#0b1d15' : '#064e3b',
                                    color: '#a7f3d0',
                                    fontSize: 10,
                                    fontWeight: 700,
                                    cursor: isRetryingThis ? 'not-allowed' : 'pointer',
                                    opacity: isRetryingThis ? 0.65 : 1,
                                  }}
                                >
                                  {isRetryingThis ? 'Retrying…' : '↻ Retry'}
                                </button>
                                <button
                                  type="button"
                                  disabled={isRetryingThis}
                                  onClick={() => {
                                    if (isEditingThis) {
                                      setEditingStepKey(null);
                                      setStepEditorError(null);
                                    } else {
                                      setEditingStepKey(stepKey);
                                      setEditedStepArgsJson(
                                        JSON.stringify(
                                          step.arguments && typeof step.arguments === 'object' ? step.arguments : {},
                                          null,
                                          2
                                        )
                                      );
                                      setStepEditorError(null);
                                    }
                                  }}
                                  title="Edit step parameters JSON and retry"
                                  style={{
                                    padding: '2px 7px',
                                    borderRadius: 5,
                                    border: '1px solid #334155',
                                    background: isEditingThis ? '#1e293b' : '#0f172a',
                                    color: '#cbd5e1',
                                    fontSize: 10,
                                    fontWeight: 600,
                                    cursor: isRetryingThis ? 'not-allowed' : 'pointer',
                                  }}
                                >
                                  {isEditingThis ? 'Cancel Edit' : '✏ Edit & Retry'}
                                </button>
                              </div>
                            )}
                          </div>
                        </div>

                        {step.retryError && (
                          <div style={{ fontSize: 10, color: '#fb7185', background: 'rgba(244, 63, 94, 0.1)', border: '1px solid rgba(244, 63, 94, 0.3)', borderRadius: 5, padding: '4px 6px', wordBreak: 'break-word' }}>
                            {step.retryError}
                          </div>
                        )}

                        {canRetryStep && isEditingThis && (
                          <div style={{ display: 'flex', flexDirection: 'column', gap: 5, padding: 6, background: '#0b1210', border: '1px solid #264232', borderRadius: 6 }}>
                            <div style={{ fontSize: 10, color: '#94a3b8', fontWeight: 600 }}>
                              Parameters for <code>{step.toolId || step.tool || step.stepId}</code> ({step.stepId})
                            </div>
                            <textarea
                              aria-label={`Edit arguments for ${step.stepId}`}
                              value={editedStepArgsJson}
                              onChange={(e) => {
                                setEditedStepArgsJson(e.target.value);
                                if (stepEditorError) setStepEditorError(null);
                              }}
                              rows={4}
                              style={{
                                width: '100%',
                                boxSizing: 'border-box',
                                background: '#050806',
                                color: '#e2e8f0',
                                border: '1px solid #334155',
                                borderRadius: 5,
                                padding: 6,
                                fontSize: 10,
                                fontFamily: 'var(--font-mono)',
                              }}
                            />
                            {stepEditorError && (
                              <div style={{ fontSize: 10, color: '#fca5a5' }}>{stepEditorError}</div>
                            )}
                            <div style={{ display: 'flex', gap: 6, justifyContent: 'flex-end' }}>
                              <button
                                type="button"
                                disabled={isRetryingThis}
                                onClick={() => {
                                  let parsedArgs;
                                  try {
                                    parsedArgs = JSON.parse(editedStepArgsJson);
                                  } catch {
                                    setStepEditorError('Invalid JSON format. Please enter a valid JSON object.');
                                    return;
                                  }
                                  if (!parsedArgs || typeof parsedArgs !== 'object' || Array.isArray(parsedArgs)) {
                                    setStepEditorError('Arguments must be a JSON object (e.g. {"query": "..."}).');
                                    return;
                                  }
                                  handleRetryTimelineStep(msgTarget, msg, step, sIdx, parsedArgs);
                                }}
                                style={{
                                  padding: '3px 9px',
                                  borderRadius: 5,
                                  border: 'none',
                                  background: isRetryingThis ? '#065f46' : '#059669',
                                  color: '#ffffff',
                                  fontSize: 10,
                                  fontWeight: 700,
                                  cursor: isRetryingThis ? 'not-allowed' : 'pointer',
                                }}
                              >
                                {isRetryingThis ? 'Submitting…' : 'Submit Retry'}
                              </button>
                              <button
                                type="button"
                                disabled={isRetryingThis}
                                onClick={() => {
                                  setEditingStepKey(null);
                                  setStepEditorError(null);
                                }}
                                style={{
                                  padding: '3px 9px',
                                  borderRadius: 5,
                                  border: '1px solid #334155',
                                  background: '#1e293b',
                                  color: '#cbd5e1',
                                  fontSize: 10,
                                  fontWeight: 600,
                                  cursor: 'pointer',
                                }}
                              >
                                Cancel
                              </button>
                            </div>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
                );
                if (showExpandedTimeline) {
                  return timelineBody;
                }
                return (
                  <details style={{ margin: '6px 0 2px' }}>
                    <summary style={{ cursor: 'pointer', listStyle: 'none', display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 10, color: '#6ee7b7', background: '#08110c', border: '1px solid #162b1e', borderRadius: 6, padding: '2px 8px' }}>
                      <span>✓ Executed {summaryCount} step{summaryCount === 1 ? '' : 's'}</span>
                      {totalDurationMs > 0 && <span style={{ color: '#64748b', fontFamily: 'var(--font-mono)' }}>{Math.round(totalDurationMs)}ms</span>}
                    </summary>
                    {timelineBody}
                  </details>
                );
              })()}

              {/* Bound HITL Approval Card */}
              {!isUser && msg.pendingApproval && msg.pendingApproval.status === 'pending' && (
                <div style={{ margin: '8px 0', padding: '10px 12px', background: '#111827', border: '1px solid #d97706', borderRadius: 10 }}>
                  <div style={{ fontSize: 11, fontWeight: 700, color: '#fbbf24', marginBottom: 4 }}>
                    🛡 Approval Required ({msg.pendingApproval.impact_preview?.what_changes || 'Mutating Action'})
                  </div>
                  <div style={{ fontSize: 10, color: '#cbd5e1', display: 'flex', flexWrap: 'wrap', gap: 8, marginBottom: 6 }}>
                    {msg.pendingApproval.impact_preview?.dataset_id && (
                      <span>Dataset: <strong>{msg.pendingApproval.impact_preview.dataset_id}</strong> ({msg.pendingApproval.dataset_version || 'v1'})</span>
                    )}
                    {Array.isArray(msg.pendingApproval.impact_preview?.affected_columns) && msg.pendingApproval.impact_preview.affected_columns.length > 0 && (
                      <span>Columns: <strong>{msg.pendingApproval.impact_preview.affected_columns.join(', ')}</strong></span>
                    )}
                    {msg.pendingApproval.impact_preview?.expected_rows_affected != null && (
                      <span>Rows: <strong>{msg.pendingApproval.impact_preview.expected_rows_affected}</strong></span>
                    )}
                    <span>Reversible: <strong>{msg.pendingApproval.impact_preview?.reversible ? 'Yes (Undo/Redo)' : 'No (External)'}</strong></span>
                  </div>
                  {editingApprovalId === msg.pendingApproval.approval_id ? (
                    <textarea
                      value={editedArgsJson}
                      onChange={e => setEditedArgsJson(e.target.value)}
                      rows={4}
                      style={{ width: '100%', background: '#090d0b', color: '#e2e8f0', border: '1px solid #334155', borderRadius: 6, padding: 6, fontSize: 10, fontFamily: 'var(--font-mono)', marginBottom: 6 }}
                    />
                  ) : (
                    (() => {
                      const calls = Array.isArray(msg.pendingApproval.proposed_tool_calls) ? msg.pendingApproval.proposed_tool_calls : [];
                      const selected = Array.isArray(msg.pendingApproval.selected_calls) ? msg.pendingApproval.selected_calls : calls.map((c, i) => (c.id != null ? c.id : `call-${i}`));
                      const callKey = (c, i) => (c.id != null ? c.id : `call-${i}`);
                      if (calls.length === 0) {
                        return (
                          <pre style={{ margin: '0 0 8px 0', padding: 6, background: '#090d0b', borderRadius: 6, fontSize: 10, color: '#94a3b8', overflowX: 'auto' }}>
                            No pending tool calls.
                          </pre>
                        );
                      }
                      if (calls.length === 1) {
                        const only = calls[0] || {};
                        return (
                          <pre style={{ margin: '0 0 8px 0', padding: 6, background: '#090d0b', borderRadius: 6, fontSize: 10, color: '#94a3b8', overflowX: 'auto' }}>
                            {`${only.name || only.tool || 'tool'}${only.destructive ? '  [destructive]' : ''}\n${JSON.stringify(only.arguments ?? {}, null, 2)}`}
                          </pre>
                        );
                      }
                      return (
                        <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginBottom: 8 }}>
                          {calls.map((call, callIdx) => {
                            const key = callKey(call, callIdx);
                            const checked = selected.includes(key);
                            return (
                              <label key={key} style={{ display: 'block', padding: 6, background: '#090d0b', border: `1px solid ${checked ? '#065f46' : '#334155'}`, borderRadius: 6, cursor: 'pointer' }}>
                                <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 4 }}>
                                  <input
                                    type="checkbox"
                                    checked={checked}
                                    onChange={() => {
                                      const nextSelected = checked ? selected.filter(k => k !== key) : [...selected, key];
                                      if (typeof patchMessage === 'function') {
                                        patchMessage(msgKey, { pendingApproval: { ...msg.pendingApproval, selected_calls: nextSelected } });
                                      }
                                    }}
                                  />
                                  <span style={{ fontSize: 10, fontWeight: 700, color: '#e2e8f0', fontFamily: 'var(--font-mono)' }}>{call.name || call.tool || `call_${callIdx + 1}`}</span>
                                  {call.destructive && <span style={{ fontSize: 9, color: '#fca5a5', fontWeight: 700 }}>DESTRUCTIVE</span>}
                                </div>
                                <pre style={{ margin: 0, fontSize: 10, color: '#94a3b8', overflowX: 'auto', whiteSpace: 'pre-wrap' }}>
                                  {JSON.stringify(call.arguments ?? {}, null, 2)}
                                </pre>
                              </label>
                            );
                          })}
                        </div>
                      );
                    })()
                  )}
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                    <button
                      type="button"
                      onClick={async () => {
                        const apr = msg.pendingApproval;
                        let activeAprId = apr.approval_id;
                        const allCalls = Array.isArray(apr.proposed_tool_calls) ? apr.proposed_tool_calls : [];
                        let callsToRun = allCalls;
                        if (editingApprovalId === apr.approval_id) {
                          try {
                            callsToRun = JSON.parse(editedArgsJson);
                          } catch {
                            if (typeof patchMessage === 'function') {
                              patchMessage(msgKey, { pendingApproval: { ...apr, error: 'Edited arguments are not valid JSON.' } });
                            }
                            return;
                          }
                        } else {
                          const selected = Array.isArray(apr.selected_calls) ? apr.selected_calls : allCalls.map((c, i) => (c.id != null ? c.id : `call-${i}`));
                          callsToRun = allCalls.filter((c, i) => selected.includes(c.id != null ? c.id : `call-${i}`));
                        }
                        if (!Array.isArray(callsToRun) || callsToRun.length === 0) {
                          if (typeof patchMessage === 'function') {
                            patchMessage(msgKey, { pendingApproval: { ...apr, error: 'Select at least one step to approve.' } });
                          }
                          return;
                        }
                        if (editingApprovalId === apr.approval_id || callsToRun.length !== allCalls.length) {
                          const resignRes = await fetch(`${API}/api/runs/${encodeURIComponent(apr.runId || 'run')}/resign-approval`, {
                            method: 'POST',
                            headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
                            body: JSON.stringify({
                              old_approval_id: apr.approval_id,
                              proposed_tool_calls: callsToRun,
                              dataset_id: apr.impact_preview?.dataset_id
                            })
                          });
                          if (!resignRes.ok) {
                            const errJson = await resignRes.json().catch(() => null);
                            const errMsg = errJson?.detail?.message || errJson?.detail?.error || `Approval re-sign failed (HTTP ${resignRes.status}).`;
                            if (typeof patchMessage === 'function') {
                              patchMessage(msgKey, { pendingApproval: { ...apr, error: errMsg } });
                            }
                            return;
                          }
                          const fresh = await resignRes.json();
                          activeAprId = fresh.approval_id;
                          setEditingApprovalId(null);
                        }
                        if (typeof patchMessage === 'function') {
                          patchMessage(msgKey, { pendingApproval: { ...apr, status: 'approved' } });
                        }
                        await handleSendQuery(null, apr.originalQuery || 'Execute approved steps', {
                          mode: 'act',
                          plan_id: apr.runId,
                          approval_id: activeAprId,
                          approved_tool_calls: callsToRun
                        });
                      }}
                      disabled={(() => {
                        if (editingApprovalId === msg.pendingApproval.approval_id) return false;
                        const calls = Array.isArray(msg.pendingApproval.proposed_tool_calls) ? msg.pendingApproval.proposed_tool_calls : [];
                        const selected = Array.isArray(msg.pendingApproval.selected_calls) ? msg.pendingApproval.selected_calls : calls.map((c, i) => (c.id != null ? c.id : `call-${i}`));
                        return calls.length > 0 && selected.length === 0;
                      })()}
                      style={{ padding: '4px 10px', borderRadius: 6, border: 'none', background: '#059669', color: '#fff', fontSize: 10, fontWeight: 700, cursor: 'pointer' }}
                    >
                      {(() => {
                        const calls = Array.isArray(msg.pendingApproval.proposed_tool_calls) ? msg.pendingApproval.proposed_tool_calls : [];
                        const selected = Array.isArray(msg.pendingApproval.selected_calls) ? msg.pendingApproval.selected_calls : calls.map((c, i) => (c.id != null ? c.id : `call-${i}`));
                        if (calls.length > 1 && selected.length < calls.length) {
                          return `Approve Selected (${selected.length}/${calls.length})`;
                        }
                        return calls.length > 1 ? `Approve All (${calls.length})` : 'Approve & Run';
                      })()}
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        const apr = msg.pendingApproval;
                        if (editingApprovalId === apr.approval_id) {
                          setEditingApprovalId(null);
                        } else {
                          setEditingApprovalId(apr.approval_id);
                          setEditedArgsJson(JSON.stringify(apr.proposed_tool_calls, null, 2));
                        }
                      }}
                      style={{ padding: '4px 10px', borderRadius: 6, border: '1px solid #475569', background: '#1e293b', color: '#e2e8f0', fontSize: 10, fontWeight: 600, cursor: 'pointer' }}
                    >
                      {editingApprovalId === msg.pendingApproval.approval_id ? 'Cancel Edit' : 'Edit Args'}
                    </button>
                    <button
                      type="button"
                      onClick={async () => {
                        const apr = msg.pendingApproval;
                        await fetch(`${API}/api/runs/${encodeURIComponent(apr.runId || 'run')}/reject-approval`, {
                          method: 'POST',
                          headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
                          body: JSON.stringify({ approval_id: apr.approval_id, reason: 'Rejected in UI' })
                        }).catch(() => {});
                        if (typeof patchMessage === 'function') {
                          patchMessage(msgKey, { pendingApproval: { ...apr, status: 'rejected' } });
                        }
                      }}
                      style={{ padding: '4px 10px', borderRadius: 6, border: '1px solid #7f1d1d', background: '#2a1215', color: '#fca5a5', fontSize: 10, fontWeight: 600, cursor: 'pointer' }}
                    >
                      {(() => {
                        const calls = Array.isArray(msg.pendingApproval.proposed_tool_calls) ? msg.pendingApproval.proposed_tool_calls : [];
                        return calls.length > 1 ? 'Reject All' : 'Reject';
                      })()}
                    </button>
                  </div>
                  {msg.pendingApproval.error && (
                    <div style={{ marginTop: 6, fontSize: 10, color: '#fca5a5' }}>{msg.pendingApproval.error}</div>
                  )}
                </div>
              )}

              {/* Registered Artifact Chips & Lazy Inline Output Previews */}
              {!isUser && Array.isArray(msg.artifactRefs) && msg.artifactRefs.length > 0 && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6, margin: '4px 0 6px 0' }}>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                    {msg.artifactRefs.map((art, artIdx) => {
                      const artId = art.artifact_id || `inline-${artIdx}`;
                      const previewKey = `${msgKey}:${artId}`;
                      const hasInlinePayload = Boolean(
                        art.inlinePresentation ||
                        (Array.isArray(art.display_bundle) && art.display_bundle.length > 0)
                      );
                      const isInlineExpanded = expandedInlineArtifacts[previewKey] !== undefined
                        ? Boolean(expandedInlineArtifacts[previewKey])
                        : hasInlinePayload;
                      const cachedArt = art.artifact_id ? inlineArtifactCache[art.artifact_id] : null;
                      return (
                        <div
                          key={artId}
                          style={{
                            display: 'inline-flex',
                            alignItems: 'center',
                            borderRadius: 6,
                            background: '#0d2319',
                            border: '1px solid #10b981',
                            overflow: 'hidden'
                          }}
                        >
                          <button
                            type="button"
                            onClick={() => onOpenArtifact && onOpenArtifact(art.artifact_id)}
                            style={{
                              fontSize: 10,
                              padding: '3px 8px',
                              background: 'transparent',
                              border: 'none',
                              color: '#6ee7b7',
                              cursor: onOpenArtifact ? 'pointer' : 'default',
                              fontWeight: 600
                            }}
                            title={`Inspect artifact ${art.artifact_id || ''} in workspace`}
                          >
                            📊 {art.title || art.artifact_type}
                          </button>
                          <button
                            type="button"
                            onClick={() => handleToggleInlineArtifact(art, previewKey, isInlineExpanded)}
                            aria-expanded={isInlineExpanded}
                            style={{
                              fontSize: 10,
                              padding: '3px 7px',
                              background: isInlineExpanded ? 'rgba(16, 185, 129, 0.22)' : 'rgba(255, 255, 255, 0.04)',
                              border: 'none',
                              borderLeft: '1px solid rgba(16, 185, 129, 0.35)',
                              color: isInlineExpanded ? '#a7f3d0' : '#94a3b8',
                              cursor: 'pointer',
                              fontWeight: 600,
                              display: 'inline-flex',
                              alignItems: 'center',
                              gap: 3
                            }}
                            title={isInlineExpanded ? 'Hide inline preview' : 'Preview artifact inline'}
                          >
                            {cachedArt?.loading ? <Loader2 size={10} className="spin" /> : isInlineExpanded ? <ChevronDown size={10} /> : <ChevronRight size={10} />}
                            <span>{isInlineExpanded ? 'Hide' : 'Preview'}</span>
                          </button>
                          {onOpenArtifact && art.artifact_id && (
                            <button
                              type="button"
                              onClick={() => onOpenArtifact && onOpenArtifact(art.artifact_id)}
                              style={{
                                fontSize: 10,
                                padding: '3px 7px',
                                background: 'transparent',
                                border: 'none',
                                borderLeft: '1px solid rgba(16, 185, 129, 0.25)',
                                color: '#7dd3fc',
                                cursor: 'pointer',
                                fontWeight: 600
                              }}
                              title="Open artifact in Run Canvas"
                            >
                              Canvas ↗
                            </button>
                          )}
                        </div>
                      );
                    })}
                  </div>

                  {msg.artifactRefs.map((art, artIdx) => {
                    const artId = art.artifact_id || `inline-${artIdx}`;
                    const previewKey = `${msgKey}:${artId}`;
                    const hasInlinePayload = Boolean(
                      art.inlinePresentation ||
                      (Array.isArray(art.display_bundle) && art.display_bundle.length > 0)
                    );
                    const isInlineExpanded = expandedInlineArtifacts[previewKey] !== undefined
                      ? Boolean(expandedInlineArtifacts[previewKey])
                      : hasInlinePayload;
                    if (!isInlineExpanded) return null;

                    const cachedArt = art.artifact_id ? inlineArtifactCache[art.artifact_id] : null;
                    if (cachedArt?.loading) {
                      return (
                        <div key={`inline-body-${artId}`} style={{ fontSize: 11, color: '#94a3b8', display: 'flex', alignItems: 'center', gap: 6, padding: '6px 8px', background: '#070b09', borderRadius: 6, border: '1px solid #1a2921' }}>
                          <Loader2 size={12} className="spin" color="#34d399" />
                          <span>Loading artifact preview…</span>
                        </div>
                      );
                    }
                    if (cachedArt?.error) {
                      return (
                        <div key={`inline-body-${artId}`} role="alert" style={{ fontSize: 11, color: '#fca5a5', padding: '6px 8px', background: 'rgba(244, 63, 94, 0.08)', borderRadius: 6, border: '1px solid rgba(244, 63, 94, 0.35)' }}>
                          {cachedArt.error}
                        </div>
                      );
                    }
                    const inlinePres = art.inlinePresentation || cachedArt?.presentation || (
                      Array.isArray(art.display_bundle)
                        ? { artifact_id: art.artifact_id, artifact_type: art.artifact_type, title: art.title, display_bundle: art.display_bundle }
                        : null
                    );
                    const inlineBundle = inlinePres?.display_bundle || art.display_bundle || null;
                    if (!inlinePres && !inlineBundle) return null;

                    return (
                      <div key={`inline-body-${artId}`} style={{ marginTop: 2 }}>
                        <DisplayBundleRenderer
                          compact
                          bundle={inlineBundle}
                          presentation={inlinePres}
                          apiBase={API}
                          authHeaders={getAuthHeaders()}
                          onZoomImage={handleZoomImage}
                          onWidgetMessage={(txt) => {
                            if (txt) setInputPrompt(String(txt));
                          }}
                          onOpenFilePreview={handleOpenFilePreview}
                          onExpandToCanvas={() => onOpenArtifact && onOpenArtifact(art.artifact_id)}
                        />
                      </div>
                    );
                  })}
                </div>
              )}

              {/* Grouped Expandable Tool-Call Cards */}
              {!isUser && Array.isArray(msg.toolCalls) && msg.toolCalls.length > 0 && (() => {
                const groups = groupToolCallsByTurn(msg.toolCalls);
                const renderToolCard = (tc, tcIdx) => {
                    const toolName = tc.tool || tc.tool_name || tc.name || `tool_${tcIdx + 1}`;
                    const toolCardKey = `${msgKey}:tc:${tc.id || tcIdx}`;
                    const isExpanded = Boolean(openToolCards[toolCardKey]);
                    const rawStatus = String(tc.status || '').toLowerCase();
                    const isFailed = tc.ok === false || rawStatus === 'failed' || rawStatus === 'error';
                    const isRunning = !isFailed && (tc.ok === null || rawStatus === 'running' || rawStatus === 'in_progress');
                    const durationVal = tc.durationMs ?? tc.duration_ms ?? tc.latency_ms ?? null;
                    const rowVal = tc.rowCount ?? tc.row_count ?? null;
                    const toolArgs = tc.arguments ?? tc.args ?? null;
                    const toolOutput = tc.output ?? tc.result ?? tc.observation ?? tc.summary ?? null;
                    const toolError = tc.error ?? tc.error_message ?? null;
                    const formatPayload = (val) => {
                      if (val === null || val === undefined) return '';
                      if (typeof val === 'string') return val;
                      try {
                        return JSON.stringify(val, null, 2);
                      } catch {
                        return String(val);
                      }
                    };
                    const argsText = formatPayload(toolArgs);
                    const outputText = formatPayload(toolOutput);
                    const hasExpandableDetails = Boolean(argsText || outputText || toolError);

                    return (
                      <div
                        key={tc.id || `tc-${tcIdx}`}
                        style={{
                          background: isFailed ? 'rgba(244, 63, 94, 0.08)' : 'rgba(255, 255, 255, 0.03)',
                          border: 'none',
                          borderLeft: `2px solid ${isFailed ? '#f43f5e' : isExpanded ? '#10b981' : 'rgba(52, 211, 153, 0.35)'}`,
                          borderRadius: 6,
                          overflow: 'hidden'
                        }}
                      >
                        <button
                          type="button"
                          onClick={() => toggleToolCard(toolCardKey)}
                          aria-expanded={isExpanded}
                          style={{
                            width: '100%',
                            background: 'transparent',
                            border: 'none',
                            padding: '6px 10px',
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'space-between',
                            gap: 8,
                            cursor: 'pointer',
                            textAlign: 'left',
                            color: isFailed ? '#fca5a5' : isRunning ? '#7dd3fc' : '#a7f3d0',
                            fontSize: 11
                          }}
                        >
                          <div style={{ display: 'flex', alignItems: 'center', gap: 7, minWidth: 0 }}>
                            {isRunning ? (
                              <Loader2 size={12} className="spin" color="#38bdf8" style={{ flexShrink: 0 }} />
                            ) : isFailed ? (
                              <XCircle size={12} color="#f87171" style={{ flexShrink: 0 }} />
                            ) : (
                              <CheckCircle2 size={12} color="#34d399" style={{ flexShrink: 0 }} />
                            )}
                            <span
                              style={{
                                fontFamily: 'var(--font-mono)',
                                fontWeight: 600,
                                overflow: 'hidden',
                                textOverflow: 'ellipsis',
                                whiteSpace: 'nowrap'
                              }}
                            >
                              {toolName}
                            </span>
                          </div>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexShrink: 0 }}>
                            {rowVal != null && (
                              <span
                                style={{
                                  fontSize: 10,
                                  fontFamily: 'var(--font-mono)',
                                  color: '#94a3b8',
                                  background: 'rgba(15, 23, 42, 0.6)',
                                  padding: '1px 6px',
                                  borderRadius: 4
                                }}
                              >
                                {rowVal} rows
                              </span>
                            )}
                            {durationVal != null && (
                              <span style={{ fontSize: 10, fontFamily: 'var(--font-mono)', color: '#64748b' }}>
                                {Math.round(durationVal)}ms
                              </span>
                            )}
                            {isExpanded ? <ChevronDown size={12} color="#64748b" /> : <ChevronRight size={12} color="#64748b" />}
                          </div>
                        </button>

                        {isExpanded && (
                          <div
                            style={{
                              padding: '8px 10px',
                              borderTop: `1px solid ${isFailed ? 'rgba(127, 29, 29, 0.55)' : '#16281e'}`,
                              background: '#050806',
                              display: 'flex',
                              flexDirection: 'column',
                              gap: 8,
                              fontSize: 10.5
                            }}
                          >
                            {argsText && (
                              <div>
                                <div style={{ color: '#64748b', fontSize: 9.5, fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.04em', marginBottom: 3 }}>
                                  Arguments
                                </div>
                                <pre
                                  className="dark-scrollbar"
                                  style={{
                                    margin: 0,
                                    padding: '6px 8px',
                                    background: '#0a0f0c',
                                    border: '1px solid #16241c',
                                    borderRadius: 6,
                                    color: '#cbd5e1',
                                    fontFamily: 'var(--font-mono)',
                                    fontSize: 10.5,
                                    overflowX: 'auto',
                                    maxHeight: 180,
                                    whiteSpace: 'pre-wrap',
                                    wordBreak: 'break-word'
                                  }}
                                >
                                  {argsText}
                                </pre>
                              </div>
                            )}
                            {outputText && (
                              <div>
                                <div style={{ color: '#6ee7b7', fontSize: 9.5, fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.04em', marginBottom: 3 }}>
                                  Output
                                </div>
                                <pre
                                  className="dark-scrollbar"
                                  style={{
                                    margin: 0,
                                    padding: '6px 8px',
                                    background: '#0a0f0c',
                                    border: '1px solid #16241c',
                                    borderRadius: 6,
                                    color: '#a7f3d0',
                                    fontFamily: 'var(--font-mono)',
                                    fontSize: 10.5,
                                    overflowX: 'auto',
                                    maxHeight: 200,
                                    whiteSpace: 'pre-wrap',
                                    wordBreak: 'break-word'
                                  }}
                                >
                                  {outputText}
                                </pre>
                              </div>
                            )}
                            {toolError && (
                              <div>
                                <div style={{ color: '#fca5a5', fontSize: 9.5, fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.04em', marginBottom: 3 }}>
                                  Error
                                </div>
                                <pre
                                  className="dark-scrollbar"
                                  style={{
                                    margin: 0,
                                    padding: '6px 8px',
                                    background: '#1a0b0e',
                                    border: '1px solid #7f1d1d',
                                    borderRadius: 6,
                                    color: '#fecaca',
                                    fontFamily: 'var(--font-mono)',
                                    fontSize: 10.5,
                                    overflowX: 'auto',
                                    maxHeight: 160,
                                    whiteSpace: 'pre-wrap',
                                    wordBreak: 'break-word'
                                  }}
                                >
                                  {String(toolError)}
                                </pre>
                              </div>
                            )}
                            {!hasExpandableDetails && (
                              <div style={{ color: '#64748b', fontStyle: 'italic' }}>
                                No arguments or output recorded for this tool call.
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    );
                };

                return (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 5, margin: '8px 0' }}>
                    {groups.map((grp, gIdx) => {
                      if (grp.items.length === 1) {
                        return renderToolCard(grp.items[0].tc, grp.items[0].idx);
                      }
                      const grpKey = `${msgKey}:tg:${grp.key}:${gIdx}`;
                      const failedCount = grp.items.filter(({ tc }) => tc.ok === false || String(tc.status || '').toLowerCase() === 'failed' || String(tc.status || '').toLowerCase() === 'error').length;
                      const grpFailed = failedCount > 0;
                      const grpRunning = !grpFailed && grp.items.some(({ tc }) => tc.ok === null || String(tc.status || '').toLowerCase() === 'running' || String(tc.status || '').toLowerCase() === 'in_progress');
                      const defaultOpen = Boolean(msg.isStreaming || grpFailed);
                      const isGrpOpen = openToolGroups[grpKey] !== undefined ? Boolean(openToolGroups[grpKey]) : defaultOpen;
                      let totalMs = 0;
                      let hasDuration = false;
                      grp.items.forEach(({ tc }) => {
                        const d = tc.durationMs ?? tc.duration_ms ?? tc.latency_ms;
                        if (d !== null && d !== undefined && String(d).trim() !== '' && Number.isFinite(Number(d))) {
                          totalMs += Number(d);
                          hasDuration = true;
                        }
                      });
                      const summaryText = grpRunning
                        ? `Running ${grp.items.length} tools${hasDuration ? ` · ${Math.round(totalMs)}ms` : '…'}`
                        : `${grp.items.length} tools ran${grpFailed ? ` (${failedCount} failed)` : ''}${hasDuration ? ` · ${Math.round(totalMs)}ms` : ''}`;

                      return (
                        <div key={grpKey} style={{ borderLeft: `2px solid ${grpFailed ? '#f43f5e' : 'rgba(52, 211, 153, 0.35)'}`, paddingLeft: 8 }}>
                          <button
                            type="button"
                            onClick={() => toggleToolGroup(grpKey, defaultOpen)}
                            aria-expanded={isGrpOpen}
                            style={{
                              width: '100%',
                              background: 'rgba(255,255,255,0.025)',
                              border: 'none',
                              borderRadius: 6,
                              padding: '5px 8px',
                              display: 'flex',
                              alignItems: 'center',
                              justifyContent: 'space-between',
                              gap: 8,
                              cursor: 'pointer',
                              color: grpFailed ? '#fca5a5' : grpRunning ? '#7dd3fc' : '#cbd5e1',
                              fontSize: 11
                            }}
                          >
                            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontWeight: 600 }}>
                              {grpRunning ? <Loader2 size={12} color="#38bdf8" className="spin" /> : grpFailed ? <XCircle size={12} color="#f87171" /> : <CheckCircle2 size={12} color="#34d399" />}
                              <span>{summaryText}</span>
                            </span>
                            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 10, color: '#64748b', fontFamily: 'var(--font-mono)' }}>
                              {grp.turnLabel != null ? `Turn ${grp.turnLabel}` : null}
                              {isGrpOpen ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
                            </span>
                          </button>
                          {isGrpOpen && (
                            <div style={{ display: 'flex', flexDirection: 'column', gap: 4, marginTop: 4 }}>
                              {grp.items.map(({ tc, idx: tcIdx }) => renderToolCard(tc, tcIdx))}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                );
              })()}

              {/* Honest Verification Warning Banner */}
              {!isUser && msg.verificationWarning && (
                <div
                  role="alert"
                  style={{
                    marginTop: 6,
                    padding: '6px 10px',
                    borderRadius: 6,
                    borderLeft: '2px solid #f59e0b',
                    background: 'rgba(245, 158, 11, 0.08)',
                    color: '#fde68a',
                    fontSize: 11.5,
                    display: 'flex',
                    alignItems: 'center',
                    gap: 6
                  }}
                >
                  <AlertTriangle size={13} color="#f59e0b" style={{ flexShrink: 0 }} />
                  <span>{msg.verificationWarning}</span>
                </div>
              )}

              {!isUser && !msg.isStreaming && (msg.resumeCheckpoint || msg.undoAvailable) && (
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginTop: 6 }}>
                  {msg.resumeCheckpoint && (
                    <button type="button" onClick={() => handleResumeRun(msg)} style={{ fontSize: 10, padding: '3px 8px', borderRadius: 6, border: '1px solid #0ea5e9', background: '#082f49', color: '#bae6fd', cursor: 'pointer', fontWeight: 700 }}>
                      ▶ Resume safely
                    </button>
                  )}
                  {msg.undoAvailable && (
                    <button type="button" onClick={() => handleUndoCopilotRun(msg.runId)} style={{ fontSize: 10, padding: '3px 8px', borderRadius: 6, border: '1px solid #10b981', background: '#052e22', color: '#a7f3d0', cursor: 'pointer', fontWeight: 700 }}>
                      ↺ Undo reversible changes
                    </button>
                  )}
                  {msg.resumeError && <span style={{ color: '#fca5a5', fontSize: 10 }}>{msg.resumeError}</span>}
                </div>
              )}

              {/* Inspect Result & Feedback Controls (shown only for substantive runs with tool/artifact execution) */}
              {!isUser && msg.runId && !msg.isStreaming && hasSubstantiveRun && (
                <div style={{ marginTop: 6, paddingTop: 5, borderTop: '1px solid #16241c' }}>
                  <div style={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 6, opacity: 0.9 }}>
                    <button
                      type="button"
                      onClick={async () => {
                        const res = await fetch(`${API}/api/runs/${encodeURIComponent(msg.runId)}/inspect`, { headers: getAuthHeaders() });
                        if (res.ok) setInspectData(await res.json());
                      }}
                      style={{ fontSize: 10, padding: '2px 7px', borderRadius: 6, border: '1px solid #1e3226', background: 'transparent', color: '#93c5fd', cursor: 'pointer', fontWeight: 600 }}
                    >
                      🔍 Inspect Result
                    </button>
                    <button
                      type="button"
                      disabled={Boolean(exportingKey)}
                      onClick={() => handleExportNotebook({ runId: msg.runId, format: 'ipynb', scopeKey: msgKey })}
                      title="Export run as Jupyter Notebook (.ipynb)"
                      style={{ fontSize: 10, padding: '2px 6px', borderRadius: 6, border: '1px solid #1e3226', background: 'transparent', color: '#6ee7b7', cursor: exportingKey ? 'not-allowed' : 'pointer', fontWeight: 600, display: 'inline-flex', alignItems: 'center', gap: 3 }}
                    >
                      <Download size={10} />
                      <span>{exportingKey === `${msgKey}:ipynb` ? 'Exporting…' : '.ipynb'}</span>
                    </button>
                    <button
                      type="button"
                      disabled={Boolean(exportingKey)}
                      onClick={() => handleExportNotebook({ runId: msg.runId, format: 'py', scopeKey: msgKey })}
                      title="Export run as Python script (.py)"
                      style={{ fontSize: 10, padding: '2px 6px', borderRadius: 6, border: '1px solid #1e3226', background: 'transparent', color: '#7dd3fc', cursor: exportingKey ? 'not-allowed' : 'pointer', fontWeight: 600, display: 'inline-flex', alignItems: 'center', gap: 3 }}
                    >
                      <FileCode size={10} />
                      <span>{exportingKey === `${msgKey}:py` ? 'Exporting…' : '.py'}</span>
                    </button>
                    {['up', 'down'].map(r => {
                      const active = feedbackSent[msg.runId] === r;
                      return (
                        <button
                          key={r}
                          type="button"
                          onClick={async () => {
                            setFeedbackSent(prev => ({ ...prev, [msg.runId]: r }));
                            await fetch(`${API}/api/runs/${encodeURIComponent(msg.runId)}/feedback`, {
                              method: 'POST',
                              headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
                              body: JSON.stringify({ rating: r, model_used: msg.modelUsed || activeModel || '' })
                            }).catch(() => {});
                          }}
                          style={{
                            fontSize: 10,
                            padding: '1px 5px',
                            borderRadius: 6,
                            border: `1px solid ${active ? '#10b981' : 'transparent'}`,
                            background: active ? '#0d2319' : 'transparent',
                            color: '#cbd5e1',
                            cursor: 'pointer'
                          }}
                          title={r === 'up' ? 'Helpful response' : 'Needs improvement'}
                        >
                          {r === 'up' ? '👍' : '👎'}
                        </button>
                      );
                    })}
                  </div>
                  {runExportErrors[msgKey] && (
                    <div
                      role="alert"
                      style={{
                        marginTop: 5,
                        fontSize: 10,
                        color: '#fda4af',
                        background: 'rgba(244, 63, 94, 0.12)',
                        border: '1px solid rgba(244, 63, 94, 0.35)',
                        borderRadius: 6,
                        padding: '4px 7px',
                      }}
                    >
                      {runExportErrors[msgKey]}
                    </div>
                  )}
                </div>
              )}

              {/* Clarification Prompt */}
              {!isUser && (msg.decision === 'clarify' || msg.status === 'NEEDS_CLARIFICATION' || msg.clarification || (msg.candidateColumns && msg.candidateColumns.length > 0) || msg.slotFilling) && (
                <ClarificationPrompt
                  prompt={msg.clarification || msg.text}
                  candidateColumns={msg.candidateColumns || []}
                  slotFilling={msg.slotFilling || null}
                  onSelectCandidate={(col) => setInputPrompt(prev => prev ? `${prev.trim()} ${col}` : col)}
                  onSubmitClarification={(text) => handleSendQuery(null, text)}
                />
              )}

              {/* Scanned Text Content Drawer */}
              {msg.extractedText && (
                <details
                  open
                  style={{
                    marginTop: 8,
                    background: '#050806',
                    border: '1px solid #1a2921',
                    borderRadius: 6,
                    padding: '6px 10px',
                    fontSize: 11,
                    color: '#94a3b8'
                  }}
                >
                  <summary style={{ cursor: 'pointer', fontWeight: 600, color: '#34d399' }}>
                    📑 Scanned Active Window Content ({msg.extractedText.length} chars)
                  </summary>
                  <pre
                    style={{
                      marginTop: 6,
                      marginBottom: 0,
                      whiteSpace: 'pre-wrap',
                      wordBreak: 'break-word',
                      color: '#cbd5e1',
                      fontSize: 11,
                      fontFamily: 'var(--font-mono)'
                    }}
                  >
                    {msg.extractedText}
                  </pre>
                </details>
              )}

              {/* Multi-Intent Sub-Results Sequential Card List */}
              {msg.multiResults && msg.multiResults.length > 0 && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 12, marginTop: 10 }}>
                  {msg.multiResults.map((sub, sIdx) => {
                    const subKey = `sub-${msgKey}-${sIdx}`;
                    const isSubCopied = copiedKey === subKey;

                    return (
                      <div
                        key={sIdx}
                        style={{
                          background: '#070b09',
                          borderRadius: 8,
                          border: '1px solid #1a2921',
                          padding: 10
                        }}
                      >
                        <div
                          style={{
                            fontSize: 11,
                            fontWeight: 700,
                            color: '#34d399',
                            marginBottom: 4
                          }}
                        >
                          Part {sIdx + 1}: "{sub.sub_query}" ({sub.label || 'Step'})
                        </div>
                        <div
                          style={{
                            color: '#e2e8f0',
                            fontSize: 12,
                            lineHeight: 1.5,
                            marginBottom: 8
                          }}
                        >
                          {renderFormattedText(sub.response)}
                        </div>

                        {sub.code && (
                          <div style={{ marginTop: 6, marginBottom: 8 }}>
                            <div
                              style={{
                                display: 'flex',
                                justifyContent: 'space-between',
                                alignItems: 'center',
                                marginBottom: 4
                              }}
                            >
                              <span style={{ fontSize: 10, color: '#64748b', fontWeight: 600 }}>
                                Python Script
                              </span>
                              <div style={{ display: 'flex', gap: 6 }}>
                                <button
                                  onClick={() => handleCopyCode(sub.code, subKey)}
                                  style={{
                                    background: '#121c17',
                                    color: isSubCopied ? '#34d399' : '#a7f3d0',
                                    border: '1px solid #1a2921',
                                    borderRadius: 4,
                                    padding: '2px 8px',
                                    fontSize: 10,
                                    fontWeight: 600,
                                    cursor: 'pointer',
                                    display: 'flex',
                                    alignItems: 'center',
                                    gap: 3
                                  }}
                                  title="Copy code to clipboard"
                                >
                                  {isSubCopied ? <Check size={10} /> : <Copy size={10} />}
                                  {isSubCopied ? 'Copied!' : 'Copy'}
                                </button>
                                <button
                                  onClick={() => handleRunCode(sub.code)}
                                  style={{
                                    background: 'linear-gradient(135deg, #10b981, #059669)',
                                    color: '#ffffff',
                                    border: 'none',
                                    borderRadius: 4,
                                    padding: '2px 8px',
                                    fontSize: 10,
                                    fontWeight: 700,
                                    cursor: 'pointer',
                                    display: 'flex',
                                    alignItems: 'center',
                                    gap: 3
                                  }}
                                  title="Execute in bottom Terminal HUD"
                                >
                                  <Play size={9} fill="#fff" />
                                  Run
                                </button>
                              </div>
                            </div>
                            <pre
                              style={{
                                background: '#040605',
                                border: '1px solid #1a2921',
                                borderRadius: 6,
                                padding: 8,
                                fontSize: 11,
                                color: '#a7f3d0',
                                overflowX: 'auto'
                              }}
                            >
                              <code>{sub.code}</code>
                            </pre>
                          </div>
                        )}

                        {sub.plot_image && (
                          <div
                            style={{
                              marginTop: 8,
                              background: '#040605',
                              borderRadius: 8,
                              overflow: 'hidden',
                              border: '1px solid #1a2921',
                              padding: 6
                            }}
                          >
                            <div
                              style={{
                                fontSize: 10,
                                fontWeight: 700,
                                color: '#34d399',
                                marginBottom: 4,
                                display: 'flex',
                                justifyContent: 'space-between',
                                alignItems: 'center'
                              }}
                            >
                              <span>📊 Plot: {sub.label}</span>
                              <div style={{ display: 'flex', gap: 8 }}>
                                <button
                                  onClick={() => handleZoomImage(sub.plot_image)}
                                  style={{
                                    background: 'transparent',
                                    border: 'none',
                                    color: '#34d399',
                                    fontSize: 10,
                                    fontWeight: 700,
                                    cursor: 'pointer',
                                    display: 'flex',
                                    alignItems: 'center',
                                    gap: 2
                                  }}
                                >
                                  <Maximize2 size={10} /> Inspect
                                </button>
                                <a
                                  href={sub.plot_image}
                                  download={`plot_part_${sIdx + 1}.png`}
                                  style={{
                                    color: '#34d399',
                                    fontSize: 10,
                                    fontWeight: 700,
                                    textDecoration: 'none'
                                  }}
                                >
                                  Download PNG
                                </a>
                              </div>
                            </div>
                            <img
                              src={sub.plot_image}
                              alt={sub.label}
                              onClick={() => handleZoomImage(sub.plot_image)}
                              style={{ width: '100%', borderRadius: 6, cursor: 'zoom-in' }}
                            />
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}

              {/* Clean Action Badges: Direct navigation to dedicated Code Panel / Results Panel */}
              {!isUser && (msg.actionCode || msg.code || msg.plotImage) && (
                <div style={{ display: 'flex', gap: 6, marginTop: 10, flexWrap: 'wrap' }}>
                  {(msg.actionCode || msg.code) && (
                    <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                      <button
                        onClick={() => {
                          if (typeof onSelectTab === 'function') onSelectTab('code');
                          if (typeof onOpenCodePanel === 'function') onOpenCodePanel();
                        }}
                        style={{
                          background: 'rgba(16, 185, 129, 0.15)',
                          border: '1px solid rgba(52, 211, 153, 0.35)',
                          color: '#6ee7b7',
                          padding: '4px 10px',
                          borderRadius: 6,
                          fontSize: 11,
                          fontWeight: 600,
                          cursor: 'pointer',
                          display: 'flex',
                          alignItems: 'center',
                          gap: 5,
                          transition: 'all 0.15s ease'
                        }}
                        title="View and edit code in dedicated Center Code Editor"
                      >
                        <Terminal size={12} color="#34d399" />
                        <span>Python Script in Editor ↗</span>
                      </button>
                      <button
                        onClick={() => toggleCodeDrawer(msgKey)}
                        style={{
                          background: '#0a0e0c',
                          border: '1px solid #1a2921',
                          color: '#94a3b8',
                          padding: '4px 6px',
                          borderRadius: 6,
                          fontSize: 10,
                          cursor: 'pointer',
                          display: 'flex',
                          alignItems: 'center',
                          gap: 2
                        }}
                        title={openCodeDrawers[msgKey] ? "Hide inline code preview" : "Show inline code preview"}
                      >
                        {openCodeDrawers[msgKey] ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
                        <span>{openCodeDrawers[msgKey] ? 'Hide' : 'Peek'}</span>
                      </button>
                    </div>
                  )}

                  {msg.plotImage && (
                    <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                      <button
                        onClick={() => {
                          if (typeof onSelectTab === 'function') onSelectTab('results');
                          if (typeof onZoomImage === 'function') onZoomImage(msg.plotImage);
                        }}
                        style={{
                          background: 'rgba(56, 189, 248, 0.15)',
                          border: '1px solid rgba(56, 189, 248, 0.35)',
                          color: '#7dd3fc',
                          padding: '4px 10px',
                          borderRadius: 6,
                          fontSize: 11,
                          fontWeight: 600,
                          cursor: 'pointer',
                          display: 'flex',
                          alignItems: 'center',
                          gap: 5,
                          transition: 'all 0.15s ease'
                        }}
                        title="View full chart in dedicated Results Panel"
                      >
                        <Activity size={12} color="#38bdf8" />
                        <span>Chart in Results Panel ↗</span>
                      </button>
                      <button
                        onClick={() => togglePlotDrawer(msgKey)}
                        style={{
                          background: '#0a0e0c',
                          border: '1px solid #1a2921',
                          color: '#94a3b8',
                          padding: '4px 6px',
                          borderRadius: 6,
                          fontSize: 10,
                          cursor: 'pointer',
                          display: 'flex',
                          alignItems: 'center',
                          gap: 2
                        }}
                        title={openPlotDrawers[msgKey] ? "Hide inline plot preview" : "Show inline plot preview"}
                      >
                        {openPlotDrawers[msgKey] ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
                        <span>{openPlotDrawers[msgKey] ? 'Hide' : 'Peek'}</span>
                      </button>
                    </div>
                  )}
                </div>
              )}

              {/* Collapsible Inline Code Preview (Only when explicitly peeked) */}
              {openCodeDrawers[msgKey] && (msg.actionCode || msg.code) && (
                <div
                  style={{
                    marginTop: 8,
                    background: '#050806',
                    borderRadius: 8,
                    overflow: 'hidden',
                    border: '1px solid #1a2921'
                  }}
                >
                  <div
                    style={{
                      background: '#0a0e0c',
                      padding: '6px 10px',
                      borderBottom: '1px solid #1a2921',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      fontSize: 11,
                      color: '#a7f3d0',
                      fontWeight: 700
                    }}
                  >
                    <span>🐍 Python Code Snippet</span>
                    <div style={{ display: 'flex', gap: 6 }}>
                      <button
                        onClick={() => handleCopyCode(msg.actionCode || msg.code, `main-${msgKey}`)}
                        style={{
                          background: '#121c17',
                          color: copiedKey === `main-${msgKey}` ? '#34d399' : '#a7f3d0',
                          border: '1px solid #1a2921',
                          borderRadius: 4,
                          padding: '2px 8px',
                          fontSize: 10,
                          fontWeight: 600,
                          cursor: 'pointer'
                        }}
                      >
                        {copiedKey === `main-${msgKey}` ? 'Copied!' : 'Copy'}
                      </button>
                      <button
                        onClick={() => handleRunCode(msg.actionCode || msg.code)}
                        style={{
                          background: 'linear-gradient(135deg, #10b981, #059669)',
                          color: '#ffffff',
                          border: 'none',
                          borderRadius: 4,
                          padding: '2px 8px',
                          fontSize: 10,
                          fontWeight: 700,
                          cursor: 'pointer',
                          display: 'flex',
                          alignItems: 'center',
                          gap: 3
                        }}
                      >
                        <Play size={9} fill="#fff" />
                        Run
                      </button>
                    </div>
                  </div>
                  <pre
                    style={{
                      margin: 0,
                      padding: 10,
                      fontSize: 11,
                      fontFamily: 'var(--font-mono)',
                      color: '#34d399',
                      overflowX: 'auto',
                      whiteSpace: 'pre-wrap',
                      maxHeight: 200
                    }}
                  >
                    {msg.actionCode || msg.code}
                  </pre>
                </div>
              )}

              {/* Collapsible Inline Plot Preview (Only when explicitly peeked) */}
              {openPlotDrawers[msgKey] && msg.plotImage && (
                <div
                  style={{
                    marginTop: 8,
                    background: '#050806',
                    borderRadius: 8,
                    overflow: 'hidden',
                    border: '1px solid #1a2921',
                    padding: 6
                  }}
                >
                  <img
                    src={msg.plotImage}
                    alt="Generated Plot"
                    onClick={() => handleZoomImage(msg.plotImage)}
                    style={{ width: '100%', borderRadius: 6, cursor: 'zoom-in' }}
                  />
                </div>
              )}
            </div>
          );
        })}

        {isThinking && !messages.some(m => m?.isStreaming) && (
          <div
            style={{
              alignSelf: 'flex-start',
              background: '#0a0e0c',
              border: '1px solid #1a2921',
              padding: '8px 14px',
              borderRadius: 16,
              fontSize: 11,
              color: '#94a3b8',
              display: 'flex',
              alignItems: 'center',
              gap: 8,
              boxShadow: '0 2px 10px rgba(0,0,0,0.3)'
            }}
          >
            <Cpu size={14} className="spin" color="#34d399" />
            <span style={{ color: '#e2e8f0' }}>AI Brain reasoning & executing query…</span>
          </div>
        )}
      </div>

      {/* Attached exact target-window capture badge */}
      {activeScreenContext && (
        <div
          style={{
            padding: '6px 12px',
            background: '#0a1610',
            borderTop: '1px solid #163828',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            fontSize: 11,
            color: '#34d399',
            flexShrink: 0
          }}
        >
          <span style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
            <span>
              {activeScreenContext.contentType === 'dataset'
                ? '📊'
                : activeScreenContext.contentType === 'document'
                ? '📄'
                : '📸'}{' '}
              Screen capture attached:
            </span>
            <strong style={{ color: '#6ee7b7' }}>
              {activeScreenContext.summary || activeScreenContext.activeTitle}
            </strong>
            {!activeScreenContext.modelCanInspect && (
              <span style={{ color: '#fbbf24', fontSize: 10 }}>Local preview only — current model cannot inspect this image.</span>
            )}
          </span>
          <button
            onClick={handleDetachContext}
            style={{
              background: 'transparent',
              border: 'none',
              color: '#f43f5e',
              cursor: 'pointer',
              fontSize: 11,
              fontWeight: 700,
              display: 'flex',
              alignItems: 'center',
              gap: 2
            }}
            title="Detach active context from future queries"
          >
            <X size={12} /> Detach
          </button>
        </div>
      )}

      {/* Suggested Follow-up Action Chips */}
      {recommendations.length > 0 && (
        <div
          style={{
            padding: '6px 12px',
            background: '#060907',
            display: 'flex',
            gap: 6,
            overflowX: 'auto',
            flexShrink: 0,
            borderTop: '1px solid #1a2921'
          }}
        >
          {recommendations.map((rec, idx) => (
            <button
              key={idx}
              onClick={() => handleSendQuery(null, rec)}
              style={{
                background: '#0d1310',
                color: '#34d399',
                border: '1px solid #1a2921',
                borderRadius: 14,
                padding: '4px 12px',
                fontSize: 11,
                fontWeight: 600,
                cursor: 'pointer',
                whiteSpace: 'nowrap',
                transition: 'all 0.15s ease',
                display: 'flex',
                alignItems: 'center',
                gap: 4
              }}
              onMouseOver={e => {
                e.currentTarget.style.background = '#16221c';
                e.currentTarget.style.borderColor = '#34d399';
              }}
              onMouseOut={e => {
                e.currentTarget.style.background = '#0d1310';
                e.currentTarget.style.borderColor = '#1a2921';
              }}
              title={`Run: ${rec}`}
            >
              <Zap size={10} /> {rec}
            </button>
          ))}
        </div>
      )}

      {/* Workflow Phase Indicator (hidden when idle to avoid clutter) */}
      {normalizedWorkflowPhase !== 'idle' && (
      <div
        style={{
          padding: '4px 14px',
          background: '#0a0e0c',
          borderTop: '1px solid #1a2921',
          fontSize: 11,
          color: '#94a3b8',
          display: 'flex',
          alignItems: 'center',
          gap: 6,
          flexShrink: 0
        }}
      >
        {normalizedWorkflowPhase === 'analyzing' && (
          <>
            <Cpu size={12} className="spin" color="#38bdf8" />{' '}
            <span style={{ color: '#38bdf8' }}>Phase: Analyzing Request...</span>
          </>
        )}
        {(normalizedWorkflowPhase === 'planning' || normalizedWorkflowPhase === 'plan_validation') && (
          <>
            <ListTree size={12} color="#facc15" />{' '}
            <span style={{ color: '#facc15' }}>
              Phase: {normalizedWorkflowPhase === 'plan_validation' ? 'Plan Review' : 'Planning Execution Graph...'}
            </span>
          </>
        )}
        {normalizedWorkflowPhase === 'executing' && (
          <>
            <Play size={12} color="#10b981" />{' '}
            <span style={{ color: '#10b981' }}>Phase: Executing Graph Nodes...</span>
          </>
        )}
        {normalizedWorkflowPhase === 'validated' && (
          <>
            <CheckCircle2 size={12} color="#34d399" />{' '}
            <span style={{ color: '#34d399' }}>Phase: Results Validated</span>
          </>
        )}
        {normalizedWorkflowPhase === 'complete' && (
          <>
            <Sparkles size={12} color="#a78bfa" />{' '}
            <span style={{ color: '#a78bfa' }}>Phase: Workflow Complete</span>
          </>
        )}
        {(normalizedWorkflowPhase === 'error' || normalizedWorkflowPhase === 'failed') && (
          <>
            <ServerCrash size={12} color="#f43f5e" />{' '}
            <span style={{ color: '#f43f5e' }}>Phase: Execution Error</span>
          </>
        )}
      </div>
      )}

      {/* Versioned Dataset Undo / Redo Bar */}
      {datasetVersionState && (datasetVersionState.can_undo || datasetVersionState.can_redo || (datasetVersionState.versions && datasetVersionState.versions.length > 1)) && (
        <div style={{ padding: '5px 12px', background: '#080e0b', borderTop: '1px solid #16281e', display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: 10, color: '#94a3b8' }}>
          <span>Dataset Version: <strong style={{ color: '#6ee7b7' }}>{datasetVersionState.active_version || 'v1'}</strong></span>
          <div style={{ display: 'flex', gap: 6 }}>
            <button
              type="button"
              disabled={!datasetVersionState.can_undo}
              onClick={() => onUndoDataset && onUndoDataset()}
              style={{ padding: '2px 8px', borderRadius: 6, border: '1px solid #1f3529', background: datasetVersionState.can_undo ? '#112219' : '#0b120e', color: datasetVersionState.can_undo ? '#a7f3d0' : '#475569', cursor: datasetVersionState.can_undo ? 'pointer' : 'not-allowed', fontSize: 10, fontWeight: 600 }}
            >
              ↩ Undo
            </button>
            <button
              type="button"
              disabled={!datasetVersionState.can_redo}
              onClick={() => onRedoDataset && onRedoDataset()}
              style={{ padding: '2px 8px', borderRadius: 6, border: '1px solid #1f3529', background: datasetVersionState.can_redo ? '#112219' : '#0b120e', color: datasetVersionState.can_redo ? '#a7f3d0' : '#475569', cursor: datasetVersionState.can_redo ? 'pointer' : 'not-allowed', fontSize: 10, fontWeight: 600 }}
            >
              ↪ Redo
            </button>
          </div>
        </div>
      )}

      {/* Pinned @ References */}
      {pinnedRefs.length > 0 && (
        <div style={{ padding: '6px 12px', background: '#090d0b', borderTop: '1px solid #15221a', display: 'flex', flexWrap: 'wrap', gap: 5 }}>
          {pinnedRefs.map((ref, idx) => (
            <span
              key={`pin-${idx}`}
              style={{
                fontSize: 10,
                padding: '2px 7px',
                borderRadius: 10,
                background: '#0d2319',
                border: '1px solid #10b981',
                color: '#a7f3d0',
                display: 'inline-flex',
                alignItems: 'center',
                gap: 4
              }}
            >
              {formatReferenceTag(ref)}
              {ref.dtype ? <span style={{ color: '#6ee7b7', opacity: 0.8 }}>({ref.dtype})</span> : null}
              <button
                type="button"
                onClick={() => setPinnedRefs(prev => prev.filter((_, i) => i !== idx))}
                style={{ border: 'none', background: 'transparent', color: '#a7f3d0', cursor: 'pointer', padding: 0, fontSize: 11, lineHeight: 1 }}
                aria-label="Remove reference"
              >
                ×
              </button>
            </span>
          ))}
        </div>
      )}

      {/* Floating @ Context Picker Popover */}
      {atMention && (
        <div
          role="listbox"
          aria-label="Context references"
          className="dark-scrollbar"
          style={{
            margin: '0 12px 6px 12px',
            background: '#0c1410',
            border: '1px solid #1f3a2c',
            borderRadius: 10,
            padding: 8,
            maxHeight: 200,
            overflowY: 'auto',
            boxShadow: '0 -6px 20px rgba(0,0,0,0.5)'
          }}
        >
          <div style={{ display: 'flex', gap: 4, marginBottom: 6 }}>
            {['all', 'column', 'dataset', 'file', 'sheet'].map(sc => (
              <button
                key={sc}
                type="button"
                onClick={() => setAtScopeFilter(sc)}
                style={{
                  fontSize: 10,
                  padding: '2px 7px',
                  borderRadius: 6,
                  border: '1px solid #1e3226',
                  background: (atMention.scope !== 'all' ? atMention.scope === sc : atScopeFilter === sc) ? '#047857' : '#121c17',
                  color: '#e2e8f0',
                  cursor: 'pointer',
                  textTransform: 'capitalize'
                }}
              >
                {sc}
              </button>
            ))}
          </div>
          {(() => {
            const effScope = atMention.scope !== 'all' ? atMention.scope : atScopeFilter;
            const items = filterCatalogItems(contextCatalog, effScope, atMention.query);
            if (items.length === 0) {
              return <div style={{ fontSize: 11, color: '#64748b', padding: '4px 6px' }}>No matching context items found.</div>;
            }
            return items.map((item, idx) => (
              <button
                key={`at-${idx}`}
                type="button"
                onClick={() => {
                  const tag = formatReferenceTag(item);
                  const before = inputPrompt.slice(0, atMention.atIndex);
                  const after = inputPrompt.slice(atMention.endIndex);
                  setInputPrompt(`${before}${tag} ${after}`);
                  setPinnedRefs(prev => {
                    const key = JSON.stringify(item);
                    return prev.some(x => JSON.stringify(x) === key) ? prev : [...prev, item];
                  });
                  setAtMention(null);
                }}
                style={{
                  width: '100%',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  padding: '5px 8px',
                  border: 'none',
                  borderRadius: 6,
                  background: 'transparent',
                  color: '#e2e8f0',
                  fontSize: 11,
                  cursor: 'pointer',
                  textAlign: 'left'
                }}
              >
                <span>{item.display_name || item.relative_path}</span>
                <span style={{ fontSize: 10, color: '#6ee7b7', fontFamily: 'var(--font-mono)' }}>
                  {item.dtype || item.type.replace('_reference', '')}
                </span>
              </button>
            ));
          })()}
        </div>
      )}

      {desktopTargetChoices.length > 0 && (
        <div role="listbox" aria-label="Choose desktop window" className="dark-scrollbar" style={{ margin: '0 12px 6px', maxHeight: 180, overflowY: 'auto', padding: 8, borderRadius: 9, background: '#0c1410', border: '1px solid #1f3a2c' }}>
          <div style={{ color: '#cbd5e1', fontSize: 10, marginBottom: 6 }}>Choose one exact window to capture locally:</div>
          {desktopTargetChoices.map((target) => (
            <button key={`${target.pid}:${target.hwnd}:${target.process_started_at}`} type="button" onClick={() => handleCaptureSelectedTarget(target)} style={{ width: '100%', textAlign: 'left', padding: '5px 7px', border: 0, borderRadius: 5, background: 'transparent', color: '#e2e8f0', fontSize: 10, cursor: 'pointer' }}>
              {target.title_snapshot || target.executable_path}
            </button>
          ))}
          <button type="button" onClick={() => setDesktopTargetChoices([])} style={{ marginTop: 4, padding: '3px 7px', borderRadius: 5, border: '1px solid #334155', background: '#111827', color: '#94a3b8', fontSize: 10, cursor: 'pointer' }}>Cancel</button>
        </div>
      )}

      {/* Chat Prompt Input Form */}
      <form
        data-testid="copilot-composer"
        onSubmit={handleSendQuery}
        style={{
          margin: '0 10px 10px',
          padding: '10px',
          background: '#101512',
          border: '1px solid #223028',
          borderRadius: 16,
          borderTop: '1px solid #1a2921',
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'stretch',
          gap: 8,
          flexShrink: 0,
          minWidth: 0,
          boxSizing: 'border-box',
        }}
      >
        <textarea
          ref={composerRef}
          data-testid="copilot-composer-input"
          rows={2}
          value={inputPrompt}
          onChange={e => {
            const val = e.target.value;
            setInputPrompt(val);
            setAtMention(detectAtMention(val, e.target.selectionStart));
          }}
          onKeyDown={e => {
            if (e.key === 'Escape' && atMention) {
              e.preventDefault();
              setAtMention(null);
              return;
            }
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent?.isComposing) {
              e.preventDefault();
              if (!isThinking && inputPrompt.trim()) {
                handleSendQuery(e);
              }
            }
          }}
          placeholder="Ask anything..."
          aria-label="Message DataPilot Copilot"
          className="dark-scrollbar"
          style={{
            display: 'block',
            width: '100%',
            minWidth: 0,
            minHeight: 54,
            maxHeight: 160,
            boxSizing: 'border-box',
            resize: 'none',
            overflowY: 'auto',
            background: 'transparent',
            border: 'none',
            borderRadius: 10,
            padding: '8px 9px',
            fontSize: 13,
            lineHeight: 1.5,
            fontFamily: 'var(--font-ui)',
            color: '#f8fafc',
            outline: 'none',
          }}
        />
        <div
          data-testid="copilot-composer-toolbar"
          style={{
            position: 'relative',
            display: 'flex',
            alignItems: 'center',
            gap: 6,
            flexWrap: 'wrap',
            width: '100%',
            minWidth: 0,
          }}
        >
          <div
            data-testid="copilot-composer-controls"
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 6,
              flexWrap: 'wrap',
              flex: '1 1 140px',
              minWidth: 0,
            }}
          >
            <button
              type="button"
              onClick={handleAttachScreen}
              title="Choose one desktop window and attach a short-lived local capture"
              style={{ padding: '6px 8px', borderRadius: 9, border: '1px solid rgba(255,255,255,0.08)', background: 'rgba(255,255,255,0.04)', color: '#cbd5e1', fontSize: 10, cursor: 'pointer', flexShrink: 0, whiteSpace: 'nowrap' }}
            >
              ▣ Attach screen
            </button>
            <div ref={accessMenuRef} style={{ flexShrink: 0 }}>
              <button
                type="button"
                aria-label="Access level"
                aria-haspopup="menu"
                aria-expanded={showAccessMenu}
                disabled={agentControl.saving}
                onClick={() => {
                  setShowModeDropdown(false);
                  setShowAccessMenu((open) => !open);
                }}
                title="Choose how Copilot actions are approved"
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 5,
                  padding: '6px 10px',
                  borderRadius: 9,
                  border: `1px solid ${activeAccessLevel === 'full_access' ? '#ea580c' : 'rgba(255,255,255,0.08)'}`,
                  background: activeAccessLevel === 'full_access' ? 'rgba(154, 52, 18, 0.28)' : 'rgba(255,255,255,0.04)',
                  color: activeAccessLevel === 'full_access' ? '#fb923c' : '#cbd5e1',
                  fontSize: 10,
                  fontWeight: 700,
                  cursor: agentControl.saving ? 'wait' : 'pointer',
                  whiteSpace: 'nowrap',
                }}
              >
                <span>{agentControl.saving ? 'Saving…' : activeAccessLabel}</span>
                <ChevronDown size={11} />
              </button>

              {showAccessMenu && (
                <div
                  role="menu"
                  aria-label="Choose access level"
                  style={{
                    position: 'absolute',
                    bottom: 'calc(100% + 7px)',
                    left: 0,
                    width: 'min(270px, 100%)',
                    maxWidth: 'calc(100vw - 24px)',
                    boxSizing: 'border-box',
                    padding: 5,
                    borderRadius: 11,
                    border: '1px solid rgba(255,255,255,0.12)',
                    background: '#171a18',
                    boxShadow: '0 14px 34px rgba(0,0,0,0.6)',
                    zIndex: 80,
                  }}
                >
                  <button
                    type="button"
                    role="menuitemradio"
                    aria-checked={activeAccessLevel === 'review'}
                    data-access-level="review"
                    disabled={agentControl.saving}
                    onClick={async () => {
                      const ok = await handleUpdateAgentPolicy({ policy: 'review', full_access: false });
                      if (ok) setShowAccessMenu(false);
                    }}
                    style={{ width: '100%', border: 0, borderRadius: 7, padding: '8px 9px', background: activeAccessLevel === 'review' ? 'rgba(255,255,255,0.07)' : 'transparent', color: '#f1f5f9', textAlign: 'left', cursor: 'pointer' }}
                  >
                    <div style={{ fontSize: 11, fontWeight: 700 }}>Ask for approval</div>
                    <div style={{ marginTop: 2, fontSize: 9.5, color: '#94a3b8' }}>Ask before editing files or running actions</div>
                  </button>
                  <button
                    type="button"
                    role="menuitemradio"
                    aria-checked={activeAccessLevel === 'auto_edit'}
                    data-access-level="auto_edit"
                    disabled={agentControl.saving}
                    onClick={async () => {
                      const ok = await handleUpdateAgentPolicy({ policy: 'auto_edit', full_access: false });
                      if (ok) setShowAccessMenu(false);
                    }}
                    style={{ width: '100%', border: 0, borderRadius: 7, padding: '8px 9px', background: activeAccessLevel === 'auto_edit' ? 'rgba(255,255,255,0.07)' : 'transparent', color: '#f1f5f9', textAlign: 'left', cursor: 'pointer' }}
                  >
                    <div style={{ fontSize: 11, fontWeight: 700 }}>Approve for me</div>
                    <div style={{ marginTop: 2, fontSize: 9.5, color: '#94a3b8' }}>Only ask for actions detected as unsafe</div>
                  </button>
                  <button
                    type="button"
                    role="menuitemradio"
                    aria-checked={activeAccessLevel === 'full_access'}
                    data-access-level="full_access"
                    disabled={agentControl.saving}
                    onClick={async () => {
                      const ok = await handleUpdateAgentPolicy({ policy: 'autonomous', full_access: true });
                      if (ok) setShowAccessMenu(false);
                    }}
                    style={{ width: '100%', border: 0, borderRadius: 7, padding: '8px 9px', background: activeAccessLevel === 'full_access' ? 'rgba(154, 52, 18, 0.3)' : 'transparent', color: '#fb923c', textAlign: 'left', cursor: 'pointer' }}
                  >
                    <div style={{ fontSize: 11, fontWeight: 800 }}>Full access</div>
                    <div style={{ marginTop: 2, fontSize: 9.5, color: '#cbd5e1' }}>Broader filesystem scope; safety checks and confirmations still apply</div>
                  </button>
                  {extensionsError && (
                    <div role="alert" style={{ margin: '5px 4px 2px', color: '#fda4af', fontSize: 9.5, lineHeight: 1.35 }}>
                      {extensionsError}
                    </div>
                  )}
                </div>
              )}
            </div>
            <div ref={modeMenuRef} style={{ position: 'relative', flexShrink: 0 }}>
              <button
                type="button"
                aria-haspopup="listbox"
                aria-expanded={showModeDropdown}
                aria-label="Copilot mode"
                onClick={() => {
                  setShowAccessMenu(false);
                  setShowModeDropdown(prev => !prev);
                }}
                title={copilotMode === 'plan' ? 'Plan the work without executing it' : 'Autonomous Act Mode (Discover → Plan → Execute → Verify)'}
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 5,
                  border: '1px solid rgba(255,255,255,0.08)',
                  borderRadius: 10,
                  padding: '6px 10px',
                  background: 'rgba(255,255,255,0.04)',
                  color: copilotMode === 'plan' ? '#93c5fd' : '#6ee7b7',
                  cursor: 'pointer',
                  fontSize: 11.5,
                  fontWeight: 600,
                  letterSpacing: '0.02em',
                  textTransform: 'capitalize',
                  whiteSpace: 'nowrap',
                }}
              >
                <span>{copilotMode === 'plan' ? 'Plan' : 'Act'}</span>
                <ChevronDown size={12} />
              </button>
              {showModeDropdown && (
                <div
                  role="listbox"
                  aria-label="Select Copilot mode"
                  style={{
                    position: 'absolute',
                    bottom: 'calc(100% + 6px)',
                    left: 0,
                    minWidth: 165,
                    maxWidth: 'calc(100vw - 24px)',
                    boxSizing: 'border-box',
                    background: '#0d1411',
                    border: '1px solid rgba(255,255,255,0.1)',
                    borderRadius: 10,
                    padding: 4,
                    boxShadow: '0 8px 24px rgba(0,0,0,0.55)',
                    zIndex: 60,
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 2
                  }}
                >
                  {['plan', 'act'].map(mode => {
                    const selected = copilotMode === mode;
                    return (
                      <button
                        key={mode}
                        type="button"
                        role="option"
                        aria-selected={selected}
                        onClick={() => {
                          setCopilotMode(mode);
                          setShowModeDropdown(false);
                        }}
                        title={mode === 'plan' ? 'Plan the work without executing it' : 'Autonomous Act Mode (Discover → Plan → Execute → Verify)'}
                        style={{
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'space-between',
                          width: '100%',
                          border: 'none',
                          borderRadius: 7,
                          padding: '6px 10px',
                          background: selected ? 'rgba(16, 185, 129, 0.14)' : 'transparent',
                          color: selected ? '#f8fafc' : '#94a3b8',
                          cursor: 'pointer',
                          fontSize: 12,
                          fontWeight: selected ? 600 : 500,
                          textAlign: 'left'
                        }}
                      >
                        <span>{mode === 'plan' ? 'Plan' : 'Act'}</span>
                        <span style={{ fontSize: 10, color: '#64748b' }}>
                          {mode === 'plan' ? 'Review' : 'Auto'}
                        </span>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          </div>
          <button
            type={isThinking ? 'button' : 'submit'}
            disabled={isThinking ? isCancelling : !inputPrompt.trim()}
            onClick={isThinking ? handleStopExecution : undefined}
            aria-label={isThinking ? 'Stop execution' : 'Send query'}
            style={{
              width: 36,
              height: 36,
              borderRadius: 14,
              background: isThinking
                ? (isCancelling ? '#450a0a' : '#7f1d1d')
                : (!inputPrompt.trim()
                    ? '#1e2922'
                    : 'linear-gradient(135deg, #10b981, #059669)'),
              color: isThinking
                ? '#fecaca'
                : (!inputPrompt.trim() ? '#64748b' : '#ffffff'),
              border: isThinking ? '1px solid #ef4444' : 'none',
              cursor: (isThinking ? isCancelling : !inputPrompt.trim()) ? 'not-allowed' : 'pointer',
              opacity: isThinking && isCancelling ? 0.65 : 1,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              flexShrink: 0,
              marginLeft: 'auto',
              boxShadow: isThinking
                ? (isCancelling ? 'none' : '0 2px 8px rgba(239, 68, 68, 0.35)')
                : (!inputPrompt.trim()
                    ? 'none'
                    : '0 3px 10px rgba(16, 185, 129, 0.45)'),
              transition: 'all 0.15s ease'
            }}
            onMouseDown={e => {
              if (isThinking ? !isCancelling : inputPrompt.trim()) {
                e.currentTarget.style.transform = 'scale(0.95)';
              }
            }}
            onMouseUp={e => {
              e.currentTarget.style.transform = 'scale(1)';
            }}
            title={isThinking ? 'Stop execution' : 'Send query'}
          >
            {isThinking ? <Square size={13} fill="currentColor" /> : <Send size={14} />}
          </button>
        </div>
      </form>

      {/* UX Phase 4: Execution Lineage & Reproducibility Inspector Modal */}
      {inspectData && (
        <div
          onClick={() => setInspectData(null)}
          style={{
            position: 'fixed',
            inset: 0,
            background: 'rgba(2, 6, 23, 0.78)',
            backdropFilter: 'blur(4px)',
            zIndex: 9999,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: 16
          }}
        >
          <div
            onClick={e => e.stopPropagation()}
            className="dark-scrollbar"
            style={{
              width: 'min(760px, 95vw)',
              maxHeight: '85vh',
              overflowY: 'auto',
              background: '#0b1120',
              border: '1px solid #334155',
              borderRadius: 12,
              padding: 18,
              color: '#e2e8f0',
              boxShadow: '0 20px 50px rgba(0, 0, 0, 0.6)'
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
              <div>
                <div style={{ fontSize: 15, fontWeight: 700, color: '#f8fafc' }}>
                  Execution Lineage &amp; Reproducibility
                </div>
                <div style={{ fontSize: 11, color: '#94a3b8', marginTop: 2 }}>
                  Run ID: <code>{inspectData.run_id}</code> · Model: <code>{inspectData.model_used || 'unknown'}</code> · Events: {inspectData.event_count ?? 0}
                </div>
              </div>
              <button
                type="button"
                onClick={() => setInspectData(null)}
                style={{
                  background: '#1e293b',
                  color: '#cbd5e1',
                  border: '1px solid #334155',
                  borderRadius: 6,
                  padding: '4px 10px',
                  cursor: 'pointer',
                  fontSize: 12
                }}
              >
                Close
              </button>
            </div>

            {inspectData.objective && (
              <div style={{ marginBottom: 12, padding: '8px 10px', background: '#111827', borderRadius: 8, border: '1px solid #1e293b', fontSize: 12 }}>
                <strong style={{ color: '#38bdf8' }}>Objective:</strong> {inspectData.objective}
              </div>
            )}

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 8, marginBottom: 12, fontSize: 12 }}>
              <div style={{ padding: '8px 10px', background: '#111827', borderRadius: 8, border: '1px solid #1e293b' }}>
                <div style={{ color: '#94a3b8', fontSize: 11 }}>Dataset ID</div>
                <div style={{ fontWeight: 600, marginTop: 2, wordBreak: 'break-all' }}>{inspectData.dataset_id || '—'}</div>
              </div>
              <div style={{ padding: '8px 10px', background: '#111827', borderRadius: 8, border: '1px solid #1e293b' }}>
                <div style={{ color: '#94a3b8', fontSize: 11 }}>Dataset Version</div>
                <div style={{ fontWeight: 600, marginTop: 2 }}>{inspectData.dataset_version || '—'}</div>
              </div>
            </div>

            {Array.isArray(inspectData.steps) && inspectData.steps.length > 0 && (
              <div style={{ marginBottom: 12 }}>
                <div style={{ fontSize: 12, fontWeight: 700, color: '#cbd5e1', marginBottom: 6 }}>
                  Task Plan Steps ({inspectData.steps.length})
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                  {inspectData.steps.map((st, idx) => {
                    const status = String(st?.status || 'pending').toLowerCase();
                    const badgeColor =
                      status === 'done' || status === 'completed'
                        ? '#34d399'
                        : status === 'failed'
                        ? '#fca5a5'
                        : status === 'in_progress' || status === 'running'
                        ? '#38bdf8'
                        : '#94a3b8';
                    return (
                      <div
                        key={idx}
                        style={{
                          padding: '6px 10px',
                          background: '#111827',
                          borderRadius: 6,
                          border: '1px solid #1e293b',
                          fontSize: 11,
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          gap: 8,
                        }}
                      >
                        <span style={{ color: '#e2e8f0' }}>
                          <strong style={{ color: '#64748b', marginRight: 6 }}>{idx + 1}.</strong>
                          {st?.title || st?.label || `Step ${idx + 1}`}
                        </span>
                        <span style={{ color: badgeColor, fontWeight: 700, textTransform: 'uppercase', fontSize: 10 }}>
                          {status}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {Array.isArray(inspectData.tool_calls) && inspectData.tool_calls.length > 0 && (
              <div style={{ marginBottom: 12 }}>
                <div style={{ fontSize: 12, fontWeight: 700, color: '#cbd5e1', marginBottom: 6 }}>
                  Tool Calls ({inspectData.tool_calls.length})
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  {inspectData.tool_calls.map((tc, idx) => (
                    <div key={idx} style={{ padding: '8px 10px', background: '#111827', borderRadius: 8, border: '1px solid #1e293b', fontSize: 12 }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <strong style={{ color: '#34d399' }}>{tc.tool_name || tc.name || `tool_${idx + 1}`}</strong>
                        <span style={{ color: '#94a3b8', fontSize: 11 }}>
                          {tc.status || 'completed'}
                          {tc.duration_ms != null ? ` · ${tc.duration_ms} ms` : ''}
                          {tc.row_count != null ? ` · ${tc.row_count} rows` : ''}
                        </span>
                      </div>
                      {tc.summary && <div style={{ color: '#cbd5e1', marginTop: 4 }}>{tc.summary}</div>}
                      {(tc.sql || tc.code) && (
                        <pre style={{ marginTop: 6, padding: 8, background: '#020617', borderRadius: 6, overflowX: 'auto', fontSize: 11, color: '#a5f3fc' }}>
                          {tc.sql || tc.code}
                        </pre>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {Array.isArray(inspectData.artifacts) && inspectData.artifacts.length > 0 && (
              <div style={{ marginBottom: 12 }}>
                <div style={{ fontSize: 12, fontWeight: 700, color: '#cbd5e1', marginBottom: 6 }}>
                  Artifacts ({inspectData.artifacts.length})
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  {inspectData.artifacts.map((art, idx) => (
                    <div key={art.artifact_id || idx} style={{ padding: '6px 10px', background: '#111827', borderRadius: 8, border: '1px solid #1e293b', fontSize: 12 }}>
                      <span style={{ color: '#fbbf24', fontWeight: 600 }}>[{art.type || 'artifact'}]</span>{' '}
                      <span>{art.title || art.artifact_id}</span>
                      {art.code && (
                        <pre style={{ marginTop: 6, padding: 8, background: '#020617', borderRadius: 6, overflowX: 'auto', fontSize: 11, color: '#a5f3fc' }}>
                          {art.code}
                        </pre>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {Array.isArray(inspectData.version_history) && inspectData.version_history.length > 0 && (
              <div style={{ marginBottom: 12 }}>
                <div style={{ fontSize: 12, fontWeight: 700, color: '#cbd5e1', marginBottom: 6 }}>
                  Dataset Version History ({inspectData.version_history.length})
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11 }}>
                  {inspectData.version_history.map((v, idx) => (
                    <div key={v.version_id || idx} style={{ padding: '5px 8px', background: '#111827', borderRadius: 6, border: '1px solid #1e293b' }}>
                      <code>{v.version_id}</code> · {v.operation || 'snapshot'} {v.timestamp ? `· ${v.timestamp}` : ''}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {Array.isArray(inspectData.provenance_events) && inspectData.provenance_events.length > 0 && (
              <div>
                <div style={{ fontSize: 12, fontWeight: 700, color: '#cbd5e1', marginBottom: 6 }}>
                  Provenance Events ({inspectData.provenance_events.length})
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11 }}>
                  {inspectData.provenance_events.map((ev, idx) => (
                    <div key={idx} style={{ padding: '5px 8px', background: '#111827', borderRadius: 6, border: '1px solid #1e293b' }}>
                      <strong style={{ color: '#a78bfa' }}>{ev.event_type || ev.type || 'event'}</strong>
                      {ev.timestamp ? ` · ${ev.timestamp}` : ''}
                      {ev.summary ? ` — ${ev.summary}` : ''}
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Inline File Preview Modal */}
      {filePreview && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="File Preview"
          style={{
            position: 'fixed',
            inset: 0,
            background: 'rgba(2, 6, 4, 0.78)',
            backdropFilter: 'blur(4px)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            zIndex: 9998,
            padding: 16
          }}
          onClick={closeFilePreview}
        >
          <div
            style={{
              width: 'min(820px, 95vw)',
              maxHeight: '85vh',
              background: '#0a0f0c',
              border: '1px solid #1e3528',
              borderRadius: 10,
              display: 'flex',
              flexDirection: 'column',
              overflow: 'hidden',
              boxShadow: '0 20px 50px rgba(0,0,0,0.65)'
            }}
            onClick={e => e.stopPropagation()}
          >
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '10px 14px', borderBottom: '1px solid #182b20', gap: 10 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
                <FileText size={14} color="#34d399" style={{ flexShrink: 0 }} />
                <span
                  title={filePreview.path || filePreview.displayPath}
                  style={{ fontFamily: 'var(--font-mono)', fontSize: 12, color: '#e2e8f0', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}
                >
                  {filePreview.displayPath || filePreview.path}
                </span>
                {filePreview.language && (
                  <span style={{ fontSize: 10, fontFamily: 'var(--font-mono)', color: '#6ee7b7', background: 'rgba(16, 185, 129, 0.12)', border: '1px solid rgba(52, 211, 153, 0.25)', borderRadius: 4, padding: '1px 6px', flexShrink: 0 }}>
                    {filePreview.language}
                  </span>
                )}
                {!filePreview.loading && !filePreview.error && filePreview.totalLines != null && (
                  <span style={{ fontSize: 10, color: '#64748b', fontFamily: 'var(--font-mono)', flexShrink: 0 }}>
                    {filePreview.totalLines} lines
                  </span>
                )}
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexShrink: 0 }}>
                <button
                  type="button"
                  onClick={() => handleCopyCode(filePreview.path || filePreview.displayPath, 'file-preview-path')}
                  style={{
                    background: '#111c16',
                    color: copiedKey === 'file-preview-path' ? '#34d399' : '#cbd5e1',
                    border: '1px solid #1f3529',
                    borderRadius: 6,
                    padding: '4px 9px',
                    fontSize: 11,
                    cursor: 'pointer',
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 4
                  }}
                >
                  {copiedKey === 'file-preview-path' ? <Check size={11} /> : <Copy size={11} />}
                  <span>{copiedKey === 'file-preview-path' ? 'Copied' : 'Copy Path'}</span>
                </button>
                <button
                  type="button"
                  aria-label="Close file preview"
                  onClick={closeFilePreview}
                  style={{ background: 'transparent', color: '#94a3b8', border: 'none', cursor: 'pointer', padding: 4, display: 'inline-flex', alignItems: 'center' }}
                >
                  <X size={15} />
                </button>
              </div>
            </div>
            <div className="dark-scrollbar" style={{ flex: 1, overflow: 'auto', padding: 12, fontSize: 12, background: '#050806' }}>
              {filePreview.loading ? (
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: '#94a3b8', padding: 8 }}>
                  <Loader2 size={14} className="spin" color="#34d399" />
                  <span>Loading file preview…</span>
                </div>
              ) : filePreview.error ? (
                <div style={{ display: 'flex', alignItems: 'flex-start', gap: 8, color: '#fca5a5', background: 'rgba(244, 63, 94, 0.08)', border: '1px solid rgba(244, 63, 94, 0.35)', borderRadius: 8, padding: 10 }}>
                  <AlertTriangle size={14} color="#f87171" style={{ flexShrink: 0, marginTop: 1 }} />
                  <span>{filePreview.error}</span>
                </div>
              ) : filePreview.isBinary ? (
                <div style={{ color: '#94a3b8', padding: 8 }}>
                  Binary file ({filePreview.sizeBytes != null ? `${filePreview.sizeBytes} bytes` : 'non-text'}) — inline text preview is unavailable.
                </div>
              ) : !Array.isArray(filePreview.lines) || (filePreview.lines.length === 0) || (filePreview.lines.length === 1 && filePreview.lines[0] === '' && !filePreview.content) ? (
                <div style={{ color: '#64748b', fontStyle: 'italic', padding: 8 }}>
                  (Empty file)
                </div>
              ) : (
                <div style={{ background: '#020617', border: '1px solid #1e293b', borderRadius: 8, overflowX: 'auto' }}>
                  <div style={{ display: 'table', width: '100%', fontFamily: 'var(--font-mono)', fontSize: 11.5, lineHeight: 1.55 }}>
                    {filePreview.lines.map((lineText, lIdx) => {
                      const lineNum = (filePreview.lineStart || 1) + lIdx;
                      const isTargetLine = filePreview.targetStart != null && lineNum >= filePreview.targetStart && lineNum <= (filePreview.targetEnd ?? filePreview.targetStart);
                      return (
                        <div
                          key={lineNum}
                          style={{
                            display: 'table-row',
                            background: isTargetLine ? 'rgba(16, 185, 129, 0.14)' : 'transparent'
                          }}
                        >
                          <span
                            style={{
                              display: 'table-cell',
                              userSelect: 'none',
                              textAlign: 'right',
                              padding: '0 12px 0 10px',
                              color: isTargetLine ? '#6ee7b7' : '#475569',
                              borderRight: '1px solid #1e293b',
                              width: '1%',
                              whiteSpace: 'nowrap'
                            }}
                          >
                            {lineNum}
                          </span>
                          <span
                            style={{
                              display: 'table-cell',
                              padding: '0 12px',
                              color: '#cbd5e1',
                              whiteSpace: 'pre'
                            }}
                          >
                            {lineText || ' '}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
              {!filePreview.loading && !filePreview.error && filePreview.truncated && (
                <div style={{ marginTop: 8, fontSize: 11, color: '#fbbf24' }}>
                  Preview truncated ({filePreview.lines?.length ?? 0} of {filePreview.totalLines ?? '?'} lines shown).
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Fallback Internal Plot Zoom Modal (when parent onZoomImage is unavailable) */}
      {previewImage && !onZoomImage && (
        <PlotZoomModal imageSrc={previewImage} onClose={() => setPreviewImage(null)} />
      )}

      <RemoteLlmModal
        isOpen={showRemoteLlmModal}
        onClose={() => setShowRemoteLlmModal(false)}
        onSaved={handleRemoteLlmSaved}
      />
    </div>
  );
}
