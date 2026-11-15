import React, { useState, useEffect, useCallback, useRef } from 'react';
import {
  FolderOpen, Folder, FileText, Search, Play, CheckCircle2,
  XCircle, AlertTriangle, Shield, ShieldCheck, Terminal,
  RefreshCw, RotateCcw, Ban, Check, X, FileSpreadsheet,
  Layers, Sparkles, Trash2, HelpCircle, CheckSquare, Clock
} from 'lucide-react';
import { API, getAuthHeaders } from '../apiConfig';
import InteractiveChart from './InteractiveChart';

export default function AgentStudio({ activeDataset, onDatasetConnected }) {
  const [workspaces, setWorkspaces] = useState([]);
  const [activeWorkspace, setActiveWorkspace] = useState('');
  const [policy, setPolicy] = useState('review');
  const [fileTree, setFileTree] = useState([]);
  const [disclosedExclusions, setDisclosedExclusions] = useState([]);
  const [isLoadingTree, setIsLoadingTree] = useState(false);

  // Search & Inspection
  const [searchQuery, setSearchQuery] = useState('');
  const [searchResults, setSearchResults] = useState(null);
  const [isSearching, setIsSearching] = useState(false);
  const [selectedFile, setSelectedFile] = useState(null);
  const [fileDetails, setFileDetails] = useState(null);
  const [isLoadingFile, setIsLoadingFile] = useState(false);

  // Task planning & execution
  const [taskPrompt, setTaskPrompt] = useState('');
  const [clarificationInput, setClarificationInput] = useState('');
  const [isPlanning, setIsPlanning] = useState(false);
  const [isExecuting, setIsExecuting] = useState(false);
  const [currentPlan, setCurrentPlan] = useState(null);
  const [planError, setPlanError] = useState(null); // { code, message, required_action } or string
  const [selectedDiff, setSelectedDiff] = useState(null);
  const [isAdaptiveMode, setIsAdaptiveMode] = useState(true);
  const [activeSubTab, setActiveSubTab] = useState('tasks'); // 'tasks' | 'terminal' | 'evidence' | 'audit'

  // Evidence Ledger
  const [taskEvidence, setTaskEvidence] = useState([]);
  const [isLoadingEvidence, setIsLoadingEvidence] = useState(false);

  // Audit records
  const [auditRecords, setAuditRecords] = useState([]);

  // Polling ref to prevent request leaks
  const pollingTimerRef = useRef(null);

  // Fetch workspaces & policy on mount
  const fetchWorkspaces = useCallback(async () => {
    try {
      const res = await fetch(`${API}/api/agent/workspaces`, { headers: getAuthHeaders() });
      if (res.ok) {
        const data = await res.json();
        setWorkspaces(data.authorized_workspaces || []);
        setActiveWorkspace(data.active_workspace || '');
        setPolicy(data.policy || 'review');
      }
    } catch (err) {
      console.warn('Failed to fetch workspaces:', err);
    }
  }, []);

  const fetchDirectory = useCallback(async (dirPath) => {
    if (!dirPath) return;
    setIsLoadingTree(true);
    try {
      const res = await fetch(`${API}/api/agent/tools/invoke`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({
          tool_name: 'list_directory',
          arguments: { path: dirPath, recursive: false },
        }),
      });
      if (res.ok) {
        const data = await res.json();
        setFileTree(data.output || []);
        setDisclosedExclusions(data.metadata?.disclosed_exclusions || []);
      }
    } catch (err) {
      console.error('Failed to list directory:', err);
    } finally {
      setIsLoadingTree(false);
    }
  }, []);

  const fetchAuditLog = useCallback(async () => {
    try {
      const res = await fetch(`${API}/api/agent/audit?limit=50`, { headers: getAuthHeaders() });
      if (res.ok) {
        const data = await res.json();
        setAuditRecords(data.records || []);
      }
    } catch (err) {
      console.warn('Failed to fetch audit log:', err);
    }
  }, []);

  // Fetch evidence for a specific task ID
  const fetchTaskEvidence = useCallback(async (taskId) => {
    if (!taskId) return;
    setIsLoadingEvidence(true);
    try {
      const res = await fetch(`${API}/api/agent/unified/evidence/${taskId}`, {
        headers: getAuthHeaders(),
      });
      if (res.ok) {
        const data = await res.json();
        if (data.task_id === taskId) {
          setTaskEvidence(data.evidence || []);
        }
      }
    } catch (err) {
      console.warn('Failed to fetch task evidence:', err);
    } finally {
      setIsLoadingEvidence(false);
    }
  }, []);

  useEffect(() => {
    fetchWorkspaces();
    fetchAuditLog();
  }, [fetchWorkspaces, fetchAuditLog]);

  useEffect(() => {
    if (activeWorkspace) {
      fetchDirectory(activeWorkspace);
    }
  }, [activeWorkspace, fetchDirectory]);

  // Clean up polling interval on unmount
  useEffect(() => {
    return () => {
      if (pollingTimerRef.current) {
        clearInterval(pollingTimerRef.current);
      }
    };
  }, []);

  // Poll task progress while executing or verifying
  useEffect(() => {
    const isTransitional = currentPlan && (currentPlan.status === 'EXECUTING' || currentPlan.status === 'VERIFYING');
    if (isTransitional) {
      if (pollingTimerRef.current) clearInterval(pollingTimerRef.current);
      pollingTimerRef.current = setInterval(async () => {
        try {
          const res = await fetch(`${API}/api/agent/tasks/${currentPlan.task_id}`, {
            headers: getAuthHeaders(),
          });
          if (res.ok) {
            const updated = await res.json();
            setCurrentPlan(updated);
            if (updated.status !== 'EXECUTING' && updated.status !== 'VERIFYING') {
              clearInterval(pollingTimerRef.current);
              pollingTimerRef.current = null;
              setIsExecuting(false);
              fetchTaskEvidence(updated.task_id);
              fetchDirectory(activeWorkspace);
              fetchAuditLog();
            }
          }
        } catch (e) {
          console.warn('Task polling error:', e);
        }
      }, 1000);
    } else {
      if (pollingTimerRef.current) {
        clearInterval(pollingTimerRef.current);
        pollingTimerRef.current = null;
      }
    }
    return () => {
      if (pollingTimerRef.current) {
        clearInterval(pollingTimerRef.current);
        pollingTimerRef.current = null;
      }
    };
  }, [currentPlan?.task_id, currentPlan?.status, activeWorkspace, fetchDirectory, fetchAuditLog, fetchTaskEvidence]);

  // Open native directory dialog
  const handleOpenFolderDialog = async () => {
    let chosenPath = null;
    if (window.electron && typeof window.electron.openDirectoryDialog === 'function') {
      chosenPath = await window.electron.openDirectoryDialog({
        title: 'Select Workspace Directory for DataPilot Agent',
      });
    } else {
      chosenPath = window.prompt('Enter absolute local directory path:');
    }

    if (!chosenPath) return;

    try {
      const res = await fetch(`${API}/api/agent/workspaces/authorize`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ path: chosenPath }),
      });
      const data = await res.json();
      if (res.ok && data.success) {
        setActiveWorkspace(data.authorized_path);
        setWorkspaces(data.workspaces || []);
        fetchDirectory(data.authorized_path);
        setPlanError(null);
      } else {
        setPlanError({
          code: data.code || 'AUTHORIZATION_FAILED',
          message: data.message || 'Could not authorize directory.',
          required_action: data.required_action || 'Ensure the directory path is valid and not a root drive.',
        });
      }
    } catch (err) {
      setPlanError({
        code: 'NETWORK_ERROR',
        message: `Authorization error: ${err.message}`,
        required_action: 'Check backend server connectivity.',
      });
    }
  };

  const handleRevokeWorkspace = async (target) => {
    try {
      const res = await fetch(`${API}/api/agent/workspaces/revoke`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ path: target }),
      });
      const data = await res.json();
      if (res.ok) {
        setWorkspaces(data.workspaces || []);
        setActiveWorkspace(data.active_workspace || '');
        if (data.active_workspace) fetchDirectory(data.active_workspace);
        else setFileTree([]);
      }
    } catch (err) {
      console.error('Revocation failed:', err);
    }
  };

  const handlePolicyChange = async (newPolicy) => {
    setPolicy(newPolicy);
    try {
      await fetch(`${API}/api/agent/policy`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ policy: newPolicy }),
      });
    } catch (err) {
      console.error('Failed to set policy:', err);
    }
  };

  // Inspect / Read File
  const handleSelectFile = async (entry) => {
    if (entry.is_dir) {
      fetchDirectory(entry.path);
      return;
    }
    setSelectedFile(entry);
    setIsLoadingFile(true);
    setFileDetails(null);
    try {
      const res = await fetch(`${API}/api/agent/tools/invoke`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({
          tool_name: 'read_file',
          arguments: { path: entry.path, max_bytes: 524288 },
        }),
      });
      const data = await res.json();
      if (res.ok) {
        setFileDetails({
          content: data.output,
          encoding: data.metadata?.encoding,
          sha256: data.metadata?.sha256,
          total_lines: data.metadata?.total_lines,
          is_binary: data.metadata?.is_binary,
        });
      } else {
        setFileDetails({ error: data.message || 'Could not read file.' });
      }
    } catch (err) {
      setFileDetails({ error: err.message });
    } finally {
      setIsLoadingFile(false);
    }
  };

  // Connect local file as Dataset In-Place
  const handleConnectDatasetInPlace = async (filePath) => {
    try {
      const res = await fetch(`${API}/api/datasets/connect`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({
          source_type: 'local',
          file_path: filePath,
        }),
      });
      const data = await res.json();
      if (res.ok) {
        alert(`Dataset '${data.name}' connected in-place as source-native!`);
        if (onDatasetConnected) onDatasetConnected();
      } else {
        alert(`Failed to connect dataset: ${data.detail || data.message}`);
      }
    } catch (err) {
      alert(`Connect error: ${err.message}`);
    }
  };

  // Search files & contents
  const handleSearch = async (e) => {
    e?.preventDefault();
    if (!searchQuery.trim() || !activeWorkspace) return;
    setIsSearching(true);
    try {
      const res = await fetch(`${API}/api/agent/tools/invoke`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({
          tool_name: 'search_files',
          arguments: { workspace_path: activeWorkspace, pattern: searchQuery },
        }),
      });
      const data = await res.json();
      if (res.ok) {
        setSearchResults(data.output || []);
      }
    } catch (err) {
      console.error('Search failed:', err);
    } finally {
      setIsSearching(false);
    }
  };

  // Execute a plan by task ID
  const executePlanById = async (taskId) => {
    if (!taskId) return;
    setIsExecuting(true);
    try {
      const res = await fetch(`${API}/api/agent/execute`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ task_id: taskId, adaptive: isAdaptiveMode }),
      });
      const data = await res.json();
      if (res.ok) {
        setCurrentPlan(data);
        fetchTaskEvidence(data.task_id);
        fetchDirectory(activeWorkspace);
        fetchAuditLog();
      } else {
        setPlanError({
          code: data.code || 'EXECUTION_FAILED',
          message: data.message || 'Execution halted.',
          required_action: data.required_action || 'Review step errors or permissions.',
        });
      }
    } catch (err) {
      setPlanError({
        code: 'EXECUTION_COMMUNICATION_ERROR',
        message: `Execution communication error: ${err.message}`,
        required_action: 'Ensure backend server is running and accessible.',
      });
    } finally {
      setIsExecuting(false);
    }
  };

  // Submit and run task
  const handleRunTask = async (customPrompt) => {
    const promptToUse = customPrompt || taskPrompt;
    if (!promptToUse.trim()) return;

    if (!activeWorkspace) {
      setPlanError({
        code: 'NO_AUTHORIZED_WORKSPACE',
        message: 'No workspace folder is currently authorized.',
        required_action: 'Click "Open Workspace Folder" to authorize a local directory first.',
      });
      return;
    }

    setIsPlanning(true);
    setIsExecuting(false);
    setPlanError(null);
    setCurrentPlan(null);
    setTaskEvidence([]);
    setSelectedDiff(null);

    try {
      const contextFiles = [];
      if (activeDataset?.file_path) {
        contextFiles.push(activeDataset.file_path);
      } else if (selectedFile?.path) {
        contextFiles.push(selectedFile.path);
      }

      const res = await fetch(`${API}/api/agent/plan`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({
          prompt: promptToUse,
          workspace_path: activeWorkspace,
          context_files: contextFiles,
          adaptive: isAdaptiveMode,
        }),
      });
      const data = await res.json();
      if (res.ok) {
        setCurrentPlan(data);
        setIsPlanning(false);

        // If the task requires clarification, halt and prompt user
        if (data.status === 'NEEDS_CLARIFICATION') {
          return;
        }

        // Auto-initiate execution of synthesized plan
        if ((data.status === 'PLANNED' || data.status === 'AWAITING_APPROVAL') && data.task_id) {
          await executePlanById(data.task_id);
        }
      } else {
        setPlanError({
          code: data.code || 'PLANNING_FAILED',
          message: data.message || 'Failed to synthesize task plan.',
          required_action: data.required_action || 'Verify Ollama status and prompt details.',
        });
        setIsPlanning(false);
      }
    } catch (err) {
      setPlanError({
        code: 'PLANNER_COMMUNICATION_ERROR',
        message: `Planner communication error: ${err.message}`,
        required_action: 'Check that local Ollama background service is running.',
      });
      setIsPlanning(false);
    }
  };

  // Clarification reply
  const handleClarifyAndRun = async () => {
    if (!clarificationInput.trim()) return;
    const refined = `${taskPrompt} (Clarification: ${clarificationInput.trim()})`;
    setTaskPrompt(refined);
    setClarificationInput('');
    await handleRunTask(refined);
  };

  // Approve a step
  const handleApproveStep = async (stepId) => {
    if (!currentPlan) return;
    setIsExecuting(true);
    try {
      const res = await fetch(`${API}/api/agent/tasks/${currentPlan.task_id}/approve`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ step_id: stepId }),
      });
      const data = await res.json();
      if (res.ok) {
        setCurrentPlan(data);
        fetchTaskEvidence(data.task_id);
        fetchDirectory(activeWorkspace);
        fetchAuditLog();
      } else {
        setPlanError({
          code: data.code || 'APPROVAL_FAILED',
          message: data.message || 'Step approval failed.',
          required_action: data.required_action || 'Check workspace permissions.',
        });
      }
    } catch (err) {
      setPlanError({
        code: 'APPROVAL_ERROR',
        message: `Approval communication error: ${err.message}`,
        required_action: 'Check backend connectivity.',
      });
    } finally {
      setIsExecuting(false);
    }
  };

  // Reject a step
  const handleRejectStep = async (stepId) => {
    if (!currentPlan) return;
    try {
      const res = await fetch(`${API}/api/agent/tasks/${currentPlan.task_id}/reject`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ step_id: stepId, reason: 'Rejected by user via UI' }),
      });
      const data = await res.json();
      if (res.ok) {
        setCurrentPlan(data);
        fetchAuditLog();
      }
    } catch (err) {
      console.error('Rejection failed:', err);
    }
  };

  // Cancel task
  const handleCancelTask = async () => {
    if (!currentPlan) return;
    try {
      const res = await fetch(`${API}/api/agent/tasks/${currentPlan.task_id}/cancel`, {
        method: 'POST',
        headers: getAuthHeaders(),
      });
      const data = await res.json();
      if (res.ok) {
        setCurrentPlan(data);
        fetchAuditLog();
      }
    } catch (err) {
      console.error('Cancel error:', err);
    }
  };

  // Rollback task
  const handleRollbackTask = async () => {
    if (!currentPlan) return;
    if (!window.confirm('Roll back all file changes made by this task?')) return;
    try {
      const res = await fetch(`${API}/api/agent/tasks/${currentPlan.task_id}/rollback`, {
        method: 'POST',
        headers: getAuthHeaders(),
      });
      const data = await res.json();
      if (res.ok && data.success) {
        alert('File changes rolled back successfully.');
        fetchDirectory(activeWorkspace);
        fetchAuditLog();
      } else {
        alert('Rollback failed or no backups available.');
      }
    } catch (err) {
      alert(`Rollback error: ${err.message}`);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%', background: '#050811', color: '#f1f5f9', overflow: 'hidden' }}>
      
      {/* 1. TOP WORKSPACE & GOVERNANCE BAR */}
      <div style={{
        background: '#0a0f1d', borderBottom: '1px solid #1e293b', padding: '12px 20px',
        display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 16, flexShrink: 0
      }}>
        {/* Workspace Root Badge & Selector */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, minWidth: 0 }}>
          <div style={{ background: '#0284c7', padding: '8px 10px', borderRadius: 8, display: 'flex', alignItems: 'center' }}>
            <FolderOpen size={18} color="#fff" />
          </div>
          <div style={{ minWidth: 0 }}>
            <div style={{ fontSize: 11, color: '#94a3b8', fontWeight: 600 }}>AUTHORIZED WORKSPACE ROOT</div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              {activeWorkspace ? (
                <span style={{ fontSize: 13, fontWeight: 700, color: '#38bdf8', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis', maxWidth: 420 }} title={activeWorkspace}>
                  {activeWorkspace}
                </span>
              ) : (
                <span style={{ fontSize: 13, color: '#ef4444', fontWeight: 600 }}>No workspace selected</span>
              )}
              {activeWorkspace && (
                <button
                  onClick={() => handleRevokeWorkspace(activeWorkspace)}
                  className="btn btn--ghost btn--sm"
                  style={{ color: '#ef4444', padding: '2px 6px', fontSize: 11 }}
                  title="Revoke workspace access"
                >
                  <Trash2 size={12} /> Revoke
                </button>
              )}
            </div>
          </div>
        </div>

        {/* Center: Quick Action Buttons */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <button
            onClick={handleOpenFolderDialog}
            className="btn btn--primary"
            style={{ padding: '8px 14px', fontSize: 12, fontWeight: 700 }}
          >
            <FolderOpen size={14} /> Open Workspace Folder
          </button>
        </div>

        {/* Right: Policy Engine Selector & Adaptive Mode */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
          {activeDataset && (
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, background: '#064e3b', border: '1px solid #059669', borderRadius: 6, padding: '4px 10px', fontSize: 11 }}>
              <FileSpreadsheet size={14} color="#34d399" />
              <span style={{ color: '#a7f3d0', fontWeight: 600 }}>Active Dataset:</span>
              <span style={{ color: '#fff', fontWeight: 700, maxWidth: 160, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={activeDataset.file_path || activeDataset.name}>
                {activeDataset.name}
              </span>
            </div>
          )}

          <label style={{ display: 'flex', alignItems: 'center', gap: 6, cursor: 'pointer', fontSize: 11, color: '#94a3b8', fontWeight: 600, userSelect: 'none' }}>
            <input
              type="checkbox"
              checked={isAdaptiveMode}
              onChange={(e) => setIsAdaptiveMode(e.target.checked)}
              style={{ accentColor: '#38bdf8', cursor: 'pointer' }}
            />
            <span style={{ color: isAdaptiveMode ? '#38bdf8' : '#94a3b8' }}>Adaptive Loop</span>
          </label>

          <div style={{ display: 'flex', alignItems: 'center', gap: 10, background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: '4px 10px' }}>
            <Shield size={16} color={policy === 'review' ? '#38bdf8' : policy === 'auto_edit' ? '#f59e0b' : '#10b981'} />
            <span style={{ fontSize: 11, color: '#94a3b8', fontWeight: 600 }}>Policy:</span>
            <select
              value={policy}
              onChange={(e) => handlePolicyChange(e.target.value)}
              style={{
                background: 'transparent', color: '#f8fafc', border: 'none', fontSize: 12,
                fontWeight: 700, outline: 'none', cursor: 'pointer'
              }}
            >
              <option value="review" style={{ background: '#0f172a' }}>Review (Requires Approvals)</option>
              <option value="auto_edit" style={{ background: '#0f172a' }}>Auto-edit (Writes Authorized)</option>
              <option value="autonomous" style={{ background: '#0f172a' }}>Controlled Autonomous</option>
            </select>
          </div>
        </div>
      </div>

      {/* 2. MAIN TWO-PANEL WORKSPACE BODY */}
      <div style={{ display: 'flex', flex: 1, overflow: 'hidden' }}>

        {/* LEFT PANEL: Workspace Explorer & Search (Width 360px) */}
        <div style={{
          width: 360, borderRight: '1px solid #1e293b', background: '#080c18',
          display: 'flex', flexDirection: 'column', overflow: 'hidden'
        }}>
          {/* Search Header */}
          <div style={{ padding: '12px 14px', borderBottom: '1px solid #1e293b' }}>
            <form onSubmit={handleSearch} style={{ display: 'flex', gap: 6 }}>
              <div style={{ flex: 1, position: 'relative' }}>
                <Search size={14} style={{ position: 'absolute', left: 10, top: 10, color: '#64748b' }} />
                <input
                  type="text"
                  placeholder="Search files in workspace..."
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  style={{
                    width: '100%', background: '#0f172a', border: '1px solid #1e293b', borderRadius: 6,
                    padding: '6px 10px 6px 30px', fontSize: 12, color: '#f8fafc', outline: 'none'
                  }}
                />
              </div>
              <button type="submit" className="btn btn--ghost btn--sm" style={{ padding: '6px 10px' }} disabled={isSearching}>
                {isSearching ? <RefreshCw size={12} className="spin" /> : 'Find'}
              </button>
            </form>
          </div>

          {/* Directory Tree Toolbar */}
          <div style={{
            padding: '8px 14px', background: '#0a0f1d', borderBottom: '1px solid #1e293b',
            display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: 11, color: '#94a3b8'
          }}>
            <span>WORKSPACE FILES ({fileTree.length})</span>
            <button
              onClick={() => fetchDirectory(activeWorkspace)}
              className="btn btn--ghost btn--sm"
              style={{ color: '#94a3b8', padding: '2px 4px' }}
              title="Refresh Directory"
            >
              <RefreshCw size={12} className={isLoadingTree ? 'spin' : ''} />
            </button>
          </div>

          {/* File Tree List */}
          <div style={{ flex: 1, overflowY: 'auto', padding: '8px 10px' }}>
            {isLoadingTree ? (
              <div style={{ padding: 20, textAlign: 'center', color: '#64748b', fontSize: 12 }}>
                <RefreshCw size={18} className="spin" style={{ margin: '0 auto 8px' }} />
                Scanning workspace files...
              </div>
            ) : fileTree.length === 0 ? (
              <div style={{ padding: 24, textAlign: 'center', color: '#64748b', fontSize: 12 }}>
                {activeWorkspace ? 'Workspace directory is empty.' : 'Authorize a workspace folder to view files.'}
              </div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                {fileTree.map((item) => {
                  const isSelected = selectedFile?.path === item.path;
                  const isCsvOrExcel = /\.(csv|tsv|parquet|xlsx|xls)$/i.test(item.name);
                  return (
                    <div
                      key={item.path}
                      onClick={() => handleSelectFile(item)}
                      style={{
                        display: 'flex', alignItems: 'center', justifyContent: 'space-between',
                        padding: '6px 10px', borderRadius: 6, fontSize: 12, cursor: 'pointer',
                        background: isSelected ? '#1e293b' : 'transparent',
                        color: isSelected ? '#38bdf8' : '#cbd5e1',
                      }}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8, overflow: 'hidden' }}>
                        {item.is_dir ? <Folder size={14} color="#f59e0b" /> : isCsvOrExcel ? <FileSpreadsheet size={14} color="#10b981" /> : <FileText size={14} color="#94a3b8" />}
                        <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{item.name}</span>
                      </div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                        {isCsvOrExcel && (
                          <button
                            onClick={(e) => { e.stopPropagation(); handleConnectDatasetInPlace(item.path); }}
                            className="btn btn--ghost btn--sm"
                            style={{ padding: '2px 6px', fontSize: 10, color: '#10b981', border: '1px solid #059669' }}
                            title="Connect directly without copying to uploads"
                          >
                            +Dataset
                          </button>
                        )}
                        {!item.is_dir && item.size !== null && (
                          <span style={{ fontSize: 10, color: '#64748b' }}>
                            {item.size > 1024 ? `${Math.round(item.size / 1024)} KB` : `${item.size} B`}
                          </span>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            {/* Disclosed Exclusions Notice */}
            {disclosedExclusions.length > 0 && (
              <div style={{
                marginTop: 14, padding: '8px 10px', background: '#0a0f1d', border: '1px solid #1e293b',
                borderRadius: 6, fontSize: 11, color: '#64748b'
              }}>
                <div style={{ fontWeight: 600, color: '#94a3b8', marginBottom: 2 }}>Excluded by default:</div>
                <div>{disclosedExclusions.join(', ')}</div>
              </div>
            )}
          </div>

          {/* Quick File Inspection Previewer (Bottom of Left Panel) */}
          {selectedFile && (
            <div style={{
              height: 220, borderTop: '1px solid #1e293b', background: '#0a0f1d',
              display: 'flex', flexDirection: 'column', overflow: 'hidden'
            }}>
              <div style={{
                padding: '6px 12px', background: '#0f172a', borderBottom: '1px solid #1e293b',
                display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: 11
              }}>
                <span style={{ fontWeight: 700, color: '#f8fafc', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  {selectedFile.name}
                </span>
                <span style={{ color: '#64748b' }}>
                  {fileDetails?.encoding || 'utf-8'}
                </span>
              </div>
              <div style={{ flex: 1, overflow: 'auto', padding: 10, fontFamily: 'monospace', fontSize: 11, background: '#050811' }}>
                {isLoadingFile ? (
                  <div style={{ color: '#64748b' }}>Reading file...</div>
                ) : fileDetails?.error ? (
                  <div style={{ color: '#ef4444' }}>{fileDetails.error}</div>
                ) : (
                  <pre style={{ margin: 0, whiteSpace: 'pre-wrap', wordBreak: 'break-all' }}>
                    {fileDetails?.content || 'No content.'}
                  </pre>
                )}
              </div>
            </div>
          )}
        </div>

        {/* RIGHT PANEL: Task Console, Execution HUD, Evidence & Diffs */}
        <div style={{ flex: 1, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>

          {/* Prompt Input Header */}
          <div style={{ padding: '16px 24px', background: '#090d16', borderBottom: '1px solid #1e293b' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
              <Sparkles size={16} color="#38bdf8" />
              <h3 style={{ margin: 0, fontSize: 14, fontWeight: 700, color: '#f8fafc' }}>
                Workspace Agent Task Console
              </h3>
            </div>
            
            <form onSubmit={(e) => { e.preventDefault(); handleRunTask(); }} style={{ display: 'flex', gap: 10 }}>
              <input
                type="text"
                placeholder='e.g., "Inspect this project and explain entry point", "Trace calculate_total callers", "Run pytest and verify"'
                value={taskPrompt}
                onChange={(e) => setTaskPrompt(e.target.value)}
                style={{
                  flex: 1, background: '#0f172a', border: '1px solid #334155', borderRadius: 8,
                  padding: '10px 16px', color: '#f8fafc', fontSize: 13, outline: 'none'
                }}
              />
              <button
                type="submit"
                className="btn btn--primary"
                disabled={isPlanning || isExecuting || !activeWorkspace || !taskPrompt.trim()}
                style={{ padding: '10px 20px', fontWeight: 700, display: 'flex', alignItems: 'center', gap: 8 }}
              >
                {isPlanning || isExecuting ? <RefreshCw size={15} className="spin" /> : <Play size={15} />}
                {isPlanning ? 'Planning...' : isExecuting ? 'Running...' : 'Run Task'}
              </button>
            </form>

            {/* Quick Suggestion Chips */}
            <div style={{ display: 'flex', gap: 8, marginTop: 10, flexWrap: 'wrap' }}>
              {[
                'Inspect project structure and dependencies',
                'Trace calculate_total callers and definitions',
                'Run pytest and report real exit code',
                'Inspect this CSV and calculate average sales by region',
                'Profile dataset quality and missing values',
              ].map((s) => (
                <button
                  key={s}
                  onClick={() => { setTaskPrompt(s); handleRunTask(s); }}
                  className="btn btn--ghost btn--sm"
                  style={{ fontSize: 11, background: '#0f172a', border: '1px solid #1e293b', color: '#94a3b8' }}
                >
                  {s}
                </button>
              ))}
            </div>

            {/* Structured Error Banner */}
            {planError && (
              <div style={{
                marginTop: 12, padding: '12px 16px', background: 'rgba(239, 68, 68, 0.12)',
                border: '1px solid #ef4444', borderRadius: 8, fontSize: 12, color: '#fca5a5',
                display: 'flex', flexDirection: 'column', gap: 6
              }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 700, color: '#f87171' }}>
                    <AlertTriangle size={16} color="#ef4444" />
                    <span>[{typeof planError === 'object' ? planError.code : 'ERROR'}] {typeof planError === 'object' ? planError.message : planError}</span>
                  </div>
                  <button onClick={() => setPlanError(null)} className="btn btn--ghost btn--sm" style={{ padding: '0 4px', color: '#94a3b8' }}>
                    <X size={14} />
                  </button>
                </div>
                {typeof planError === 'object' && planError.required_action && (
                  <div style={{ fontSize: 11, color: '#e2e8f0', marginLeft: 24 }}>
                    <strong>Action:</strong> {planError.required_action}
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Subtabs for Right Panel */}
          <div style={{
            display: 'flex', borderBottom: '1px solid #1e293b', background: '#0a0f1d', padding: '0 24px'
          }}>
            {[
              { id: 'tasks', label: 'Task Execution & Diffs', icon: Layers },
              { id: 'terminal', label: 'Command Runner HUD', icon: Terminal },
              { id: 'evidence', label: `Evidence Ledger (${taskEvidence.length})`, icon: ShieldCheck },
              { id: 'audit', label: 'Operation Audit Log', icon: Shield },
            ].map((tab) => {
              const Icon = tab.icon;
              const isActive = activeSubTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveSubTab(tab.id)}
                  style={{
                    display: 'flex', alignItems: 'center', gap: 8, padding: '10px 16px',
                    border: 'none', background: 'transparent',
                    borderBottom: isActive ? '2px solid #38bdf8' : '2px solid transparent',
                    color: isActive ? '#38bdf8' : '#94a3b8', fontWeight: isActive ? 700 : 500,
                    cursor: 'pointer', fontSize: 12
                  }}
                >
                  <Icon size={14} />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </div>

          {/* Subtab 1: Tasks & Diffs */}
          {activeSubTab === 'tasks' && (
            <div style={{ flex: 1, overflowY: 'auto', padding: 24, display: 'flex', flexDirection: 'column', gap: 18 }}>
              {currentPlan ? (
                <>
                  {/* Task Objective Header */}
                  <div style={{
                    background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: 16,
                    display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 12
                  }}>
                    <div>
                      <div style={{ fontSize: 11, color: '#94a3b8', fontWeight: 600 }}>TASK OBJECTIVE • ID: {currentPlan.task_id}</div>
                      <div style={{ fontSize: 15, fontWeight: 700, color: '#f8fafc', marginTop: 2 }}>
                        {currentPlan.objective || taskPrompt}
                      </div>
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                      <span style={{
                        padding: '4px 10px', borderRadius: 12, fontSize: 11, fontWeight: 700,
                        background: currentPlan.status === 'COMPLETED' ? '#065f46' : currentPlan.status === 'FAILED' ? '#991b1b' : currentPlan.status === 'AWAITING_APPROVAL' ? '#78350f' : currentPlan.status === 'NEEDS_CLARIFICATION' ? '#4338ca' : '#0369a1',
                        color: currentPlan.status === 'AWAITING_APPROVAL' ? '#fde68a' : '#fff',
                        display: 'flex', alignItems: 'center', gap: 6
                      }}>
                        {currentPlan.status === 'COMPLETED' ? <CheckCircle2 size={12} /> : currentPlan.status === 'FAILED' ? <XCircle size={12} /> : currentPlan.status === 'AWAITING_APPROVAL' ? <AlertTriangle size={12} /> : <Clock size={12} />}
                        {currentPlan.status}
                      </span>
                      {currentPlan.status === 'PLANNED' && (
                        <button
                          onClick={() => executePlanById(currentPlan.task_id)}
                          className="btn btn--primary btn--sm"
                          disabled={isExecuting}
                          style={{ padding: '6px 14px', fontWeight: 700 }}
                        >
                          <Play size={12} /> {isExecuting ? 'Running...' : 'Execute Plan'}
                        </button>
                      )}
                      {currentPlan.status !== 'COMPLETED' && currentPlan.status !== 'FAILED' && (
                        <button
                          onClick={handleCancelTask}
                          className="btn btn--danger btn--sm"
                          style={{ padding: '6px 10px' }}
                          title="Cancel task execution"
                        >
                          <Ban size={12} /> Cancel
                        </button>
                      )}
                      <button
                        onClick={handleRollbackTask}
                        className="btn btn--ghost btn--sm"
                        style={{ color: '#f59e0b', border: '1px solid #f59e0b', padding: '6px 10px' }}
                        title="Roll back modified files"
                      >
                        <RotateCcw size={12} /> Rollback
                      </button>
                    </div>
                  </div>

                  {/* Clarification Needed Card */}
                  {currentPlan.status === 'NEEDS_CLARIFICATION' && (
                    <div style={{
                      background: '#1e1b4b', border: '1px solid #4338ca', borderRadius: 8, padding: 16,
                      display: 'flex', flexDirection: 'column', gap: 10
                    }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: '#a5b4fc', fontWeight: 700 }}>
                        <HelpCircle size={18} color="#818cf8" />
                        <span>CLARIFICATION NEEDED FOR UNDERSPECIFIED TASK</span>
                      </div>
                      <div style={{ fontSize: 13, color: '#e0e7ff', lineHeight: 1.5 }}>
                        {currentPlan.clarification_needed || 'Please provide more details on the files or actions to take.'}
                      </div>
                      <div style={{ display: 'flex', gap: 8, marginTop: 4 }}>
                        <input
                          type="text"
                          placeholder="Provide specific file path, function name, or action..."
                          value={clarificationInput}
                          onChange={(e) => setClarificationInput(e.target.value)}
                          onKeyDown={(e) => { if (e.key === 'Enter') handleClarifyAndRun(); }}
                          style={{
                            flex: 1, background: '#0f172a', border: '1px solid #6366f1', borderRadius: 6,
                            padding: '8px 12px', fontSize: 12, color: '#f8fafc', outline: 'none'
                          }}
                        />
                        <button
                          onClick={handleClarifyAndRun}
                          className="btn btn--primary btn--sm"
                          disabled={!clarificationInput.trim()}
                          style={{ background: '#6366f1', border: 'none', padding: '8px 16px', fontWeight: 700 }}
                        >
                          Refine & Run
                        </button>
                      </div>
                    </div>
                  )}

                  {/* Verification Criteria Checklist */}
                  {currentPlan.verification_criteria?.length > 0 && (
                    <div style={{
                      background: '#0a0f1d', border: '1px solid #1e293b', borderRadius: 8, padding: 14,
                      display: 'flex', flexDirection: 'column', gap: 8
                    }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 11, fontWeight: 700, color: '#94a3b8' }}>
                        <CheckSquare size={14} color="#38bdf8" />
                        <span>VERIFICATION CRITERIA ({currentPlan.verification_criteria.length})</span>
                      </div>
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                        {currentPlan.verification_criteria.map((c, i) => {
                          const passedList = currentPlan.summary?.checks_passed || [];
                          const isPassed = passedList.some((p) => p.description === c.description || p.path === c.path);
                          const isFailed = currentPlan.status === 'FAILED' && !isPassed;
                          return (
                            <div
                              key={i}
                              style={{
                                display: 'flex', alignItems: 'center', justifyContent: 'space-between',
                                padding: '6px 10px', background: '#0f172a', borderRadius: 6, fontSize: 11
                              }}
                            >
                              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                                <span style={{
                                  padding: '2px 6px', borderRadius: 4, background: '#1e293b',
                                  color: '#38bdf8', fontFamily: 'monospace', fontSize: 10
                                }}>
                                  {c.type}
                                </span>
                                <span style={{ color: '#cbd5e1' }}>{c.description}</span>
                                {c.path && <span style={{ color: '#64748b' }}>({c.path})</span>}
                              </div>
                              <div>
                                {isPassed ? (
                                  <span style={{ color: '#34d399', fontWeight: 700, display: 'flex', alignItems: 'center', gap: 4 }}>
                                    <Check size={12} /> PASSED
                                  </span>
                                ) : isFailed ? (
                                  <span style={{ color: '#ef4444', fontWeight: 700, display: 'flex', alignItems: 'center', gap: 4 }}>
                                    <X size={12} /> FAILED
                                  </span>
                                ) : (
                                  <span style={{ color: '#64748b' }}>PENDING</span>
                                )}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {/* Planned Steps List */}
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                    <div style={{ fontSize: 12, fontWeight: 700, color: '#94a3b8' }}>PLANNED STEPS ({currentPlan.steps.length})</div>
                    {currentPlan.steps.map((step, idx) => {
                      const isPendingApproval = step.status === 'AWAITING_APPROVAL' || (currentPlan.status === 'AWAITING_APPROVAL' && step.requires_approval);
                      const isWriteOrCommand = ['create_file', 'apply_file_patch', 'execute_command', 'write_file'].includes(step.tool_name);
                      return (
                        <div
                          key={step.step_id}
                          style={{
                            background: isPendingApproval ? 'rgba(245, 158, 11, 0.08)' : '#0f172a',
                            border: isPendingApproval ? '1px solid #f59e0b' : step.status === 'FAILED' ? '1px solid #ef4444' : '1px solid #1e293b',
                            borderRadius: 8, padding: 14, display: 'flex', flexDirection: 'column', gap: 10
                          }}
                        >
                          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
                            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                              <span style={{ fontSize: 11, fontWeight: 700, color: '#64748b' }}>#{idx + 1}</span>
                              <span style={{
                                padding: '2px 8px', borderRadius: 4,
                                background: isWriteOrCommand ? '#1e1b4b' : '#1e293b',
                                color: isWriteOrCommand ? '#a78bfa' : '#38bdf8',
                                fontSize: 11, fontFamily: 'monospace', fontWeight: 700
                              }}>
                                {step.tool_name}
                              </span>
                              <span style={{ fontSize: 13, color: '#cbd5e1' }}>{step.explanation}</span>
                            </div>

                            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                              <span style={{
                                fontSize: 11, fontWeight: 700,
                                color: step.status === 'SUCCEEDED' ? '#34d399' : step.status === 'FAILED' ? '#ef4444' : isPendingApproval ? '#f59e0b' : '#94a3b8'
                              }}>
                                {step.status}
                              </span>
                            </div>
                          </div>

                          {/* Approval Banner if Step Requires Approval */}
                          {isPendingApproval && (
                            <div style={{
                              background: '#1c1917', border: '1px solid #78350f', borderRadius: 6,
                              padding: '12px 14px', display: 'flex', flexDirection: 'column', gap: 10
                            }}>
                              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                                <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12, color: '#fde68a' }}>
                                  <AlertTriangle size={15} color="#f59e0b" />
                                  <span>Protected operation requires user approval under policy: <strong>{policy}</strong></span>
                                </div>
                                <div style={{ display: 'flex', gap: 8 }}>
                                  <button
                                    onClick={() => handleApproveStep(step.step_id)}
                                    className="btn btn--primary btn--sm"
                                    style={{ background: '#10b981', border: 'none', padding: '4px 14px', fontSize: 11, fontWeight: 700 }}
                                  >
                                    <Check size={12} /> Approve Step
                                  </button>
                                  <button
                                    onClick={() => handleRejectStep(step.step_id)}
                                    className="btn btn--danger btn--sm"
                                    style={{ padding: '4px 10px', fontSize: 11 }}
                                  >
                                    <X size={12} /> Reject
                                  </button>
                                </div>
                              </div>

                              {/* Preview of pending write or command */}
                              {step.arguments?.command && (
                                <div style={{ background: '#0c0a09', padding: 8, borderRadius: 4, fontFamily: 'monospace', fontSize: 11, color: '#fde047' }}>
                                  <strong>Command:</strong> {step.arguments.command}
                                </div>
                              )}
                              {step.arguments?.path && (
                                <div style={{ fontSize: 11, color: '#fed7aa' }}>
                                  <strong>Target Path:</strong> {step.arguments.path}
                                </div>
                              )}
                              {step.proposed_diff && (
                                <div style={{ background: '#050811', border: '1px solid #1e293b', borderRadius: 6, padding: 10, fontFamily: 'monospace', fontSize: 11 }}>
                                  <div style={{ color: '#94a3b8', marginBottom: 4, fontWeight: 600 }}>Proposed File Diff:</div>
                                  <pre style={{ margin: 0, color: '#38bdf8', whiteSpace: 'pre-wrap' }}>{step.proposed_diff}</pre>
                                </div>
                              )}
                            </div>
                          )}

                          {/* Failure Details */}
                          {step.status === 'FAILED' && step.error && (
                            <div style={{ background: 'rgba(239, 68, 68, 0.1)', border: '1px solid #ef4444', borderRadius: 6, padding: 10, fontSize: 11, color: '#fca5a5' }}>
                              <strong>Error:</strong> {step.error}
                            </div>
                          )}

                          {/* Step Command Result (Stdout, Stderr, Exit Code) */}
                          {step.tool_name === 'execute_command' && step.result && typeof step.result === 'object' && (
                            <div style={{ background: '#050811', border: '1px solid #1e293b', borderRadius: 6, padding: 10, fontFamily: 'monospace', fontSize: 11 }}>
                              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
                                <span style={{ color: '#f59e0b' }}>$ {step.result.command}</span>
                                <span style={{
                                  padding: '1px 6px', borderRadius: 4, fontSize: 10, fontWeight: 700,
                                  background: step.result.exit_code === 0 ? '#065f46' : '#991b1b', color: '#fff'
                                }}>
                                  Exit: {step.result.exit_code} ({step.result.duration_ms}ms)
                                </span>
                              </div>
                              {step.result.stdout && (
                                <pre style={{ margin: 0, color: '#34d399', whiteSpace: 'pre-wrap', maxHeight: 200, overflowY: 'auto' }}>
                                  {step.result.stdout}
                                </pre>
                              )}
                              {step.result.stderr && (
                                <pre style={{ margin: '6px 0 0', color: '#ef4444', whiteSpace: 'pre-wrap', maxHeight: 200, overflowY: 'auto' }}>
                                  {step.result.stderr}
                                </pre>
                              )}
                            </div>
                          )}

                          {/* Step Proposed Diff or Unified Diff Result */}
                          {((step.proposed_diff) || (step.result && typeof step.result === 'string' && step.result.includes('@@'))) && (
                            <div style={{ background: '#050811', border: '1px solid #1e293b', borderRadius: 6, padding: 10, fontFamily: 'monospace', fontSize: 11 }}>
                              <div style={{ color: '#94a3b8', marginBottom: 4, fontWeight: 600 }}>File Diff:</div>
                              <pre style={{ margin: 0, color: '#34d399', whiteSpace: 'pre-wrap' }}>
                                {step.proposed_diff || step.result}
                              </pre>
                            </div>
                          )}

                          {/* Project Structure Inspection Result */}
                          {step.tool_name === 'inspect_project_structure' && step.result && typeof step.result === 'object' && (
                            <div style={{ background: '#050811', border: '1px solid #1e293b', borderRadius: 6, padding: 10, fontSize: 11 }}>
                              <div style={{ display: 'flex', gap: 14, flexWrap: 'wrap' }}>
                                <div><span style={{ color: '#94a3b8' }}>Types:</span> <strong style={{ color: '#38bdf8' }}>{(step.result.project_types || []).join(', ') || 'unknown'}</strong></div>
                                <div><span style={{ color: '#94a3b8' }}>Entry Points:</span> <strong style={{ color: '#10b981' }}>{(step.result.entry_points || []).join(', ') || 'none detected'}</strong></div>
                                <div><span style={{ color: '#94a3b8' }}>Test Frameworks:</span> <strong style={{ color: '#a78bfa' }}>{(step.result.test_frameworks || []).join(', ') || 'none'}</strong></div>
                              </div>
                            </div>
                          )}

                          {/* Code Relationship Tracing Result */}
                          {step.tool_name === 'trace_code_relationships' && step.result && typeof step.result === 'object' && (
                            <div style={{ background: '#050811', border: '1px solid #1e293b', borderRadius: 6, padding: 10, fontSize: 11 }}>
                              <div style={{ display: 'flex', gap: 14, flexWrap: 'wrap', marginBottom: 6 }}>
                                <div><span style={{ color: '#94a3b8' }}>Symbol:</span> <strong style={{ color: '#38bdf8' }}>{step.result.symbol}</strong></div>
                                <div><span style={{ color: '#94a3b8' }}>Definitions:</span> <strong style={{ color: '#10b981' }}>{step.result.definitions_count}</strong></div>
                                <div><span style={{ color: '#94a3b8' }}>Callers:</span> <strong style={{ color: '#a78bfa' }}>{step.result.callers_count}</strong></div>
                                <div><span style={{ color: '#94a3b8' }}>Imports:</span> <strong style={{ color: '#f59e0b' }}>{step.result.imports_count}</strong></div>
                              </div>
                              {step.result.callers?.length > 0 && (
                                <div style={{ color: '#cbd5e1', fontSize: 10, marginTop: 4 }}>
                                  Callers in: {step.result.callers.map(c => `${c.file}:${c.line}`).join(', ')}
                                </div>
                              )}
                            </div>
                          )}

                          {/* Source-Native Dataset Analysis & Analytical Result */}
                          {step.tool_name === 'analyze_dataset' && step.result && typeof step.result === 'object' && (
                            <div style={{ background: '#050811', border: '1px solid #1e293b', borderRadius: 6, padding: 12, fontSize: 11, display: 'flex', flexDirection: 'column', gap: 10 }}>
                              <div style={{ display: 'flex', gap: 14, flexWrap: 'wrap' }}>
                                <div><span style={{ color: '#94a3b8' }}>Dataset: </span><strong style={{ color: '#38bdf8' }}>{step.result.file_path ? step.result.file_path.split(/[/\\]/).pop() : step.result.dataset_id}</strong></div>
                                <div><span style={{ color: '#94a3b8' }}>Rows: </span><strong style={{ color: '#10b981' }}>{step.result.row_count}</strong></div>
                                <div><span style={{ color: '#94a3b8' }}>Columns: </span><strong style={{ color: '#10b981' }}>{step.result.column_count}</strong></div>
                                <div><span style={{ color: '#94a3b8' }}>Missing Cells: </span><strong style={{ color: step.result.missing_cells > 0 ? '#f59e0b' : '#34d399' }}>{step.result.missing_cells} ({typeof step.result.missing_percentage === 'number' ? step.result.missing_percentage.toFixed(1) : step.result.missing_percentage}%)</strong></div>
                                {step.result.schema_status && (
                                  <div>
                                    <span style={{ color: '#94a3b8' }}>Schema: </span>
                                    <strong style={{ color: '#a78bfa' }}>
                                      {typeof step.result.schema_status === 'object' ? step.result.schema_status.status || 'Valid' : String(step.result.schema_status)}
                                    </strong>
                                  </div>
                                )}
                              </div>

                              {/* Analytical query result from QueryOrchestrator */}
                              {step.result.analytical_result && (
                                <div style={{ background: '#0a0f1d', border: '1px solid #1e293b', borderRadius: 6, padding: 10 }}>
                                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
                                    <span style={{ fontWeight: 700, color: '#38bdf8' }}>Analytical Query Result</span>
                                    <span style={{
                                      padding: '2px 6px', borderRadius: 4, fontSize: 10, fontWeight: 700,
                                      background: step.result.analytical_result.status === 'SUCCEEDED' ? '#065f46' : '#78350f',
                                      color: '#fff'
                                    }}>
                                      {step.result.analytical_result.status}
                                    </span>
                                  </div>
                                  {step.result.analytical_result.response && (
                                    <div style={{ color: '#f1f5f9', fontSize: 12, lineHeight: 1.4, marginBottom: 8 }}>
                                      {typeof step.result.analytical_result.response === 'object'
                                        ? JSON.stringify(step.result.analytical_result.response)
                                        : String(step.result.analytical_result.response)}
                                    </div>
                                  )}

                                  {/* Dynamic Analytical Chart Visualization */}
                                  {step.result.analytical_result.visualization && (
                                    <div style={{ marginTop: 8, marginBottom: 8 }}>
                                      {step.result.analytical_result.visualization.is_valid && step.result.analytical_result.visualization.plotly_spec ? (
                                        <InteractiveChart
                                          spec={step.result.analytical_result.visualization.plotly_spec}
                                          fallbackImage={step.result.analytical_result.plot_image}
                                          title={step.result.analytical_result.visualization.title}
                                          height={260}
                                        />
                                      ) : (
                                        <div style={{
                                          padding: '8px 12px',
                                          background: 'rgba(239, 68, 68, 0.08)',
                                          border: '1px solid rgba(239, 68, 68, 0.25)',
                                          borderRadius: 6,
                                          color: '#f87171',
                                          fontSize: 11
                                        }}>
                                          <div style={{ fontWeight: 600, marginBottom: 2 }}>Visualization Unavailable</div>
                                          <div>
                                            {(step.result.analytical_result.visualization.validation_errors || []).join(', ') ||
                                              'Dataset or query is not suitable for chart rendering.'}
                                          </div>
                                        </div>
                                      )}
                                    </div>
                                  )}
                                  {!step.result.analytical_result.visualization && step.result.analytical_result.plotly_spec && (
                                    <div style={{ marginTop: 8, marginBottom: 8 }}>
                                      <InteractiveChart
                                        spec={step.result.analytical_result.plotly_spec}
                                        fallbackImage={step.result.analytical_result.plot_image}
                                        height={260}
                                      />
                                    </div>
                                  )}
                                  {/* Render tabular records */}
                                  {Array.isArray(step.result.analytical_result.data?.records) && step.result.analytical_result.data.records.length > 0 && (
                                    <div style={{ overflowX: 'auto', marginTop: 6 }}>
                                      <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 11 }}>
                                        <thead>
                                          <tr style={{ background: '#0f172a', borderBottom: '1px solid #334155' }}>
                                            {Object.keys(step.result.analytical_result.data.records[0]).map((col) => (
                                              <th key={col} style={{ padding: '6px 10px', textAlign: 'left', color: '#94a3b8', fontWeight: 600 }}>{col}</th>
                                            ))}
                                          </tr>
                                        </thead>
                                        <tbody>
                                          {step.result.analytical_result.data.records.slice(0, 10).map((row, rIdx) => (
                                            <tr key={rIdx} style={{ borderBottom: '1px solid #1e293b' }}>
                                              {Object.values(row).map((val, cIdx) => (
                                                <td key={cIdx} style={{ padding: '6px 10px', color: '#cbd5e1' }}>{val !== null ? String(val) : 'null'}</td>
                                              ))}
                                            </tr>
                                          ))}
                                        </tbody>
                                      </table>
                                      {step.result.analytical_result.data.records.length > 10 && (
                                        <div style={{ color: '#64748b', fontSize: 10, marginTop: 4 }}>
                                          Showing 10 of {step.result.analytical_result.data.records.length} rows
                                        </div>
                                      )}
                                    </div>
                                  )}
                                  {step.result.analytical_result.code && (
                                    <pre style={{ margin: '8px 0 0', background: '#050811', padding: 8, borderRadius: 4, color: '#38bdf8', fontSize: 10, overflowX: 'auto' }}>
                                      {step.result.analytical_result.code}
                                    </pre>
                                  )}
                                </div>
                              )}
                            </div>
                          )}

                          {/* Read File Inspection Result */}
                          {step.tool_name === 'read_file' && step.result && (
                            <div style={{ background: '#050811', border: '1px solid #1e293b', borderRadius: 6, padding: 10, fontFamily: 'monospace', fontSize: 11 }}>
                              <div style={{ color: '#94a3b8', marginBottom: 4, fontWeight: 600 }}>File Content:</div>
                              <pre style={{ margin: 0, color: '#cbd5e1', whiteSpace: 'pre-wrap', maxHeight: 200, overflowY: 'auto' }}>
                                {typeof step.result === 'string' ? step.result : JSON.stringify(step.result, null, 2)}
                              </pre>
                            </div>
                          )}

                          {/* Search Files Result */}
                          {(step.tool_name === 'search_files' || step.tool_name === 'search_file_contents') && step.result && (
                            <div style={{ background: '#050811', border: '1px solid #1e293b', borderRadius: 6, padding: 10, fontSize: 11 }}>
                              <div style={{ color: '#94a3b8', marginBottom: 4, fontWeight: 600 }}>
                                Matches ({Array.isArray(step.result) ? step.result.length : 'Result'}):
                              </div>
                              {Array.isArray(step.result) ? (
                                <div style={{ display: 'flex', flexDirection: 'column', gap: 4, maxHeight: 150, overflowY: 'auto' }}>
                                  {step.result.map((m, mIdx) => (
                                    <div key={mIdx} style={{ color: '#38bdf8', fontFamily: 'monospace' }}>
                                      {typeof m === 'object' ? `${m.file || m.path}:${m.line || ''} ${m.match || ''}` : String(m)}
                                    </div>
                                  ))}
                                </div>
                              ) : (
                                <pre style={{ margin: 0, color: '#cbd5e1' }}>{String(step.result)}</pre>
                              )}
                            </div>
                          )}

                          {/* Fallback Result Display for other tools */}
                          {!['execute_command', 'inspect_project_structure', 'trace_code_relationships', 'analyze_dataset', 'read_file', 'search_files', 'search_file_contents'].includes(step.tool_name) &&
                            !step.proposed_diff &&
                            step.result && (
                              <div style={{ background: '#050811', border: '1px solid #1e293b', borderRadius: 6, padding: 10, fontSize: 11 }}>
                                <div style={{ color: '#94a3b8', marginBottom: 4, fontWeight: 600 }}>Result:</div>
                                <pre style={{ margin: 0, color: '#cbd5e1', whiteSpace: 'pre-wrap', maxHeight: 150, overflowY: 'auto' }}>
                                  {typeof step.result === 'object' ? JSON.stringify(step.result, null, 2) : String(step.result)}
                                </pre>
                              </div>
                          )}
                        </div>
                      );
                    })}
                  </div>

                  {/* Task Summary Card */}
                  {currentPlan.summary && (
                    <div style={{
                      background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: 16,
                      display: 'flex', flexDirection: 'column', gap: 8
                    }}>
                      <div style={{ fontSize: 12, fontWeight: 700, color: '#f8fafc' }}>EXECUTION SUMMARY</div>
                      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: 12, fontSize: 12 }}>
                        <div>
                          <span style={{ color: '#94a3b8' }}>Files Inspected: </span>
                          <strong style={{ color: '#38bdf8' }}>{(currentPlan.summary.files_inspected || []).length}</strong>
                        </div>
                        <div>
                          <span style={{ color: '#94a3b8' }}>Files Changed: </span>
                          <strong style={{ color: '#10b981' }}>{(currentPlan.summary.files_changed || []).length}</strong>
                        </div>
                        <div>
                          <span style={{ color: '#94a3b8' }}>Commands Executed: </span>
                          <strong style={{ color: '#a78bfa' }}>{(currentPlan.summary.commands_executed || []).length}</strong>
                        </div>
                        <div>
                          <span style={{ color: '#94a3b8' }}>Checks Passed: </span>
                          <strong style={{ color: '#34d399' }}>{(currentPlan.summary.checks_passed || []).length}</strong>
                        </div>
                      </div>
                      {currentPlan.summary.final_summary && (
                        <div style={{ marginTop: 8, padding: 10, background: '#0a1020', border: '1px solid #1e293b', borderRadius: 6, fontSize: 12, color: '#e2e8f0', lineHeight: 1.5 }}>
                          <strong style={{ color: '#38bdf8', display: 'block', marginBottom: 4 }}>Agent Findings:</strong>
                          {currentPlan.summary.final_summary}
                        </div>
                      )}
                      {currentPlan.summary.unresolved_errors?.length > 0 && (
                        <div style={{ marginTop: 8, padding: 8, background: 'rgba(239, 68, 68, 0.1)', borderRadius: 6, fontSize: 11, color: '#fca5a5' }}>
                          <strong>Unresolved Errors:</strong>
                          <ul style={{ margin: '4px 0 0 16px', padding: 0 }}>
                            {currentPlan.summary.unresolved_errors.map((err, i) => (
                              <li key={i}>{err}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </div>
                  )}
                </>
              ) : (
                <div style={{
                  padding: 40, textAlign: 'center', color: '#64748b', display: 'flex',
                  flexDirection: 'column', alignItems: 'center', gap: 12
                }}>
                  <Sparkles size={36} color="#334155" />
                  <h4 style={{ margin: 0, color: '#94a3b8', fontSize: 16 }}>No Active Task Plan</h4>
                  <p style={{ margin: 0, maxWidth: 440, fontSize: 13, lineHeight: 1.5 }}>
                    Enter a natural language request above to plan architecture inspections, multi-file code modifications, or targeted command executions.
                  </p>
                </div>
              )}
            </div>
          )}

          {/* Subtab 2: Command Runner Terminal HUD */}
          {activeSubTab === 'terminal' && (
            <div style={{ flex: 1, background: '#050811', padding: 20, overflowY: 'auto', fontFamily: 'monospace', fontSize: 12 }}>
              <div style={{ color: '#38bdf8', marginBottom: 14, fontWeight: 700 }}>
                DataPilot OS Controlled Subprocess Terminal
              </div>
              {currentPlan?.summary?.commands_executed?.length > 0 ? (
                currentPlan.summary.commands_executed.map((cmd, i) => {
                  const matchingStep = currentPlan.steps.find(
                    (s) => s.tool_name === 'execute_command' && s.result?.command === cmd.command
                  );
                  const stdout = matchingStep?.result?.stdout;
                  const stderr = matchingStep?.result?.stderr;
                  return (
                    <div key={i} style={{ marginBottom: 16, borderBottom: '1px solid #1e293b', paddingBottom: 14 }}>
                      <div style={{ color: '#f59e0b', fontWeight: 700 }}>$ {cmd.command}</div>
                      <div style={{ color: cmd.exit_code === 0 ? '#34d399' : '#ef4444', fontSize: 11, marginTop: 4 }}>
                        Exit Code: {cmd.exit_code} • Duration: {cmd.duration_ms}ms
                      </div>
                      {stdout && (
                        <pre style={{ margin: '8px 0 0', color: '#34d399', fontSize: 11, whiteSpace: 'pre-wrap', maxHeight: 250, overflowY: 'auto', background: '#0a0f1d', padding: 10, borderRadius: 6 }}>
                          {stdout}
                        </pre>
                      )}
                      {stderr && (
                        <pre style={{ margin: '8px 0 0', color: '#ef4444', fontSize: 11, whiteSpace: 'pre-wrap', maxHeight: 250, overflowY: 'auto', background: '#1c1917', padding: 10, borderRadius: 6 }}>
                          {stderr}
                        </pre>
                      )}
                    </div>
                  );
                })
              ) : (
                <div style={{ color: '#64748b' }}>No commands executed yet in current task session.</div>
              )}
            </div>
          )}

          {/* Subtab 3: Evidence Ledger */}
          {activeSubTab === 'evidence' && (
            <div style={{ flex: 1, overflowY: 'auto', padding: 20 }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 14 }}>
                <span style={{ fontSize: 12, fontWeight: 700, color: '#94a3b8' }}>
                  FACTUAL EVIDENCE LEDGER ({taskEvidence.length} items {currentPlan?.task_id ? `for ${currentPlan.task_id}` : ''})
                </span>
                {currentPlan?.task_id && (
                  <button onClick={() => fetchTaskEvidence(currentPlan.task_id)} className="btn btn--ghost btn--sm" style={{ color: '#38bdf8' }}>
                    <RefreshCw size={12} className={isLoadingEvidence ? 'spin' : ''} /> Refresh Evidence
                  </button>
                )}
              </div>
              {isLoadingEvidence ? (
                <div style={{ padding: 30, textAlign: 'center', color: '#64748b' }}>
                  <RefreshCw size={18} className="spin" style={{ margin: '0 auto 8px' }} />
                  Retrieving factual evidence records...
                </div>
              ) : taskEvidence.length === 0 ? (
                <div style={{ padding: 30, textAlign: 'center', color: '#64748b', fontSize: 12 }}>
                  {currentPlan ? 'No verified evidence items recorded for this task.' : 'Run a task to generate factual evidence.'}
                </div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  {taskEvidence.map((ev, i) => (
                    <div
                      key={ev.evidence_id || i}
                      style={{
                        background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: 14,
                        display: 'flex', flexDirection: 'column', gap: 8
                      }}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                          <span style={{
                            padding: '2px 8px', borderRadius: 4, background: '#1e293b',
                            color: '#38bdf8', fontSize: 11, fontFamily: 'monospace', fontWeight: 700
                          }}>
                            {ev.fact_type}
                          </span>
                          <span style={{
                            padding: '1px 6px', borderRadius: 4, background: '#065f46',
                            color: '#34d399', fontSize: 10, fontWeight: 700
                          }}>
                            {ev.confidence || 'OBSERVED'}
                          </span>
                          <span style={{ fontSize: 11, color: '#94a3b8' }}>Domain: {ev.domain}</span>
                        </div>
                        <span style={{ fontSize: 11, color: '#64748b' }}>
                          {ev.timestamp ? new Date(ev.timestamp * 1000).toLocaleTimeString() : ''}
                        </span>
                      </div>
                      <div style={{ fontSize: 12, color: '#cbd5e1' }}>
                        <strong>Source:</strong> <span style={{ fontFamily: 'monospace' }}>{ev.source}</span>
                      </div>
                      {ev.observed_data && (
                        <div style={{ background: '#050811', padding: 8, borderRadius: 6, fontSize: 11, fontFamily: 'monospace' }}>
                          <pre style={{ margin: 0, color: '#94a3b8', whiteSpace: 'pre-wrap', maxHeight: 150, overflowY: 'auto' }}>
                            {typeof ev.observed_data === 'object' ? JSON.stringify(ev.observed_data, null, 2) : String(ev.observed_data)}
                          </pre>
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Subtab 4: Audit Log */}
          {activeSubTab === 'audit' && (
            <div style={{ flex: 1, overflowY: 'auto', padding: 20 }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 14 }}>
                <span style={{ fontSize: 12, fontWeight: 700, color: '#94a3b8' }}>RECENT AGENT OPERATIONS ({auditRecords.length})</span>
                <button onClick={fetchAuditLog} className="btn btn--ghost btn--sm" style={{ color: '#38bdf8' }}>
                  <RefreshCw size={12} /> Refresh Audit
                </button>
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                {auditRecords.map((r, i) => (
                  <div
                    key={i}
                    style={{
                      background: '#0f172a', border: '1px solid #1e293b', borderRadius: 6,
                      padding: '8px 12px', fontSize: 11, display: 'flex', alignItems: 'center', justifyContent: 'space-between'
                    }}
                  >
                    <div>
                      <span style={{ color: '#38bdf8', fontWeight: 700, marginRight: 8 }}>{r.operation}</span>
                      <span style={{ color: '#cbd5e1' }}>{r.path || r.command || 'N/A'}</span>
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                      <span style={{ color: '#64748b' }}>{r.timestamp?.slice(11, 19)}</span>
                      <span style={{ color: r.status === 'SUCCESS' ? '#34d399' : '#ef4444', fontWeight: 700 }}>
                        {r.status}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

        </div>
      </div>
    </div>
  );
}
