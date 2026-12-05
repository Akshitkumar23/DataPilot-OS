import { useState, useEffect, useId, useRef } from 'react';
import {
  Server,
  Cpu,
  CheckCircle2,
  AlertCircle,
  Loader2,
  X,
  Eye,
  EyeOff,
  Wifi,
  ShieldAlert,
} from 'lucide-react';
import { API, getAuthHeaders, formatApiError } from '../apiConfig';

const DEFAULT_REMOTE_MODEL = 'Qwen/Qwen3-8B';
const DEFAULT_OLLAMA_MODEL = 'qwen2.5:7b-instruct';
const DEFAULT_KEYLESS_TOKEN = 'kaggle-direct';

function validateEndpointUrl(rawUrl) {
  const trimmed = String(rawUrl || '').trim();
  if (!trimmed) {
    return { ok: false, error: 'Server URL is required for Remote Qwen.' };
  }
  if (/[\s\\]/.test(trimmed)) {
    return { ok: false, error: 'Server URL cannot contain whitespace or backslashes.' };
  }
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    return { ok: false, error: 'Enter a valid URL starting with https:// or http://.' };
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    return { ok: false, error: 'Server URL must use https:// or http://.' };
  }
  if (!parsed.hostname) {
    return { ok: false, error: 'Server URL must include a valid hostname.' };
  }
  if (parsed.username || parsed.password) {
    return { ok: false, error: 'Embedded credentials in the URL are not allowed; use the API Key field instead.' };
  }
  return { ok: true, url: trimmed.replace(/\/+$/, '') };
}

function parseModelApiError(data, status) {
  const detail = data?.detail;
  const code =
    (detail && typeof detail === 'object' && !Array.isArray(detail) && detail.code)
    || data?.code
    || data?.error_code
    || '';
  const message =
    (detail && typeof detail === 'object' && !Array.isArray(detail) && detail.message)
    || formatApiError(data, status);
  return {
    code: String(code || ''),
    message: String(message || `Request failed (${status})`),
  };
}

export default function RemoteLlmModal({ isOpen, onClose, onSaved }) {
  const titleId = useId();
  const requestSeqRef = useRef(0);

  const [mode, setMode] = useState('openai_compatible');
  const [remoteUrl, setRemoteUrl] = useState(() => {
    try { return window.localStorage?.getItem('datapilot_last_remote_url') || ''; } catch { return ''; }
  });
  const [remoteModel, setRemoteModel] = useState(() => {
    try { return window.localStorage?.getItem('datapilot_last_remote_model') || DEFAULT_REMOTE_MODEL; } catch { return DEFAULT_REMOTE_MODEL; }
  });
  const [apiKey, setApiKey] = useState('');
  const [showApiKey, setShowApiKey] = useState(false);
  const [ollamaModel, setOllamaModel] = useState(DEFAULT_OLLAMA_MODEL);
  const [installedOllamaModels, setInstalledOllamaModels] = useState([]);

  const [activeStatus, setActiveStatus] = useState(null);
  const [isLoadingActive, setIsLoadingActive] = useState(false);
  const [isTesting, setIsTesting] = useState(false);
  const [isSaving, setIsSaving] = useState(false);
  const [enablingPolicy, setEnablingPolicy] = useState(false);

  const [pingResult, setPingResult] = useState(null);
  const [errorState, setErrorState] = useState(null);
  const [infoNotice, setInfoNotice] = useState(null);
  const [externalBlocked, setExternalBlocked] = useState(false);

  useEffect(() => {
    if (!isOpen) return undefined;
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') {
        onClose?.();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onClose]);

  useEffect(() => {
    if (!isOpen) return undefined;

    const seq = ++requestSeqRef.current;
    const controller = new AbortController();

    setPingResult(null);
    setErrorState(null);
    setInfoNotice(null);
    setExternalBlocked(false);
    setShowApiKey(false);
    setIsLoadingActive(true);

    fetch(`${API}/api/ollama/models`, {
      headers: getAuthHeaders(),
      signal: controller.signal,
    })
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (controller.signal.aborted || !d || !Array.isArray(d.models)) return;
        const names = d.models
          .map((m) => (typeof m === 'string' ? m : m?.name || m?.model || ''))
          .map((s) => s.trim())
          .filter(Boolean);
        setInstalledOllamaModels(names);
        if (names.length > 0) {
          setOllamaModel((prev) => (names.includes(prev.trim()) ? prev : names[0]));
        }
      })
      .catch(() => {});

    fetch(`${API}/api/models/active`, {
      headers: getAuthHeaders(),
      signal: controller.signal,
    })
      .then(async (res) => {
        const data = await res.json().catch(() => null);
        if (controller.signal.aborted || requestSeqRef.current !== seq) return;
        if (!res.ok) {
          const parsedErr = parseModelApiError(data, res.status);
          setErrorState({ code: parsedErr.code, message: parsedErr.message });
          return;
        }
        if (data && typeof data === 'object') {
          setActiveStatus(data);
          if (data.active_provider === 'openai_compatible') {
            setMode('openai_compatible');
            if (typeof data.endpoint_url === 'string' && data.endpoint_url.trim()) {
              setRemoteUrl(data.endpoint_url.trim());
              try { window.localStorage?.setItem('datapilot_last_remote_url', data.endpoint_url.trim()); } catch {}
            }
            if (typeof data.active_model === 'string' && data.active_model.trim()) {
              setRemoteModel(data.active_model.trim());
              try { window.localStorage?.setItem('datapilot_last_remote_model', data.active_model.trim()); } catch {}
            }
          } else if (data.active_provider === 'ollama') {
            if (typeof data.active_model === 'string' && data.active_model.trim()) {
              setOllamaModel(data.active_model.trim());
            }
            setMode(data.is_available ? 'ollama' : 'openai_compatible');
          } else {
            setMode('openai_compatible');
          }
        }
      })
      .catch((err) => {
        if (controller.signal.aborted || err?.name === 'AbortError' || requestSeqRef.current !== seq) return;
        setErrorState({ code: 'LOAD_FAILED', message: err?.message || 'Unable to load active LLM configuration.' });
      })
      .finally(() => {
        if (!controller.signal.aborted && requestSeqRef.current === seq) {
          setIsLoadingActive(false);
        }
      });

    return () => {
      controller.abort();
    };
  }, [isOpen]);

  if (!isOpen) return null;

  const handleModeSwitch = (nextMode) => {
    if (nextMode === mode || isTesting || isSaving) return;
    requestSeqRef.current += 1;
    setMode(nextMode);
    setPingResult(null);
    setErrorState(null);
    setInfoNotice(null);
    setExternalBlocked(false);
  };

  const runPing = async (overrideUrl = null) => {
    if (isTesting || isSaving) return;
    const seq = ++requestSeqRef.current;
    setErrorState(null);
    setInfoNotice(null);
    setPingResult(null);
    setExternalBlocked(false);

    let payload;
    let cleanUrl = '';
    if (mode === 'openai_compatible') {
      const targetInput = overrideUrl !== null ? overrideUrl : remoteUrl;
      const check = validateEndpointUrl(targetInput);
      if (!check.ok) {
        setErrorState({ code: 'INVALID_URL', message: check.error });
        return;
      }
      cleanUrl = check.url;
      payload = { provider: 'openai_compatible', endpoint_url: cleanUrl };
    } else {
      payload = { provider: 'ollama' };
    }

    setIsTesting(true);
    try {
      const res = await fetch(`${API}/api/models/ping`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(payload),
      });
      const data = await res.json().catch(() => null);
      if (requestSeqRef.current !== seq) return;

      if (!res.ok) {
        const parsedErr = parseModelApiError(data, res.status);
        if (parsedErr.code === 'EXTERNAL_LLM_DISABLED' || res.status === 403) {
          setExternalBlocked(true);
        }
        const msg =
          parsedErr.code === 'API_KEY_MISSING'
            ? `${parsedErr.message} Ping uses the currently saved backend key — click "Save & Activate" to register your API key (or '${DEFAULT_KEYLESS_TOKEN}' if blank) and verify health.`
            : parsedErr.message;
        setErrorState({ code: parsedErr.code, message: msg });
        return;
      }

      const availableModels = Array.isArray(data?.available_models) ? data.available_models : [];
      if (data?.is_available) {
        setPingResult({
          ok: true,
          latencyMs: typeof data.latency_ms === 'number' ? data.latency_ms : null,
          endpointUrl: data.endpoint_url || cleanUrl,
          availableModels,
        });
      } else {
        const errMsg = data?.error_message || 'Provider endpoint is unreachable.';
        const canRetryWithV1 =
          mode === 'openai_compatible'
          && cleanUrl
          && !cleanUrl.endsWith('/v1')
          && errMsg.includes('404');
        setPingResult({
          ok: false,
          latencyMs: typeof data?.latency_ms === 'number' ? data.latency_ms : null,
          endpointUrl: data?.endpoint_url || cleanUrl,
          errorMessage: errMsg,
          canRetryWithV1: canRetryWithV1 ? cleanUrl : null,
        });
      }
    } catch (err) {
      if (requestSeqRef.current !== seq) return;
      setErrorState({ code: 'NETWORK_ERROR', message: err?.message || 'Connection test request failed.' });
    } finally {
      if (requestSeqRef.current === seq) {
        setIsTesting(false);
      }
    }
  };

  const handleSaveAndActivate = async (e) => {
    if (e) e.preventDefault();
    if (isSaving || isTesting) return;
    const seq = ++requestSeqRef.current;

    setErrorState(null);
    setInfoNotice(null);
    setExternalBlocked(false);

    let payload;
    let cleanUrl = '';
    if (mode === 'openai_compatible') {
      const check = validateEndpointUrl(remoteUrl);
      if (!check.ok) {
        setErrorState({ code: 'INVALID_URL', message: check.error });
        return;
      }
      const trimmedModel = remoteModel.trim();
      if (!trimmedModel) {
        setErrorState({ code: 'INVALID_MODEL', message: 'Model Name is required for Remote Qwen.' });
        return;
      }
      cleanUrl = check.url;
      payload = {
        provider: 'openai_compatible',
        endpoint_url: cleanUrl,
        model: trimmedModel,
        api_key: apiKey.trim() || DEFAULT_KEYLESS_TOKEN,
        verify_health: true,
      };
    } else {
      const trimmedOllama = ollamaModel.trim();
      if (!trimmedOllama) {
        setErrorState({ code: 'INVALID_MODEL', message: 'Ollama Model Name is required.' });
        return;
      }
      payload = {
        provider: 'ollama',
        model: trimmedOllama,
        verify_health: true,
      };
    }

    setIsSaving(true);
    try {
      const res = await fetch(`${API}/api/models/active`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(payload),
      });
      const data = await res.json().catch(() => null);
      if (requestSeqRef.current !== seq) return;

      if (!res.ok) {
        const parsedErr = parseModelApiError(data, res.status);
        if (parsedErr.code === 'EXTERNAL_LLM_DISABLED' || res.status === 403) {
          setExternalBlocked(true);
        }
        const canRetryWithV1 =
          mode === 'openai_compatible'
          && cleanUrl
          && !cleanUrl.endsWith('/v1')
          && parsedErr.message.includes('HTTP 404');
        setErrorState({
          code: parsedErr.code,
          message: parsedErr.message,
          canRetryWithV1: canRetryWithV1 ? cleanUrl : null,
        });
        return;
      }

      if (data && typeof data === 'object') {
        if (mode === 'openai_compatible') {
        try {
          window.localStorage?.setItem('datapilot_last_remote_url', cleanUrl);
          window.localStorage?.setItem('datapilot_last_remote_model', payload.model);
        } catch {}
      }
      setActiveStatus(data);
        await onSaved?.(data);
      } else {
        await onSaved?.(null);
      }
      onClose?.();
    } catch (err) {
      if (requestSeqRef.current !== seq) return;
      setErrorState({ code: 'NETWORK_ERROR', message: err?.message || 'Failed to activate LLM provider.' });
    } finally {
      if (requestSeqRef.current === seq) {
        setIsSaving(false);
      }
    }
  };

  const handleAllowExternalLlm = async () => {
    if (enablingPolicy) return;
    setEnablingPolicy(true);
    setErrorState(null);
    try {
      const res = await fetch(`${API}/api/copilot/network-policy`, {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ allow_cloud_llm: true }),
      });
      const data = await res.json().catch(() => null);
      if (!res.ok) {
        const parsedErr = parseModelApiError(data, res.status);
        setErrorState({ code: parsedErr.code, message: parsedErr.message });
        return;
      }
      setExternalBlocked(false);
      setInfoNotice('External LLM access enabled in Network Shield. Click "Test Connection" or "Save & Activate" to continue.');
      window.dispatchEvent(new Event('datapilot:network-policy-updated'));
    } catch (err) {
      setErrorState({ code: 'POLICY_ERROR', message: err?.message || 'Failed to update Network Shield policy.' });
    } finally {
      setEnablingPolicy(false);
    }
  };

  const activeLabel = activeStatus
    ? (activeStatus.active_provider === 'openai_compatible' ? 'Remote Qwen' : activeStatus.active_provider)
    : null;

  const inputStyle = {
    width: '100%',
    background: '#070b09',
    color: '#f8fafc',
    border: '1px solid #1f3529',
    borderRadius: 8,
    padding: '9px 12px',
    fontSize: 13,
    fontFamily: 'var(--font-ui)',
    boxSizing: 'border-box',
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby={titleId}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose?.();
      }}
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 9999,
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        backgroundColor: 'rgba(6, 10, 8, 0.82)',
        backdropFilter: 'blur(8px)',
        WebkitBackdropFilter: 'blur(8px)',
        padding: 16,
      }}
    >
      <style>{`
        .remote-llm-input:focus {
          outline: none;
          border-color: #10b981 !important;
          box-shadow: 0 0 0 2px rgba(16, 185, 129, 0.22) !important;
        }
      `}</style>

      <form
        onSubmit={handleSaveAndActivate}
        style={{
          width: 'min(540px, 100%)',
          maxHeight: '90vh',
          background: 'linear-gradient(180deg, rgba(14, 22, 18, 0.98) 0%, rgba(9, 14, 11, 0.99) 100%)',
          border: '1px solid #1e3529',
          borderRadius: 14,
          boxShadow: '0 24px 60px rgba(0, 0, 0, 0.78), 0 0 0 1px rgba(255, 255, 255, 0.04)',
          color: '#f8fafc',
          display: 'flex',
          flexDirection: 'column',
          overflow: 'hidden',
        }}
      >
        {/* Header */}
        <div
          style={{
            padding: '16px 20px',
            borderBottom: '1px solid #182b20',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 12,
            background: 'rgba(13, 21, 17, 0.85)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 11, minWidth: 0 }}>
            <div
              style={{
                width: 38,
                height: 38,
                borderRadius: 10,
                background: 'rgba(16, 185, 129, 0.12)',
                border: '1px solid rgba(16, 185, 129, 0.32)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: '#34d399',
                flexShrink: 0,
              }}
            >
              <Server size={19} />
            </div>
            <div style={{ minWidth: 0 }}>
              <h2 id={titleId} style={{ fontSize: 16, fontWeight: 700, color: '#f8fafc', margin: 0 }}>
                LLM Provider Settings
              </h2>
              <p style={{ fontSize: 12, color: '#94a3b8', margin: '2px 0 0 0' }}>
                Connect Remote Qwen (Python / vLLM) or choose Local Ollama fallback
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close LLM Settings"
            style={{
              background: 'transparent',
              border: 'none',
              color: '#94a3b8',
              cursor: 'pointer',
              padding: 6,
              borderRadius: 6,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
            }}
          >
            <X size={18} />
          </button>
        </div>

        {/* Body */}
        <div
          className="dark-scrollbar"
          style={{
            padding: '16px 20px',
            overflowY: 'auto',
            display: 'flex',
            flexDirection: 'column',
            gap: 14,
          }}
        >
          {/* Current Active Provider Summary */}
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 8,
              padding: '8px 12px',
              background: '#070b09',
              border: '1px solid #182b20',
              borderRadius: 8,
              fontSize: 11.5,
            }}
          >
            <span style={{ color: '#94a3b8' }}>
              Active:{' '}
              {isLoadingActive ? (
                <span style={{ color: '#cbd5e1' }}>Checking…</span>
              ) : activeStatus ? (
                <strong style={{ color: '#e2e8f0' }}>
                  {activeLabel} · {activeStatus.active_model || 'none'}
                </strong>
              ) : (
                <span style={{ color: '#cbd5e1' }}>Unavailable</span>
              )}
            </span>
            {!isLoadingActive && activeStatus && (
              <span
                style={{
                  fontSize: 10.5,
                  fontWeight: 700,
                  padding: '2px 8px',
                  borderRadius: 999,
                  color: activeStatus.is_available ? '#34d399' : '#fb7185',
                  background: activeStatus.is_available ? 'rgba(52, 211, 153, 0.12)' : 'rgba(244, 63, 94, 0.12)',
                  border: `1px solid ${activeStatus.is_available ? 'rgba(52, 211, 153, 0.3)' : 'rgba(244, 63, 94, 0.3)'}`,
                }}
              >
                {activeStatus.is_available ? 'Online' : 'Offline'}
              </span>
            )}
          </div>

          {/* Mode Selector */}
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
            <button
              type="button"
              onClick={() => handleModeSwitch('openai_compatible')}
              style={{
                textAlign: 'left',
                padding: '10px 12px',
                borderRadius: 10,
                border: `1px solid ${mode === 'openai_compatible' ? '#10b981' : '#1b2e24'}`,
                background: mode === 'openai_compatible' ? 'rgba(16, 185, 129, 0.11)' : '#0b120e',
                color: '#f8fafc',
                cursor: 'pointer',
                transition: 'all 0.15s ease',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12.5, fontWeight: 700, color: mode === 'openai_compatible' ? '#6ee7b7' : '#e2e8f0' }}>
                <Server size={14} />
                <span>Remote Qwen</span>
              </div>
              <div style={{ fontSize: 11, color: '#94a3b8', marginTop: 3 }}>
                Python / vLLM / Kaggle tunnel
              </div>
            </button>

            <button
              type="button"
              onClick={() => handleModeSwitch('ollama')}
              style={{
                textAlign: 'left',
                padding: '10px 12px',
                borderRadius: 10,
                border: `1px solid ${mode === 'ollama' ? '#10b981' : '#1b2e24'}`,
                background: mode === 'ollama' ? 'rgba(16, 185, 129, 0.11)' : '#0b120e',
                color: '#f8fafc',
                cursor: 'pointer',
                transition: 'all 0.15s ease',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12.5, fontWeight: 700, color: mode === 'ollama' ? '#6ee7b7' : '#e2e8f0' }}>
                <Cpu size={14} />
                <span>Local Ollama</span>
              </div>
              <div style={{ fontSize: 11, color: '#94a3b8', marginTop: 3 }}>
                Secondary local fallback
              </div>
            </button>
          </div>

          {/* Mode Fields */}
          {mode === 'openai_compatible' ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div>
                <label
                  htmlFor={`${titleId}-url`}
                  style={{ display: 'block', fontSize: 12, fontWeight: 600, color: '#cbd5e1', marginBottom: 5 }}
                >
                  Server URL
                </label>
                <input
                  id={`${titleId}-url`}
                  className="remote-llm-input"
                  type="text"
                  inputMode="url"
                  value={remoteUrl}
                  onChange={(e) => setRemoteUrl(e.target.value)}
                  placeholder="https://xxxx.trycloudflare.com/v1"
                  style={inputStyle}
                  autoFocus
                />
                <div style={{ fontSize: 11, color: '#64748b', marginTop: 4 }}>
                  e.g. <code>https://xxxx.trycloudflare.com/v1</code> or GPU server URL (include <code>/v1</code> for vLLM).
                </div>
              </div>

              <div>
                <label
                  htmlFor={`${titleId}-model`}
                  style={{ display: 'block', fontSize: 12, fontWeight: 600, color: '#cbd5e1', marginBottom: 5 }}
                >
                  Model Name
                </label>
                <input
                  id={`${titleId}-model`}
                  className="remote-llm-input"
                  type="text"
                  value={remoteModel}
                  onChange={(e) => setRemoteModel(e.target.value)}
                  placeholder={DEFAULT_REMOTE_MODEL}
                  style={inputStyle}
                />
                {Array.isArray(pingResult?.availableModels) && pingResult.availableModels.length > 0 && (
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5, marginTop: 6 }}>
                    {pingResult.availableModels.slice(0, 6).map((modelId) => (
                      <button
                        key={modelId}
                        type="button"
                        onClick={() => setRemoteModel(modelId)}
                        style={{
                          padding: '2px 8px',
                          borderRadius: 999,
                          fontSize: 10.5,
                          fontWeight: 600,
                          cursor: 'pointer',
                          border: `1px solid ${remoteModel === modelId ? '#10b981' : '#1f3529'}`,
                          background: remoteModel === modelId ? 'rgba(16, 185, 129, 0.16)' : '#0b120e',
                          color: remoteModel === modelId ? '#6ee7b7' : '#94a3b8',
                        }}
                      >
                        {modelId}
                      </button>
                    ))}
                  </div>
                )}
              </div>

              <div>
                <label
                  htmlFor={`${titleId}-key`}
                  style={{ display: 'block', fontSize: 12, fontWeight: 600, color: '#cbd5e1', marginBottom: 5 }}
                >
                  API Key <span style={{ fontWeight: 400, color: '#64748b' }}>(optional)</span>
                </label>
                <div style={{ position: 'relative' }}>
                  <input
                    id={`${titleId}-key`}
                    className="remote-llm-input"
                    type={showApiKey ? 'text' : 'password'}
                    value={apiKey}
                    onChange={(e) => setApiKey(e.target.value)}
                    placeholder={`Leave blank to send '${DEFAULT_KEYLESS_TOKEN}'`}
                    style={{ ...inputStyle, paddingRight: 38 }}
                    autoComplete="off"
                  />
                  <button
                    type="button"
                    onClick={() => setShowApiKey((prev) => !prev)}
                    aria-label={showApiKey ? 'Hide API key' : 'Show API key'}
                    style={{
                      position: 'absolute',
                      right: 8,
                      top: '50%',
                      transform: 'translateY(-50%)',
                      background: 'transparent',
                      border: 'none',
                      color: '#64748b',
                      cursor: 'pointer',
                      padding: 4,
                      display: 'flex',
                      alignItems: 'center',
                    }}
                  >
                    {showApiKey ? <EyeOff size={15} /> : <Eye size={15} />}
                  </button>
                </div>
                <div style={{ fontSize: 11, color: '#64748b', marginTop: 4 }}>
                  Keyless Kaggle / vLLM servers work automatically with <code>{DEFAULT_KEYLESS_TOKEN}</code>.
                </div>
              </div>
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div>
                <label
                  htmlFor={`${titleId}-ollama-model`}
                  style={{ display: 'block', fontSize: 12, fontWeight: 600, color: '#cbd5e1', marginBottom: 5 }}
                >
                  Ollama Model Name
                </label>
                <input
                  id={`${titleId}-ollama-model`}
                  className="remote-llm-input"
                  type="text"
                  value={ollamaModel}
                  onChange={(e) => setOllamaModel(e.target.value)}
                  placeholder={DEFAULT_OLLAMA_MODEL}
                  style={inputStyle}
                />
                <div style={{ fontSize: 11, color: '#64748b', marginTop: 4 }}>
                  Uses local Ollama daemon at <code>http://localhost:11434</code> when running.
                </div>
                {installedOllamaModels.length > 0 && (
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5, marginTop: 8 }}>
                    {installedOllamaModels.map((m) => (
                      <button
                        key={m}
                        type="button"
                        onClick={() => setOllamaModel(m)}
                        style={{
                          padding: '2px 8px',
                          borderRadius: 6,
                          border: `1px solid ${ollamaModel.trim() === m ? '#10b981' : '#1e3529'}`,
                          background: ollamaModel.trim() === m ? 'rgba(16, 185, 129, 0.16)' : '#0d1411',
                          color: '#a7f3d0',
                          fontSize: 11,
                          cursor: 'pointer',
                        }}
                      >
                        {m}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Status & Feedback Banners */}
          {infoNotice && (
            <div
              role="status"
              style={{
                padding: '9px 12px',
                borderRadius: 8,
                background: 'rgba(16, 185, 129, 0.12)',
                border: '1px solid rgba(16, 185, 129, 0.35)',
                color: '#6ee7b7',
                fontSize: 12,
                display: 'flex',
                alignItems: 'flex-start',
                gap: 8,
              }}
            >
              <CheckCircle2 size={15} style={{ flexShrink: 0, marginTop: 1 }} />
              <span>{infoNotice}</span>
            </div>
          )}

          {pingResult && (
            <div
              role="status"
              style={{
                padding: '10px 12px',
                borderRadius: 8,
                background: pingResult.ok ? 'rgba(6, 78, 59, 0.35)' : 'rgba(127, 29, 29, 0.35)',
                border: `1px solid ${pingResult.ok ? '#047857' : '#991b1b'}`,
                color: pingResult.ok ? '#6ee7b7' : '#fca5a5',
                fontSize: 12,
                display: 'flex',
                flexDirection: 'column',
                gap: 6,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'flex-start', gap: 8 }}>
                {pingResult.ok ? (
                  <CheckCircle2 size={15} style={{ flexShrink: 0, marginTop: 1, color: '#34d399' }} />
                ) : (
                  <AlertCircle size={15} style={{ flexShrink: 0, marginTop: 1, color: '#f87171' }} />
                )}
                <div style={{ flex: 1, wordBreak: 'break-word' }}>
                  {pingResult.ok ? (
                    <>
                      <strong>Connected</strong>
                      {pingResult.latencyMs != null ? ` (${Math.round(pingResult.latencyMs)} ms)` : ''}
                      {pingResult.availableModels.length > 0
                        ? ` · ${pingResult.availableModels.length} model${pingResult.availableModels.length === 1 ? '' : 's'} discovered`
                        : ''}
                    </>
                  ) : (
                    <>
                      <strong>Connection failed</strong>
                      {pingResult.latencyMs != null ? ` (${Math.round(pingResult.latencyMs)} ms)` : ''}
                      {`: ${pingResult.errorMessage}`}
                    </>
                  )}
                </div>
              </div>
              {pingResult.canRetryWithV1 && (
                <div>
                  <button
                    type="button"
                    onClick={() => {
                      const nextUrl = `${pingResult.canRetryWithV1}/v1`;
                      setRemoteUrl(nextUrl);
                      runPing(nextUrl);
                    }}
                    style={{
                      padding: '4px 9px',
                      borderRadius: 6,
                      border: '1px solid #10b981',
                      background: 'rgba(16, 185, 129, 0.14)',
                      color: '#6ee7b7',
                      fontSize: 11,
                      fontWeight: 700,
                      cursor: 'pointer',
                    }}
                  >
                    Retry with /v1 ({pingResult.canRetryWithV1}/v1)
                  </button>
                </div>
              )}
            </div>
          )}

          {errorState && (
            <div
              role="alert"
              style={{
                padding: '10px 12px',
                borderRadius: 8,
                background: 'rgba(127, 29, 29, 0.38)',
                border: '1px solid #991b1b',
                color: '#fca5a5',
                fontSize: 12,
                display: 'flex',
                flexDirection: 'column',
                gap: 8,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'flex-start', gap: 8 }}>
                {externalBlocked ? (
                  <ShieldAlert size={16} style={{ flexShrink: 0, marginTop: 1, color: '#fbbf24' }} />
                ) : (
                  <AlertCircle size={15} style={{ flexShrink: 0, marginTop: 1, color: '#f87171' }} />
                )}
                <div style={{ flex: 1, wordBreak: 'break-word' }}>{errorState.message}</div>
              </div>

              {externalBlocked && (
                <div>
                  <button
                    type="button"
                    disabled={enablingPolicy}
                    onClick={handleAllowExternalLlm}
                    style={{
                      padding: '5px 10px',
                      borderRadius: 6,
                      border: '1px solid #d97706',
                      background: '#451a03',
                      color: '#fde68a',
                      fontSize: 11.5,
                      fontWeight: 700,
                      cursor: enablingPolicy ? 'not-allowed' : 'pointer',
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 6,
                    }}
                  >
                    {enablingPolicy && <Loader2 size={12} className="spin" />}
                    <span>Enable External LLM Access in Network Shield</span>
                  </button>
                </div>
              )}

              {errorState.canRetryWithV1 && (
                <div>
                  <button
                    type="button"
                    onClick={() => setRemoteUrl(`${errorState.canRetryWithV1}/v1`)}
                    style={{
                      padding: '4px 9px',
                      borderRadius: 6,
                      border: '1px solid #10b981',
                      background: 'rgba(16, 185, 129, 0.14)',
                      color: '#6ee7b7',
                      fontSize: 11,
                      fontWeight: 700,
                      cursor: 'pointer',
                    }}
                  >
                    Append /v1 to Server URL
                  </button>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Footer */}
        <div
          style={{
            padding: '13px 20px',
            borderTop: '1px solid #182b20',
            background: 'rgba(10, 15, 13, 0.96)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 10,
            flexWrap: 'wrap',
          }}
        >
          <button
            type="button"
            disabled={isTesting || isSaving}
            onClick={() => runPing()}
            style={{
              padding: '8px 13px',
              borderRadius: 8,
              border: '1px solid #1f3529',
              background: '#0d1511',
              color: '#a7f3d0',
              fontSize: 12.5,
              fontWeight: 600,
              cursor: isTesting || isSaving ? 'not-allowed' : 'pointer',
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              opacity: isTesting || isSaving ? 0.65 : 1,
            }}
          >
            {isTesting ? <Loader2 size={14} className="spin" /> : <Wifi size={14} />}
            <span>{isTesting ? 'Testing…' : 'Test Connection'}</span>
          </button>

          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <button
              type="button"
              onClick={onClose}
              style={{
                padding: '8px 13px',
                borderRadius: 8,
                border: '1px solid #1e293b',
                background: 'transparent',
                color: '#94a3b8',
                fontSize: 12.5,
                fontWeight: 600,
                cursor: 'pointer',
              }}
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={isSaving || isTesting}
              style={{
                padding: '8px 16px',
                borderRadius: 8,
                border: 'none',
                background: 'linear-gradient(135deg, #10b981, #059669)',
                color: '#ffffff',
                fontSize: 12.5,
                fontWeight: 700,
                cursor: isSaving || isTesting ? 'not-allowed' : 'pointer',
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
                opacity: isSaving || isTesting ? 0.7 : 1,
                boxShadow: '0 3px 12px rgba(16, 185, 129, 0.35)',
              }}
            >
              {isSaving && <Loader2 size={14} className="spin" />}
              <span>{isSaving ? 'Activating…' : 'Save & Activate'}</span>
            </button>
          </div>
        </div>
      </form>
    </div>
  );
}
