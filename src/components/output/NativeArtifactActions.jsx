import React, { useMemo, useState } from 'react';
import { Download, ExternalLink, FolderOpen, AlertTriangle } from 'lucide-react';

function opaqueRef(value) {
  if (typeof value === 'string') return { grant_id: value };
  if (!value || typeof value !== 'object') return null;
  if (typeof value.grant_id === 'string' && !value.file_token) return { grant_id: value.grant_id };
  if (typeof value.file_token === 'string' && !value.grant_id) return { file_token: value.file_token };
  return null;
}

function actionRef(file, action) {
  const actions = file?.native_actions || file?.native_grants || {};
  return opaqueRef(actions?.[action]) || opaqueRef(file?.file_token ? { file_token: file.file_token } : null);
}

export default function NativeArtifactActions({ file, filename, compact = false }) {
  const [running, setRunning] = useState('');
  const [message, setMessage] = useState(null);
  const api = typeof window !== 'undefined' ? (window.electronAPI || window.electron) : null;
  const refs = useMemo(() => ({
    open: actionRef(file, 'open'),
    reveal: actionRef(file, 'reveal'),
    save_copy: actionRef(file, 'save_copy'),
  }), [file]);

  if (!api || (!refs.open && !refs.reveal && !refs.save_copy)) return null;

  const invoke = async (action) => {
    if (running || !refs[action]) return;
    setRunning(action);
    setMessage(null);
    try {
      let result;
      if (action === 'open') result = await api.openArtifact?.(refs.open);
      else if (action === 'reveal') result = await api.revealArtifact?.(refs.reveal);
      else result = await api.saveArtifactCopy?.(refs.save_copy, filename);
      if (!result?.success && !result?.canceled) throw new Error(result?.error || 'Artifact action failed.');
      if (result?.success) setMessage({ ok: true, text: action === 'save_copy' ? 'Copy saved.' : 'Done.' });
    } catch (error) {
      setMessage({ ok: false, text: error?.message || 'Artifact action failed.' });
    } finally {
      setRunning('');
    }
  };

  const buttonStyle = {
    background: '#1e293b',
    color: '#e2e8f0',
    border: '1px solid #334155',
    borderRadius: 4,
    padding: compact ? '3px 7px' : '4px 8px',
    fontSize: 10,
    fontWeight: 600,
    cursor: running ? 'wait' : 'pointer',
    display: 'inline-flex',
    alignItems: 'center',
    gap: 4,
    opacity: running ? 0.7 : 1,
  };

  return (
    <div data-testid="native-artifact-actions" style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 5, flexWrap: 'wrap' }}>
        {refs.open && typeof api.openArtifact === 'function' && (
          <button type="button" style={buttonStyle} disabled={Boolean(running)} onClick={() => invoke('open')}>
            <ExternalLink size={11} /> {running === 'open' ? 'Opening…' : 'Open'}
          </button>
        )}
        {refs.reveal && typeof api.revealArtifact === 'function' && (
          <button type="button" style={buttonStyle} disabled={Boolean(running)} onClick={() => invoke('reveal')}>
            <FolderOpen size={11} /> {running === 'reveal' ? 'Finding…' : 'Show in folder'}
          </button>
        )}
        {refs.save_copy && typeof api.saveArtifactCopy === 'function' && (
          <button type="button" style={{ ...buttonStyle, background: '#075985', borderColor: '#0ea5e9' }} disabled={Boolean(running)} onClick={() => invoke('save_copy')}>
            <Download size={11} /> {running === 'save_copy' ? 'Saving…' : 'Save copy'}
          </button>
        )}
      </div>
      {message && (
        <div role={message.ok ? 'status' : 'alert'} style={{ display: 'flex', alignItems: 'center', gap: 5, color: message.ok ? '#86efac' : '#fca5a5', fontSize: 10 }}>
          {!message.ok && <AlertTriangle size={11} />}{message.text}
        </div>
      )}
    </div>
  );
}
