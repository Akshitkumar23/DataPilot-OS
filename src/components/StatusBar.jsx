import { Activity, Database, Rows3, AlertTriangle, Gauge, Lock, ShieldCheck } from 'lucide-react';

export default function StatusBar({
  connectionStatus,
  datasetName,
  rowCount,
  colCount,
  dirtyCount = 0,
  activeModule,
  memoryUsedBytes = null,
  memoryTotalBytes = null,
  streamingActive = false,
  spillingActive = false,
  isAirGapped = true,
  networkPolicy = null,
}) {
  const connected = connectionStatus === 'connected';
  const effectiveAirGapped = networkPolicy ? Boolean(networkPolicy.air_gap_mode) : Boolean(isAirGapped);
  const onlinePerms = [
    networkPolicy?.allow_web_search ? 'Web Search' : null,
    networkPolicy?.allow_network_mcp ? 'Remote MCP' : null,
  ].filter(Boolean);

  // Dynamic Engine Memory footprint calculation & 3-tier pressure status
  const isMemoryAvailable = typeof memoryUsedBytes === 'number' &&
    typeof memoryTotalBytes === 'number' &&
    memoryTotalBytes > 0 &&
    !isNaN(memoryUsedBytes) &&
    !isNaN(memoryTotalBytes);

  let memoryColor = '#94a3b8';
  let memoryLabel = 'RAM: Unavailable';
  let memoryStatusTitle = 'Host memory telemetry unavailable (backend offline or disconnected).';

  if (isMemoryAvailable) {
    const usedGB = (memoryUsedBytes / (1024 * 1024 * 1024)).toFixed(1);
    const totalGB = (memoryTotalBytes / (1024 * 1024 * 1024)).toFixed(1);
    const ratio = memoryTotalBytes > 0 ? (memoryUsedBytes / memoryTotalBytes) : 0;
    const percent = Math.round(ratio * 100);

    memoryColor = '#10b981';
    memoryLabel = `RAM: ${usedGB} GB / ${totalGB} GB`;
    memoryStatusTitle = `Engine Memory: ${percent}% used. Safe operating threshold (<40%).`;

    if (spillingActive || ratio > 0.7) {
      memoryColor = '#ef4444';
      memoryLabel = `RAM: ${usedGB} GB (Disk Spilling)`;
      memoryStatusTitle = `Critical Memory Pressure (${percent}%): DuckDB spilling to disk scratch storage.`;
    } else if (streamingActive || ratio >= 0.4) {
      memoryColor = '#f59e0b';
      memoryLabel = `RAM: ${usedGB} GB (DuckDB Streaming)`;
      memoryStatusTitle = `Active Streaming Mode (${percent}%): Out-of-core DuckDB streaming active.`;
    }
  }

  return (
    <div className="status-bar">
      {/* Backend status */}
      <div className={`status-item ${connected ? 'status-item--success' : ''}`}>
        <div className={`status-dot ${connected ? 'status-dot--green' : 'status-dot--red'}`} />
        {connected ? 'DataPilot OS Ready 🟢' : 'Engine Offline 🔴'}
      </div>

      {datasetName && (
        <>
          <div className="status-divider" />
          <div className="status-item status-item--active" style={{ maxWidth: 160, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', flexShrink: 1 }}>
            <Database size={11} style={{ flexShrink: 0 }} />
            <span style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>{datasetName}</span>
          </div>

          <div className="status-divider" />
          <div className="status-item" style={{ flexShrink: 0 }}>
            <Rows3 size={11} />
            {rowCount?.toLocaleString() ?? 0} rows × {colCount ?? 0} cols
          </div>

          {dirtyCount > 0 && (
            <>
              <div className="status-divider" />
              <div className="status-item" style={{ color: 'var(--warning)', flexShrink: 0 }}>
                <AlertTriangle size={11} />
                {dirtyCount} null col{dirtyCount !== 1 ? 's' : ''}
              </div>
            </>
          )}
        </>
      )}

      <div className="status-bar__spacer" />

      {/* Air-Gapped / Controlled Online Node Status */}
      {effectiveAirGapped ? (
        <>
          <div
            className="status-item"
            title="100% Offline Air-Gapped Workstation Node • Hardware Isolated"
            style={{ color: '#38bdf8', display: 'flex', alignItems: 'center', gap: 5, flexShrink: 0 }}
          >
            <Lock size={11} color="#38bdf8" />
            <span>100% Air-Gapped</span>
          </div>
          <div className="status-divider" />
        </>
      ) : (
        <>
          <div
            className="status-item"
            title={`Controlled Online Mode (${onlinePerms.join(', ') || 'Enabled'}) • Outbound PII/Secret Redaction Active`}
            style={{ color: '#f59e0b', display: 'flex', alignItems: 'center', gap: 5, flexShrink: 0, fontWeight: 600 }}
          >
            <ShieldCheck size={11} color="#f59e0b" />
            <span>Controlled Online (PII-Redacted)</span>
          </div>
          <div className="status-divider" />
        </>
      )}

      {/* Dynamic Engine Memory Footprint */}
      <div
        className="status-item"
        title={memoryStatusTitle}
        style={{ color: memoryColor, display: 'flex', alignItems: 'center', gap: 5, fontWeight: 600, flexShrink: 0 }}
      >
        <Gauge size={11} color={memoryColor} />
        <span>{memoryLabel}</span>
      </div>

      <div className="status-divider" />

      {/* Active Module Indicator */}
      <div className="status-item" style={{ flexShrink: 0 }}>
        <Activity size={11} />
        {activeModule ? activeModule.toUpperCase() : 'GRID VIEW'}
      </div>
    </div>
  );
}
