import { useState, useRef, useEffect } from 'react';
import {
  Home, PlugZap, Eraser, Shuffle, BrainCircuit, BarChart3, LineChart,
  FolderOpen, Folder, Save, Code2, Database, Table, ChevronUp, ChevronDown
} from 'lucide-react';

const TABS = [
  { id: 'home',       label: 'Home',            icon: Home         },
  { id: 'preview',    label: 'Data Grid',       icon: Table        },
  { id: 'connect',    label: 'Connect',         icon: PlugZap      },
  { id: 'clean',      label: 'Clean',           icon: Eraser       },
  { id: 'transform',  label: 'Transform',       icon: Shuffle      },
  { id: 'stats',      label: 'EDA & Stats',     icon: LineChart    },
  { id: 'ml',         label: 'ML Studio',       icon: BrainCircuit },
  { id: 'reports',    label: 'Reports',         icon: BarChart3    },
  { id: 'code',       label: 'Code & SQL',      icon: Code2        },
];

export default function Ribbon({
  activeModule,
  onModuleChange,
  datasetLoaded,
  onOpenFile,
  onOpenFolder,
  onOpenDbModal,
  onOpenReceiptModal,
  onSaveFile,
  onUndo: _onUndo,
  onRedo: _onRedo,
  canUndo: _canUndo,
  canRedo: _canRedo,
  isSaving,
  onOpenCodeInspector,
  isCollapsed,
  onToggleCollapse
}) {
  const [isOpenMenuOpen, setIsOpenMenuOpen] = useState(false);
  const openMenuRef = useRef(null);

  useEffect(() => {
    const handleClickOutside = (e) => {
      if (openMenuRef.current && !openMenuRef.current.contains(e.target)) {
        setIsOpenMenuOpen(false);
      }
    };
    if (isOpenMenuOpen) {
      document.addEventListener('mousedown', handleClickOutside);
    }
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, [isOpenMenuOpen]);

  return (
    <div className={`ribbon ${isCollapsed ? 'ribbon--collapsed' : ''}`} style={{
      height: isCollapsed ? 32 : 'var(--ribbon-h)',
      transition: 'height 0.2s ease',
      WebkitAppRegion: 'no-drag'
    }}>
      {/* Module tabs */}
      <div className="ribbon__tabs">
        {TABS.map((tab) => {
          const Icon = tab.icon;
          const disabled = tab.id !== 'home' && tab.id !== 'connect' && !datasetLoaded;
          const isActive = activeModule === tab.id || (tab.id === 'reports' && activeModule === 'report') || (tab.id === 'report' && activeModule === 'reports');
          return (
            <button
              key={tab.id}
              className={`ribbon__tab ${isActive ? 'active' : ''}`}
              onClick={() => !disabled && onModuleChange?.(tab.id)}
              disabled={disabled}
              style={{
                opacity: disabled ? 0.4 : 1,
                cursor: disabled ? 'not-allowed' : 'pointer',
                padding: isCollapsed ? '0 10px' : undefined
              }}
              title={disabled ? 'Load a dataset first to access this module' : tab.label}
            >
              <Icon size={isCollapsed ? 15 : 14} />
              {!isCollapsed && <span>{tab.label}</span>}
            </button>
          );
        })}
      </div>

      <div className="ribbon__divider" />

      {/* Quick Actions */}
      <div className="ribbon__actions">
        {!isCollapsed && (
          <>
            <div style={{ position: 'relative' }} ref={openMenuRef}>
              <button
                className="btn btn--ghost btn--sm"
                onClick={() => setIsOpenMenuOpen(prev => !prev)}
                title="Open Dataset File or Folder (Ctrl+O)"
                style={{
                  color: 'var(--accent)',
                  fontWeight: 700,
                  display: 'flex',
                  alignItems: 'center',
                  gap: 5,
                  background: isOpenMenuOpen ? 'rgba(16, 185, 129, 0.15)' : 'transparent',
                  border: isOpenMenuOpen ? '1px solid rgba(52, 211, 153, 0.4)' : undefined
                }}
              >
                <FolderOpen size={13} color="var(--accent)" />
                <span className="ribbon-action-label">Open Data</span>
                <ChevronDown size={11} style={{ transform: isOpenMenuOpen ? 'rotate(180deg)' : 'none', transition: 'transform 0.15s ease' }} />
              </button>

              {isOpenMenuOpen && (
                <div style={{
                  position: 'absolute',
                  top: 'calc(100% + 4px)',
                  left: 0,
                  background: '#0d131f',
                  border: '1px solid #1e293b',
                  borderRadius: 8,
                  boxShadow: '0 8px 24px rgba(0,0,0,0.6)',
                  padding: 5,
                  minWidth: 260,
                  zIndex: 100,
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 2
                }}>
                  <button
                    onClick={() => { setIsOpenMenuOpen(false); onOpenFile?.(); }}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: 9,
                      padding: '8px 10px',
                      background: 'transparent',
                      border: 'none',
                      borderRadius: 6,
                      color: '#f8fafc',
                      fontSize: 12,
                      fontWeight: 600,
                      cursor: 'pointer',
                      textAlign: 'left',
                      transition: 'background 0.12s ease'
                    }}
                    onMouseEnter={e => e.currentTarget.style.background = '#1e293b'}
                    onMouseLeave={e => e.currentTarget.style.background = 'transparent'}
                  >
                    <FolderOpen size={16} color="#34d399" />
                    <div>
                      <div style={{ color: '#34d399', fontWeight: 700 }}>Choose Dataset File...</div>
                      <div style={{ fontSize: 10, color: '#94a3b8', fontWeight: 400 }}>CSV, Excel (.xlsx), Parquet, JSON, SQLite</div>
                    </div>
                  </button>

                  <button
                    onClick={() => { setIsOpenMenuOpen(false); onOpenFolder?.(); }}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: 9,
                      padding: '8px 10px',
                      background: 'transparent',
                      border: 'none',
                      borderRadius: 6,
                      color: '#f8fafc',
                      fontSize: 12,
                      fontWeight: 600,
                      cursor: 'pointer',
                      textAlign: 'left',
                      transition: 'background 0.12s ease'
                    }}
                    onMouseEnter={e => e.currentTarget.style.background = '#1e293b'}
                    onMouseLeave={e => e.currentTarget.style.background = 'transparent'}
                  >
                    <Folder size={16} color="#38bdf8" />
                    <div>
                      <div style={{ color: '#38bdf8', fontWeight: 700 }}>Choose Folder / Directory...</div>
                      <div style={{ fontSize: 10, color: '#94a3b8', fontWeight: 400 }}>Auto-detects data file or reconciles folder</div>
                    </div>
                  </button>
                </div>
              )}
            </div>

            <button className="btn btn--ghost btn--sm" onClick={onOpenDbModal} title="Connect to Database (SQL/Cloud)">
              <Database size={13} />
              <span className="ribbon-action-label">Database</span>
            </button>
          </>
        )}

        {datasetLoaded && !isCollapsed && (
          <>
            <div className="ribbon__divider" style={{ height: 20 }} />
            <button
              className="btn btn--ghost btn--sm"
              onClick={onSaveFile}
              disabled={isSaving}
              title="Save / Export Dataset"
              style={{ color: '#10b981', fontWeight: 600 }}
            >
              <Save size={13} />
              <span className="ribbon-action-label">{isSaving ? 'Saving...' : 'Save'}</span>
            </button>
            {/* Undo/Redo buttons are hidden until Phase 8 historical state rollback is connected */}
            <div className="ribbon__divider" style={{ height: 20 }} />
            <button
              className="btn btn--sm btn--ghost"
              onClick={onOpenCodeInspector ? onOpenCodeInspector : () => onModuleChange?.('code')}
              title="Inspect generated Python & DuckDB SQL code"
              style={{ color: 'var(--accent)', borderColor: 'var(--border-accent)' }}
            >
              <Code2 size={13} />
              Code & SQL
            </button>
          </>
        )}

        {/* Feature 2: Collapse / Expand Ribbon Toggle Button */}
        <button
          className="btn btn--ghost btn--sm"
          onClick={onToggleCollapse}
          title={isCollapsed ? 'Expand Ribbon' : 'Collapse Ribbon (Maximize Workspace)'}
          style={{ padding: '3px 8px', marginLeft: 4 }}
        >
          {isCollapsed ? <ChevronDown size={14} /> : <ChevronUp size={14} />}
        </button>
      </div>
    </div>
  );
}
