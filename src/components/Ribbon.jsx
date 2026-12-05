import { useState, useRef, useEffect, useLayoutEffect, useCallback } from 'react';
import { createPortal } from 'react-dom';
import {
  Home, PlugZap, Eraser, Shuffle, BrainCircuit, BarChart3, LineChart,
  FolderOpen, Folder, Save, Code2, Database, Table, ChevronUp, ChevronDown, ShieldCheck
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
  const [menuPos, setMenuPos] = useState({ top: 0, left: 0 });
  const openButtonRef = useRef(null);
  const openMenuRef = useRef(null);
  const menuVisible = isOpenMenuOpen && !isCollapsed;

  const computeMenuPosition = useCallback(() => {
    const btnEl = openButtonRef.current;
    if (!btnEl) return null;
    const rect = btnEl.getBoundingClientRect();
    const menuEl = openMenuRef.current;
    const menuWidth = menuEl ? menuEl.offsetWidth : 260;
    const menuHeight = menuEl ? menuEl.offsetHeight : 112;
    const margin = 8;
    const gap = 4;

    const maxLeft = Math.max(margin, window.innerWidth - menuWidth - margin);
    const left = Math.min(Math.max(margin, rect.left), maxLeft);

    let top = rect.bottom + gap;
    const maxTop = Math.max(margin, window.innerHeight - menuHeight - margin);
    if (top + menuHeight > window.innerHeight - margin) {
      const aboveTop = rect.top - gap - menuHeight;
      top = aboveTop >= margin ? aboveTop : maxTop;
    }

    return { top, left };
  }, []);

  useLayoutEffect(() => {
    if (!menuVisible) return;
    const syncPosition = () => {
      const nextPos = computeMenuPosition();
      if (!nextPos) return;
      setMenuPos((prev) => (prev.top === nextPos.top && prev.left === nextPos.left ? prev : nextPos));
    };
    syncPosition();
    window.addEventListener('resize', syncPosition);
    window.addEventListener('scroll', syncPosition, true);
    return () => {
      window.removeEventListener('resize', syncPosition);
      window.removeEventListener('scroll', syncPosition, true);
    };
  }, [menuVisible, computeMenuPosition]);

  useEffect(() => {
    if (!menuVisible) return;
    const handleClickOutside = (e) => {
      const clickedButton = openButtonRef.current?.contains(e.target);
      const clickedMenu = openMenuRef.current?.contains(e.target);
      if (!clickedButton && !clickedMenu) {
        setIsOpenMenuOpen(false);
      }
    };
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') {
        setIsOpenMenuOpen(false);
        openButtonRef.current?.focus();
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [menuVisible]);

  const handleToggleOpenMenu = () => {
    if (!menuVisible && openButtonRef.current) {
      const nextPos = computeMenuPosition();
      if (nextPos) setMenuPos(nextPos);
    }
    setIsOpenMenuOpen((prev) => !prev);
  };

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
          const isActive = activeModule === tab.id || (tab.id === 'reports' && activeModule === 'report');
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
            <div style={{ position: 'relative' }}>
              <button
                ref={openButtonRef}
                type="button"
                className="btn btn--ghost btn--sm"
                onClick={handleToggleOpenMenu}
                aria-haspopup="menu"
                aria-expanded={menuVisible}
                title="Open Dataset File or Folder (Ctrl+O)"
                style={{
                  color: 'var(--accent)',
                  fontWeight: 700,
                  display: 'flex',
                  alignItems: 'center',
                  gap: 5,
                  background: menuVisible ? 'rgba(16, 185, 129, 0.15)' : 'transparent',
                  border: menuVisible ? '1px solid rgba(52, 211, 153, 0.4)' : undefined
                }}
              >
                <FolderOpen size={13} color="var(--accent)" />
                <span className="ribbon-action-label">Open Data</span>
                <ChevronDown size={11} style={{ transform: menuVisible ? 'rotate(180deg)' : 'none', transition: 'transform 0.15s ease' }} />
              </button>

              {menuVisible && typeof document !== 'undefined' && createPortal(
                <div
                  ref={openMenuRef}
                  role="menu"
                  aria-label="Open Data"
                  style={{
                    position: 'fixed',
                    top: menuPos.top,
                    left: menuPos.left,
                    background: '#0d131f',
                    border: '1px solid #1e293b',
                    borderRadius: 8,
                    boxShadow: '0 8px 24px rgba(0,0,0,0.6)',
                    padding: 5,
                    minWidth: 'min(260px, calc(100vw - 16px))',
                    maxWidth: 'calc(100vw - 16px)',
                    zIndex: 9999,
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 2,
                    WebkitAppRegion: 'no-drag'
                  }}
                >
                  <button
                    type="button"
                    role="menuitem"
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
                    type="button"
                    role="menuitem"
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
                </div>,
                document.body
              )}
            </div>

            <button className="btn btn--ghost btn--sm" onClick={onOpenDbModal} title="Connect to Database (SQL/Cloud)">
              <Database size={13} />
              <span className="ribbon-action-label">Database</span>
            </button>

            <button
              className="btn btn--ghost btn--sm"
              onClick={() => onOpenReceiptModal?.()}
              title="Inspect Cryptographic Audit Receipts (HMAC-SHA256)"
            >
              <ShieldCheck size={13} color="#34d399" />
              <span className="ribbon-action-label">Audit Receipts</span>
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
          onClick={() => {
            setIsOpenMenuOpen(false);
            onToggleCollapse?.();
          }}
          title={isCollapsed ? 'Expand Ribbon' : 'Collapse Ribbon (Maximize Workspace)'}
          style={{ padding: '3px 8px', marginLeft: 4 }}
        >
          {isCollapsed ? <ChevronDown size={14} /> : <ChevronUp size={14} />}
        </button>
      </div>
    </div>
  );
}
