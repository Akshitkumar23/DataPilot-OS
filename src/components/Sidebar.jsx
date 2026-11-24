import React from 'react';
import { Layers, GitBranch, History, Database, Sparkles, ChevronLeft, ChevronRight } from 'lucide-react';
import DatasetManager from './DatasetManager';
import AnalysisGraph from './AnalysisGraph';
import WorkflowHistory from './WorkflowHistory';

export default function Sidebar({
  activeTab = 'datasets',
  onTabChange,
  datasets = [],
  activeDatasetId,
  onConnect,
  onDisconnect,
  onSetActive,
  onRefresh,
  engineStatus,
  workflowState,
  onRefreshGraph,
  workflows = [],
  onLoadWorkflow,
  onDeleteWorkflow,
  isCollapsed = false,
  onToggleCollapse
}) {
  const tabs = [
    {
      id: 'datasets',
      label: 'Datasets',
      icon: Layers,
      badge: datasets.length > 0 ? datasets.length : null
    },
    {
      id: 'graph',
      label: 'Graph',
      icon: GitBranch,
      badge: workflowState?.graphState?.nodes?.length ? `${workflowState.graphState.nodes.length}` : null
    },
    {
      id: 'history',
      label: 'History',
      icon: History,
      badge: workflows?.length ? `${workflows.length}` : null
    }
  ];

  return (
    <div
      style={{
        width: isCollapsed ? 48 : 260,
        minWidth: isCollapsed ? 48 : 220,
        borderRight: '1px solid #1e293b',
        background: '#0b0f19',
        display: 'flex',
        flexDirection: 'column',
        flexShrink: 0,
        height: '100%',
        overflow: 'hidden',
        transition: 'width 0.2s ease, min-width 0.2s ease'
      }}
    >
      {/* Tab Navigation Header */}
      <div
        style={{
          display: 'flex',
          borderBottom: '1px solid #1e293b',
          background: '#0f172a',
          flexShrink: 0,
          alignItems: 'center'
        }}
      >
        {!isCollapsed ? (
          <>
            {tabs.map((t) => {
              const Icon = t.icon;
              const isActive = activeTab === t.id;
              return (
                <button
                  key={t.id}
                  onClick={() => onTabChange && onTabChange(t.id)}
                  title={t.label}
                  style={{
                    flex: 1,
                    padding: '9px 4px',
                    background: isActive ? '#0b0f19' : 'transparent',
                    border: 'none',
                    borderBottom: isActive ? '2px solid #38bdf8' : '2px solid transparent',
                    color: isActive ? '#38bdf8' : '#64748b',
                    fontSize: 11,
                    fontWeight: 700,
                    cursor: 'pointer',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    gap: 5,
                    transition: 'all 0.15s ease'
                  }}
                >
                  <Icon size={13} />
                  <span>{t.label}</span>
                  {t.badge && (
                    <span
                      style={{
                        fontSize: 9,
                        background: isActive ? '#0284c7' : '#334155',
                        color: '#fff',
                        padding: '0 4px',
                        borderRadius: '8px',
                        lineHeight: '13px'
                      }}
                    >
                      {t.badge}
                    </span>
                  )}
                </button>
              );
            })}
            {onToggleCollapse && (
              <button
                onClick={onToggleCollapse}
                title="Collapse Sidebar"
                style={{
                  background: 'transparent',
                  border: 'none',
                  color: '#64748b',
                  padding: '8px 6px',
                  cursor: 'pointer',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center'
                }}
              >
                <ChevronLeft size={14} />
              </button>
            )}
          </>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', width: '100%', alignItems: 'center' }}>
            {onToggleCollapse && (
              <button
                onClick={onToggleCollapse}
                title="Expand Sidebar"
                style={{
                  width: '100%',
                  background: '#1e293b',
                  border: 'none',
                  borderBottom: '1px solid #334155',
                  color: '#38bdf8',
                  padding: '9px 0',
                  cursor: 'pointer',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center'
                }}
              >
                <ChevronRight size={14} />
              </button>
            )}
          </div>
        )}
      </div>

      {/* Tab Panels */}
      {!isCollapsed ? (
        <div style={{ flex: 1, overflow: 'hidden', display: 'flex', flexDirection: 'column' }}>
          {activeTab === 'datasets' && (
            <DatasetManager
              datasets={datasets}
              activeDatasetId={activeDatasetId}
              onConnect={onConnect}
              onDisconnect={onDisconnect}
              onSetActive={onSetActive}
              onRefresh={onRefresh}
              engineStatus={engineStatus}
            />
          )}

          {activeTab === 'graph' && (
            <AnalysisGraph
              workflowId={workflowState?.graphState?.workflow_id}
              graphState={workflowState?.graphState}
              onRefreshState={onRefreshGraph}
            />
          )}

          {activeTab === 'history' && (
            <WorkflowHistory
              workflows={workflows}
              onLoadWorkflow={onLoadWorkflow}
              onDeleteWorkflow={onDeleteWorkflow}
            />
          )}
        </div>
      ) : (
        <div style={{ flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 10, paddingTop: 10 }}>
          {tabs.map((t) => {
            const Icon = t.icon;
            const isActive = activeTab === t.id;
            return (
              <button
                key={t.id}
                onClick={() => {
                  onTabChange?.(t.id);
                  onToggleCollapse?.();
                }}
                title={`${t.label} (Click to expand)`}
                style={{
                  width: 34,
                  height: 34,
                  borderRadius: 6,
                  background: isActive ? '#0284c7' : 'transparent',
                  border: 'none',
                  color: isActive ? '#fff' : '#64748b',
                  cursor: 'pointer',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  position: 'relative'
                }}
              >
                <Icon size={16} />
                {t.badge && (
                  <span
                    style={{
                      position: 'absolute',
                      top: 2,
                      right: 2,
                      width: 7,
                      height: 7,
                      borderRadius: '50%',
                      background: '#38bdf8'
                    }}
                  />
                )}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
