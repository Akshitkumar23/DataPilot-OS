import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ZoomIn, ZoomOut, RotateCcw, Eye, EyeOff, Image, BarChart2,
  Maximize2, Copy, Check, Activity
} from 'lucide-react';
import EChartsCanvas from './output/EChartsCanvas';
import { copyImageToClipboard } from '../utils/imageClipboard';

const EXTENDED_PLOTLY_TYPES = new Set([
  'pie',
  'box',
  'boxplot',
  'heatmap',
  'violin',
  'treemap',
  'sankey',
  'graph',
  'funnel',
  'gauge',
  'radar',
  'scatterpolar',
  'parallel',
  'candlestick',
]);

const BASIC_SVG_TYPES = new Set(['', 'bar', 'histogram', 'scatter', 'line']);

const PALETTE = [
  '#38bdf8', // sky blue
  '#10b981', // emerald
  '#f59e0b', // amber
  '#a855f7', // purple
  '#ec4899', // pink
  '#6366f1', // indigo
  '#06b6d4', // cyan
  '#f97316', // orange
];

function binRawHistogram(rawX) {
  const nums = (Array.isArray(rawX) ? rawX : []).map(Number).filter((v) => Number.isFinite(v));
  if (nums.length === 0) return { x: [], y: [] };
  let min = nums[0];
  let max = nums[0];
  for (const v of nums) {
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (min === max) return { x: [String(min)], y: [nums.length] };
  const binCount = Math.min(20, Math.max(5, Math.ceil(Math.log2(nums.length) + 1)));
  const step = (max - min) / binCount;
  const counts = new Array(binCount).fill(0);
  for (const v of nums) {
    const idx = Math.min(binCount - 1, Math.max(0, Math.floor((v - min) / step)));
    counts[idx] += 1;
  }
  const fmt = (n) => (Math.abs(n) >= 1000 ? n.toFixed(0) : Number(n.toFixed(2)).toString());
  const labels = counts.map((_, i) => `${fmt(min + i * step)}–${fmt(min + (i + 1) * step)}`);
  return { x: labels, y: counts };
}

function resolveDefaultMode({ hasBasicSvg, hasEcharts, fallbackImage }) {
  if (hasBasicSvg) return 'interactive';
  if (hasEcharts) return 'echarts';
  if (fallbackImage) return 'image';
  return 'image';
}

/**
 * DataPilot OS — Professional Interactive Chart Component.
 * Supports:
 * - Interactive SVG Vector mode (preserving .interactive-chart-svg / .chart-bar-rect / .chart-point-circle hooks)
 * - Offline Apache ECharts mode (15+ chart families, ResizeObserver, PNG export)
 * - Static Matplotlib PNG fallback mode
 */
export default function InteractiveChart({
  spec,
  echartsOption,
  fallbackImage,
  title,
  height = 300,
  onZoomImage
}) {
  const [hiddenSeries, setHiddenSeries] = useState(new Set());
  const [hoveredPoint, setHoveredPoint] = useState(null);
  const [zoomLevel, setZoomLevel] = useState(1);
  const [copied, setCopied] = useState(false);
  const containerRef = useRef(null);

  const rawTraces = useMemo(() => {
    if (!spec || !Array.isArray(spec.data)) return [];
    return spec.data.filter((t) => t && typeof t === 'object');
  }, [spec]);

  const hasExtendedTrace = useMemo(() => {
    return rawTraces.some((t) => EXTENDED_PLOTLY_TYPES.has(String(t.type || '').toLowerCase()));
  }, [rawTraces]);

  const hasBasicSvg = useMemo(() => {
    return rawTraces.length > 0 && !hasExtendedTrace && rawTraces.every((t) => BASIC_SVG_TYPES.has(String(t.type || '').toLowerCase()));
  }, [rawTraces, hasExtendedTrace]);

  const hasEcharts = useMemo(() => {
    return Boolean(echartsOption && typeof echartsOption === 'object' && !Array.isArray(echartsOption)) || rawTraces.length > 0;
  }, [echartsOption, rawTraces]);

  const [viewMode, setViewMode] = useState(() =>
    resolveDefaultMode({ hasBasicSvg, hasEcharts, fallbackImage })
  );

  useEffect(() => {
    setViewMode((prev) => {
      if (prev === 'interactive' && hasBasicSvg) return prev;
      if (prev === 'echarts' && hasEcharts && !hasBasicSvg) return prev;
      if (prev === 'image' && fallbackImage && !hasBasicSvg && !hasEcharts) return prev;
      return resolveDefaultMode({ hasBasicSvg, hasEcharts, fallbackImage });
    });
    setHiddenSeries(new Set());
    setHoveredPoint(null);
    setZoomLevel(1);
  }, [spec, echartsOption, fallbackImage, hasBasicSvg, hasEcharts]);

  const traces = useMemo(() => {
    return rawTraces.map((trace, idx) => {
      const tType = String(trace.type || 'scatter').toLowerCase();
      const color = trace.marker?.color || trace.line?.color || PALETTE[idx % PALETTE.length];
      let nextTrace = trace;
      if (tType === 'histogram' && !Array.isArray(trace.y) && Array.isArray(trace.x)) {
        const binned = binRawHistogram(trace.x);
        nextTrace = { ...trace, x: binned.x, y: binned.y };
      }
      return {
        ...nextTrace,
        id: trace.name || `Series ${idx + 1}`,
        color: typeof color === 'string' ? color : PALETTE[idx % PALETTE.length]
      };
    });
  }, [rawTraces]);

  const visibleTraces = useMemo(() => {
    return traces.filter(t => !hiddenSeries.has(t.id));
  }, [traces, hiddenSeries]);

  const maxSeriesLength = useMemo(() => {
    return Math.max(0, ...visibleTraces.map(t => (Array.isArray(t.x) ? t.x.length : 0)));
  }, [visibleTraces]);

  const isDownsampled = maxSeriesLength > 1000;

  // Compute bounding boxes for numeric coordinates
  const bounds = useMemo(() => {
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    let isCategoricalX = false;
    const catLabels = [];

    visibleTraces.forEach(t => {
      const xVals = Array.isArray(t.x) ? t.x : [];
      const yVals = Array.isArray(t.y) ? t.y : [];

      if (xVals.length > 0 && typeof xVals[0] === 'string' && isNaN(Number(xVals[0]))) {
        isCategoricalX = true;
        xVals.forEach(c => {
          if (!catLabels.includes(c)) catLabels.push(c);
        });
      } else {
        xVals.forEach(v => {
          const num = Number(v);
          if (Number.isFinite(num)) {
            if (num < minX) minX = num;
            if (num > maxX) maxX = num;
          }
        });
      }

      yVals.forEach(v => {
        const num = Number(v);
        if (Number.isFinite(num)) {
          if (num < minY) minY = num;
          if (num > maxY) maxY = num;
        }
      });
    });

    if (minX === Infinity) { minX = 0; maxX = 1; }
    if (minY === Infinity) { minY = 0; maxY = 1; }
    if (minX === maxX) { minX -= 1; maxX += 1; }
    if (minY === maxY) { minY -= 1; maxY += 1; }

    const padY = (maxY - minY) * 0.08 || 1;
    const padX = (maxX - minX) * 0.05 || 1;

    return {
      minX: minX - padX,
      maxX: maxX + padX,
      minY: Math.min(0, minY - padY),
      maxY: maxY + padY,
      isCategoricalX,
      catLabels
    };
  }, [visibleTraces]);

  // Dimensions
  const svgWidth = 600;
  const svgHeight = height;
  const margin = { top: 25, right: 30, bottom: 40, left: 55 };
  const plotWidth = svgWidth - margin.left - margin.right;
  const plotHeight = svgHeight - margin.top - margin.bottom;

  const scaleX = useCallback((x) => {
    if (bounds.isCategoricalX) {
      const idx = bounds.catLabels.indexOf(x);
      const step = plotWidth / Math.max(1, bounds.catLabels.length);
      return margin.left + idx * step + step / 2;
    }
    const ratio = (Number(x) - bounds.minX) / (bounds.maxX - bounds.minX);
    return margin.left + ratio * plotWidth;
  }, [bounds, margin.left, plotWidth]);

  const scaleY = useCallback((y) => {
    const ratio = (Number(y) - bounds.minY) / (bounds.maxY - bounds.minY);
    return margin.top + plotHeight - ratio * plotHeight;
  }, [bounds, margin.top, plotHeight]);

  const xTicks = useMemo(() => {
    if (bounds.isCategoricalX) {
      return bounds.catLabels.slice(0, 10).map((label) => ({
        val: label,
        x: scaleX(label)
      }));
    }
    const count = 5;
    const step = (bounds.maxX - bounds.minX) / count;
    return Array.from({ length: count + 1 }, (_, i) => {
      const val = bounds.minX + i * step;
      return { val: val.toFixed(1), x: scaleX(val) };
    });
  }, [bounds, scaleX]);

  const yTicks = useMemo(() => {
    const count = 5;
    const step = (bounds.maxY - bounds.minY) / count;
    return Array.from({ length: count + 1 }, (_, i) => {
      const val = bounds.minY + i * step;
      return { val: val >= 1000 ? val.toFixed(0) : val.toFixed(1), y: scaleY(val) };
    });
  }, [bounds, scaleY]);

  const resolvedTitle =
    title ||
    spec?.layout?.title?.text ||
    (typeof spec?.layout?.title === 'string' ? spec.layout.title : null) ||
    echartsOption?.title?.text ||
    'Interactive Chart';

  const toggleSeries = (id) => {
    const next = new Set(hiddenSeries);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    setHiddenSeries(next);
  };

  const handleCopy = async () => {
    if (!fallbackImage) return;
    try {
      await copyImageToClipboard(fallbackImage);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setCopied(false);
    }
  };

  const modeSwitchButtons = (currentMode) => (
    <>
      {hasBasicSvg && currentMode !== 'interactive' && (
        <button
          type="button"
          onClick={() => setViewMode('interactive')}
          style={{ background: '#1e293b', color: '#38bdf8', border: '1px solid #334155', borderRadius: 4, padding: '2px 8px', fontSize: 10, cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 4 }}
          title="Switch to Interactive Vector SVG Chart"
        >
          <BarChart2 size={11} /> Vector SVG
        </button>
      )}
      {hasEcharts && currentMode !== 'echarts' && (
        <button
          type="button"
          onClick={() => setViewMode('echarts')}
          style={{ background: '#1e293b', color: '#38bdf8', border: '1px solid #334155', borderRadius: 4, padding: '2px 8px', fontSize: 10, cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 4 }}
          title="Switch to Apache ECharts View"
        >
          <Activity size={11} /> ECharts View
        </button>
      )}
      {fallbackImage && currentMode !== 'image' && (
        <button
          type="button"
          onClick={() => setViewMode('image')}
          style={{ background: '#1e293b', color: '#e2e8f0', border: '1px solid #334155', borderRadius: 4, padding: '2px 8px', fontSize: 10, cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 4 }}
          title="Switch to Matplotlib Static Image View"
        >
          <Image size={11} /> Static PNG
        </button>
      )}
    </>
  );

  // Mode 1: Apache ECharts Canvas
  if (viewMode === 'echarts' && hasEcharts) {
    return (
      <div
        ref={containerRef}
        data-testid="interactive-chart-container"
        className="interactive-chart-container"
        style={{ background: '#0c101d', border: '1px solid #1e293b', borderRadius: 8, padding: 12, display: 'flex', flexDirection: 'column', gap: 10, position: 'relative' }}
      >
        <EChartsCanvas
          option={echartsOption}
          spec={spec}
          title={resolvedTitle}
          height={height}
          onZoomImage={onZoomImage}
          embedded
          showHeader
          headerExtra={modeSwitchButtons('echarts')}
        />
      </div>
    );
  }

  // Mode 2: Static Image Fallback (or empty)
  if (!hasBasicSvg || viewMode === 'image') {
    return (
      <div
        ref={containerRef}
        data-testid="interactive-chart-container"
        className="interactive-chart-container"
        style={{ background: '#0c101d', border: '1px solid #1e293b', borderRadius: 8, padding: 12, display: 'flex', flexDirection: 'column', gap: 10 }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 6 }}>
          <span style={{ fontSize: 12, fontWeight: 700, color: '#38bdf8', display: 'flex', alignItems: 'center', gap: 6 }}>
            <BarChart2 size={14} color="#38bdf8" />
            {resolvedTitle || 'Visual Analysis Plot'}
          </span>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            {modeSwitchButtons('image')}
            {fallbackImage && (
              <>
                <button
                  type="button"
                  onClick={handleCopy}
                  style={{ background: '#1e293b', color: '#e2e8f0', border: '1px solid #334155', borderRadius: 4, padding: '2px 8px', fontSize: 10, cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 4 }}
                  title="Copy PNG to Clipboard"
                >
                  {copied ? <Check size={11} color="#4ade80" /> : <Copy size={11} />} {copied ? 'Copied' : 'Copy'}
                </button>
                <button
                  type="button"
                  onClick={() => onZoomImage && onZoomImage(fallbackImage)}
                  style={{ background: '#1e293b', color: '#38bdf8', border: '1px solid #334155', borderRadius: 4, padding: '2px 8px', fontSize: 10, cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 4 }}
                  title="Inspect Fullscreen"
                >
                  <Maximize2 size={11} /> Zoom
                </button>
              </>
            )}
          </div>
        </div>
        {fallbackImage ? (
          <img
            src={fallbackImage}
            alt={resolvedTitle || 'Chart'}
            style={{ width: '100%', maxHeight: height, objectFit: 'contain', borderRadius: 4, cursor: onZoomImage ? 'zoom-in' : 'default' }}
            onClick={() => onZoomImage && onZoomImage(fallbackImage)}
          />
        ) : (
          <div style={{ padding: 30, textAlign: 'center', color: '#64748b', fontSize: 12 }}>
            No visual chart generated.
          </div>
        )}
      </div>
    );
  }

  // Mode 3: Interactive SVG Vector Mode (preserves Playwright hooks & applies zoomLevel)
  const scaledHeight = Math.round(height * zoomLevel);
  const scaledWidthPct = `${Math.round(zoomLevel * 100)}%`;

  return (
    <div ref={containerRef} data-testid="interactive-chart-container" className="interactive-chart-container" style={{ background: '#0c101d', border: '1px solid #1e293b', borderRadius: 8, padding: 12, display: 'flex', flexDirection: 'column', gap: 10, position: 'relative' }}>
      {/* Header bar with controls */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
        <span style={{ fontSize: 12, fontWeight: 700, color: '#38bdf8', display: 'flex', alignItems: 'center', gap: 6 }}>
          <BarChart2 size={14} color="#38bdf8" />
          {resolvedTitle || 'Interactive Vector Plot'}
        </span>

        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
          {/* Zoom controls */}
          <button
            type="button"
            onClick={() => setZoomLevel(prev => Number(Math.min(2.0, prev + 0.2).toFixed(2)))}
            style={{ background: '#1e293b', color: '#94a3b8', border: '1px solid #334155', borderRadius: 3, padding: '2px 6px', fontSize: 10, cursor: 'pointer' }}
            title="Zoom In"
          >
            <ZoomIn size={12} />
          </button>
          <button
            type="button"
            onClick={() => setZoomLevel(prev => Number(Math.max(0.6, prev - 0.2).toFixed(2)))}
            style={{ background: '#1e293b', color: '#94a3b8', border: '1px solid #334155', borderRadius: 3, padding: '2px 6px', fontSize: 10, cursor: 'pointer' }}
            title="Zoom Out"
          >
            <ZoomOut size={12} />
          </button>
          {zoomLevel !== 1 && (
            <span style={{ fontSize: 10, color: '#7dd3fc', fontFamily: 'monospace' }}>
              {Math.round(zoomLevel * 100)}%
            </span>
          )}
          <button
            type="button"
            onClick={() => { setZoomLevel(1); setHiddenSeries(new Set()); }}
            style={{ background: '#1e293b', color: '#94a3b8', border: '1px solid #334155', borderRadius: 3, padding: '2px 6px', fontSize: 10, cursor: 'pointer' }}
            title="Reset Chart View"
          >
            <RotateCcw size={12} />
          </button>

          {modeSwitchButtons('interactive')}
        </div>
      </div>

      {/* Downsampling / Large Series Disclosure */}
      {isDownsampled && (
        <div style={{
          display: 'flex',
          alignItems: 'center',
          gap: 6,
          background: 'rgba(56, 189, 248, 0.08)',
          border: '1px solid rgba(56, 189, 248, 0.2)',
          borderRadius: 4,
          padding: '4px 8px',
          fontSize: 10,
          color: '#7dd3fc'
        }}>
          <span>ℹ️</span>
          <span>
            <strong>Large Series Disclosure:</strong> Displaying {Math.min(1000, maxSeriesLength).toLocaleString()} representative points from {maxSeriesLength.toLocaleString()} total observations for responsive interaction. All {maxSeriesLength.toLocaleString()} rows are preserved in the result table.
          </span>
        </div>
      )}

      {/* Interactive Legend Bar */}
      {traces.length > 1 && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, padding: '4px 8px', background: '#090d16', borderRadius: 4, border: '1px solid #1e293b' }}>
          {traces.map(t => {
            const isHidden = hiddenSeries.has(t.id);
            return (
              <button
                type="button"
                key={t.id}
                onClick={() => toggleSeries(t.id)}
                style={{
                  background: isHidden ? 'transparent' : 'rgba(30, 41, 59, 0.6)',
                  border: isHidden ? '1px dashed #334155' : `1px solid ${t.color}`,
                  borderRadius: 3,
                  padding: '2px 8px',
                  display: 'flex',
                  alignItems: 'center',
                  gap: 5,
                  fontSize: 10,
                  color: isHidden ? '#64748b' : '#f8fafc',
                  cursor: 'pointer',
                  opacity: isHidden ? 0.5 : 1
                }}
              >
                <span style={{ width: 8, height: 8, borderRadius: '50%', background: isHidden ? '#64748b' : t.color }} />
                <span>{t.id}</span>
                {isHidden ? <EyeOff size={10} color="#64748b" /> : <Eye size={10} color="#94a3b8" />}
              </button>
            );
          })}
        </div>
      )}

      {/* SVG Vector Canvas */}
      <div
        style={{
          overflow: zoomLevel > 1 ? 'auto' : 'hidden',
          position: 'relative',
          width: '100%',
          minHeight: height,
          maxHeight: Math.round(height * 1.8)
        }}
      >
        <svg
          data-testid="interactive-chart-svg"
          className="interactive-chart-svg"
          viewBox={`0 0 ${svgWidth} ${svgHeight}`}
          style={{
            width: scaledWidthPct,
            height: scaledHeight,
            display: 'block',
            margin: zoomLevel < 1 ? '0 auto' : undefined
          }}
          onMouseLeave={() => setHoveredPoint(null)}
        >
          {/* Grid lines */}
          {yTicks.map((tick, idx) => (
            <g key={idx}>
              <line
                x1={margin.left}
                y1={tick.y}
                x2={margin.left + plotWidth}
                y2={tick.y}
                stroke="#1e293b"
                strokeDasharray="2,2"
                strokeWidth={1}
              />
              <text
                x={margin.left - 8}
                y={tick.y + 3}
                fill="#64748b"
                fontSize={9}
                textAnchor="end"
                fontFamily="monospace"
              >
                {tick.val}
              </text>
            </g>
          ))}

          {xTicks.map((tick, idx) => (
            <g key={idx}>
              <line
                x1={tick.x}
                y1={margin.top}
                x2={tick.x}
                y2={margin.top + plotHeight}
                stroke="#1e293b"
                strokeDasharray="2,2"
                strokeWidth={1}
              />
              <text
                x={tick.x}
                y={margin.top + plotHeight + 14}
                fill="#64748b"
                fontSize={9}
                textAnchor="middle"
                fontFamily="monospace"
              >
                {tick.val}
              </text>
            </g>
          ))}

          {/* Axes */}
          <line
            x1={margin.left}
            y1={margin.top + plotHeight}
            x2={margin.left + plotWidth}
            y2={margin.top + plotHeight}
            stroke="#334155"
            strokeWidth={1.5}
          />
          <line
            x1={margin.left}
            y1={margin.top}
            x2={margin.left}
            y2={margin.top + plotHeight}
            stroke="#334155"
            strokeWidth={1.5}
          />

          {/* Axis Labels */}
          {spec.layout?.xaxis?.title && (
            <text
              x={margin.left + plotWidth / 2}
              y={svgHeight - 4}
              fill="#94a3b8"
              fontSize={10}
              fontWeight={600}
              textAnchor="middle"
            >
              {typeof spec.layout.xaxis.title === 'string' ? spec.layout.xaxis.title : spec.layout.xaxis.title.text}
            </text>
          )}

          {spec.layout?.yaxis?.title && (
            <text
              x={14}
              y={margin.top + plotHeight / 2}
              fill="#94a3b8"
              fontSize={10}
              fontWeight={600}
              textAnchor="middle"
              transform={`rotate(-90, 14, ${margin.top + plotHeight / 2})`}
            >
              {typeof spec.layout.yaxis.title === 'string' ? spec.layout.yaxis.title : spec.layout.yaxis.title.text}
            </text>
          )}

          {/* Traces */}
          {visibleTraces.map((trace, tIdx) => {
            const xVals = Array.isArray(trace.x) ? trace.x : [];
            const yVals = Array.isArray(trace.y) ? trace.y : [];
            const traceType = String(trace.type || 'scatter').toLowerCase();

            // Bars
            if (traceType === 'bar' || traceType === 'histogram') {
              const barWidth = Math.max(3, (plotWidth / Math.max(1, xVals.length)) * 0.7);
              return (
                <g key={tIdx}>
                  {xVals.map((x, i) => {
                    const y = yVals[i] !== undefined ? yVals[i] : 0;
                    const px = scaleX(x) - barWidth / 2;
                    const py = scaleY(y);
                    const zeroY = scaleY(0);
                    const h = Math.max(2, Math.abs(zeroY - py));
                    const topY = Math.min(py, zeroY);

                    return (
                      <rect
                        key={i}
                        data-testid="chart-bar"
                        className="chart-bar-rect"
                        x={px}
                        y={topY}
                        width={barWidth}
                        height={h}
                        fill={trace.color}
                        opacity={0.85}
                        rx={2}
                        onMouseEnter={() => setHoveredPoint({ x, y, series: trace.id, color: trace.color })}
                      />
                    );
                  })}
                </g>
              );
            }

            // Scatter / Line
            if (traceType === 'scatter' || traceType === 'line') {
              const stride = xVals.length > 1000 ? Math.ceil(xVals.length / 1000) : 1;
              const sampledIndices = [];
              for (let i = 0; i < xVals.length; i += stride) {
                sampledIndices.push(i);
              }
              if (sampledIndices.length > 0 && sampledIndices[sampledIndices.length - 1] !== xVals.length - 1) {
                sampledIndices.push(xVals.length - 1);
              }

              const points = sampledIndices.map(i => ({
                x: xVals[i],
                y: yVals[i],
                px: scaleX(xVals[i]),
                py: scaleY(yVals[i])
              })).filter(p => Number.isFinite(p.px) && Number.isFinite(p.py));

              const explicitLines = trace.mode && trace.mode.includes('lines');
              const explicitMarkers = trace.mode && trace.mode.includes('markers');

              const isLine = traceType === 'line' || explicitLines || (!trace.mode && !bounds.isCategoricalX);
              const isMarkers = explicitMarkers || (!trace.mode && traceType !== 'line') || points.length < 100 || bounds.isCategoricalX;

              const pathData = (isLine && points.length > 1)
                ? points.map((p, i) => (i === 0 ? `M ${p.px} ${p.py}` : `L ${p.px} ${p.py}`)).join(' ')
                : '';

              return (
                <g key={tIdx}>
                  {trace.lower_ci && trace.upper_ci && (
                    <polygon
                      points={[
                        ...points.map((p, idx) => `${p.px},${scaleY(trace.lower_ci[idx])}`),
                        ...points.slice().reverse().map((p, idx) => `${p.px},${scaleY(trace.upper_ci[points.length - 1 - idx])}`)
                      ].join(' ')}
                      fill={trace.color}
                      opacity={0.15}
                    />
                  )}

                  {isLine && pathData && (
                    <path
                      d={pathData}
                      fill="none"
                      stroke={trace.color}
                      strokeWidth={2}
                      strokeLinejoin="round"
                      strokeLinecap="round"
                    />
                  )}

                  {isMarkers && points.map((p, i) => (
                    <circle
                      key={i}
                      data-testid="chart-point"
                      className="chart-point-circle"
                      cx={p.px}
                      cy={p.py}
                      r={hoveredPoint?.x === p.x && hoveredPoint?.series === trace.id ? 5 : 3}
                      fill={trace.color}
                      stroke="#0f172a"
                      strokeWidth={1}
                      style={{ cursor: 'pointer', transition: 'r 0.1s ease' }}
                      onMouseEnter={() => setHoveredPoint({ x: p.x, y: p.y, series: trace.id, color: trace.color })}
                    />
                  ))}
                </g>
              );
            }

            return null;
          })}
        </svg>

        {/* Hover Tooltip Overlay */}
        {hoveredPoint && (
          <div style={{
            position: 'absolute',
            top: 8,
            right: 8,
            background: 'rgba(15, 23, 42, 0.95)',
            border: `1px solid ${hoveredPoint.color || '#38bdf8'}`,
            borderRadius: 6,
            padding: '6px 10px',
            fontSize: 11,
            color: '#f8fafc',
            boxShadow: '0 4px 12px rgba(0, 0, 0, 0.4)',
            pointerEvents: 'none',
            display: 'flex',
            flexDirection: 'column',
            gap: 2,
            zIndex: 10
          }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 700, color: hoveredPoint.color || '#38bdf8' }}>
              <span style={{ width: 6, height: 6, borderRadius: '50%', background: hoveredPoint.color || '#38bdf8' }} />
              {hoveredPoint.series}
            </div>
            <div style={{ color: '#cbd5e1', fontFamily: 'monospace' }}>
              X: <span style={{ color: '#ffffff' }}>{String(hoveredPoint.x)}</span>
            </div>
            <div style={{ color: '#cbd5e1', fontFamily: 'monospace' }}>
              Y: <span style={{ color: '#ffffff' }}>{typeof hoveredPoint.y === 'number' ? hoveredPoint.y.toFixed(4) : String(hoveredPoint.y)}</span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
