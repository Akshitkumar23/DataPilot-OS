import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as echarts from 'echarts/core';
import {
  BarChart,
  LineChart,
  ScatterChart,
  PieChart,
  BoxplotChart,
  HeatmapChart,
  RadarChart,
  FunnelChart,
  GaugeChart,
  TreemapChart,
  SankeyChart,
  GraphChart,
  ParallelChart,
  CandlestickChart,
} from 'echarts/charts';
import {
  GridComponent,
  TooltipComponent,
  LegendComponent,
  VisualMapComponent,
  DataZoomComponent,
  TitleComponent,
  DatasetComponent,
  PolarComponent,
  ParallelComponent,
  RadarComponent,
} from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import { BarChart2, Copy, Check, Download, Maximize2 } from 'lucide-react';
import { copyImageToClipboard } from '../../utils/imageClipboard';

echarts.use([
  BarChart,
  LineChart,
  ScatterChart,
  PieChart,
  BoxplotChart,
  HeatmapChart,
  RadarChart,
  FunnelChart,
  GaugeChart,
  TreemapChart,
  SankeyChart,
  GraphChart,
  ParallelChart,
  CandlestickChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  VisualMapComponent,
  DataZoomComponent,
  TitleComponent,
  DatasetComponent,
  PolarComponent,
  ParallelComponent,
  RadarComponent,
  CanvasRenderer,
]);

const DARK_PALETTE = [
  '#38bdf8',
  '#10b981',
  '#f59e0b',
  '#a855f7',
  '#ec4899',
  '#6366f1',
  '#06b6d4',
  '#f97316',
];

const BASE_TOOLTIP = {
  backgroundColor: '#0f172a',
  borderColor: '#334155',
  borderWidth: 1,
  textStyle: { color: '#f8fafc', fontSize: 11 },
};

const BASE_AXIS = {
  axisLine: { lineStyle: { color: '#334155' } },
  axisTick: { lineStyle: { color: '#334155' } },
  axisLabel: { color: '#94a3b8', fontSize: 10 },
  splitLine: { lineStyle: { color: '#1e293b', type: 'dashed' } },
  nameTextStyle: { color: '#94a3b8', fontSize: 10 },
};

function getLayoutTitle(spec) {
  const raw = spec?.layout?.title;
  if (typeof raw === 'string') return raw;
  if (raw && typeof raw === 'object' && typeof raw.text === 'string') return raw.text;
  return '';
}

function getAxisTitle(axis) {
  if (!axis) return '';
  if (typeof axis.title === 'string') return axis.title;
  if (axis.title && typeof axis.title === 'object' && typeof axis.title.text === 'string') {
    return axis.title.text;
  }
  return '';
}

function computeHistogramBins(rawValues) {
  const nums = (Array.isArray(rawValues) ? rawValues : [])
    .map(Number)
    .filter((v) => Number.isFinite(v));
  if (nums.length === 0) return { labels: [], counts: [] };
  let min = nums[0];
  let max = nums[0];
  for (const v of nums) {
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (min === max) {
    return { labels: [String(min)], counts: [nums.length] };
  }
  const binCount = Math.min(20, Math.max(5, Math.ceil(Math.log2(nums.length) + 1)));
  const step = (max - min) / binCount;
  const counts = new Array(binCount).fill(0);
  for (const v of nums) {
    const idx = Math.min(binCount - 1, Math.max(0, Math.floor((v - min) / step)));
    counts[idx] += 1;
  }
  const fmt = (n) => (Math.abs(n) >= 1000 ? n.toFixed(0) : Number(n.toFixed(2)).toString());
  const labels = counts.map((_, i) => `${fmt(min + i * step)}–${fmt(min + (i + 1) * step)}`);
  return { labels, counts };
}

function quantile(sorted, q) {
  if (sorted.length === 0) return 0;
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (sorted[base + 1] !== undefined) {
    return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
  }
  return sorted[base];
}

function summarizeBoxArray(values) {
  const sorted = (Array.isArray(values) ? values : [])
    .map(Number)
    .filter((v) => Number.isFinite(v))
    .sort((a, b) => a - b);
  if (sorted.length === 0) return [0, 0, 0, 0, 0];
  return [
    sorted[0],
    quantile(sorted, 0.25),
    quantile(sorted, 0.5),
    quantile(sorted, 0.75),
    sorted[sorted.length - 1],
  ];
}

function isNumericSeries(arr) {
  if (!Array.isArray(arr) || arr.length === 0) return false;
  let numericCount = 0;
  for (const item of arr) {
    if (item === null || item === undefined || item === '') continue;
    if (typeof item === 'number' && Number.isFinite(item)) {
      numericCount += 1;
    } else if (typeof item === 'string' && !Number.isNaN(Number(item.trim()))) {
      numericCount += 1;
    } else {
      return false;
    }
  }
  return numericCount > 0;
}

export function plotlySpecToEChartsOption(spec) {
  if (!spec || typeof spec !== 'object') return null;
  const traces = Array.isArray(spec.data) ? spec.data.filter((t) => t && typeof t === 'object') : [];
  if (traces.length === 0) return null;

  const titleText = getLayoutTitle(spec);
  const xTitle = getAxisTitle(spec.layout?.xaxis);
  const yTitle = getAxisTitle(spec.layout?.yaxis);
  const primaryType = String(traces[0]?.type || 'scatter').toLowerCase();

  const baseOption = {
    backgroundColor: 'transparent',
    color: DARK_PALETTE,
    tooltip: { ...BASE_TOOLTIP },
    ...(titleText
      ? {
          title: {
            text: titleText,
            left: 'center',
            top: 4,
            textStyle: { color: '#f8fafc', fontSize: 12, fontWeight: 700 },
          },
        }
      : {}),
  };

  if (primaryType === 'pie') {
    const t = traces[0];
    const labels = Array.isArray(t.labels) ? t.labels : (Array.isArray(t.x) ? t.x : []);
    const values = Array.isArray(t.values) ? t.values : (Array.isArray(t.y) ? t.y : []);
    const pieData = labels.map((lbl, idx) => ({
      name: String(lbl ?? `Item ${idx + 1}`),
      value: Number(values[idx] ?? 0),
    }));
    return {
      ...baseOption,
      tooltip: { ...BASE_TOOLTIP, trigger: 'item', formatter: '{b}: {c} ({d}%)' },
      legend: {
        orient: 'horizontal',
        bottom: 4,
        textStyle: { color: '#cbd5e1', fontSize: 10 },
      },
      series: [
        {
          name: t.name || titleText || 'Share',
          type: 'pie',
          radius: ['38%', '68%'],
          center: ['50%', '48%'],
          data: pieData,
          label: { color: '#e2e8f0', fontSize: 10 },
          itemStyle: { borderColor: '#090d16', borderWidth: 2 },
        },
      ],
    };
  }

  if (primaryType === 'heatmap') {
    const t = traces[0];
    const zMatrix = Array.isArray(t.z) ? t.z : [];
    const yLabels = Array.isArray(t.y) ? t.y.map(String) : zMatrix.map((_, idx) => String(idx));
    const maxCols = zMatrix.reduce((acc, row) => Math.max(acc, Array.isArray(row) ? row.length : 0), 0);
    const xLabels = Array.isArray(t.x)
      ? t.x.map(String)
      : Array.from({ length: maxCols }, (_, idx) => String(idx));

    const cells = [];
    let minVal = Infinity;
    let maxVal = -Infinity;
    zMatrix.forEach((row, rIdx) => {
      if (!Array.isArray(row)) return;
      row.forEach((rawVal, cIdx) => {
        const val = Number(rawVal);
        if (Number.isFinite(val)) {
          if (val < minVal) minVal = val;
          if (val > maxVal) maxVal = val;
          cells.push([cIdx, rIdx, val]);
        }
      });
    });
    if (minVal === Infinity) {
      minVal = 0;
      maxVal = 1;
    }
    if (minVal === maxVal) maxVal = minVal + 1;

    return {
      ...baseOption,
      tooltip: {
        ...BASE_TOOLTIP,
        position: 'top',
        formatter: (params) => {
          const [xi, yi, v] = params.value || [];
          return `${yLabels[yi] ?? yi} × ${xLabels[xi] ?? xi}: <b>${v}</b>`;
        },
      },
      grid: { top: titleText ? 38 : 18, bottom: 64, left: 68, right: 24, containLabel: true },
      xAxis: {
        ...BASE_AXIS,
        type: 'category',
        data: xLabels,
        name: xTitle,
        splitArea: { show: true },
      },
      yAxis: {
        ...BASE_AXIS,
        type: 'category',
        data: yLabels,
        name: yTitle,
        splitArea: { show: true },
      },
      visualMap: {
        min: minVal,
        max: maxVal,
        calculable: true,
        orient: 'horizontal',
        left: 'center',
        bottom: 4,
        itemWidth: 12,
        itemHeight: 110,
        textStyle: { color: '#94a3b8', fontSize: 10 },
        inRange: {
          color: ['#0f172a', '#0369a1', '#38bdf8', '#f59e0b'],
        },
      },
      series: [
        {
          name: t.name || 'Heatmap',
          type: 'heatmap',
          data: cells,
          label: {
            show: cells.length <= 120,
            color: '#f8fafc',
            fontSize: 9,
          },
        },
      ],
    };
  }

  if (primaryType === 'box' || primaryType === 'boxplot') {
    const categories = [];
    const boxRows = [];

    traces.forEach((t, idx) => {
      if (Array.isArray(t.box_data)) {
        t.box_data.forEach((row, rIdx) => {
          categories.push(String(t.x?.[rIdx] ?? t.name ?? `Group ${rIdx + 1}`));
          boxRows.push(row);
        });
        return;
      }
      if (Array.isArray(t.x) && Array.isArray(t.y) && t.x.length === t.y.length && !isNumericSeries(t.x)) {
        const grouped = new Map();
        t.x.forEach((cat, i) => {
          const key = String(cat ?? '(Missing)');
          if (!grouped.has(key)) grouped.set(key, []);
          grouped.get(key).push(t.y[i]);
        });
        grouped.forEach((vals, key) => {
          categories.push(key);
          boxRows.push(summarizeBoxArray(vals));
        });
      } else {
        const vals = Array.isArray(t.y) ? t.y : (Array.isArray(t.x) ? t.x : []);
        categories.push(String(t.name || `Group ${idx + 1}`));
        boxRows.push(summarizeBoxArray(vals));
      }
    });

    return {
      ...baseOption,
      tooltip: { ...BASE_TOOLTIP, trigger: 'item' },
      grid: { top: titleText ? 42 : 24, bottom: 44, left: 52, right: 24, containLabel: true },
      xAxis: { ...BASE_AXIS, type: 'category', data: categories, name: xTitle },
      yAxis: { ...BASE_AXIS, type: 'value', name: yTitle, scale: true },
      series: [
        {
          name: titleText || 'Distribution',
          type: 'boxplot',
          data: boxRows,
          itemStyle: {
            color: '#1e3a5f',
            borderColor: '#38bdf8',
            borderWidth: 1.5,
          },
        },
      ],
    };
  }

  if (primaryType === 'funnel') {
    const t = traces[0];
    const labels = Array.isArray(t.y) ? t.y : (Array.isArray(t.labels) ? t.labels : (Array.isArray(t.x) ? t.x : []));
    const values = Array.isArray(t.x) && Array.isArray(t.y) && isNumericSeries(t.x)
      ? t.x
      : (Array.isArray(t.values) ? t.values : (Array.isArray(t.y) ? t.y : []));
    const data = labels.map((lbl, idx) => ({
      name: String(lbl ?? `Stage ${idx + 1}`),
      value: Number(values[idx] ?? 0),
    }));
    return {
      ...baseOption,
      tooltip: { ...BASE_TOOLTIP, trigger: 'item', formatter: '{b}: {c}' },
      legend: { bottom: 4, textStyle: { color: '#cbd5e1', fontSize: 10 } },
      series: [
        {
          name: t.name || titleText || 'Funnel',
          type: 'funnel',
          left: '12%',
          top: titleText ? 42 : 20,
          bottom: 40,
          width: '76%',
          sort: 'descending',
          gap: 2,
          label: { show: true, position: 'inside', color: '#f8fafc', fontSize: 10 },
          data,
        },
      ],
    };
  }

  if (primaryType === 'treemap') {
    const t = traces[0];
    let treeData = [];
    if (Array.isArray(t.data) && t.data.length > 0 && typeof t.data[0] === 'object') {
      treeData = t.data;
    } else if (Array.isArray(t.labels)) {
      const values = Array.isArray(t.values) ? t.values : [];
      const parents = Array.isArray(t.parents) ? t.parents : [];
      const byName = new Map();
      t.labels.forEach((lbl, idx) => {
        byName.set(String(lbl), {
          name: String(lbl),
          value: Number(values[idx] ?? 1),
          children: [],
        });
      });
      t.labels.forEach((lbl, idx) => {
        const parentName = parents[idx] ? String(parents[idx]) : '';
        const node = byName.get(String(lbl));
        if (parentName && byName.has(parentName) && parentName !== String(lbl)) {
          byName.get(parentName).children.push(node);
        } else {
          treeData.push(node);
        }
      });
    } else {
      const labels = Array.isArray(t.x) ? t.x : [];
      const values = Array.isArray(t.y) ? t.y : [];
      treeData = labels.map((lbl, idx) => ({ name: String(lbl), value: Number(values[idx] ?? 0) }));
    }
    return {
      ...baseOption,
      tooltip: { ...BASE_TOOLTIP, trigger: 'item' },
      series: [
        {
          type: 'treemap',
          top: titleText ? 38 : 14,
          bottom: 14,
          left: 14,
          right: 14,
          roam: false,
          label: { show: true, color: '#f8fafc', fontSize: 11 },
          itemStyle: { borderColor: '#090d16', borderWidth: 1.5, gapWidth: 1 },
          data: treeData,
        },
      ],
    };
  }

  if (primaryType === 'radar' || primaryType === 'scatterpolar') {
    const first = traces[0];
    const theta = Array.isArray(first.theta)
      ? first.theta
      : (Array.isArray(first.indicators) ? first.indicators : []);
    const allVals = traces.flatMap((t) => (Array.isArray(t.r) ? t.r : (Array.isArray(t.values) ? t.values : [])).map(Number).filter(Number.isFinite));
    const maxVal = allVals.length > 0 ? Math.max(...allVals) * 1.15 : 100;
    const indicators = theta.map((item) =>
      typeof item === 'object' && item !== null
        ? item
        : { name: String(item), max: maxVal || 100 }
    );
    return {
      ...baseOption,
      tooltip: { ...BASE_TOOLTIP, trigger: 'item' },
      legend: { bottom: 4, textStyle: { color: '#cbd5e1', fontSize: 10 } },
      radar: {
        indicator: indicators.length > 0 ? indicators : [{ name: 'Metric', max: maxVal || 100 }],
        axisName: { color: '#94a3b8', fontSize: 10 },
        splitLine: { lineStyle: { color: '#1e293b' } },
        splitArea: { areaStyle: { color: ['rgba(15, 23, 42, 0.4)', 'rgba(9, 13, 22, 0.4)'] } },
        axisLine: { lineStyle: { color: '#334155' } },
      },
      series: [
        {
          type: 'radar',
          data: traces.map((t, idx) => ({
            name: t.name || `Series ${idx + 1}`,
            value: Array.isArray(t.r) ? t.r : (Array.isArray(t.values) ? t.values : []),
          })),
        },
      ],
    };
  }

  if (primaryType === 'candlestick') {
    const t = traces[0];
    const xLabels = Array.isArray(t.x) ? t.x.map(String) : [];
    const open = Array.isArray(t.open) ? t.open : [];
    const close = Array.isArray(t.close) ? t.close : [];
    const low = Array.isArray(t.low) ? t.low : [];
    const high = Array.isArray(t.high) ? t.high : [];
    const rows = xLabels.map((_, idx) => [
      Number(open[idx] ?? 0),
      Number(close[idx] ?? 0),
      Number(low[idx] ?? 0),
      Number(high[idx] ?? 0),
    ]);
    return {
      ...baseOption,
      tooltip: { ...BASE_TOOLTIP, trigger: 'axis' },
      grid: { top: titleText ? 42 : 24, bottom: 44, left: 52, right: 24, containLabel: true },
      xAxis: { ...BASE_AXIS, type: 'category', data: xLabels, name: xTitle },
      yAxis: { ...BASE_AXIS, type: 'value', scale: true, name: yTitle },
      dataZoom: xLabels.length > 20 ? [{ type: 'inside' }] : undefined,
      series: [
        {
          name: t.name || 'OHLC',
          type: 'candlestick',
          data: rows,
          itemStyle: {
            color: '#10b981',
            color0: '#ef4444',
            borderColor: '#10b981',
            borderColor0: '#ef4444',
          },
        },
      ],
    };
  }

  if (primaryType === 'sankey') {
    const t = traces[0];
    const labels = Array.isArray(t.node?.label) ? t.node.label : (Array.isArray(t.nodes) ? t.nodes : []);
    const nodes = labels.map((n) => (typeof n === 'object' ? n : { name: String(n) }));
    const links = Array.isArray(t.links)
      ? t.links
      : (Array.isArray(t.link?.source)
          ? t.link.source.map((srcIdx, i) => ({
              source: String(labels[srcIdx] ?? srcIdx),
              target: String(labels[t.link.target?.[i]] ?? t.link.target?.[i]),
              value: Number(t.link.value?.[i] ?? 1),
            }))
          : []);
    return {
      ...baseOption,
      tooltip: { ...BASE_TOOLTIP, trigger: 'item' },
      series: [
        {
          type: 'sankey',
          data: nodes,
          links,
          label: { color: '#e2e8f0', fontSize: 10 },
          lineStyle: { color: 'gradient', curveness: 0.5 },
        },
      ],
    };
  }

  if (primaryType === 'gauge') {
    const t = traces[0];
    const val = Number(t.value ?? t.y?.[0] ?? 0);
    return {
      ...baseOption,
      series: [
        {
          type: 'gauge',
          progress: { show: true, width: 12 },
          axisLine: { lineStyle: { width: 12, color: [[1, '#1e293b']] } },
          axisTick: { show: false },
          splitLine: { length: 10, lineStyle: { width: 2, color: '#64748b' } },
          axisLabel: { color: '#94a3b8', fontSize: 10 },
          detail: { valueAnimation: true, fontSize: 20, color: '#f8fafc' },
          data: [{ value: Number.isFinite(val) ? val : 0, name: t.name || titleText || '' }],
        },
      ],
    };
  }

  // Cartesian series: bar, histogram, scatter, line
  const isHistogramRaw = traces.some((t) => String(t.type || '').toLowerCase() === 'histogram' && !Array.isArray(t.y));
  if (isHistogramRaw) {
    const first = traces[0];
    const { labels, counts } = computeHistogramBins(first.x);
    return {
      ...baseOption,
      tooltip: { ...BASE_TOOLTIP, trigger: 'axis' },
      grid: { top: titleText ? 42 : 24, bottom: 44, left: 52, right: 24, containLabel: true },
      xAxis: { ...BASE_AXIS, type: 'category', data: labels, name: xTitle },
      yAxis: { ...BASE_AXIS, type: 'value', name: yTitle || 'Count' },
      series: [
        {
          name: first.name || 'count',
          type: 'bar',
          data: counts,
          barMaxWidth: 42,
          itemStyle: { color: first.marker?.color || '#38bdf8', borderRadius: [3, 3, 0, 0] },
        },
      ],
    };
  }

  const firstX = Array.isArray(traces[0]?.x) ? traces[0].x : [];
  const hasBar = traces.some((t) => {
    const tp = String(t.type || '').toLowerCase();
    return tp === 'bar' || tp === 'histogram';
  });
  const horizontalBar = hasBar && traces[0]?.orientation === 'h';
  const categoricalX = hasBar || !isNumericSeries(firstX);

  const categoryLabels = categoricalX
    ? Array.from(
        new Set(
          traces.flatMap((t) => {
            const vals = horizontalBar ? t.y : t.x;
            return Array.isArray(vals) ? vals.map(String) : [];
          })
        )
      )
    : [];

  const series = traces.map((trace, idx) => {
    const tType = String(trace.type || 'scatter').toLowerCase();
    const color =
      (typeof trace.marker?.color === 'string' && trace.marker.color) ||
      (typeof trace.line?.color === 'string' && trace.line.color) ||
      DARK_PALETTE[idx % DARK_PALETTE.length];
    const xVals = Array.isArray(trace.x) ? trace.x : [];
    const yVals = Array.isArray(trace.y) ? trace.y : [];

    if (tType === 'bar' || tType === 'histogram') {
      const catAxisVals = horizontalBar ? yVals : xVals;
      const numAxisVals = horizontalBar ? xVals : yVals;
      const mapByCat = new Map(catAxisVals.map((c, i) => [String(c), Number(numAxisVals[i] ?? 0)]));
      return {
        name: trace.name || `Series ${idx + 1}`,
        type: 'bar',
        barMaxWidth: 44,
        itemStyle: { color, borderRadius: horizontalBar ? [0, 3, 3, 0] : [3, 3, 0, 0] },
        data: categoryLabels.map((cat) => (mapByCat.has(cat) ? mapByCat.get(cat) : 0)),
      };
    }

    const mode = String(trace.mode || '').toLowerCase();
    const hasLines = mode.includes('lines') || (!mode && !categoricalX);
    const hasMarkers = mode.includes('markers') || !mode || xVals.length < 100;

    if (!hasLines && !categoricalX) {
      return {
        name: trace.name || `Series ${idx + 1}`,
        type: 'scatter',
        symbolSize: 7,
        itemStyle: { color },
        data: xVals.map((xv, i) => [Number(xv), Number(yVals[i])]).filter(([a, b]) => Number.isFinite(a) && Number.isFinite(b)),
      };
    }

    const data = categoricalX
      ? categoryLabels.map((cat) => {
          const pos = xVals.findIndex((xv) => String(xv) === cat);
          return pos >= 0 ? Number(yVals[pos]) : null;
        })
      : xVals
          .map((xv, i) => [Number(xv), Number(yVals[i])])
          .filter(([a, b]) => Number.isFinite(a) && Number.isFinite(b));

    return {
      name: trace.name || `Series ${idx + 1}`,
      type: 'line',
      showSymbol: hasMarkers,
      symbolSize: 5,
      lineStyle: { color, width: 2 },
      itemStyle: { color },
      data,
    };
  });

  const maxPoints = traces.reduce((acc, t) => Math.max(acc, Array.isArray(t.x) ? t.x.length : 0), 0);

  return {
    ...baseOption,
    tooltip: { ...BASE_TOOLTIP, trigger: hasBar ? 'axis' : 'item' },
    legend: traces.length > 1
      ? { top: titleText ? 26 : 4, textStyle: { color: '#cbd5e1', fontSize: 10 } }
      : undefined,
    grid: {
      top: (titleText ? 28 : 14) + (traces.length > 1 ? 26 : 8),
      bottom: 40,
      left: 52,
      right: 24,
      containLabel: true,
    },
    xAxis: horizontalBar
      ? { ...BASE_AXIS, type: 'value', name: xTitle }
      : categoricalX
        ? { ...BASE_AXIS, type: 'category', data: categoryLabels, name: xTitle }
        : { ...BASE_AXIS, type: 'value', scale: true, name: xTitle },
    yAxis: horizontalBar
      ? { ...BASE_AXIS, type: 'category', data: categoryLabels, name: yTitle }
      : { ...BASE_AXIS, type: 'value', scale: true, name: yTitle },
    dataZoom: maxPoints > 25 ? [{ type: 'inside' }] : undefined,
    series,
  };
}

export default function EChartsCanvas({
  option,
  spec,
  title,
  height = 300,
  onZoomImage,
  embedded = false,
  showHeader = true,
  headerExtra = null,
}) {
  const containerRef = useRef(null);
  const chartRef = useRef(null);
  const [copied, setCopied] = useState(false);
  const [chartError, setChartError] = useState('');

  const resolvedOption = useMemo(() => {
    if (option && typeof option === 'object' && !Array.isArray(option)) {
      return {
        backgroundColor: 'transparent',
        color: DARK_PALETTE,
        ...option,
        tooltip: { ...BASE_TOOLTIP, ...(option.tooltip || {}) },
      };
    }
    return plotlySpecToEChartsOption(spec);
  }, [option, spec]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !resolvedOption) return undefined;

    let chart = null;
    let ro = null;
    setChartError('');
    try {
      chart = echarts.init(el, null, { renderer: 'canvas' });
      chartRef.current = chart;
      chart.setOption(resolvedOption, { notMerge: true, lazyUpdate: false });
    } catch (err) {
      if (chart) chart.dispose();
      chartRef.current = null;
      setChartError(err?.message || 'Unable to render this chart specification.');
      return undefined;
    }

    if (typeof ResizeObserver !== 'undefined') {
      ro = new ResizeObserver(() => {
        if (!chart.isDisposed()) chart.resize();
      });
      ro.observe(el);
    }
    const onWinResize = () => {
      if (!chart.isDisposed()) chart.resize();
    };
    window.addEventListener('resize', onWinResize);

    return () => {
      window.removeEventListener('resize', onWinResize);
      if (ro) ro.disconnect();
      chart.dispose();
      if (chartRef.current === chart) {
        chartRef.current = null;
      }
    };
  }, [resolvedOption]);

  const exportPngDataUrl = () => {
    if (!chartRef.current) return null;
    try {
      return chartRef.current.getDataURL({
        type: 'png',
        pixelRatio: 2,
        backgroundColor: '#090d16',
      });
    } catch {
      return null;
    }
  };

  const handleCopyPng = async () => {
    const url = exportPngDataUrl();
    if (!url) return;
    try {
      await copyImageToClipboard(url);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const handleDownloadPng = () => {
    const url = exportPngDataUrl();
    if (!url) return;
    const link = document.createElement('a');
    link.href = url;
    const safeSlug = String(title || 'datapilot-chart')
      .toLowerCase()
      .replace(/[^a-z0-9_-]+/g, '-')
      .replace(/^-+|-+$/g, '') || 'datapilot-chart';
    link.download = `${safeSlug}.png`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const handleZoom = () => {
    const url = exportPngDataUrl();
    if (url && typeof onZoomImage === 'function') {
      onZoomImage(url);
    }
  };

  if (!resolvedOption) {
    return (
      <div
        data-testid="echarts-canvas-empty"
        style={{
          background: '#0c101d',
          border: '1px solid #1e293b',
          borderRadius: 8,
          padding: 20,
          textAlign: 'center',
          color: '#64748b',
          fontSize: 12,
        }}
      >
        No ECharts specification available.
      </div>
    );
  }

  if (chartError) {
    return (
      <div
        data-testid="echarts-canvas-error"
        role="alert"
        style={{
          background: 'rgba(239, 68, 68, 0.08)',
          border: '1px solid rgba(239, 68, 68, 0.35)',
          borderRadius: 8,
          padding: 14,
          color: '#fca5a5',
          fontSize: 12,
        }}
      >
        Chart could not be rendered: {chartError}
      </div>
    );
  }

  const displayTitle = title || resolvedOption?.title?.text || 'Interactive ECharts Visualization';

  return (
    <div
      data-testid="echarts-canvas-card"
      style={{
        background: embedded ? 'transparent' : '#0c101d',
        border: embedded ? 'none' : '1px solid #1e293b',
        borderRadius: embedded ? 0 : 8,
        padding: embedded ? 0 : 12,
        display: 'flex',
        flexDirection: 'column',
        gap: 8,
      }}
    >
      {showHeader && (
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            flexWrap: 'wrap',
            gap: 8,
          }}
        >
          <span
            style={{
              fontSize: 12,
              fontWeight: 700,
              color: '#38bdf8',
              display: 'flex',
              alignItems: 'center',
              gap: 6,
            }}
          >
            <BarChart2 size={14} color="#38bdf8" />
            {displayTitle}
          </span>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <button
              type="button"
              onClick={handleCopyPng}
              title="Copy chart as PNG"
              style={{
                background: '#1e293b',
                color: '#e2e8f0',
                border: '1px solid #334155',
                borderRadius: 4,
                padding: '2px 8px',
                fontSize: 10,
                cursor: 'pointer',
                display: 'flex',
                alignItems: 'center',
                gap: 4,
              }}
            >
              {copied ? <Check size={11} color="#4ade80" /> : <Copy size={11} />}
              {copied ? 'Copied' : 'Copy PNG'}
            </button>
            <button
              type="button"
              onClick={handleDownloadPng}
              title="Download PNG"
              style={{
                background: '#1e293b',
                color: '#e2e8f0',
                border: '1px solid #334155',
                borderRadius: 4,
                padding: '2px 8px',
                fontSize: 10,
                cursor: 'pointer',
                display: 'flex',
                alignItems: 'center',
                gap: 4,
              }}
            >
              <Download size={11} /> PNG
            </button>
            {typeof onZoomImage === 'function' && (
              <button
                type="button"
                onClick={handleZoom}
                title="Inspect Fullscreen"
                style={{
                  background: '#1e293b',
                  color: '#38bdf8',
                  border: '1px solid #334155',
                  borderRadius: 4,
                  padding: '2px 8px',
                  fontSize: 10,
                  cursor: 'pointer',
                  display: 'flex',
                  alignItems: 'center',
                  gap: 4,
                }}
              >
                <Maximize2 size={11} /> Zoom
              </button>
            )}
            {headerExtra}
          </div>
        </div>
      )}

      <div
        ref={containerRef}
        data-testid="echarts-canvas"
        role="img"
        aria-label={displayTitle}
        style={{
          width: '100%',
          height,
          minHeight: Math.min(height, 180),
        }}
      />
    </div>
  );
}
