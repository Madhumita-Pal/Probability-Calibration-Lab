import React, { useMemo, useState } from 'react';
import { CalibrationMethod, ModelEvaluation, ReliabilityBin } from '../ml/types';

interface ReliabilityDiagramProps {
  evaluation: ModelEvaluation;
  activeMethod: CalibrationMethod;
  onSelectMethod: (method: CalibrationMethod) => void;
}

const METHOD_META: Record<
  CalibrationMethod,
  { label: string; color: string; strokeDash?: string }
> = {
  uncalibrated: { label: 'Uncalibrated (Raw)', color: '#f59e0b', strokeDash: '5 3' },
  platt: { label: 'Platt Scaling (Sigmoid)', color: '#ff4d00' },
  isotonic: { label: 'Isotonic Regression (PAVA)', color: '#14b8a6' },
};

function buildHistCounts(probs: number[], binCount = 10): number[] {
  const counts = new Array(binCount).fill(0);
  for (const p of probs) {
    let idx = Math.floor(p * binCount);
    if (idx >= binCount) idx = binCount - 1;
    if (idx < 0) idx = 0;
    counts[idx]++;
  }
  return counts;
}

interface SinglePlotProps {
  title: string;
  subtitle: string;
  binsBySeries: { method: CalibrationMethod; bins: ReliabilityBin[] }[];
  showGapFor?: CalibrationMethod;
  hoveredIndex: number | null;
  onHoverIndex: (idx: number | null) => void;
  width?: number;
  height?: number;
}

function ReliabilitySvgPlot({
  title,
  subtitle,
  binsBySeries,
  showGapFor,
  hoveredIndex,
  onHoverIndex,
  width = 540,
  height = 350,
}: SinglePlotProps) {
  const pad = { top: 20, right: 20, bottom: 44, left: 52 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const xScale = (v: number) => pad.left + v * plotW;
  const yScale = (v: number) => pad.top + (1 - v) * plotH;

  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];

  const primarySeries =
    binsBySeries.find((s) => s.method === showGapFor) ?? binsBySeries[0];

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    const normX = (relX - pad.left) / plotW;
    if (normX < 0 || normX > 1) {
      onHoverIndex(null);
      return;
    }
    const bins = primarySeries.bins;
    let nearest = -1;
    let minDist = Infinity;
    bins.forEach((b, idx) => {
      if (b.count === 0) return;
      const dist = Math.abs(b.meanPredicted - normX);
      if (dist < minDist) {
        minDist = dist;
        nearest = idx;
      }
    });
    onHoverIndex(nearest >= 0 ? nearest : null);
  };

  return (
    <div className="flex flex-col">
      <div className="mb-2.5">
        <h4 className="text-sm font-semibold text-[#f2efeb] tracking-tight">{title}</h4>
        <p className="text-xs text-[#f2efeb]/60 mt-0.5">{subtitle}</p>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto select-none cursor-crosshair bg-[#111113] border border-[#f2efeb]/15"
        onMouseMove={handleMouseMove}
        onMouseLeave={() => onHoverIndex(null)}
        role="img"
        aria-label={title}
      >
        {ticks.map((t) => (
          <g key={t}>
            <line
              x1={xScale(t)}
              y1={pad.top}
              x2={xScale(t)}
              y2={pad.top + plotH}
              stroke="rgba(242, 239, 235, 0.07)"
              strokeWidth={1}
            />
            <line
              x1={pad.left}
              y1={yScale(t)}
              x2={pad.left + plotW}
              y2={yScale(t)}
              stroke="rgba(242, 239, 235, 0.07)"
              strokeWidth={1}
            />
          </g>
        ))}

        {/* Diagonal perfect calibration line */}
        <line
          x1={xScale(0)}
          y1={yScale(0)}
          x2={xScale(1)}
          y2={yScale(1)}
          stroke="rgba(242, 239, 235, 0.35)"
          strokeWidth={1.25}
          strokeDasharray="6 4"
        />
        <text
          x={xScale(0.75)}
          y={yScale(0.81)}
          fill="rgba(242, 239, 235, 0.55)"
          fontSize="10"
          fontFamily="Space Mono, monospace"
          transform={`rotate(-33, ${xScale(0.75)}, ${yScale(0.81)})`}
        >
          IDEAL (y = x)
        </text>

        {/* Calibration residual bars */}
        {primarySeries &&
          primarySeries.bins.map((b, idx) => {
            if (b.count === 0) return null;
            const x = xScale(b.meanPredicted);
            const yPred = yScale(b.meanPredicted);
            const yObs = yScale(b.empiricalFreq);
            const isHovered = hoveredIndex === idx;
            const barTop = Math.min(yPred, yObs);
            const barH = Math.abs(yObs - yPred);
            const color = METHOD_META[primarySeries.method].color;
            return (
              <line
                key={`gap-${idx}`}
                x1={x}
                y1={barTop}
                x2={x}
                y2={barTop + barH}
                stroke={color}
                strokeOpacity={isHovered ? 0.75 : 0.3}
                strokeWidth={isHovered ? 8 : 5}
              />
            );
          })}

        {/* Reliability lines and points */}
        {binsBySeries.map((series) => {
          const validBins = series.bins.filter((b) => b.count > 0);
          const meta = METHOD_META[series.method];
          const pointsStr = validBins
            .map((b) => `${xScale(b.meanPredicted)},${yScale(b.empiricalFreq)}`)
            .join(' ');

          return (
            <g key={series.method}>
              {validBins.length > 1 && (
                <polyline
                  fill="none"
                  stroke={meta.color}
                  strokeWidth={2.25}
                  strokeDasharray={meta.strokeDash}
                  points={pointsStr}
                />
              )}
              {series.bins.map((b, idx) => {
                if (b.count === 0) return null;
                const cx = xScale(b.meanPredicted);
                const cy = yScale(b.empiricalFreq);
                const isHovered = hoveredIndex === idx;
                const radius = isHovered ? 5.5 : 3.8;

                if (series.method === 'uncalibrated') {
                  return (
                    <rect
                      key={`${series.method}-${idx}`}
                      x={cx - radius}
                      y={cy - radius}
                      width={radius * 2}
                      height={radius * 2}
                      fill="#111113"
                      stroke={meta.color}
                      strokeWidth={2}
                    />
                  );
                }

                if (series.method === 'isotonic') {
                  return (
                    <polygon
                      key={`${series.method}-${idx}`}
                      points={`${cx},${cy - radius - 1} ${cx + radius + 1},${cy} ${cx},${cy + radius + 1} ${cx - radius - 1},${cy}`}
                      fill={meta.color}
                      stroke="#111113"
                      strokeWidth={1.2}
                    />
                  );
                }

                return (
                  <circle
                    key={`${series.method}-${idx}`}
                    cx={cx}
                    cy={cy}
                    r={radius}
                    fill={meta.color}
                    stroke="#111113"
                    strokeWidth={1.5}
                  />
                );
              })}
            </g>
          );
        })}

        {/* Hover crosshair */}
        {hoveredIndex !== null &&
          primarySeries?.bins[hoveredIndex] &&
          primarySeries.bins[hoveredIndex].count > 0 && (
            <line
              x1={xScale(primarySeries.bins[hoveredIndex].meanPredicted)}
              y1={pad.top}
              x2={xScale(primarySeries.bins[hoveredIndex].meanPredicted)}
              y2={pad.top + plotH}
              stroke="#f2efeb"
              strokeWidth={1}
              strokeDasharray="3 3"
              strokeOpacity={0.45}
            />
          )}

        {/* Axes */}
        <line
          x1={pad.left}
          y1={pad.top + plotH}
          x2={pad.left + plotW}
          y2={pad.top + plotH}
          stroke="rgba(242, 239, 235, 0.3)"
          strokeWidth={1}
        />
        <line
          x1={pad.left}
          y1={pad.top}
          x2={pad.left}
          y2={pad.top + plotH}
          stroke="rgba(242, 239, 235, 0.3)"
          strokeWidth={1}
        />

        {ticks.map((t) => (
          <g key={`lbl-${t}`}>
            <text
              x={xScale(t)}
              y={pad.top + plotH + 16}
              textAnchor="middle"
              fill="rgba(242, 239, 235, 0.65)"
              fontSize="10"
              fontFamily="Space Mono, monospace"
            >
              {t.toFixed(1)}
            </text>
            <text
              x={pad.left - 8}
              y={yScale(t) + 3.5}
              textAnchor="end"
              fill="rgba(242, 239, 235, 0.65)"
              fontSize="10"
              fontFamily="Space Mono, monospace"
            >
              {t.toFixed(1)}
            </text>
          </g>
        ))}

        <text
          x={pad.left + plotW / 2}
          y={height - 8}
          textAnchor="middle"
          fill="rgba(242, 239, 235, 0.72)"
          fontSize="10.5"
          fontFamily="Space Mono, monospace"
        >
          MEAN PREDICTED PROBABILITY
        </text>
        <text
          x={14}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          fill="rgba(242, 239, 235, 0.72)"
          fontSize="10.5"
          fontFamily="Space Mono, monospace"
          transform={`rotate(-90, 14, ${pad.top + plotH / 2})`}
        >
          OBSERVED FREQUENCY
        </text>
      </svg>
    </div>
  );
}

export const ReliabilityDiagram: React.FC<ReliabilityDiagramProps> = ({
  evaluation,
  activeMethod,
  onSelectMethod,
}) => {
  const [viewMode, setViewMode] = useState<'overlay' | 'side_by_side'>('overlay');
  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);

  const calibratedMethod: CalibrationMethod =
    activeMethod === 'uncalibrated' ? 'platt' : activeMethod;

  const rawHist = useMemo(
    () => buildHistCounts(evaluation.testRawProbs, 10),
    [evaluation.testRawProbs]
  );
  const plattHist = useMemo(
    () => buildHistCounts(evaluation.testPlattProbs, 10),
    [evaluation.testPlattProbs]
  );
  const isoHist = useMemo(
    () => buildHistCounts(evaluation.testIsotonicProbs, 10),
    [evaluation.testIsotonicProbs]
  );

  const maxHistCount = Math.max(1, ...rawHist, ...plattHist, ...isoHist);

  const activeBins = evaluation.metrics[activeMethod].bins;
  const hoveredBin =
    hoveredIndex !== null && activeBins[hoveredIndex]?.count > 0
      ? activeBins[hoveredIndex]
      : null;

  const uncalMetrics = evaluation.metrics.uncalibrated;
  const calMetrics = evaluation.metrics[calibratedMethod];
  const eceReduction =
    uncalMetrics.ece > 1e-6
      ? ((uncalMetrics.ece - calMetrics.ece) / uncalMetrics.ece) * 100
      : 0;

  return (
    <section
      id="reliability-diagrams"
      className="bg-[#18181b] border border-[#f2efeb]/15 p-6"
    >
      <div className="flex flex-col xl:flex-row xl:items-end xl:justify-between gap-4 pb-5 border-b border-[#f2efeb]/15">
        <div>
          <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-[#ff4d00] block mb-1">
            01. Reliability Curve &amp; Score Density
          </span>
          <h2 className="text-xl font-bold text-[#f2efeb] tracking-tight">
            Observed vs. Predicted Frequency
          </h2>
          <p className="text-xs text-[#f2efeb]/65 mt-1">
            {evaluation.modelName} on holdout split · Hover chart to inspect bin calibration residuals
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div
            className="inline-flex items-center border border-[#f2efeb]/20 bg-[#111113]"
            role="group"
            aria-label="Calibration method"
          >
            {(['uncalibrated', 'platt', 'isotonic'] as CalibrationMethod[]).map(
              (m) => {
                const active = activeMethod === m;
                const shortLabel =
                  m === 'uncalibrated'
                    ? 'Uncalibrated'
                    : m === 'platt'
                    ? 'Platt'
                    : 'Isotonic';
                return (
                  <button
                    key={m}
                    type="button"
                    onClick={() => onSelectMethod(m)}
                    className={`px-3 py-1.5 font-mono text-[11px] uppercase tracking-wider transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      active
                        ? 'bg-[#ff4d00] text-[#111113] font-bold'
                        : 'text-[#f2efeb]/70 hover:text-[#f2efeb]'
                    }`}
                  >
                    {shortLabel}
                  </button>
                );
              }
            )}
          </div>

          <div
            className="inline-flex items-center border border-[#f2efeb]/20 bg-[#111113]"
            role="group"
            aria-label="Diagram view mode"
          >
            <button
              type="button"
              onClick={() => setViewMode('overlay')}
              className={`px-3 py-1.5 font-mono text-[11px] uppercase tracking-wider transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                viewMode === 'overlay'
                  ? 'bg-[#f2efeb] text-[#111113] font-bold'
                  : 'text-[#f2efeb]/70 hover:text-[#f2efeb]'
              }`}
            >
              Overlay
            </button>
            <button
              type="button"
              onClick={() => setViewMode('side_by_side')}
              className={`px-3 py-1.5 font-mono text-[11px] uppercase tracking-wider transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                viewMode === 'side_by_side'
                  ? 'bg-[#f2efeb] text-[#111113] font-bold'
                  : 'text-[#f2efeb]/70 hover:text-[#f2efeb]'
              }`}
            >
              Side-by-Side
            </button>
          </div>
        </div>
      </div>

      {/* Legend & Live Bin Inspector */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3 py-3.5 text-xs">
        <div className="flex flex-wrap items-center gap-5 font-mono text-[11px] text-[#f2efeb]/80">
          <span className="inline-flex items-center gap-2">
            <span className="w-4 h-0.5 border-t-2 border-dashed border-[#f59e0b] inline-block" />
            <span>Uncalibrated ({uncalMetrics.ece.toFixed(4)})</span>
          </span>
          <span className="inline-flex items-center gap-2">
            <span className="w-4 h-0.5 bg-[#ff4d00] inline-block" />
            <span>Platt ({evaluation.metrics.platt.ece.toFixed(4)})</span>
          </span>
          <span className="inline-flex items-center gap-2">
            <span className="w-4 h-0.5 bg-[#14b8a6] inline-block" />
            <span>Isotonic ({evaluation.metrics.isotonic.ece.toFixed(4)})</span>
          </span>
        </div>

        <div className="font-mono tabular-nums text-[11px] text-[#f2efeb] bg-[#111113] border border-[#f2efeb]/20 px-3 py-1.5">
          {hoveredBin ? (
            <span>
              BIN [{hoveredBin.lower.toFixed(2)}, {hoveredBin.upper.toFixed(2)}] · n=
              {hoveredBin.count} · PRED {hoveredBin.meanPredicted.toFixed(3)} · OBS{' '}
              {hoveredBin.empiricalFreq.toFixed(3)} · |Δ|{' '}
              {hoveredBin.absError.toFixed(3)}
            </span>
          ) : (
            <span>
              {METHOD_META[calibratedMethod].label.toUpperCase()}:{' '}
              {eceReduction >= 0
                ? `${eceReduction.toFixed(1)}% LOWER ECE`
                : `${Math.abs(eceReduction).toFixed(1)}% HIGHER ECE`}{' '}
              VS. RAW
            </span>
          )}
        </div>
      </div>

      {viewMode === 'overlay' ? (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 mt-2 items-start">
          <div className="xl:col-span-7">
            <ReliabilitySvgPlot
              title="Reliability Curves (All Regimes)"
              subtitle="Vertical bars show calibration gap |Observed − Predicted| for selected regime"
              binsBySeries={[
                { method: 'uncalibrated', bins: evaluation.metrics.uncalibrated.bins },
                { method: 'platt', bins: evaluation.metrics.platt.bins },
                { method: 'isotonic', bins: evaluation.metrics.isotonic.bins },
              ]}
              showGapFor={activeMethod}
              hoveredIndex={hoveredIndex}
              onHoverIndex={setHoveredIndex}
            />
          </div>

          <div className="xl:col-span-5 flex flex-col">
            <div className="mb-2.5">
              <h4 className="text-sm font-semibold text-[#f2efeb] tracking-tight">
                Predicted Probability Histogram
              </h4>
              <p className="text-xs text-[#f2efeb]/60 mt-0.5">
                Sample distribution across 10 probability bins (Raw vs.{' '}
                {calibratedMethod === 'platt' ? 'Platt' : 'Isotonic'})
              </p>
            </div>

            <div className="border border-[#f2efeb]/15 bg-[#111113] p-4">
              <svg
                viewBox="0 0 420 260"
                className="w-full h-auto select-none"
                role="img"
                aria-label="Predicted probability histogram comparing uncalibrated and calibrated counts"
              >
                {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
                  const y = 20 + (1 - frac) * 195;
                  const val = Math.round(frac * maxHistCount);
                  return (
                    <g key={frac}>
                      <line
                        x1={44}
                        y1={y}
                        x2={404}
                        y2={y}
                        stroke="rgba(242, 239, 235, 0.08)"
                        strokeWidth={1}
                      />
                      <text
                        x={38}
                        y={y + 3}
                        textAnchor="end"
                        fill="rgba(242, 239, 235, 0.55)"
                        fontSize="10"
                        fontFamily="Space Mono, monospace"
                      >
                        {val}
                      </text>
                    </g>
                  );
                })}

                {rawHist.map((rawCnt, idx) => {
                  const calCnt =
                    calibratedMethod === 'platt' ? plattHist[idx] : isoHist[idx];
                  const calColor =
                    calibratedMethod === 'platt' ? '#ff4d00' : '#14b8a6';
                  const groupW = 360 / 10;
                  const gx = 44 + idx * groupW;
                  const barW = 12;
                  const rawH = (rawCnt / maxHistCount) * 195;
                  const calH = (calCnt / maxHistCount) * 195;

                  return (
                    <g key={idx}>
                      <rect
                        x={gx + 5}
                        y={215 - rawH}
                        width={barW}
                        height={rawH}
                        fill="#f59e0b"
                        fillOpacity={0.78}
                      />
                      <rect
                        x={gx + 5 + barW + 2}
                        y={215 - calH}
                        width={barW}
                        height={calH}
                        fill={calColor}
                        fillOpacity={0.9}
                      />
                      <text
                        x={gx + groupW / 2}
                        y={232}
                        textAnchor="middle"
                        fill="rgba(242, 239, 235, 0.55)"
                        fontSize="9.5"
                        fontFamily="Space Mono, monospace"
                      >
                        {(idx * 0.1 + 0.05).toFixed(1)}
                      </text>
                    </g>
                  );
                })}

                <line
                  x1={44}
                  y1={215}
                  x2={404}
                  y2={215}
                  stroke="rgba(242, 239, 235, 0.3)"
                  strokeWidth={1}
                />
                <text
                  x={224}
                  y={250}
                  textAnchor="middle"
                  fill="rgba(242, 239, 235, 0.65)"
                  fontSize="10"
                  fontFamily="Space Mono, monospace"
                >
                  BIN CENTER
                </text>
              </svg>

              <div className="mt-3 pt-3 border-t border-[#f2efeb]/10 grid grid-cols-2 gap-3 text-xs">
                <div>
                  <div className="font-mono text-[10px] uppercase text-[#f2efeb]/55">
                    Uncalibrated Mean Score
                  </div>
                  <div className="font-mono tabular-nums text-sm font-bold text-[#f2efeb] mt-0.5">
                    {(uncalMetrics.meanPred * 100).toFixed(2)}%
                  </div>
                </div>
                <div>
                  <div className="font-mono text-[10px] uppercase text-[#f2efeb]/55">
                    Observed Positive Rate
                  </div>
                  <div className="font-mono tabular-nums text-sm font-bold text-[#f2efeb] mt-0.5">
                    {(uncalMetrics.empiricalRate * 100).toFixed(2)}%
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-6 mt-2">
          <ReliabilitySvgPlot
            title="Before Calibration: Uncalibrated Output"
            subtitle={`ECE ${uncalMetrics.ece.toFixed(4)} · Brier ${uncalMetrics.brier.toFixed(4)} · MCE ${uncalMetrics.mce.toFixed(4)}`}
            binsBySeries={[
              { method: 'uncalibrated', bins: evaluation.metrics.uncalibrated.bins },
            ]}
            showGapFor="uncalibrated"
            hoveredIndex={hoveredIndex}
            onHoverIndex={setHoveredIndex}
          />
          <ReliabilitySvgPlot
            title={`After Calibration: ${
              calibratedMethod === 'platt' ? 'Platt Scaling' : 'Isotonic Regression'
            }`}
            subtitle={`ECE ${calMetrics.ece.toFixed(4)} · Brier ${calMetrics.brier.toFixed(4)} · MCE ${calMetrics.mce.toFixed(4)}`}
            binsBySeries={[
              { method: calibratedMethod, bins: evaluation.metrics[calibratedMethod].bins },
            ]}
            showGapFor={calibratedMethod}
            hoveredIndex={hoveredIndex}
            onHoverIndex={setHoveredIndex}
          />
        </div>
      )}
    </section>
  );
};
