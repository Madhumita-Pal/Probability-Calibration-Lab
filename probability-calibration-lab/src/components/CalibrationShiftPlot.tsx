import React, { useMemo } from 'react';
import { ExperimentResult, ModelEvaluation, ModelId } from '../ml/types';

interface CalibrationShiftPlotProps {
  evaluation: ModelEvaluation;
  experiment: ExperimentResult;
  onSelectModel: (id: ModelId) => void;
}

export const CalibrationShiftPlot: React.FC<CalibrationShiftPlotProps> = ({
  evaluation,
  experiment,
  onSelectModel,
}) => {
  const width = 460;
  const height = 290;
  const pad = { top: 18, right: 20, bottom: 42, left: 48 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const xScale = (v: number) => pad.left + v * plotW;
  const yScale = (v: number) => pad.top + (1 - v) * plotH;

  const plattPoints = useMemo(
    () =>
      evaluation.mappingCurve
        .map((pt) => `${xScale(pt.raw)},${yScale(pt.platt)}`)
        .join(' '),
    [evaluation.mappingCurve]
  );

  const isoPoints = useMemo(
    () =>
      evaluation.mappingCurve
        .map((pt) => `${xScale(pt.raw)},${yScale(pt.isotonic)}`)
        .join(' '),
    [evaluation.mappingCurve]
  );

  const sampleTicks = useMemo(() => {
    const step = Math.max(1, Math.floor(evaluation.testRawProbs.length / 120));
    const items: { raw: number; label: 0 | 1 }[] = [];
    for (let i = 0; i < evaluation.testRawProbs.length; i += step) {
      items.push({
        raw: evaluation.testRawProbs[i],
        label: experiment.testLabels[i],
      });
    }
    return items;
  }, [evaluation.testRawProbs, experiment.testLabels]);

  const modelIds: ModelId[] = ['logistic_regression', 'random_forest', 'naive_bayes'];
  const maxEce = useMemo(() => {
    let m = 0.05;
    for (const id of modelIds) {
      const ev = experiment.models[id];
      m = Math.max(
        m,
        ev.metrics.uncalibrated.ece,
        ev.metrics.platt.ece,
        ev.metrics.isotonic.ece
      );
    }
    return Math.ceil(m * 20) / 20;
  }, [experiment]);

  return (
    <section className="grid grid-cols-1 xl:grid-cols-2 gap-6">
      <div className="bg-[#18181b] border border-[#f2efeb]/15 p-6">
        <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-2 mb-4">
          <div>
            <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-[#ff4d00] block mb-1">
              02. Transfer Function
            </span>
            <h3 className="text-base font-semibold text-[#f2efeb]">
              Learned Calibration Mapping
            </h3>
            <p className="text-xs text-[#f2efeb]/60 mt-0.5">
              Raw {evaluation.modelShortName} score mapped to calibrated probability
            </p>
          </div>
          <div className="font-mono tabular-nums text-[11px] text-[#f2efeb]/70">
            A={evaluation.plattParams.A.toFixed(2)} · B={evaluation.plattParams.B.toFixed(2)} ·{' '}
            {evaluation.isotonicKnots} knots
          </div>
        </div>

        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-auto select-none border border-[#f2efeb]/15 bg-[#111113]"
          role="img"
          aria-label="Learned Platt and Isotonic calibration mapping curves"
        >
          {[0, 0.2, 0.4, 0.6, 0.8, 1].map((t) => (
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
              <text
                x={xScale(t)}
                y={pad.top + plotH + 15}
                textAnchor="middle"
                fill="rgba(242, 239, 235, 0.6)"
                fontSize="10"
                fontFamily="Space Mono, monospace"
              >
                {t.toFixed(1)}
              </text>
              <text
                x={pad.left - 8}
                y={yScale(t) + 3.5}
                textAnchor="end"
                fill="rgba(242, 239, 235, 0.6)"
                fontSize="10"
                fontFamily="Space Mono, monospace"
              >
                {t.toFixed(1)}
              </text>
            </g>
          ))}

          {sampleTicks.map((st, idx) => (
            <line
              key={idx}
              x1={xScale(st.raw)}
              y1={st.label === 1 ? yScale(1) : yScale(0) - 6}
              x2={xScale(st.raw)}
              y2={st.label === 1 ? yScale(1) + 6 : yScale(0)}
              stroke={st.label === 1 ? '#14b8a6' : 'rgba(242, 239, 235, 0.35)'}
              strokeOpacity={0.55}
              strokeWidth={1.2}
            />
          ))}

          <line
            x1={xScale(0)}
            y1={yScale(0)}
            x2={xScale(1)}
            y2={yScale(1)}
            stroke="rgba(242, 239, 235, 0.3)"
            strokeDasharray="5 4"
            strokeWidth={1.3}
          />

          <polyline
            fill="none"
            stroke="#ff4d00"
            strokeWidth={2.25}
            points={plattPoints}
          />

          <polyline
            fill="none"
            stroke="#14b8a6"
            strokeWidth={2.25}
            points={isoPoints}
          />

          <line
            x1={pad.left}
            y1={pad.top + plotH}
            x2={pad.left + plotW}
            y2={pad.top + plotH}
            stroke="rgba(242, 239, 235, 0.28)"
          />
          <line
            x1={pad.left}
            y1={pad.top}
            x2={pad.left}
            y2={pad.top + plotH}
            stroke="rgba(242, 239, 235, 0.28)"
          />

          <text
            x={pad.left + plotW / 2}
            y={height - 8}
            textAnchor="middle"
            fill="rgba(242, 239, 235, 0.65)"
            fontSize="10"
            fontFamily="Space Mono, monospace"
          >
            RAW PROBABILITY
          </text>
          <text
            x={13}
            y={pad.top + plotH / 2}
            textAnchor="middle"
            fill="rgba(242, 239, 235, 0.65)"
            fontSize="10"
            fontFamily="Space Mono, monospace"
            transform={`rotate(-90, 13, ${pad.top + plotH / 2})`}
          >
            CALIBRATED PROBABILITY
          </text>
        </svg>

        <div className="flex flex-wrap items-center gap-5 mt-3 font-mono text-[11px] text-[#f2efeb]/75">
          <span className="inline-flex items-center gap-2">
            <span className="w-4 h-0.5 border-t-2 border-dashed border-[#f2efeb]/45 inline-block" />
            Identity
          </span>
          <span className="inline-flex items-center gap-2">
            <span className="w-4 h-0.5 bg-[#ff4d00] inline-block" />
            Platt Sigmoid
          </span>
          <span className="inline-flex items-center gap-2">
            <span className="w-4 h-0.5 bg-[#14b8a6] inline-block" />
            Isotonic PAVA
          </span>
        </div>
      </div>

      {/* Cross-Model ECE Comparison */}
      <div className="bg-[#18181b] border border-[#f2efeb]/15 p-6">
        <div className="mb-4">
          <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-[#ff4d00] block mb-1">
            03. Cross-Classifier Comparison
          </span>
          <h3 className="text-base font-semibold text-[#f2efeb]">
            Expected Calibration Error (ECE) by Model
          </h3>
          <p className="text-xs text-[#f2efeb]/60 mt-0.5">
            Lower ECE denotes closer alignment with empirical rates · Click a model to inspect
          </p>
        </div>

        <div className="space-y-3.5 mt-5">
          {modelIds.map((id) => {
            const ev = experiment.models[id];
            const isSelected = evaluation.modelId === id;
            const rows: {
              key: string;
              label: string;
              val: number;
              colorClass: string;
            }[] = [
              {
                key: 'raw',
                label: 'RAW',
                val: ev.metrics.uncalibrated.ece,
                colorClass: 'bg-[#f59e0b]',
              },
              {
                key: 'platt',
                label: 'PLATT',
                val: ev.metrics.platt.ece,
                colorClass: 'bg-[#ff4d00]',
              },
              {
                key: 'iso',
                label: 'ISO',
                val: ev.metrics.isotonic.ece,
                colorClass: 'bg-[#14b8a6]',
              },
            ];

            return (
              <button
                key={id}
                type="button"
                onClick={() => onSelectModel(id)}
                className={`w-full text-left p-3.5 border transition-colors cursor-pointer ${
                  isSelected
                    ? 'border-[#f2efeb] bg-white/[0.04]'
                    : 'border-[#f2efeb]/12 hover:border-[#f2efeb]/35 bg-[#111113]'
                }`}
              >
                <div className="flex items-center justify-between mb-2.5">
                  <span className="text-sm font-semibold text-[#f2efeb]">
                    {ev.modelName}
                  </span>
                  <span className="font-mono tabular-nums text-[11px] text-[#f2efeb]/65">
                    AUC {ev.metrics.uncalibrated.rocAuc.toFixed(3)}
                  </span>
                </div>
                <div className="space-y-2">
                  {rows.map((r) => {
                    const pct = Math.min(100, (r.val / maxEce) * 100);
                    return (
                      <div key={r.key} className="flex items-center gap-3 text-[11px] font-mono">
                        <span className="w-12 text-[#f2efeb]/60 shrink-0">{r.label}</span>
                        <div className="flex-1 h-2 bg-[#f2efeb]/10 overflow-hidden">
                          <div
                            className={`h-full ${r.colorClass}`}
                            style={{ width: `${Math.max(2, pct)}%` }}
                          />
                        </div>
                        <span className="w-14 text-right tabular-nums text-[#f2efeb]">
                          {r.val.toFixed(4)}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </button>
            );
          })}
        </div>
      </div>
    </section>
  );
};
