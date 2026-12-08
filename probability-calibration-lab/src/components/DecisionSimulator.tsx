import React, { useEffect, useMemo, useState } from 'react';
import { DatasetSpec, ModelEvaluation } from '../ml/types';

interface DecisionSimulatorProps {
  dataset: DatasetSpec;
  evaluation: ModelEvaluation;
  testLabels: (0 | 1)[];
  threshold: number;
  onThresholdChange: (t: number) => void;
}

export interface ConfusionOutcome {
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  interventions: number;
  netUtility: number;
  precision: number;
  recall: number;
}

export function evaluateThreshold(
  probs: number[],
  labels: (0 | 1)[],
  threshold: number,
  benefitTP: number,
  costFP: number,
  costFN: number
): ConfusionOutcome {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;

  for (let i = 0; i < probs.length; i++) {
    const predPos = probs[i] >= threshold;
    const actualPos = labels[i] === 1;
    if (predPos && actualPos) tp++;
    else if (predPos && !actualPos) fp++;
    else if (!predPos && actualPos) fn++;
    else tn++;
  }

  const netUtility = tp * benefitTP - fp * costFP - fn * costFN;
  const interventions = tp + fp;
  const precision = interventions > 0 ? tp / interventions : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;

  return { tp, fp, fn, tn, interventions, netUtility, precision, recall };
}

export const DecisionSimulator: React.FC<DecisionSimulatorProps> = ({
  dataset,
  evaluation,
  testLabels,
  threshold,
  onThresholdChange,
}) => {
  const ctx = dataset.decisionContext;
  const [benefitTP, setBenefitTP] = useState<number>(ctx.benefitTruePositive);
  const [costFP, setCostFP] = useState<number>(ctx.costFalsePositive);
  const [costFN, setCostFN] = useState<number>(ctx.costFalseNegative);

  useEffect(() => {
    setBenefitTP(dataset.decisionContext.benefitTruePositive);
    setCostFP(dataset.decisionContext.costFalsePositive);
    setCostFN(dataset.decisionContext.costFalseNegative);
  }, [dataset]);

  const bayesOptimalThreshold = useMemo(() => {
    const denom = Math.max(1, benefitTP + costFP + costFN);
    return Math.min(0.95, Math.max(0.05, costFP / denom));
  }, [benefitTP, costFP, costFN]);

  const rawOutcome = useMemo(
    () =>
      evaluateThreshold(
        evaluation.testRawProbs,
        testLabels,
        threshold,
        benefitTP,
        costFP,
        costFN
      ),
    [evaluation.testRawProbs, testLabels, threshold, benefitTP, costFP, costFN]
  );

  const plattOutcome = useMemo(
    () =>
      evaluateThreshold(
        evaluation.testPlattProbs,
        testLabels,
        threshold,
        benefitTP,
        costFP,
        costFN
      ),
    [evaluation.testPlattProbs, testLabels, threshold, benefitTP, costFP, costFN]
  );

  const isoOutcome = useMemo(
    () =>
      evaluateThreshold(
        evaluation.testIsotonicProbs,
        testLabels,
        threshold,
        benefitTP,
        costFP,
        costFN
      ),
    [evaluation.testIsotonicProbs, testLabels, threshold, benefitTP, costFP, costFN]
  );

  const utilitySweep = useMemo(() => {
    const pts: { t: number; raw: number; platt: number; isotonic: number }[] = [];
    for (let step = 5; step <= 95; step += 3) {
      const t = step / 100;
      pts.push({
        t,
        raw: evaluateThreshold(
          evaluation.testRawProbs,
          testLabels,
          t,
          benefitTP,
          costFP,
          costFN
        ).netUtility,
        platt: evaluateThreshold(
          evaluation.testPlattProbs,
          testLabels,
          t,
          benefitTP,
          costFP,
          costFN
        ).netUtility,
        isotonic: evaluateThreshold(
          evaluation.testIsotonicProbs,
          testLabels,
          t,
          benefitTP,
          costFP,
          costFN
        ).netUtility,
      });
    }
    return pts;
  }, [evaluation, testLabels, benefitTP, costFP, costFN]);

  const minUtil = Math.min(
    ...utilitySweep.flatMap((p) => [p.raw, p.platt, p.isotonic])
  );
  const maxUtil = Math.max(
    ...utilitySweep.flatMap((p) => [p.raw, p.platt, p.isotonic])
  );
  const utilSpan = Math.max(1, maxUtil - minUtil);

  const w = 520;
  const h = 230;
  const pad = { top: 18, right: 18, bottom: 36, left: 72 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const xPos = (t: number) => pad.left + ((t - 0.05) / 0.9) * pw;
  const yPos = (u: number) => pad.top + (1 - (u - minUtil) / utilSpan) * ph;

  const formatMoney = (val: number) => {
    const sign = val < 0 ? '-' : '';
    return `${sign}$${Math.abs(Math.round(val)).toLocaleString()}`;
  };

  return (
    <section
      id="threshold-risk"
      className="bg-[#18181b] border border-[#f2efeb]/15 p-6"
    >
      <div className="flex flex-col xl:flex-row xl:items-end xl:justify-between gap-4 pb-5 border-b border-[#f2efeb]/15">
        <div>
          <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-[#ff4d00] block mb-1">
            05. Decision Utility &amp; Risk Thresholds
          </span>
          <h2 className="text-xl font-bold text-[#f2efeb] tracking-tight">
            Expected Value at Operational Cutoff
          </h2>
          <p className="text-xs text-[#f2efeb]/65 mt-1">
            {ctx.actionName} at P(y=1) ≥{' '}
            <span className="font-mono tabular-nums text-[#f2efeb]">
              {(threshold * 100).toFixed(0)}%
            </span>
          </p>
        </div>

        <button
          type="button"
          onClick={() => onThresholdChange(Number(bayesOptimalThreshold.toFixed(2)))}
          className="px-3.5 py-2 font-mono text-[11px] uppercase tracking-wider text-[#111113] bg-[#ff4d00] hover:bg-[#ff6524] font-bold transition-colors whitespace-nowrap shrink-0 cursor-pointer"
        >
          Set Bayes Optimal ({(bayesOptimalThreshold * 100).toFixed(1)}%)
        </button>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 mt-5">
        <div className="xl:col-span-5 space-y-4">
          <div>
            <div className="flex items-center justify-between font-mono text-xs mb-1.5">
              <label htmlFor="threshold-slider" className="text-[#f2efeb]/75 uppercase">
                Threshold (τ)
              </label>
              <span className="tabular-nums font-bold text-[#ff4d00]">
                {(threshold * 100).toFixed(0)}%
              </span>
            </div>
            <input
              id="threshold-slider"
              type="range"
              min={0.05}
              max={0.95}
              step={0.01}
              value={threshold}
              onChange={(e) => onThresholdChange(Number(e.target.value))}
              className="w-full accent-[#ff4d00] cursor-pointer"
            />
            <div className="flex justify-between font-mono text-[10px] text-[#f2efeb]/45">
              <span>5%</span>
              <span>50%</span>
              <span>95%</span>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-2.5 pt-1">
            <div>
              <label
                htmlFor="benefit-tp"
                className="block font-mono text-[10px] uppercase text-[#f2efeb]/60 mb-1"
              >
                TP Value ($)
              </label>
              <input
                id="benefit-tp"
                type="number"
                value={benefitTP}
                onChange={(e) => setBenefitTP(Math.max(0, Number(e.target.value)))}
                className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums border border-[#f2efeb]/20 bg-[#111113] text-[#f2efeb]"
              />
            </div>
            <div>
              <label
                htmlFor="cost-fp"
                className="block font-mono text-[10px] uppercase text-[#f2efeb]/60 mb-1"
              >
                FP Cost ($)
              </label>
              <input
                id="cost-fp"
                type="number"
                value={costFP}
                onChange={(e) => setCostFP(Math.max(0, Number(e.target.value)))}
                className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums border border-[#f2efeb]/20 bg-[#111113] text-[#f2efeb]"
              />
            </div>
            <div>
              <label
                htmlFor="cost-fn"
                className="block font-mono text-[10px] uppercase text-[#f2efeb]/60 mb-1"
              >
                FN Loss ($)
              </label>
              <input
                id="cost-fn"
                type="number"
                value={costFN}
                onChange={(e) => setCostFN(Math.max(0, Number(e.target.value)))}
                className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums border border-[#f2efeb]/20 bg-[#111113] text-[#f2efeb]"
              />
            </div>
          </div>

          <div className="border border-[#f2efeb]/15 bg-[#111113] overflow-hidden">
            <table className="w-full text-xs font-mono">
              <thead className="border-b border-[#f2efeb]/20 text-[10px] uppercase text-[#f2efeb]/55">
                <tr>
                  <th className="py-2 px-2.5 text-left">Regime</th>
                  <th className="py-2 px-2 text-right">Flagged</th>
                  <th className="py-2 px-2 text-right">FP/FN</th>
                  <th className="py-2 px-2.5 text-right">Net Value</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#f2efeb]/10 tabular-nums">
                <tr>
                  <td className="py-2 px-2.5 text-[#f59e0b]">Uncalibrated</td>
                  <td className="py-2 px-2 text-right text-[#f2efeb]/80">
                    {rawOutcome.interventions}
                  </td>
                  <td className="py-2 px-2 text-right text-[#f2efeb]/80">
                    {rawOutcome.fp}/{rawOutcome.fn}
                  </td>
                  <td className="py-2 px-2.5 text-right font-bold text-[#f2efeb]">
                    {formatMoney(rawOutcome.netUtility)}
                  </td>
                </tr>
                <tr>
                  <td className="py-2 px-2.5 text-[#ff4d00]">Platt</td>
                  <td className="py-2 px-2 text-right text-[#f2efeb]/80">
                    {plattOutcome.interventions}
                  </td>
                  <td className="py-2 px-2 text-right text-[#f2efeb]/80">
                    {plattOutcome.fp}/{plattOutcome.fn}
                  </td>
                  <td className="py-2 px-2.5 text-right font-bold text-[#f2efeb]">
                    {formatMoney(plattOutcome.netUtility)}
                  </td>
                </tr>
                <tr>
                  <td className="py-2 px-2.5 text-[#14b8a6]">Isotonic</td>
                  <td className="py-2 px-2 text-right text-[#f2efeb]/80">
                    {isoOutcome.interventions}
                  </td>
                  <td className="py-2 px-2 text-right text-[#f2efeb]/80">
                    {isoOutcome.fp}/{isoOutcome.fn}
                  </td>
                  <td className="py-2 px-2.5 text-right font-bold text-[#f2efeb]">
                    {formatMoney(isoOutcome.netUtility)}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        <div className="xl:col-span-7 flex flex-col">
          <div className="flex items-baseline justify-between mb-2">
            <h4 className="text-sm font-semibold text-[#f2efeb]">
              Net Utility Sweep ({evaluation.modelShortName})
            </h4>
            <span className="font-mono tabular-nums text-[11px] text-[#f2efeb]/70">
              PLATT Δ:{' '}
              <strong className="text-[#14b8a6]">
                {plattOutcome.netUtility - rawOutcome.netUtility >= 0 ? '+' : ''}
                {formatMoney(plattOutcome.netUtility - rawOutcome.netUtility)}
              </strong>
            </span>
          </div>

          <svg
            viewBox={`0 0 ${w} ${h}`}
            className="w-full h-auto border border-[#f2efeb]/15 bg-[#111113] select-none"
            role="img"
            aria-label="Expected utility across probability thresholds comparing uncalibrated and calibrated models"
          >
            {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
              const val = minUtil + frac * utilSpan;
              const y = yPos(val);
              return (
                <g key={frac}>
                  <line
                    x1={pad.left}
                    y1={y}
                    x2={pad.left + pw}
                    y2={y}
                    stroke="rgba(242, 239, 235, 0.08)"
                    strokeWidth={1}
                  />
                  <text
                    x={pad.left - 8}
                    y={y + 3.5}
                    textAnchor="end"
                    fill="rgba(242, 239, 235, 0.6)"
                    fontSize="9.5"
                    fontFamily="Space Mono, monospace"
                  >
                    {formatMoney(val)}
                  </text>
                </g>
              );
            })}

            <line
              x1={xPos(bayesOptimalThreshold)}
              y1={pad.top}
              x2={xPos(bayesOptimalThreshold)}
              y2={pad.top + ph}
              stroke="rgba(242, 239, 235, 0.35)"
              strokeDasharray="4 4"
              strokeWidth={1.25}
            />
            <text
              x={xPos(bayesOptimalThreshold) + 4}
              y={pad.top + 12}
              fill="rgba(242, 239, 235, 0.7)"
              fontSize="9.5"
              fontFamily="Space Mono, monospace"
            >
              τ* {(bayesOptimalThreshold * 100).toFixed(0)}%
            </text>

            <line
              x1={xPos(threshold)}
              y1={pad.top}
              x2={xPos(threshold)}
              y2={pad.top + ph}
              stroke="#f2efeb"
              strokeWidth={1.5}
              strokeOpacity={0.7}
            />

            <polyline
              fill="none"
              stroke="#f59e0b"
              strokeWidth={2}
              strokeDasharray="5 3"
              points={utilitySweep
                .map((p) => `${xPos(p.t)},${yPos(p.raw)}`)
                .join(' ')}
            />
            <polyline
              fill="none"
              stroke="#ff4d00"
              strokeWidth={2.25}
              points={utilitySweep
                .map((p) => `${xPos(p.t)},${yPos(p.platt)}`)
                .join(' ')}
            />
            <polyline
              fill="none"
              stroke="#14b8a6"
              strokeWidth={2.25}
              points={utilitySweep
                .map((p) => `${xPos(p.t)},${yPos(p.isotonic)}`)
                .join(' ')}
            />

            <line
              x1={pad.left}
              y1={pad.top + ph}
              x2={pad.left + pw}
              y2={pad.top + ph}
              stroke="rgba(242, 239, 235, 0.25)"
            />
            {[0.1, 0.3, 0.5, 0.7, 0.9].map((t) => (
              <text
                key={t}
                x={xPos(t)}
                y={pad.top + ph + 15}
                textAnchor="middle"
                fill="rgba(242, 239, 235, 0.6)"
                fontSize="10"
                fontFamily="Space Mono, monospace"
              >
                {(t * 100).toFixed(0)}%
              </text>
            ))}
            <text
              x={pad.left + pw / 2}
              y={h - 6}
              textAnchor="middle"
              fill="rgba(242, 239, 235, 0.65)"
              fontSize="10"
              fontFamily="Space Mono, monospace"
            >
              PROBABILITY CUTOFF (τ)
            </text>
          </svg>

          <p className="text-xs text-[#f2efeb]/65 mt-2.5 leading-relaxed">
            At Bayes-optimal τ* ={' '}
            <span className="font-mono tabular-nums text-[#f2efeb]">
              {(bayesOptimalThreshold * 100).toFixed(1)}%
            </span>
            , calibrated models peak because predicted probabilities match empirical frequencies, avoiding excessive false alarms or missed events.
          </p>
        </div>
      </div>
    </section>
  );
};
