import React from 'react';
import { CalibrationMethod, ExperimentResult, ModelId } from '../ml/types';

interface MetricsTableProps {
  experiment: ExperimentResult;
  activeModelId: ModelId;
  activeMethod: CalibrationMethod;
  onSelect: (modelId: ModelId, method: CalibrationMethod) => void;
}

export const MetricsTable: React.FC<MetricsTableProps> = ({
  experiment,
  activeModelId,
  activeMethod,
  onSelect,
}) => {
  const modelIds: ModelId[] = ['logistic_regression', 'random_forest', 'naive_bayes'];
  const methods: { id: CalibrationMethod; label: string }[] = [
    { id: 'uncalibrated', label: 'Uncalibrated' },
    { id: 'platt', label: 'Platt Scaling' },
    { id: 'isotonic', label: 'Isotonic (PAVA)' },
  ];

  return (
    <section className="bg-[#18181b] border border-[#f2efeb]/15 p-6">
      <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-2 mb-4">
        <div>
          <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-[#ff4d00] block mb-1">
            04. Benchmark Matrix
          </span>
          <h3 className="text-base font-semibold text-[#f2efeb]">
            Model &amp; Calibration Performance Table
          </h3>
          <p className="text-xs text-[#f2efeb]/60 mt-0.5">
            Holdout test set (n = {experiment.testCount}) · Click any row to focus model &amp; calibration regime
          </p>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse font-mono text-xs">
          <thead>
            <tr className="border-b border-[#f2efeb] text-[10.5px] uppercase tracking-wider text-[#f2efeb]/65">
              <th className="py-2.5 pr-4">Classifier</th>
              <th className="py-2.5 px-3">Regime</th>
              <th className="py-2.5 px-3 text-right">ECE ↓</th>
              <th className="py-2.5 px-3 text-right">MCE ↓</th>
              <th className="py-2.5 px-3 text-right">Brier ↓</th>
              <th className="py-2.5 px-3 text-right">LogLoss ↓</th>
              <th className="py-2.5 px-3 text-right">ROC-AUC ↑</th>
              <th className="py-2.5 pl-3 text-right">ECE Δ</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#f2efeb]/10">
            {modelIds.map((modelId) => {
              const ev = experiment.models[modelId];
              const rawEce = ev.metrics.uncalibrated.ece;

              return methods.map((method, mIdx) => {
                const m = ev.metrics[method.id];
                const isSelected =
                  activeModelId === modelId && activeMethod === method.id;
                const deltaPct =
                  method.id === 'uncalibrated' || rawEce < 1e-6
                    ? null
                    : ((m.ece - rawEce) / rawEce) * 100;

                return (
                  <tr
                    key={`${modelId}-${method.id}`}
                    onClick={() => onSelect(modelId, method.id)}
                    className={`cursor-pointer transition-colors ${
                      isSelected ? 'bg-white/[0.06]' : 'hover:bg-white/[0.03]'
                    }`}
                  >
                    <td className="py-2.5 pr-4 font-sans font-medium text-[#f2efeb] whitespace-nowrap">
                      {mIdx === 0 ? ev.modelName : ''}
                    </td>
                    <td className="py-2.5 px-3 whitespace-nowrap">
                      <span
                        className={
                          method.id === 'uncalibrated'
                            ? 'text-[#f59e0b]'
                            : method.id === 'platt'
                            ? 'text-[#ff4d00]'
                            : 'text-[#14b8a6]'
                        }
                      >
                        {method.label}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 text-right tabular-nums text-[#f2efeb] font-bold">
                      {m.ece.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-3 text-right tabular-nums text-[#f2efeb]/80">
                      {m.mce.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-3 text-right tabular-nums text-[#f2efeb]/80">
                      {m.brier.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-3 text-right tabular-nums text-[#f2efeb]/80">
                      {m.logLoss.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-3 text-right tabular-nums text-[#f2efeb]/80">
                      {m.rocAuc.toFixed(4)}
                    </td>
                    <td className="py-2.5 pl-3 text-right tabular-nums">
                      {deltaPct === null ? (
                        <span className="text-[#f2efeb]/40">—</span>
                      ) : deltaPct <= 0 ? (
                        <span className="text-[#14b8a6] font-bold">
                          {deltaPct.toFixed(1)}%
                        </span>
                      ) : (
                        <span className="text-[#f59e0b]">
                          +{deltaPct.toFixed(1)}%
                        </span>
                      )}
                    </td>
                  </tr>
                );
              });
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
};
