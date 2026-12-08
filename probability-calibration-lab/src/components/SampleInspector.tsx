import React, { useEffect, useMemo, useState } from 'react';
import { DatasetSpec, ExperimentResult, ModelEvaluation } from '../ml/types';

interface SampleInspectorProps {
  dataset: DatasetSpec;
  experiment: ExperimentResult;
  evaluation: ModelEvaluation;
  thresholdCutoff: number;
}

export const SampleInspector: React.FC<SampleInspectorProps> = ({
  dataset,
  experiment,
  evaluation,
  thresholdCutoff,
}) => {
  const [selectedSampleIdx, setSelectedSampleIdx] = useState<number>(0);
  const [customFeatures, setCustomFeatures] = useState<number[]>(
    experiment.testSamples[0]?.features ?? []
  );

  useEffect(() => {
    setSelectedSampleIdx(0);
    if (experiment.testSamples[0]) {
      setCustomFeatures([...experiment.testSamples[0].features]);
    }
  }, [experiment]);

  const sample = experiment.testSamples[selectedSampleIdx];

  const scores = useMemo(() => {
    if (!customFeatures.length) return { raw: 0.5, platt: 0.5, isotonic: 0.5 };
    return evaluation.predictSingle(customFeatures);
  }, [evaluation, customFeatures]);

  const hardClass = scores.raw >= 0.5 ? dataset.positiveLabel : dataset.negativeLabel;

  return (
    <section className="bg-[#18181b] border border-[#f2efeb]/15 p-6">
      <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-3 pb-4 border-b border-[#f2efeb]/15">
        <div>
          <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-[#ff4d00] block mb-1">
            06. Instance Probe
          </span>
          <h3 className="text-base font-semibold text-[#f2efeb]">
            Single-Record Probability Inspector
          </h3>
          <p className="text-xs text-[#f2efeb]/60 mt-0.5">
            Adjust feature inputs to compare hard classification vs. raw and calibrated scores
          </p>
        </div>

        <div className="flex items-center gap-2">
          <label
            htmlFor="sample-select"
            className="font-mono text-[11px] uppercase text-[#f2efeb]/60"
          >
            Record:
          </label>
          <select
            id="sample-select"
            value={selectedSampleIdx}
            onChange={(e) => {
              const idx = Number(e.target.value);
              setSelectedSampleIdx(idx);
              if (experiment.testSamples[idx]) {
                setCustomFeatures([...experiment.testSamples[idx].features]);
              }
            }}
            className="text-xs font-mono border border-[#f2efeb]/20 px-2.5 py-1.5 bg-[#111113] text-[#f2efeb]"
          >
            {experiment.testSamples.slice(0, 30).map((s, idx) => (
              <option key={s.id} value={idx}>
                #{s.id} ({s.label === 1 ? dataset.positiveLabel : dataset.negativeLabel})
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 mt-5">
        <div className="xl:col-span-7 grid grid-cols-1 sm:grid-cols-2 gap-3">
          {dataset.features.map((feat, fIdx) => {
            const val = customFeatures[fIdx] ?? feat.min;
            return (
              <div
                key={feat.name}
                className="p-3 border border-[#f2efeb]/12 bg-[#111113]"
              >
                <div className="flex items-center justify-between text-xs mb-1.5">
                  <span className="font-medium text-[#f2efeb]/85">{feat.label}</span>
                  <span className="font-mono tabular-nums text-[#f2efeb] font-bold">
                    {val}{' '}
                    <span className="text-[#f2efeb]/45 font-normal">{feat.unit}</span>
                  </span>
                </div>
                <input
                  type="range"
                  min={feat.min}
                  max={feat.max}
                  step={feat.step}
                  value={val}
                  onChange={(e) => {
                    const next = [...customFeatures];
                    next[fIdx] = Number(e.target.value);
                    setCustomFeatures(next);
                  }}
                  className="w-full accent-[#ff4d00] cursor-pointer"
                />
              </div>
            );
          })}
        </div>

        <div className="xl:col-span-5 flex flex-col justify-between border border-[#f2efeb]/15 p-5 bg-[#111113]">
          <div>
            <div className="flex items-center justify-between font-mono text-[11px] text-[#f2efeb]/65 pb-3 border-b border-[#f2efeb]/12">
              <span>
                TRUE:{' '}
                <strong className="text-[#f2efeb]">
                  {sample?.label === 1 ? dataset.positiveLabel : dataset.negativeLabel}
                </strong>
              </span>
              <span>
                HARD 0.50: <strong className="text-[#f2efeb]">{hardClass}</strong>
              </span>
            </div>

            <div className="space-y-4 mt-4">
              {[
                {
                  label: 'Uncalibrated Raw',
                  value: scores.raw,
                  barColor: 'bg-[#f59e0b]',
                  textColor: 'text-[#f59e0b]',
                },
                {
                  label: 'Platt Scaled',
                  value: scores.platt,
                  barColor: 'bg-[#ff4d00]',
                  textColor: 'text-[#ff4d00]',
                },
                {
                  label: 'Isotonic PAVA',
                  value: scores.isotonic,
                  barColor: 'bg-[#14b8a6]',
                  textColor: 'text-[#14b8a6]',
                },
              ].map((item) => (
                <div key={item.label}>
                  <div className="flex items-baseline justify-between mb-1">
                    <span className={`font-mono text-[11px] uppercase ${item.textColor}`}>
                      {item.label}
                    </span>
                    <span className="font-mono tabular-nums text-base font-bold text-[#f2efeb]">
                      {(item.value * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="relative h-2.5 bg-[#f2efeb]/10 overflow-hidden">
                    <div
                      className={`h-full ${item.barColor} transition-all duration-150`}
                      style={{ width: `${Math.min(100, Math.max(1, item.value * 100))}%` }}
                    />
                    <div
                      className="absolute top-0 bottom-0 w-0.5 bg-[#f2efeb]"
                      style={{ left: `${thresholdCutoff * 100}%` }}
                      title={`Cutoff ${(thresholdCutoff * 100).toFixed(0)}%`}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="mt-5 pt-3 border-t border-[#f2efeb]/12 text-xs text-[#f2efeb]/65">
            Decision cutoff marker at{' '}
            <span className="font-mono tabular-nums font-bold text-[#f2efeb]">
              {(thresholdCutoff * 100).toFixed(0)}%
            </span>
            .{' '}
            {(scores.raw >= thresholdCutoff) !== (scores.platt >= thresholdCutoff)
              ? 'Calibration flips the operational action for this instance.'
              : 'Raw and calibrated probabilities agree on the threshold action.'}
          </div>
        </div>
      </div>
    </section>
  );
};
