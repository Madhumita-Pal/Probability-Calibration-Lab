import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Upload, RotateCcw, Download } from 'lucide-react';
import { CalibrationShiftPlot } from './components/CalibrationShiftPlot';
import { DecisionSimulator, evaluateThreshold } from './components/DecisionSimulator';
import { MetricsTable } from './components/MetricsTable';
import { ReliabilityDiagram } from './components/ReliabilityDiagram';
import { SampleInspector } from './components/SampleInspector';
import { TechnicalReport } from './components/TechnicalReport';
import { BUILTIN_DATASETS, parseCustomCsvDataset } from './ml/datasets';
import { runCalibrationExperiment } from './ml/pipeline';
import {
  BinningStrategy,
  CalibrationMethod,
  DatasetSpec,
  ModelId,
  TrainingConfig,
} from './ml/types';

export default function App() {
  const [datasets, setDatasets] = useState<DatasetSpec[]>(BUILTIN_DATASETS);
  const [activeDatasetId, setActiveDatasetId] = useState<string>(
    BUILTIN_DATASETS[0].id
  );
  const [activeModelId, setActiveModelId] = useState<ModelId>('naive_bayes');
  const [activeMethod, setActiveMethod] = useState<CalibrationMethod>('platt');
  const [uploadError, setUploadError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [config, setConfig] = useState<TrainingConfig>({
    seed: 42,
    trainRatio: 0.5,
    calRatio: 0.25,
    binCount: 10,
    binningStrategy: 'uniform',
    rfTrees: 45,
    rfMaxDepth: 5,
    lrPenalty: 0.05,
  });

  const activeDataset = useMemo(
    () => datasets.find((d) => d.id === activeDatasetId) ?? datasets[0],
    [datasets, activeDatasetId]
  );

  const [threshold, setThreshold] = useState<number>(
    activeDataset.decisionContext.defaultThreshold
  );

  useEffect(() => {
    setThreshold(activeDataset.decisionContext.defaultThreshold);
  }, [activeDataset]);

  const experiment = useMemo(
    () => runCalibrationExperiment(activeDataset, config),
    [activeDataset, config]
  );

  const activeEval = experiment.models[activeModelId];
  const uncalMetrics = activeEval.metrics.uncalibrated;
  const activeMetrics = activeEval.metrics[activeMethod];
  const calibratedComparison =
    activeMethod === 'uncalibrated' ? activeEval.metrics.platt : activeMetrics;

  const eceImprovementPct =
    uncalMetrics.ece > 1e-6
      ? ((uncalMetrics.ece - calibratedComparison.ece) / uncalMetrics.ece) * 100
      : 0;

  const liveUtilityGain = useMemo(() => {
    const ctx = activeDataset.decisionContext;
    const raw = evaluateThreshold(
      activeEval.testRawProbs,
      experiment.testLabels,
      threshold,
      ctx.benefitTruePositive,
      ctx.costFalsePositive,
      ctx.costFalseNegative
    ).netUtility;
    const calProbs =
      activeMethod === 'isotonic'
        ? activeEval.testIsotonicProbs
        : activeEval.testPlattProbs;
    const cal = evaluateThreshold(
      calProbs,
      experiment.testLabels,
      threshold,
      ctx.benefitTruePositive,
      ctx.costFalsePositive,
      ctx.costFalseNegative
    ).netUtility;
    return { raw, cal, delta: cal - raw };
  }, [activeDataset, activeEval, experiment.testLabels, threshold, activeMethod]);

  const handleCsvUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadError(null);
    try {
      const text = await file.text();
      const parsed = parseCustomCsvDataset(text, file.name);
      setDatasets((prev) => [...prev, parsed]);
      setActiveDatasetId(parsed.id);
    } catch (err) {
      setUploadError(
        err instanceof Error ? err.message : 'Unable to parse CSV dataset.'
      );
    } finally {
      e.target.value = '';
    }
  };

  const handleExportJson = () => {
    const payload = {
      dataset: {
        id: activeDataset.id,
        name: activeDataset.name,
        domain: activeDataset.domain,
        splits: {
          train: experiment.trainCount,
          calibrationValidation: experiment.calValCount,
          holdoutTest: experiment.testCount,
        },
      },
      config,
      results: Object.values(experiment.models).map((m) => ({
        modelId: m.modelId,
        modelName: m.modelName,
        plattParams: m.plattParams,
        isotonicKnots: m.isotonicKnots,
        metrics: {
          uncalibrated: {
            ece: m.metrics.uncalibrated.ece,
            mce: m.metrics.uncalibrated.mce,
            brier: m.metrics.uncalibrated.brier,
            logLoss: m.metrics.uncalibrated.logLoss,
            rocAuc: m.metrics.uncalibrated.rocAuc,
          },
          platt: {
            ece: m.metrics.platt.ece,
            mce: m.metrics.platt.mce,
            brier: m.metrics.platt.brier,
            logLoss: m.metrics.platt.logLoss,
            rocAuc: m.metrics.platt.rocAuc,
          },
          isotonic: {
            ece: m.metrics.isotonic.ece,
            mce: m.metrics.isotonic.mce,
            brier: m.metrics.isotonic.brier,
            logLoss: m.metrics.isotonic.logLoss,
            rocAuc: m.metrics.isotonic.rocAuc,
          },
        },
      })),
    };

    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${activeDataset.id}_calibration_metrics.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const scrollToSection = (id: string) => {
    document.getElementById(id)?.scrollIntoView({ behavior: 'smooth' });
  };

  const formatMoney = (val: number) => {
    const sign = val > 0 ? '+' : val < 0 ? '-' : '';
    return `${sign}$${Math.abs(Math.round(val)).toLocaleString()}`;
  };

  return (
    <div className="min-h-screen lg:h-screen lg:overflow-hidden flex flex-col text-[#f2efeb]">
      {/* Top Bar Contract: 3 zones separated by gap-8 */}
      <header className="bg-[#111113] border-b border-[#f2efeb] px-6 py-4 shrink-0">
        <div className="flex items-center justify-between gap-8">
          <a
            href="#overview"
            onClick={(e) => {
              e.preventDefault();
              scrollToSection('overview');
            }}
            className="font-display font-extrabold text-lg tracking-tight uppercase text-[#f2efeb] whitespace-nowrap shrink-0"
          >
            Probability Calibration Lab
          </a>

          <nav className="hidden md:flex items-center gap-7 font-mono text-[11px] uppercase tracking-[0.15em] text-[#f2efeb]/65">
            <button
              type="button"
              onClick={() => scrollToSection('overview')}
              className="hover:text-[#f2efeb] hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Overview
            </button>
            <button
              type="button"
              onClick={() => scrollToSection('reliability-diagrams')}
              className="hover:text-[#f2efeb] hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Reliability
            </button>
            <button
              type="button"
              onClick={() => scrollToSection('threshold-risk')}
              className="hover:text-[#f2efeb] hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Threshold
            </button>
            <button
              type="button"
              onClick={() => scrollToSection('technical-report')}
              className="hover:text-[#f2efeb] hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Report
            </button>
          </nav>

          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={handleExportJson}
              className="inline-flex items-center gap-2 px-4 py-2 font-mono text-[11px] font-bold uppercase tracking-wider text-[#111113] bg-[#f2efeb] hover:bg-[#ff4d00] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              Export JSON Metrics
            </button>
          </div>
        </div>
      </header>

      {/* 3-Column Variation 2 Workbench */}
      <main className="flex-1 lg:grid lg:grid-cols-[290px_1fr_310px] xl:grid-cols-[310px_1fr_330px] lg:overflow-hidden">
        {/* Left Column: Datasets & Models */}
        <aside className="bg-[#111113]/90 border-b lg:border-b-0 lg:border-r border-[#f2efeb]/12 p-5 lg:overflow-y-auto space-y-7">
          <div>
            <div className="flex items-center justify-between mb-3">
              <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#ff4d00]">
                01. Dataset Domain
              </span>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-1 font-mono text-[10px] uppercase tracking-wider text-[#f2efeb]/80 hover:text-[#ff4d00] cursor-pointer whitespace-nowrap shrink-0"
              >
                <Upload className="w-3 h-3" />
                Upload CSV
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept=".csv,text/csv"
                onChange={handleCsvUpload}
                className="hidden"
              />
            </div>

            {uploadError && (
              <div className="mb-3 p-2.5 text-xs font-mono text-[#ff4d00] bg-[#ff4d00]/10 border border-[#ff4d00]/40">
                {uploadError}
              </div>
            )}

            <div className="space-y-2.5">
              {datasets.map((ds) => {
                const selected = ds.id === activeDataset.id;
                return (
                  <button
                    key={ds.id}
                    type="button"
                    onClick={() => setActiveDatasetId(ds.id)}
                    className={`w-full text-left p-3.5 border transition-colors cursor-pointer ${
                      selected
                        ? 'border-[#f2efeb] bg-white/[0.04]'
                        : 'border-[#f2efeb]/15 hover:border-[#f2efeb]/40 bg-transparent'
                    }`}
                  >
                    <div className="text-sm font-semibold text-[#f2efeb] truncate">
                      {ds.name}
                    </div>
                    <div className="font-mono text-[10.5px] uppercase text-[#f2efeb]/60 mt-1 tabular-nums">
                      {ds.domain} · n={ds.samples.length} · {ds.features.length} feat
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#ff4d00] block mb-3">
              02. Model Selection
            </span>
            <div className="space-y-2.5">
              {(
                ['logistic_regression', 'random_forest', 'naive_bayes'] as ModelId[]
              ).map((id) => {
                const m = experiment.models[id];
                const selected = activeModelId === id;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setActiveModelId(id)}
                    className={`w-full text-left p-3.5 border transition-colors cursor-pointer ${
                      selected
                        ? 'border-[#f2efeb] bg-white/[0.04]'
                        : 'border-[#f2efeb]/15 hover:border-[#f2efeb]/40 bg-transparent'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-sm font-semibold text-[#f2efeb]">
                        {m.modelName}
                      </span>
                      <span className="font-mono tabular-nums text-xs font-bold text-[#ff4d00]">
                        {m.metrics.uncalibrated.ece.toFixed(3)}
                      </span>
                    </div>
                    {selected && (
                      <p className="text-xs text-[#f2efeb]/65 mt-2 leading-relaxed">
                        {m.modelDescription}
                      </p>
                    )}
                  </button>
                );
              })}
            </div>
          </div>
        </aside>

        {/* Center Viewport Stage */}
        <section className="p-6 lg:p-8 lg:overflow-y-auto lg:border-r border-[#f2efeb]/12 space-y-6 min-w-0">
          {/* Editorial Hero & 4-cell KPI Grid */}
          <div id="overview">
            <div className="font-mono text-[11px] uppercase tracking-wider text-[#f2efeb]/60 mb-2">
              {activeDataset.domain} · Holdout n={experiment.testCount} · Train{' '}
              {experiment.trainCount} / Cal {experiment.calValCount} · Pos Rate{' '}
              {(experiment.testPositiveRate * 100).toFixed(1)}%
            </div>
            <h1 className="font-display font-extrabold text-3xl sm:text-5xl leading-[0.95] tracking-tight text-[#f2efeb] text-balance max-w-3xl">
              {activeDataset.name}
            </h1>
            <p className="text-sm text-[#f2efeb]/70 max-w-2xl mt-3 leading-relaxed">
              {activeDataset.description}
            </p>

            {/* 4-cell hairline-divided KPI grid */}
            <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-px bg-[#f2efeb]/15 border border-[#f2efeb]/15 mt-6">
              <div className="bg-[#111113] p-5">
                <div className="font-mono tabular-nums text-2xl sm:text-3xl font-bold text-[#ff4d00]">
                  {calibratedComparison.ece.toFixed(4)}
                </div>
                <div className="font-mono text-[10px] uppercase tracking-wider text-[#f2efeb]/60 mt-1.5">
                  Calibrated ECE (Raw {uncalMetrics.ece.toFixed(4)})
                </div>
                <div className="font-mono text-[11px] text-[#14b8a6] mt-1 tabular-nums">
                  {eceImprovementPct >= 0
                    ? `-${eceImprovementPct.toFixed(1)}% error`
                    : `+${Math.abs(eceImprovementPct).toFixed(1)}% delta`}
                </div>
              </div>

              <div className="bg-[#111113] p-5">
                <div className="font-mono tabular-nums text-2xl sm:text-3xl font-bold text-[#f2efeb]">
                  {calibratedComparison.brier.toFixed(4)}
                </div>
                <div className="font-mono text-[10px] uppercase tracking-wider text-[#f2efeb]/60 mt-1.5">
                  Brier Score (Raw {uncalMetrics.brier.toFixed(4)})
                </div>
                <div className="font-mono text-[11px] text-[#f2efeb]/55 mt-1 tabular-nums">
                  Rel {calibratedComparison.brierReliability.toFixed(4)}
                </div>
              </div>

              <div className="bg-[#111113] p-5">
                <div className="font-mono tabular-nums text-2xl sm:text-3xl font-bold text-[#f2efeb]">
                  {calibratedComparison.logLoss.toFixed(4)}
                </div>
                <div className="font-mono text-[10px] uppercase tracking-wider text-[#f2efeb]/60 mt-1.5">
                  Log Loss (Raw {uncalMetrics.logLoss.toFixed(4)})
                </div>
                <div className="font-mono text-[11px] text-[#f2efeb]/55 mt-1 tabular-nums">
                  MCE {calibratedComparison.mce.toFixed(4)}
                </div>
              </div>

              <div className="bg-[#111113] p-5">
                <div className="font-mono tabular-nums text-2xl sm:text-3xl font-bold text-[#f2efeb]">
                  {calibratedComparison.rocAuc.toFixed(4)}
                </div>
                <div className="font-mono text-[10px] uppercase tracking-wider text-[#f2efeb]/60 mt-1.5">
                  ROC-AUC (Raw {uncalMetrics.rocAuc.toFixed(4)})
                </div>
                <div className="font-mono text-[11px] text-[#f2efeb]/55 mt-1">
                  Ranking Preserved
                </div>
              </div>
            </div>
          </div>

          <ReliabilityDiagram
            evaluation={activeEval}
            activeMethod={activeMethod}
            onSelectMethod={setActiveMethod}
          />

          <CalibrationShiftPlot
            evaluation={activeEval}
            experiment={experiment}
            onSelectModel={setActiveModelId}
          />

          <MetricsTable
            experiment={experiment}
            activeModelId={activeModelId}
            activeMethod={activeMethod}
            onSelect={(modelId, method) => {
              setActiveModelId(modelId);
              setActiveMethod(method);
            }}
          />

          <DecisionSimulator
            dataset={activeDataset}
            evaluation={activeEval}
            testLabels={experiment.testLabels}
            threshold={threshold}
            onThresholdChange={setThreshold}
          />

          <SampleInspector
            dataset={activeDataset}
            experiment={experiment}
            evaluation={activeEval}
            thresholdCutoff={threshold}
          />

          <TechnicalReport dataset={activeDataset} experiment={experiment} />
        </section>

        {/* Right Panel: Experiment Parameters & Live Utility */}
        <aside className="bg-[#111113]/90 border-t lg:border-t-0 border-[#f2efeb]/12 p-5 lg:overflow-y-auto space-y-6">
          <div>
            <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#ff4d00] block mb-4">
              03. Experiment Params
            </span>

            <div className="space-y-5">
              <div>
                <div className="flex justify-between font-mono text-[11px] mb-1.5">
                  <span className="text-[#f2efeb]/75 uppercase">Reliability Bins</span>
                  <span className="tabular-nums font-bold text-[#f2efeb]">
                    {config.binCount}
                  </span>
                </div>
                <input
                  type="range"
                  min={6}
                  max={15}
                  step={1}
                  value={config.binCount}
                  onChange={(e) =>
                    setConfig((c) => ({ ...c, binCount: Number(e.target.value) }))
                  }
                  className="w-full accent-[#ff4d00] cursor-pointer"
                />
              </div>

              <div>
                <span className="block font-mono text-[11px] uppercase text-[#f2efeb]/75 mb-2">
                  Binning Strategy
                </span>
                <div className="grid grid-cols-2 border border-[#f2efeb]/20 bg-[#18181b]">
                  {(['uniform', 'quantile'] as BinningStrategy[]).map((strat) => (
                    <button
                      key={strat}
                      type="button"
                      onClick={() =>
                        setConfig((c) => ({ ...c, binningStrategy: strat }))
                      }
                      className={`py-1.5 font-mono text-[11px] uppercase tracking-wider transition-colors cursor-pointer ${
                        config.binningStrategy === strat
                          ? 'bg-[#f2efeb] text-[#111113] font-bold'
                          : 'text-[#f2efeb]/70 hover:text-[#f2efeb]'
                      }`}
                    >
                      {strat}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <div className="flex justify-between font-mono text-[11px] mb-1.5">
                  <span className="text-[#f2efeb]/75 uppercase">Calibration Split</span>
                  <span className="tabular-nums font-bold text-[#f2efeb]">
                    {Math.round(config.calRatio * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0.15}
                  max={0.35}
                  step={0.05}
                  value={config.calRatio}
                  onChange={(e) =>
                    setConfig((c) => ({ ...c, calRatio: Number(e.target.value) }))
                  }
                  className="w-full accent-[#ff4d00] cursor-pointer"
                />
              </div>

              <div>
                <div className="flex justify-between font-mono text-[11px] mb-1.5">
                  <span className="text-[#f2efeb]/75 uppercase">Forest Trees</span>
                  <span className="tabular-nums font-bold text-[#f2efeb]">
                    {config.rfTrees}
                  </span>
                </div>
                <input
                  type="range"
                  min={15}
                  max={80}
                  step={5}
                  value={config.rfTrees}
                  onChange={(e) =>
                    setConfig((c) => ({ ...c, rfTrees: Number(e.target.value) }))
                  }
                  className="w-full accent-[#ff4d00] cursor-pointer"
                />
              </div>

              <div>
                <div className="flex justify-between font-mono text-[11px] mb-1.5">
                  <span className="text-[#f2efeb]/75 uppercase">Forest Max Depth</span>
                  <span className="tabular-nums font-bold text-[#f2efeb]">
                    {config.rfMaxDepth}
                  </span>
                </div>
                <input
                  type="range"
                  min={3}
                  max={8}
                  step={1}
                  value={config.rfMaxDepth}
                  onChange={(e) =>
                    setConfig((c) => ({ ...c, rfMaxDepth: Number(e.target.value) }))
                  }
                  className="w-full accent-[#ff4d00] cursor-pointer"
                />
              </div>
            </div>
          </div>

          {/* Live Net Utility Summary */}
          <div className="border-t border-[#f2efeb]/15 pt-5">
            <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#f2efeb]/55 block">
              Calibrated Utility Gain
            </span>
            <div
              className={`font-mono tabular-nums text-3xl font-bold mt-2 ${
                liveUtilityGain.delta >= 0 ? 'text-[#14b8a6]' : 'text-[#f59e0b]'
              }`}
            >
              {formatMoney(liveUtilityGain.delta)}
            </div>
            <p className="text-xs text-[#f2efeb]/65 mt-1.5 leading-relaxed">
              Net value difference at{' '}
              <span className="font-mono tabular-nums text-[#f2efeb]">
                {(threshold * 100).toFixed(0)}%
              </span>{' '}
              decision cutoff using{' '}
              {activeMethod === 'isotonic' ? 'Isotonic' : 'Platt'} calibrated
              probabilities vs. raw scores.
            </p>
          </div>

          <button
            type="button"
            onClick={() =>
              setConfig((c) => ({ ...c, seed: ((c.seed * 7 + 13) % 997) + 1 }))
            }
            className="w-full inline-flex items-center justify-center gap-2 px-4 py-3 border border-[#f2efeb] text-[#f2efeb] hover:bg-[#f2efeb] hover:text-[#111113] font-mono text-[11px] uppercase tracking-wider font-bold transition-colors cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Resample &amp; Retrain (Seed {config.seed})
          </button>

          <div className="border-t border-[#f2efeb]/15 pt-5">
            <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#ff4d00] block mb-2">
              Calibration Principle
            </span>
            <p className="text-xs text-[#f2efeb]/65 leading-relaxed">
              Calibration preserves rank discrimination while aligning predicted
              probabilities with empirical event frequencies, ensuring a{' '}
              <span className="font-mono tabular-nums text-[#f2efeb]">70%</span>{' '}
              risk estimate materializes near{' '}
              <span className="font-mono tabular-nums text-[#f2efeb]">70%</span>{' '}
              of the time.
            </p>
          </div>
        </aside>
      </main>
    </div>
  );
}
