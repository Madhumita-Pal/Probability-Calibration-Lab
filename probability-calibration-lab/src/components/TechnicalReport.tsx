import React from 'react';
import { Download } from 'lucide-react';
import { DatasetSpec, ExperimentResult, ModelId } from '../ml/types';

interface TechnicalReportProps {
  dataset: DatasetSpec;
  experiment: ExperimentResult;
}

export function buildMarkdownReport(
  dataset: DatasetSpec,
  experiment: ExperimentResult
): string {
  const lr = experiment.models.logistic_regression;
  const rf = experiment.models.random_forest;
  const nb = experiment.models.naive_bayes;

  const lines = [
    `# Probability Calibration Evaluation Report: ${dataset.name}`,
    ``,
    `**Domain:** ${dataset.domain} | **Dataset Size:** ${experiment.totalSamples} (Train ${experiment.trainCount} / Calibration-Val ${experiment.calValCount} / Holdout Test ${experiment.testCount}) | **Test Positive Rate:** ${(experiment.testPositiveRate * 100).toFixed(2)}%`,
    ``,
    `## 1. Benchmark Results (Holdout Test Split)`,
    ``,
    `| Classifier | Regime | ECE | MCE | Brier Score | Log Loss | ROC-AUC |`,
    `| --- | --- | ---: | ---: | ---: | ---: | ---: |`,
  ];

  const ids: ModelId[] = ['logistic_regression', 'random_forest', 'naive_bayes'];
  for (const id of ids) {
    const m = experiment.models[id];
    for (const reg of ['uncalibrated', 'platt', 'isotonic'] as const) {
      const met = m.metrics[reg];
      lines.push(
        `| ${m.modelName} | ${reg} | ${met.ece.toFixed(4)} | ${met.mce.toFixed(4)} | ${met.brier.toFixed(4)} | ${met.logLoss.toFixed(4)} | ${met.rocAuc.toFixed(4)} |`
      );
    }
  }

  lines.push(
    ``,
    `## 2. Key Empirical Findings`,
    ``,
    `- **Tree Ensemble Shrinkage (${rf.modelName}):** Raw Random Forest vote averages achieved ROC-AUC ${rf.metrics.uncalibrated.rocAuc.toFixed(3)}, with uncalibrated ECE ${rf.metrics.uncalibrated.ece.toFixed(4)}, Platt ECE ${rf.metrics.platt.ece.toFixed(4)}, and Isotonic ECE ${rf.metrics.isotonic.ece.toFixed(4)}.`,
    `- **Independence Violation & Overconfidence (${nb.modelName}):** Naive Bayes produced extreme probability estimates (uncalibrated ECE ${nb.metrics.uncalibrated.ece.toFixed(4)}, Log Loss ${nb.metrics.uncalibrated.logLoss.toFixed(4)}). Post-hoc Platt calibration reduced Log Loss to ${nb.metrics.platt.logLoss.toFixed(4)} and ECE to ${nb.metrics.platt.ece.toFixed(4)}.`,
    `- **Linear Log-Odds Baseline (${lr.modelName}):** Logistic Regression started with ECE ${lr.metrics.uncalibrated.ece.toFixed(4)} and Brier score ${lr.metrics.uncalibrated.brier.toFixed(4)}.`,
    ``,
    `## 3. Why Calibrated Probabilities Matter in Decision-Making`,
    ``,
    `Rank-ordering metrics such as ROC-AUC evaluate whether positive cases score higher than negative cases, but operational systems act on **absolute probability thresholds** and **expected cost calculations**. In ${dataset.domain.toLowerCase()} workflows (${dataset.decisionContext.actionName}), setting a threshold based on cost-benefit ratios requires that a predicted 30% risk corresponds to an empirical 30% event rate. Monotonic calibration bridges ranking and risk assessment without sacrificing discrimination.`,
    ``
  );

  return lines.join('\n');
}

export const TechnicalReport: React.FC<TechnicalReportProps> = ({
  dataset,
  experiment,
}) => {
  const lr = experiment.models.logistic_regression;
  const rf = experiment.models.random_forest;
  const nb = experiment.models.naive_bayes;

  const rfBestCal =
    rf.metrics.platt.ece <= rf.metrics.isotonic.ece ? 'Platt Scaling' : 'Isotonic Regression';
  const rfBestEce = Math.min(rf.metrics.platt.ece, rf.metrics.isotonic.ece);
  const rfEceDropPct =
    rf.metrics.uncalibrated.ece > 1e-6
      ? ((rf.metrics.uncalibrated.ece - rfBestEce) / rf.metrics.uncalibrated.ece) * 100
      : 0;

  const nbBestEce = Math.min(nb.metrics.platt.ece, nb.metrics.isotonic.ece);
  const nbEceDropPct =
    nb.metrics.uncalibrated.ece > 1e-6
      ? ((nb.metrics.uncalibrated.ece - nbBestEce) / nb.metrics.uncalibrated.ece) * 100
      : 0;

  const handleDownloadMarkdown = () => {
    const md = buildMarkdownReport(dataset, experiment);
    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${dataset.id}_calibration_report.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section
      id="technical-report"
      className="bg-[#18181b] border border-[#f2efeb]/15 p-6 lg:p-8"
    >
      <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-4 pb-5 border-b border-[#f2efeb]/15">
        <div>
          <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-[#ff4d00] block mb-1">
            07. Technical Findings
          </span>
          <h2 className="text-xl font-bold text-[#f2efeb] tracking-tight">
            Calibration Report &amp; Decision Implications
          </h2>
          <p className="text-xs text-[#f2efeb]/60 mt-1 font-mono">
            HOLDOUT N={experiment.testCount} · SPLIT {experiment.trainCount}/{experiment.calValCount}/{experiment.testCount}
          </p>
        </div>

        <button
          type="button"
          onClick={handleDownloadMarkdown}
          className="inline-flex items-center gap-2 px-3.5 py-2 font-mono text-[11px] uppercase tracking-wider text-[#f2efeb] border border-[#f2efeb] hover:bg-[#f2efeb] hover:text-[#111113] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
        >
          <Download className="w-3.5 h-3.5" />
          Download Report (.MD)
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8 mt-6 text-sm text-[#f2efeb]/75 leading-relaxed">
        <div>
          <h3 className="font-mono text-xs uppercase tracking-wider text-[#f2efeb] mb-2">
            01. Empirical Comparison
          </h3>
          <p>
            On {dataset.name}, <strong className="text-[#f2efeb]">{lr.modelShortName}</strong>{' '}
            established a baseline ECE of{' '}
            <span className="font-mono tabular-nums text-[#f2efeb]">
              {lr.metrics.uncalibrated.ece.toFixed(4)}
            </span>{' '}
            (AUC{' '}
            <span className="font-mono tabular-nums">
              {lr.metrics.uncalibrated.rocAuc.toFixed(3)}
            </span>
            ). <strong className="text-[#f2efeb]">{rf.modelShortName}</strong> showed tree-averaging
            variance (raw ECE{' '}
            <span className="font-mono tabular-nums">
              {rf.metrics.uncalibrated.ece.toFixed(4)}
            </span>
            ), whereas <strong className="text-[#f2efeb]">{nb.modelShortName}</strong> exhibited
            severe overconfidence from correlated features (raw ECE{' '}
            <span className="font-mono tabular-nums text-[#f59e0b]">
              {nb.metrics.uncalibrated.ece.toFixed(4)}
            </span>
            , Log Loss{' '}
            <span className="font-mono tabular-nums">
              {nb.metrics.uncalibrated.logLoss.toFixed(4)}
            </span>
            ).
          </p>
        </div>

        <div>
          <h3 className="font-mono text-xs uppercase tracking-wider text-[#f2efeb] mb-2">
            02. Platt vs. Isotonic
          </h3>
          <p>
            Fitting calibrators strictly on the {experiment.calValCount}-sample validation fold
            prevented test leakage. On Random Forest,{' '}
            <strong className="text-[#f2efeb]">{rfBestCal}</strong>{' '}
            {rfEceDropPct >= 0 ? 'reduced ECE by' : 'shifted ECE by'}{' '}
            <span className="font-mono tabular-nums text-[#14b8a6] font-bold">
              {Math.abs(rfEceDropPct).toFixed(1)}%
            </span>{' '}
            (to <span className="font-mono tabular-nums">{rfBestEce.toFixed(4)}</span>). On Naive
            Bayes, calibration {nbEceDropPct >= 0 ? 'cut ECE by' : 'adjusted ECE by'}{' '}
            <span className="font-mono tabular-nums text-[#14b8a6] font-bold">
              {Math.abs(nbEceDropPct).toFixed(1)}%
            </span>{' '}
            (to <span className="font-mono tabular-nums">{nbBestEce.toFixed(4)}</span>).
          </p>
        </div>

        <div>
          <h3 className="font-mono text-xs uppercase tracking-wider text-[#f2efeb] mb-2">
            03. Decision Trustworthiness
          </h3>
          <p>
            High ROC-AUC only guarantees relative rank ordering. Operational risk systems in{' '}
            {dataset.domain.toLowerCase()} ({dataset.decisionContext.actionName}) require absolute
            likelihoods to evaluate cost-weighted thresholds. Monotonic calibration preserves
            ranking while ensuring a{' '}
            <span className="font-mono tabular-nums text-[#f2efeb]">70%</span> predicted risk
            corresponds to an empirical <span className="font-mono tabular-nums text-[#f2efeb]">70%</span>{' '}
            event rate.
          </p>
        </div>
      </div>
    </section>
  );
};
