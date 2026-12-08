import { BinningStrategy, CalibrationMetrics, ReliabilityBin } from './types';

function clampProb(p: number): number {
  return Math.min(1 - 1e-12, Math.max(1e-12, p));
}

export function computeRocAuc(probs: number[], labels: (0 | 1)[]): number {
  const n = probs.length;
  const pairs = probs.map((p, idx) => ({ p, y: labels[idx] })).sort((a, b) => a.p - b.p);

  let nPos = 0;
  let nNeg = 0;
  for (let i = 0; i < n; i++) {
    if (labels[i] === 1) nPos++;
    else nNeg++;
  }
  if (nPos === 0 || nNeg === 0) return 0.5;

  // Mann-Whitney U statistic with average rank for ties
  let rankSumPos = 0;
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && pairs[j + 1].p === pairs[i].p) {
      j++;
    }
    const avgRank = (i + 1 + (j + 1)) / 2;
    for (let k = i; k <= j; k++) {
      if (pairs[k].y === 1) {
        rankSumPos += avgRank;
      }
    }
    i = j + 1;
  }

  const auc = (rankSumPos - (nPos * (nPos + 1)) / 2) / (nPos * nNeg);
  return Math.min(1, Math.max(0, auc));
}

export function computeCalibrationMetrics(
  probs: number[],
  labels: (0 | 1)[],
  binCount = 10,
  strategy: BinningStrategy = 'uniform'
): CalibrationMetrics {
  const n = probs.length;
  if (n === 0) {
    return {
      ece: 0,
      mce: 0,
      brier: 0,
      brierReliability: 0,
      brierResolution: 0,
      brierUncertainty: 0,
      logLoss: 0,
      rocAuc: 0.5,
      meanPred: 0,
      empiricalRate: 0,
      bins: [],
    };
  }

  let brierSum = 0;
  let logLossSum = 0;
  let predSum = 0;
  let labelSum = 0;

  for (let i = 0; i < n; i++) {
    const p = clampProb(probs[i]);
    const y = labels[i];
    brierSum += (p - y) * (p - y);
    logLossSum += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
    predSum += p;
    labelSum += y;
  }

  const empiricalRate = labelSum / n;
  const meanPred = predSum / n;
  const brierUncertainty = empiricalRate * (1 - empiricalRate);

  const bins: ReliabilityBin[] = [];

  if (strategy === 'uniform') {
    for (let m = 0; m < binCount; m++) {
      const lower = m / binCount;
      const upper = (m + 1) / binCount;
      bins.push({
        binIndex: m,
        lower,
        upper,
        midpoint: (lower + upper) / 2,
        count: 0,
        meanPredicted: 0,
        empiricalFreq: 0,
        absError: 0,
      });
    }

    const sumP = new Array(binCount).fill(0);
    const sumY = new Array(binCount).fill(0);
    for (let i = 0; i < n; i++) {
      const p = probs[i];
      let idx = Math.floor(p * binCount);
      if (idx >= binCount) idx = binCount - 1;
      if (idx < 0) idx = 0;
      bins[idx].count++;
      sumP[idx] += p;
      sumY[idx] += labels[i];
    }

    for (let m = 0; m < binCount; m++) {
      const cnt = bins[m].count;
      if (cnt > 0) {
        bins[m].meanPredicted = sumP[m] / cnt;
        bins[m].empiricalFreq = sumY[m] / cnt;
        bins[m].absError = Math.abs(bins[m].empiricalFreq - bins[m].meanPredicted);
      }
    }
  } else {
    // Quantile (equal-frequency) binning
    const sorted = probs
      .map((p, idx) => ({ p, y: labels[idx] }))
      .sort((a, b) => a.p - b.p);

    for (let m = 0; m < binCount; m++) {
      const start = Math.floor((m * n) / binCount);
      const end = Math.floor(((m + 1) * n) / binCount);
      const slice = sorted.slice(start, end);
      if (slice.length === 0) continue;

      let sP = 0;
      let sY = 0;
      for (const item of slice) {
        sP += item.p;
        sY += item.y;
      }
      const lower = slice[0].p;
      const upper = slice[slice.length - 1].p;
      const meanP = sP / slice.length;
      const empF = sY / slice.length;
      bins.push({
        binIndex: m,
        lower,
        upper,
        midpoint: meanP,
        count: slice.length,
        meanPredicted: meanP,
        empiricalFreq: empF,
        absError: Math.abs(empF - meanP),
      });
    }
  }

  let ece = 0;
  let mce = 0;
  let brierReliability = 0;
  let brierResolution = 0;

  for (const bin of bins) {
    if (bin.count === 0) continue;
    const weight = bin.count / n;
    ece += weight * bin.absError;
    if (bin.absError > mce) mce = bin.absError;
    brierReliability += weight * (bin.meanPredicted - bin.empiricalFreq) ** 2;
    brierResolution += weight * (bin.empiricalFreq - empiricalRate) ** 2;
  }

  return {
    ece,
    mce,
    brier: brierSum / n,
    brierReliability,
    brierResolution,
    brierUncertainty,
    logLoss: logLossSum / n,
    rocAuc: computeRocAuc(probs, labels),
    meanPred,
    empiricalRate,
    bins,
  };
}
