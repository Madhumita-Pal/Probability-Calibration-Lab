function clampProb(p: number): number {
  return Math.min(1 - 1e-6, Math.max(1e-6, p));
}

export function probToLogit(p: number): number {
  const cp = clampProb(p);
  return Math.log(cp / (1 - cp));
}

export interface PlattCalibrator {
  A: number;
  B: number;
  calibrate: (rawProb: number) => number;
  calibrateMany: (rawProbs: number[]) => number[];
}

/**
 * Platt Scaling (Platt 1999; Lin, Lin & Weng 2007 stabilized Newton-Raphson).
 * Fits P(y = 1 | z) = 1 / (1 + exp(A * z + B)) on validation log-odds z = logit(p_raw).
 */
export function fitPlattScaling(
  valProbs: number[],
  valLabels: (0 | 1)[]
): PlattCalibrator {
  const deci = valProbs.map(probToLogit);
  const n = deci.length;

  let prior1 = 0;
  for (let i = 0; i < n; i++) {
    if (valLabels[i] === 1) prior1++;
  }
  const prior0 = n - prior1;

  const hiTarget = (prior1 + 1) / (prior1 + 2);
  const loTarget = 1 / (prior0 + 2);
  const t = valLabels.map((y) => (y === 1 ? hiTarget : loTarget));

  let A = 0;
  let B = Math.log((prior0 + 1) / (prior1 + 1));
  const maxIter = 120;
  const minStep = 1e-10;
  const sigma = 1e-12;

  const computeObj = (a: number, b: number): number => {
    let fval = 0;
    for (let i = 0; i < n; i++) {
      const fApB = deci[i] * a + b;
      if (fApB >= 0) {
        fval += t[i] * fApB + Math.log(1 + Math.exp(-fApB));
      } else {
        fval += (t[i] - 1) * fApB + Math.log(1 + Math.exp(fApB));
      }
    }
    return fval;
  };

  let fval = computeObj(A, B);

  for (let iter = 0; iter < maxIter; iter++) {
    let h11 = sigma;
    let h22 = sigma;
    let h21 = 0;
    let g1 = 0;
    let g2 = 0;

    for (let i = 0; i < n; i++) {
      const fApB = deci[i] * A + B;
      let p: number;
      let q: number;
      if (fApB >= 0) {
        p = Math.exp(-fApB) / (1 + Math.exp(-fApB));
        q = 1 / (1 + Math.exp(-fApB));
      } else {
        p = 1 / (1 + Math.exp(fApB));
        q = Math.exp(fApB) / (1 + Math.exp(fApB));
      }
      const d2 = p * q;
      h11 += deci[i] * deci[i] * d2;
      h22 += d2;
      h21 += deci[i] * d2;
      const d1 = t[i] - p;
      g1 += deci[i] * d1;
      g2 += d1;
    }

    if (Math.abs(g1) < 1e-5 && Math.abs(g2) < 1e-5) {
      break;
    }

    const det = h11 * h22 - h21 * h21;
    if (Math.abs(det) < 1e-15) break;
    const dA = -(h22 * g1 - h21 * g2) / det;
    const dB = -(-h21 * g1 + h11 * g2) / det;
    const gd = g1 * dA + g2 * dB;

    let stepsize = 1;
    while (stepsize >= minStep) {
      const newA = A + stepsize * dA;
      const newB = B + stepsize * dB;
      const newf = computeObj(newA, newB);
      if (newf < fval + 0.0001 * stepsize * gd) {
        A = newA;
        B = newB;
        fval = newf;
        break;
      }
      stepsize /= 2;
    }

    if (stepsize < minStep) break;
  }

  const calibrate = (rawProb: number): number => {
    const z = probToLogit(rawProb);
    const fApB = A * z + B;
    let p: number;
    if (fApB >= 0) {
      p = Math.exp(-fApB) / (1 + Math.exp(-fApB));
    } else {
      p = 1 / (1 + Math.exp(fApB));
    }
    return clampProb(p);
  };

  return {
    A,
    B,
    calibrate,
    calibrateMany: (rawProbs: number[]) => rawProbs.map(calibrate),
  };
}

export interface IsotonicCalibrator {
  knots: { xMin: number; xMax: number; y: number }[];
  calibrate: (rawProb: number) => number;
  calibrateMany: (rawProbs: number[]) => number[];
}

/**
 * Isotonic Regression via Pool Adjacent Violators Algorithm (PAVA).
 * Fits a non-parametric monotonic non-decreasing mapping on validation predictions,
 * aggregating ties and using piecewise linear interpolation between block centers.
 */
export function fitIsotonicRegression(
  valProbs: number[],
  valLabels: (0 | 1)[]
): IsotonicCalibrator {
  const pairs = valProbs
    .map((x, idx) => ({ x, y: valLabels[idx] as number }))
    .sort((a, b) => a.x - b.x);

  // Merge exact duplicate x values first
  interface Block {
    xMin: number;
    xMax: number;
    sumY: number;
    weight: number;
    meanY: number;
  }

  const blocks: Block[] = [];
  for (const item of pairs) {
    const last = blocks[blocks.length - 1];
    if (last && Math.abs(last.xMax - item.x) < 1e-12) {
      last.sumY += item.y;
      last.weight += 1;
      last.meanY = last.sumY / last.weight;
    } else {
      blocks.push({
        xMin: item.x,
        xMax: item.x,
        sumY: item.y,
        weight: 1,
        meanY: item.y,
      });
    }
  }

  // Pool Adjacent Violators Algorithm (PAVA)
  const pooled: Block[] = [];
  for (const block of blocks) {
    pooled.push({ ...block });
    while (pooled.length >= 2) {
      const curr = pooled[pooled.length - 1];
      const prev = pooled[pooled.length - 2];
      if (prev.meanY > curr.meanY) {
        prev.xMax = curr.xMax;
        prev.sumY += curr.sumY;
        prev.weight += curr.weight;
        prev.meanY = prev.sumY / prev.weight;
        pooled.pop();
      } else {
        break;
      }
    }
  }

  const knots = pooled.map((b) => ({
    xMin: b.xMin,
    xMax: b.xMax,
    y: clampProb(b.meanY),
  }));

  // Midpoint interpolation anchors matching scikit-learn IsotonicRegression out_of_bounds='clip'
  const anchors = knots.map((k) => ({
    x: (k.xMin + k.xMax) / 2,
    y: k.y,
  }));

  const calibrate = (rawProb: number): number => {
    if (anchors.length === 0) return clampProb(rawProb);
    if (rawProb <= anchors[0].x) return anchors[0].y;
    if (rawProb >= anchors[anchors.length - 1].x) return anchors[anchors.length - 1].y;

    // Binary search for bracketing anchors
    let lo = 0;
    let hi = anchors.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (anchors[mid].x <= rawProb) lo = mid;
      else hi = mid;
    }

    const left = anchors[lo];
    const right = anchors[hi];
    const span = right.x - left.x;
    if (span <= 1e-12) return clampProb((left.y + right.y) / 2);
    const ratio = (rawProb - left.x) / span;
    return clampProb(left.y + ratio * (right.y - left.y));
  };

  return {
    knots,
    calibrate,
    calibrateMany: (rawProbs: number[]) => rawProbs.map(calibrate),
  };
}
