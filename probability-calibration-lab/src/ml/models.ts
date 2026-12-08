import { createRng } from './datasets';

export interface TrainedClassifier {
  predictProb: (features: number[]) => number;
  predictProbs: (X: number[][]) => number[];
}

function clampProb(p: number): number {
  return Math.min(1 - 1e-6, Math.max(1e-6, p));
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

class StandardScaler {
  means: number[] = [];
  stds: number[] = [];

  fit(X: number[][]): void {
    const n = X.length;
    const d = X[0].length;
    this.means = new Array(d).fill(0);
    this.stds = new Array(d).fill(1);

    for (let i = 0; i < n; i++) {
      for (let j = 0; j < d; j++) {
        this.means[j] += X[i][j];
      }
    }
    for (let j = 0; j < d; j++) {
      this.means[j] /= n;
    }

    const vars = new Array(d).fill(0);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < d; j++) {
        const diff = X[i][j] - this.means[j];
        vars[j] += diff * diff;
      }
    }
    for (let j = 0; j < d; j++) {
      const s = Math.sqrt(vars[j] / Math.max(1, n));
      this.stds[j] = s > 1e-8 ? s : 1;
    }
  }

  transformRow(row: number[]): number[] {
    return row.map((v, j) => (v - this.means[j]) / this.stds[j]);
  }

  transform(X: number[][]): number[][] {
    return X.map((row) => this.transformRow(row));
  }
}

export function trainLogisticRegression(
  XTrain: number[][],
  yTrain: (0 | 1)[],
  l2Penalty = 0.05
): TrainedClassifier {
  const scaler = new StandardScaler();
  scaler.fit(XTrain);
  const Xs = scaler.transform(XTrain);

  const n = Xs.length;
  const d = Xs[0].length;
  const weights = new Array(d).fill(0);
  let bias = 0;

  // Adam optimizer for fast, reliable convergence
  const mW = new Array(d).fill(0);
  const vW = new Array(d).fill(0);
  let mB = 0;
  let vB = 0;
  const lr = 0.08;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const epochs = 320;

  for (let t = 1; t <= epochs; t++) {
    const gradW = new Array(d).fill(0);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      let z = bias;
      const row = Xs[i];
      for (let j = 0; j < d; j++) {
        z += weights[j] * row[j];
      }
      const p = sigmoid(z);
      const err = p - yTrain[i];
      gradB += err;
      for (let j = 0; j < d; j++) {
        gradW[j] += err * row[j];
      }
    }

    gradB /= n;
    for (let j = 0; j < d; j++) {
      gradW[j] = gradW[j] / n + l2Penalty * weights[j];
      mW[j] = beta1 * mW[j] + (1 - beta1) * gradW[j];
      vW[j] = beta2 * vW[j] + (1 - beta2) * gradW[j] * gradW[j];
      const mHat = mW[j] / (1 - Math.pow(beta1, t));
      const vHat = vW[j] / (1 - Math.pow(beta2, t));
      weights[j] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
    }

    mB = beta1 * mB + (1 - beta1) * gradB;
    vB = beta2 * vB + (1 - beta2) * gradB * gradB;
    const mBHat = mB / (1 - Math.pow(beta1, t));
    const vBHat = vB / (1 - Math.pow(beta2, t));
    bias -= (lr * mBHat) / (Math.sqrt(vBHat) + eps);
  }

  const predictProb = (features: number[]): number => {
    const row = scaler.transformRow(features);
    let z = bias;
    for (let j = 0; j < d; j++) {
      z += weights[j] * row[j];
    }
    return clampProb(sigmoid(z));
  };

  return {
    predictProb,
    predictProbs: (X: number[][]) => X.map(predictProb),
  };
}

interface TreeNode {
  isLeaf: boolean;
  prob: number;
  featureIndex?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

function giniImpurity(posCount: number, totalCount: number): number {
  if (totalCount === 0) return 0;
  const p = posCount / totalCount;
  return 2 * p * (1 - p);
}

function buildDecisionTree(
  X: number[][],
  y: (0 | 1)[],
  indices: number[],
  depth: number,
  maxDepth: number,
  minSamplesLeaf: number,
  maxFeatures: number,
  rng: () => number
): TreeNode {
  let posCount = 0;
  for (let i = 0; i < indices.length; i++) {
    posCount += y[indices[i]];
  }
  const n = indices.length;
  const leafProb = posCount / Math.max(1, n);

  if (depth >= maxDepth || n < minSamplesLeaf * 2 || posCount === 0 || posCount === n) {
    return { isLeaf: true, prob: clampProb(leafProb) };
  }

  const totalFeatures = X[0].length;
  const featureOrder = Array.from({ length: totalFeatures }, (_, k) => k);
  for (let i = featureOrder.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = featureOrder[i];
    featureOrder[i] = featureOrder[j];
    featureOrder[j] = tmp;
  }
  const candidateFeatures = featureOrder.slice(0, Math.min(maxFeatures, totalFeatures));

  const parentGini = giniImpurity(posCount, n);
  let bestGain = 0;
  let bestFeature = -1;
  let bestThreshold = 0;

  for (const fIdx of candidateFeatures) {
    // Sort subset indices by feature value
    const sorted = [...indices].sort((a, b) => X[a][fIdx] - X[b][fIdx]);
    let leftPos = 0;
    let leftCount = 0;

    for (let i = 0; i < sorted.length - 1; i++) {
      const idx = sorted[i];
      const nextIdx = sorted[i + 1];
      leftPos += y[idx];
      leftCount++;
      const rightCount = n - leftCount;

      if (X[idx][fIdx] === X[nextIdx][fIdx]) continue;
      if (leftCount < minSamplesLeaf || rightCount < minSamplesLeaf) continue;

      const rightPos = posCount - leftPos;
      const weightedGini =
        (leftCount / n) * giniImpurity(leftPos, leftCount) +
        (rightCount / n) * giniImpurity(rightPos, rightCount);
      const gain = parentGini - weightedGini;

      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = fIdx;
        bestThreshold = (X[idx][fIdx] + X[nextIdx][fIdx]) / 2;
      }
    }
  }

  if (bestFeature === -1 || bestGain <= 1e-6) {
    return { isLeaf: true, prob: clampProb(leafProb) };
  }

  const leftIndices: number[] = [];
  const rightIndices: number[] = [];
  for (const idx of indices) {
    if (X[idx][bestFeature] <= bestThreshold) {
      leftIndices.push(idx);
    } else {
      rightIndices.push(idx);
    }
  }

  if (leftIndices.length === 0 || rightIndices.length === 0) {
    return { isLeaf: true, prob: clampProb(leafProb) };
  }

  return {
    isLeaf: false,
    prob: clampProb(leafProb),
    featureIndex: bestFeature,
    threshold: bestThreshold,
    left: buildDecisionTree(X, y, leftIndices, depth + 1, maxDepth, minSamplesLeaf, maxFeatures, rng),
    right: buildDecisionTree(X, y, rightIndices, depth + 1, maxDepth, minSamplesLeaf, maxFeatures, rng),
  };
}

function predictTree(node: TreeNode, features: number[]): number {
  let curr: TreeNode = node;
  while (!curr.isLeaf) {
    if (features[curr.featureIndex!] <= curr.threshold!) {
      curr = curr.left!;
    } else {
      curr = curr.right!;
    }
  }
  return curr.prob;
}

export function trainRandomForest(
  XTrain: number[][],
  yTrain: (0 | 1)[],
  nTrees = 45,
  maxDepth = 5,
  seed = 42
): TrainedClassifier {
  const rng = createRng(seed + 777);
  const n = XTrain.length;
  const d = XTrain[0].length;
  const maxFeatures = Math.max(2, Math.round(Math.sqrt(d)));
  const minSamplesLeaf = 3;
  const trees: TreeNode[] = [];

  for (let t = 0; t < nTrees; t++) {
    const bootIndices: number[] = [];
    for (let i = 0; i < n; i++) {
      bootIndices.push(Math.floor(rng() * n));
    }
    trees.push(
      buildDecisionTree(XTrain, yTrain, bootIndices, 0, maxDepth, minSamplesLeaf, maxFeatures, rng)
    );
  }

  const predictProb = (features: number[]): number => {
    let sum = 0;
    for (let t = 0; t < trees.length; t++) {
      sum += predictTree(trees[t], features);
    }
    return clampProb(sum / trees.length);
  };

  return {
    predictProb,
    predictProbs: (X: number[][]) => X.map(predictProb),
  };
}

export function trainGaussianNaiveBayes(
  XTrain: number[][],
  yTrain: (0 | 1)[]
): TrainedClassifier {
  const n = XTrain.length;
  const d = XTrain[0].length;

  const counts = [0, 0];
  const means = [new Array(d).fill(0), new Array(d).fill(0)];
  const vars = [new Array(d).fill(0), new Array(d).fill(0)];

  for (let i = 0; i < n; i++) {
    const c = yTrain[i];
    counts[c]++;
    for (let j = 0; j < d; j++) {
      means[c][j] += XTrain[i][j];
    }
  }

  for (let c = 0; c < 2; c++) {
    const cnt = Math.max(1, counts[c]);
    for (let j = 0; j < d; j++) {
      means[c][j] /= cnt;
    }
  }

  for (let i = 0; i < n; i++) {
    const c = yTrain[i];
    for (let j = 0; j < d; j++) {
      const diff = XTrain[i][j] - means[c][j];
      vars[c][j] += diff * diff;
    }
  }

  // Variance smoothing (sklearn var_smoothing style)
  let maxGlobalVar = 1e-6;
  const globalMean = new Array(d).fill(0);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) globalMean[j] += XTrain[i][j];
  }
  for (let j = 0; j < d; j++) globalMean[j] /= n;
  for (let j = 0; j < d; j++) {
    let gv = 0;
    for (let i = 0; i < n; i++) {
      const diff = XTrain[i][j] - globalMean[j];
      gv += diff * diff;
    }
    gv /= n;
    if (gv > maxGlobalVar) maxGlobalVar = gv;
  }
  const eps = 1e-6 * maxGlobalVar;

  for (let c = 0; c < 2; c++) {
    const cnt = Math.max(1, counts[c]);
    for (let j = 0; j < d; j++) {
      vars[c][j] = vars[c][j] / cnt + eps;
    }
  }

  const logPrior0 = Math.log(Math.max(1e-6, counts[0] / n));
  const logPrior1 = Math.log(Math.max(1e-6, counts[1] / n));

  const predictProb = (features: number[]): number => {
    let lp0 = logPrior0;
    let lp1 = logPrior1;

    for (let j = 0; j < d; j++) {
      const x = features[j];
      const v0 = vars[0][j];
      const v1 = vars[1][j];
      lp0 += -0.5 * (Math.log(2 * Math.PI * v0) + ((x - means[0][j]) ** 2) / v0);
      lp1 += -0.5 * (Math.log(2 * Math.PI * v1) + ((x - means[1][j]) ** 2) / v1);
    }

    const diff = lp1 - lp0;
    return clampProb(sigmoid(diff));
  };

  return {
    predictProb,
    predictProbs: (X: number[][]) => X.map(predictProb),
  };
}
