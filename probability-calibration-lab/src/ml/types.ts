export type ModelId = 'logistic_regression' | 'random_forest' | 'naive_bayes';

export type CalibrationMethod = 'uncalibrated' | 'platt' | 'isotonic';

export type BinningStrategy = 'uniform' | 'quantile';

export interface FeatureSpec {
  name: string;
  label: string;
  unit: string;
  min: number;
  max: number;
  step: number;
}

export interface DataSample {
  id: number;
  features: number[];
  label: 0 | 1;
  trueProb?: number;
}

export interface DatasetSpec {
  id: string;
  name: string;
  domain: 'Healthcare' | 'Finance' | 'Marketing' | 'Custom';
  description: string;
  positiveLabel: string;
  negativeLabel: string;
  decisionContext: {
    actionName: string;
    defaultThreshold: number;
    benefitTruePositive: number;
    costFalsePositive: number;
    costFalseNegative: number;
    unitLabel: string;
  };
  features: FeatureSpec[];
  samples: DataSample[];
}

export interface ReliabilityBin {
  binIndex: number;
  lower: number;
  upper: number;
  midpoint: number;
  count: number;
  meanPredicted: number;
  empiricalFreq: number;
  absError: number;
}

export interface CalibrationMetrics {
  ece: number;
  mce: number;
  brier: number;
  brierReliability: number;
  brierResolution: number;
  brierUncertainty: number;
  logLoss: number;
  rocAuc: number;
  meanPred: number;
  empiricalRate: number;
  bins: ReliabilityBin[];
}

export interface CalibrationMappingPoint {
  raw: number;
  platt: number;
  isotonic: number;
}

export interface ModelEvaluation {
  modelId: ModelId;
  modelName: string;
  modelShortName: string;
  modelDescription: string;
  trainTimeMs: number;
  testRawProbs: number[];
  testPlattProbs: number[];
  testIsotonicProbs: number[];
  metrics: Record<CalibrationMethod, CalibrationMetrics>;
  plattParams: { A: number; B: number };
  isotonicKnots: number;
  mappingCurve: CalibrationMappingPoint[];
  predictSingle: (features: number[]) => {
    raw: number;
    platt: number;
    isotonic: number;
  };
}

export interface ExperimentResult {
  datasetId: string;
  datasetName: string;
  totalSamples: number;
  trainCount: number;
  calValCount: number;
  testCount: number;
  testPositiveRate: number;
  testLabels: (0 | 1)[];
  testSamples: DataSample[];
  featureNames: string[];
  models: Record<ModelId, ModelEvaluation>;
  binCount: number;
  binningStrategy: BinningStrategy;
}

export interface TrainingConfig {
  seed: number;
  trainRatio: number;
  calRatio: number;
  binCount: number;
  binningStrategy: BinningStrategy;
  rfTrees: number;
  rfMaxDepth: number;
  lrPenalty: number;
}
