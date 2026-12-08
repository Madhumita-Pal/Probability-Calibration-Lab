import { fitIsotonicRegression, fitPlattScaling } from './calibration';
import { createRng } from './datasets';
import { computeCalibrationMetrics } from './metrics';
import {
  TrainedClassifier,
  trainGaussianNaiveBayes,
  trainLogisticRegression,
  trainRandomForest,
} from './models';
import {
  CalibrationMappingPoint,
  DatasetSpec,
  ExperimentResult,
  ModelEvaluation,
  ModelId,
  TrainingConfig,
} from './types';

function buildMappingCurve(
  plattFn: (p: number) => number,
  isoFn: (p: number) => number
): CalibrationMappingPoint[] {
  const pts: CalibrationMappingPoint[] = [];
  const steps = 60;
  for (let i = 0; i <= steps; i++) {
    const raw = Math.min(0.995, Math.max(0.005, i / steps));
    pts.push({
      raw,
      platt: plattFn(raw),
      isotonic: isoFn(raw),
    });
  }
  return pts;
}

export function runCalibrationExperiment(
  dataset: DatasetSpec,
  config: TrainingConfig
): ExperimentResult {
  const rng = createRng(config.seed);
  const shuffled = [...dataset.samples];
  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = shuffled[i];
    shuffled[i] = shuffled[j];
    shuffled[j] = tmp;
  }

  const n = shuffled.length;
  const trainEnd = Math.floor(n * config.trainRatio);
  const calEnd = Math.min(n - 30, trainEnd + Math.floor(n * config.calRatio));

  const trainSamples = shuffled.slice(0, trainEnd);
  const calSamples = shuffled.slice(trainEnd, calEnd);
  const testSamples = shuffled.slice(calEnd);

  const XTrain = trainSamples.map((s) => s.features);
  const yTrain = trainSamples.map((s) => s.label);
  const XCal = calSamples.map((s) => s.features);
  const yCal = calSamples.map((s) => s.label);
  const XTest = testSamples.map((s) => s.features);
  const yTest = testSamples.map((s) => s.label);

  const testPositiveRate =
    yTest.reduce<number>((acc, y) => acc + y, 0) / Math.max(1, yTest.length);

  const modelSpecs: {
    id: ModelId;
    name: string;
    shortName: string;
    description: string;
    train: () => TrainedClassifier;
  }[] = [
    {
      id: 'logistic_regression',
      name: 'Logistic Regression (L2)',
      shortName: 'Logistic Reg.',
      description:
        'Linear log-odds classifier trained via regularized cross-entropy. Produces smooth baseline scores but miscalibrates on non-linear feature interactions.',
      train: () => trainLogisticRegression(XTrain, yTrain, config.lrPenalty),
    },
    {
      id: 'random_forest',
      name: 'Random Forest Ensemble',
      shortName: 'Random Forest',
      description:
        'Bagged CART decision trees with random subspace splits. Tree averaging pushes predicted probabilities away from 0 and 1, causing classic S-shaped underconfidence.',
      train: () =>
        trainRandomForest(XTrain, yTrain, config.rfTrees, config.rfMaxDepth, config.seed),
    },
    {
      id: 'naive_bayes',
      name: 'Gaussian Naive Bayes',
      shortName: 'Naive Bayes',
      description:
        'Generative density classifier assuming conditional independence. Correlated features cause double-counting of evidence and extreme overconfidence near 0 and 1.',
      train: () => trainGaussianNaiveBayes(XTrain, yTrain),
    },
  ];

  const models = {} as Record<ModelId, ModelEvaluation>;

  for (const spec of modelSpecs) {
    const t0 = performance.now();
    const clf = spec.train();
    const trainTimeMs = Math.max(1, Math.round(performance.now() - t0));

    const calRawProbs = clf.predictProbs(XCal);
    const testRawProbs = clf.predictProbs(XTest);

    const platt = fitPlattScaling(calRawProbs, yCal);
    const isotonic = fitIsotonicRegression(calRawProbs, yCal);

    const testPlattProbs = platt.calibrateMany(testRawProbs);
    const testIsotonicProbs = isotonic.calibrateMany(testRawProbs);

    models[spec.id] = {
      modelId: spec.id,
      modelName: spec.name,
      modelShortName: spec.shortName,
      modelDescription: spec.description,
      trainTimeMs,
      testRawProbs,
      testPlattProbs,
      testIsotonicProbs,
      metrics: {
        uncalibrated: computeCalibrationMetrics(
          testRawProbs,
          yTest,
          config.binCount,
          config.binningStrategy
        ),
        platt: computeCalibrationMetrics(
          testPlattProbs,
          yTest,
          config.binCount,
          config.binningStrategy
        ),
        isotonic: computeCalibrationMetrics(
          testIsotonicProbs,
          yTest,
          config.binCount,
          config.binningStrategy
        ),
      },
      plattParams: { A: platt.A, B: platt.B },
      isotonicKnots: isotonic.knots.length,
      mappingCurve: buildMappingCurve(platt.calibrate, isotonic.calibrate),
      predictSingle: (features: number[]) => {
        const raw = clf.predictProb(features);
        return {
          raw,
          platt: platt.calibrate(raw),
          isotonic: isotonic.calibrate(raw),
        };
      },
    };
  }

  return {
    datasetId: dataset.id,
    datasetName: dataset.name,
    totalSamples: n,
    trainCount: trainSamples.length,
    calValCount: calSamples.length,
    testCount: testSamples.length,
    testPositiveRate,
    testLabels: yTest,
    testSamples,
    featureNames: dataset.features.map((f) => f.label),
    models,
    binCount: config.binCount,
    binningStrategy: config.binningStrategy,
  };
}
