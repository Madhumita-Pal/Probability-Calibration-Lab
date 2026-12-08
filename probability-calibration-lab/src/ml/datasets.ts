import { DataSample, DatasetSpec } from './types';

export function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function randNormal(rng: () => number): number {
  const u1 = Math.max(1e-9, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

export function generateHealthcareDataset(seed = 42): DatasetSpec {
  const rng = createRng(seed);
  const n = 2400;
  const samples: DataSample[] = [];

  for (let i = 0; i < n; i++) {
    // Shared latent physiological stress induces realistic feature correlation
    const latentStress = randNormal(rng);
    const age = clamp(54 + 14 * randNormal(rng) + 3 * latentStress, 21, 92);
    const lactate = clamp(1.7 + 1.1 * Math.exp(0.35 * latentStress + 0.35 * randNormal(rng)), 0.5, 9.5);
    const wbc = clamp(9.5 + 3.2 * latentStress + 2.4 * randNormal(rng), 2.0, 26.0);
    const heartRate = clamp(86 + 15 * latentStress + 10 * randNormal(rng), 48, 155);
    const systolicBp = clamp(122 - 14 * latentStress + 14 * randNormal(rng), 72, 185);
    const comorbidity = clamp(Math.round(1.6 + 0.9 * (age - 50) / 20 + 0.7 * latentStress + 0.9 * randNormal(rng)), 0, 7);

    // Non-linear log-odds for true sepsis / deterioration risk
    const logit =
      -2.35 +
      0.032 * (age - 55) +
      0.62 * (lactate - 1.8) +
      0.11 * (wbc - 10) +
      0.025 * (heartRate - 85) -
      0.022 * (systolicBp - 120) +
      0.26 * comorbidity +
      0.35 * Math.max(0, lactate - 2.5) * Math.max(0, (105 - systolicBp) / 20);

    const trueProb = sigmoid(logit);
    const label: 0 | 1 = rng() < trueProb ? 1 : 0;

    samples.push({
      id: i + 1,
      features: [
        Number(age.toFixed(1)),
        Number(lactate.toFixed(2)),
        Number(wbc.toFixed(1)),
        Number(heartRate.toFixed(0)),
        Number(systolicBp.toFixed(0)),
        comorbidity,
      ],
      label,
      trueProb,
    });
  }

  return {
    id: 'healthcare_sepsis',
    name: 'Clinical Sepsis & Triage Risk',
    domain: 'Healthcare',
    description:
      'Emergency department patient vitals and blood chemistry panels predicting 48-hour sepsis progression. Correlated vitals cause Naive Bayes overconfidence, while tree averaging causes Random Forest boundary shrinkage.',
    positiveLabel: 'Sepsis Event',
    negativeLabel: 'Stable',
    decisionContext: {
      actionName: 'Initiate Rapid Sepsis Protocol & ICU Consult',
      defaultThreshold: 0.30,
      benefitTruePositive: 18500,
      costFalsePositive: 2400,
      costFalseNegative: 24000,
      unitLabel: '$ Net Clinical Value',
    },
    features: [
      { name: 'age', label: 'Patient Age', unit: 'yrs', min: 21, max: 92, step: 1 },
      { name: 'lactate', label: 'Serum Lactate', unit: 'mmol/L', min: 0.5, max: 9.5, step: 0.1 },
      { name: 'wbc', label: 'WBC Count', unit: 'K/uL', min: 2, max: 26, step: 0.5 },
      { name: 'hr', label: 'Heart Rate', unit: 'bpm', min: 48, max: 155, step: 1 },
      { name: 'sbp', label: 'Systolic BP', unit: 'mmHg', min: 72, max: 185, step: 1 },
      { name: 'comorbidity', label: 'Comorbidity Index', unit: 'pts', min: 0, max: 7, step: 1 },
    ],
    samples,
  };
}

export function generateFraudDataset(seed = 108): DatasetSpec {
  const rng = createRng(seed);
  const n = 2400;
  const samples: DataSample[] = [];

  for (let i = 0; i < n; i++) {
    const anomaly = randNormal(rng);
    const amountRatio = clamp(Math.exp(0.45 * anomaly + 0.55 * randNormal(rng)), 0.1, 14.0);
    const velocity1h = clamp(Math.round(Math.max(0, 1.5 + 1.6 * anomaly + 1.4 * randNormal(rng))), 0, 12);
    const distanceKm = clamp(Math.exp(2.1 + 1.15 * anomaly + 0.95 * randNormal(rng)), 0.5, 1800);
    const deviceRisk = clamp(0.32 + 0.22 * anomaly + 0.18 * randNormal(rng), 0.01, 0.99);
    const merchantEntropy = clamp(0.42 + 0.18 * anomaly + 0.16 * randNormal(rng), 0.02, 0.98);
    const acctAgeMonths = clamp(32 - 9 * anomaly + 16 * randNormal(rng), 1, 96);

    const logit =
      -3.05 +
      0.34 * (amountRatio - 1.5) +
      0.36 * (velocity1h - 1.5) +
      0.0022 * distanceKm +
      2.15 * (deviceRisk - 0.35) +
      1.35 * (merchantEntropy - 0.4) -
      0.022 * (acctAgeMonths - 24) +
      0.42 * (amountRatio > 3.5 && velocity1h >= 3 ? 1 : 0);

    const trueProb = sigmoid(logit);
    const label: 0 | 1 = rng() < trueProb ? 1 : 0;

    samples.push({
      id: i + 1,
      features: [
        Number(amountRatio.toFixed(2)),
        velocity1h,
        Number(distanceKm.toFixed(1)),
        Number(deviceRisk.toFixed(3)),
        Number(merchantEntropy.toFixed(3)),
        Number(acctAgeMonths.toFixed(0)),
      ],
      label,
      trueProb,
    });
  }

  return {
    id: 'finance_fraud',
    name: 'Card-Not-Present Fraud Scoring',
    domain: 'Finance',
    description:
      'Real-time payment authorization signals evaluating transaction fraud risk. Accurate probabilities determine whether to step-up authenticate or auto-decline based on expected chargeback loss.',
    positiveLabel: 'Fraudulent',
    negativeLabel: 'Legitimate',
    decisionContext: {
      actionName: 'Block Transaction & Trigger Fraud Review',
      defaultThreshold: 0.25,
      benefitTruePositive: 950,
      costFalsePositive: 85,
      costFalseNegative: 1100,
      unitLabel: '$ Expected Savings',
    },
    features: [
      { name: 'amountRatio', label: 'Amount / User Median', unit: 'x', min: 0.1, max: 14, step: 0.1 },
      { name: 'velocity1h', label: '1h Tx Velocity', unit: 'tx', min: 0, max: 12, step: 1 },
      { name: 'distanceKm', label: 'Geo Distance Delta', unit: 'km', min: 0.5, max: 1800, step: 5 },
      { name: 'deviceRisk', label: 'Device Fingerprint Risk', unit: 'score', min: 0.01, max: 0.99, step: 0.02 },
      { name: 'merchantEntropy', label: 'Merchant Category Risk', unit: 'score', min: 0.02, max: 0.98, step: 0.02 },
      { name: 'acctAge', label: 'Account Tenure', unit: 'mo', min: 1, max: 96, step: 1 },
    ],
    samples,
  };
}

export function generateChurnDataset(seed = 256): DatasetSpec {
  const rng = createRng(seed);
  const n = 2400;
  const samples: DataSample[] = [];

  for (let i = 0; i < n; i++) {
    const disengagement = randNormal(rng);
    const usageDropPct = clamp(18 + 22 * disengagement + 14 * randNormal(rng), -30, 95);
    const supportTickets = clamp(Math.round(Math.max(0, 2.1 + 1.8 * disengagement + 1.5 * randNormal(rng))), 0, 14);
    const seatUtilization = clamp(0.68 - 0.18 * disengagement + 0.15 * randNormal(rng), 0.05, 1.0);
    const npsScore = clamp(Math.round(6.8 - 2.1 * disengagement + 1.7 * randNormal(rng)), 0, 10);
    const contractMonths = clamp(Math.round(14 - 4 * disengagement + 7 * randNormal(rng)), 1, 36);
    const billingIssues = clamp(Math.round(Math.max(0, 0.7 + 0.9 * disengagement + 0.8 * randNormal(rng))), 0, 6);

    const logit =
      -1.45 +
      0.036 * (usageDropPct - 20) +
      0.24 * (supportTickets - 2) -
      2.35 * (seatUtilization - 0.65) -
      0.22 * (npsScore - 6) -
      0.04 * (contractMonths - 12) +
      0.38 * billingIssues +
      0.32 * (usageDropPct > 45 && seatUtilization < 0.45 ? 1 : 0);

    const trueProb = sigmoid(logit);
    const label: 0 | 1 = rng() < trueProb ? 1 : 0;

    samples.push({
      id: i + 1,
      features: [
        Number(usageDropPct.toFixed(1)),
        supportTickets,
        Number(seatUtilization.toFixed(2)),
        npsScore,
        contractMonths,
        billingIssues,
      ],
      label,
      trueProb,
    });
  }

  return {
    id: 'saas_churn',
    name: 'B2B Subscription Churn Risk',
    domain: 'Marketing',
    description:
      'Account telemetry and customer health indicators predicting 90-day renewal churn. Calibrated probabilities allow revenue teams to target retention credits strictly where expected lifetime value exceeds incentive cost.',
    positiveLabel: 'Churned',
    negativeLabel: 'Retained',
    decisionContext: {
      actionName: 'Deploy Retention Credit & Executive Outreach',
      defaultThreshold: 0.35,
      benefitTruePositive: 4200,
      costFalsePositive: 650,
      costFalseNegative: 4800,
      unitLabel: '$ Net Retention Value',
    },
    features: [
      { name: 'usageDrop', label: '30d Usage Drop', unit: '%', min: -30, max: 95, step: 1 },
      { name: 'tickets', label: 'Escalated Tickets', unit: 'cnt', min: 0, max: 14, step: 1 },
      { name: 'seatUtil', label: 'Seat Utilization', unit: 'ratio', min: 0.05, max: 1, step: 0.02 },
      { name: 'nps', label: 'Latest NPS Rating', unit: '0-10', min: 0, max: 10, step: 1 },
      { name: 'tenure', label: 'Account Tenure', unit: 'mo', min: 1, max: 36, step: 1 },
      { name: 'billing', label: 'Billing Delays', unit: 'cnt', min: 0, max: 6, step: 1 },
    ],
    samples,
  };
}

export const BUILTIN_DATASETS: DatasetSpec[] = [
  generateHealthcareDataset(42),
  generateFraudDataset(108),
  generateChurnDataset(256),
];

export function parseCustomCsvDataset(csvText: string, fileName: string): DatasetSpec {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  if (lines.length < 60) {
    throw new Error('CSV must contain a header row and at least 60 numeric data rows.');
  }

  const headers = lines[0].split(',').map((h) => h.trim());
  if (headers.length < 3) {
    throw new Error('CSV must have at least 2 numeric feature columns and 1 binary target column (last column).');
  }

  const featureCount = headers.length - 1;
  const featureMins = new Array(featureCount).fill(Infinity);
  const featureMaxs = new Array(featureCount).fill(-Infinity);
  const samples: DataSample[] = [];

  for (let r = 1; r < lines.length; r++) {
    const cols = lines[r].split(',').map((c) => c.trim());
    if (cols.length !== headers.length) continue;
    const nums = cols.slice(0, featureCount).map(Number);
    const targetRaw = cols[featureCount].toLowerCase();
    let label: 0 | 1 | null = null;
    if (targetRaw === '1' || targetRaw === 'true' || targetRaw === 'yes') label = 1;
    else if (targetRaw === '0' || targetRaw === 'false' || targetRaw === 'no') label = 0;

    if (label === null || nums.some((v) => Number.isNaN(v) || !Number.isFinite(v))) {
      continue;
    }

    for (let j = 0; j < featureCount; j++) {
      if (nums[j] < featureMins[j]) featureMins[j] = nums[j];
      if (nums[j] > featureMaxs[j]) featureMaxs[j] = nums[j];
    }

    samples.push({
      id: samples.length + 1,
      features: nums,
      label,
    });
  }

  if (samples.length < 60) {
    throw new Error('Fewer than 60 valid numeric rows with binary (0/1) targets found.');
  }

  const posCount = samples.filter((s) => s.label === 1).length;
  if (posCount < 5 || samples.length - posCount < 5) {
    throw new Error('Target column must include at least 5 positive (1) and 5 negative (0) examples.');
  }

  const features = headers.slice(0, featureCount).map((name, idx) => {
    const lo = featureMins[idx];
    const hi = featureMaxs[idx] === lo ? lo + 1 : featureMaxs[idx];
    const span = hi - lo;
    return {
      name,
      label: name,
      unit: 'val',
      min: Number(lo.toFixed(2)),
      max: Number(hi.toFixed(2)),
      step: Number((span / 50).toFixed(3)) || 0.1,
    };
  });

  return {
    id: `custom_${Date.now()}`,
    name: fileName.replace(/\.csv$/i, ''),
    domain: 'Custom',
    description: `User-uploaded dataset (${samples.length} rows, ${featureCount} numeric features) predicting binary column "${headers[featureCount]}".`,
    positiveLabel: 'Positive (1)',
    negativeLabel: 'Negative (0)',
    decisionContext: {
      actionName: 'Trigger Positive Intervention',
      defaultThreshold: 0.35,
      benefitTruePositive: 1000,
      costFalsePositive: 200,
      costFalseNegative: 1200,
      unitLabel: '$ Net Utility',
    },
    features,
    samples,
  };
}
