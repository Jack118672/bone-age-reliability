/** Educational simulation only. No trained medical model or patient data. */
export const SYNTHETIC_NOTICE = 'Synthetic educational simulation. Not patient data or trained medical predictions.';
export const DEFAULT_SEED = 29;

export function seededRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state += 0x6D2B79F5;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normal(random) {
  return Math.sqrt(-2 * Math.log(Math.max(random(), Number.EPSILON))) * Math.cos(2 * Math.PI * random());
}

function samples(count, seed, prefix) {
  const random = seededRandom(seed);
  return Array.from({ length: count }, (_, index) => {
    const group = random() < 0.70 ? 'A' : 'B';
    const reference = 24 + random() * 180;
    // Deliberately different synthetic noise; no claim about real sex categories.
    const prediction = Math.max(0, reference + normal(random) * (group === 'A' ? 4 : 11));
    return { id: `${prefix}-${index}`, group, reference, prediction, residual: Math.abs(prediction - reference) };
  });
}

export function createExperiment(seed = DEFAULT_SEED) {
  return { seed, calibration: samples(1000, seed, 'cal'), test: samples(2000, seed + 100003, 'test') };
}

export function conformalQuantile(residuals, target = 0.90) {
  if (!(target > 0 && target < 1)) throw new RangeError('Target must be strictly between zero and one.');
  if (residuals.some(x => !Number.isFinite(x) || x < 0)) throw new RangeError('Residuals must be finite and nonnegative.');
  const n = residuals.length;
  // Exactly the same finite-sample order-statistic definition as the Python study.
  const rank = Math.ceil((n + 1) * target);
  const sorted = [...residuals].sort((a, b) => a - b);
  return { n, rank, radius: !n || rank > n ? Infinity : sorted[rank - 1] };
}

export function calibrationModel(calibration, target = 0.90, method = 'pooled') {
  if (!['pooled', 'groupwise'].includes(method)) throw new RangeError('Unknown calibration method.');
  const all = conformalQuantile(calibration.map(x => x.residual), target);
  const groups = Object.fromEntries(['A', 'B'].map(group => [group,
    conformalQuantile(calibration.filter(x => x.group === group).map(x => x.residual), target)]));
  return { method, target, all, groups };
}

export function applyIntervals(test, model) {
  return test.map(row => {
    const radius = (model.method === 'pooled' ? model.all : model.groups[row.group]).radius;
    const lower = Math.max(0, row.prediction - radius);
    const upper = row.prediction + radius;
    return { ...row, radius, lower, upper, width: upper - lower,
      covered: row.reference >= lower && row.reference <= upper };
  });
}

function summarizeRows(rows) {
  if (!rows.length) return { n: 0, coverage: null, width: null };
  return { n: rows.length, coverage: rows.filter(x => x.covered).length / rows.length,
    width: rows.reduce((sum, x) => sum + x.width, 0) / rows.length };
}

export function summarizeIntervals(rows, target) {
  const groups = Object.fromEntries(['A', 'B'].map(group => [group, summarizeRows(rows.filter(x => x.group === group))]));
  const valid = ['A', 'B'].every(group => groups[group].coverage !== null);
  return { ...summarizeRows(rows), groups,
    maxDeviation: valid ? Math.max(...['A', 'B'].map(group => Math.abs(groups[group].coverage - target))) : null,
    betweenGroupGap: valid ? Math.abs(groups.A.coverage - groups.B.coverage) : null };
}

export function runExperiment(experiment, n = 300, target = 0.90) {
  if (!Number.isInteger(n) || n < 1 || n > experiment.calibration.length) throw new RangeError('Invalid calibration size.');
  const calibration = experiment.calibration.slice(0, n);
  const methods = {};
  for (const method of ['pooled', 'groupwise']) {
    const model = calibrationModel(calibration, target, method);
    const rows = applyIntervals(experiment.test, model);
    methods[method] = { model, rows, summary: summarizeIntervals(rows, target) };
  }
  const a = methods.groupwise.summary.maxDeviation, b = methods.pooled.summary.maxDeviation;
  return { notice: SYNTHETIC_NOTICE, seed: experiment.seed, n, target, testN: experiment.test.length, methods,
    pairedDeviationDifference: a === null || b === null ? null : a - b };
}

export function exportSummary(result) {
  const data = { notice: result.notice, seed: result.seed, calibrationN: result.n, nominalCoverage: result.target,
    testN: result.testN, pairedDifferenceGroupwiseMinusPooled: result.pairedDeviationDifference,
    methodResults: Object.fromEntries(Object.entries(result.methods).map(([method, value]) => [method,
      { calibration: value.model, metrics: value.summary }])) };
  return JSON.stringify(data, (_key, value) => value === Infinity ? 'Infinity' : value, 2);
}
