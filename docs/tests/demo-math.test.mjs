import test from 'node:test';
import assert from 'node:assert/strict';
import { conformalQuantile, calibrationModel, applyIntervals, summarizeIntervals,
  createExperiment, runExperiment, exportSummary } from '../demo-math.mjs';

test('finite-sample rank uses ceil((n+1)*target), including infinity', () => {
  assert.deepEqual(conformalQuantile([0,1,2,3,4,5,6,7,8], .9), { n:9, rank:9, radius:8 });
  assert.equal(conformalQuantile([1,2,3,4,5,6,7,8], .9).radius, Infinity);
  assert.equal(conformalQuantile([], .9).radius, Infinity);
  assert.throws(() => conformalQuantile([NaN], .9));
  assert.throws(() => conformalQuantile([1], 1));
});

test('missing group receives an infinite interval, never a pooled fallback', () => {
  const calibration = Array.from({length:30}, (_,i) => ({group:'A', residual:i/10}));
  const model = calibrationModel(calibration, .9, 'groupwise');
  const [row] = applyIntervals([{group:'B', reference:100, prediction:90}], model);
  assert.equal(row.lower, 0); assert.equal(row.upper, Infinity); assert.equal(row.covered, true);
});

test('same seeded data are paired across both methods and nested calibration sizes', () => {
  const a=createExperiment(29), b=createExperiment(29);
  assert.deepEqual(a,b);
  const r=runExperiment(a,100,.9);
  assert.deepEqual(r.methods.pooled.rows.map(x=>x.id),r.methods.groupwise.rows.map(x=>x.id));
  assert.equal(r.methods.pooled.model.all.n,100);
  assert.equal(r.methods.groupwise.model.groups.A.n+r.methods.groupwise.model.groups.B.n,100);
  assert.notDeepEqual(a,createExperiment(30));
});

test('equal undercoverage cannot masquerade as calibrated subgroups', () => {
  const rows=['A','A','B','B'].map((group,i)=>({group,covered:i%2===0,width:10}));
  const summary=summarizeIntervals(rows,.9);
  assert.equal(summary.betweenGroupGap,0);
  assert.equal(summary.maxDeviation,.4);
  assert.ok(Math.abs(summarizeIntervals(rows,.8).maxDeviation-.3)<1e-12);
});

test('exports label synthetic data and serialize infinity as a string', () => {
  const result=runExperiment(createExperiment(29),12,.95);
  const output=JSON.parse(exportSummary(result));
  assert.match(output.notice,/Synthetic/);
  assert.equal(output.methodResults.pooled.calibration.all.radius,'Infinity');
  assert.equal(output.nominalCoverage,.95);
});
