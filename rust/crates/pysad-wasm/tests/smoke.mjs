import assert from "node:assert/strict";
import { existsSync, statSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const testDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(testDir, "../../../..");
const distDir = path.join(repoRoot, "rust", "dist-npm");

for (const rel of ["node/pysad_wasm.d.ts", "web/pysad_wasm.d.ts", "node/pysad_wasm.js", "web/pysad_wasm.js", "package.json", "LICENSE", "README.md"]) {
  const full = path.join(distDir, rel);
  assert.ok(existsSync(full), `Missing packaged file: ${full}`);
  assert.ok(statSync(full).size > 0, `Empty packaged file: ${full}`);
}

const require = createRequire(import.meta.url);
const wasm = require(path.join(distDir, "node", "pysad_wasm.js"));

// 1. HalfSpaceTrees: batch == partial, finite scores, snapshot roundtrip
const mins = new Float64Array([-4.0, -4.0]);
const maxes = new Float64Array([4.0, 4.0]);
const hstA = new wasm.HalfSpaceTrees(mins, maxes, 10, 5, 16, 42);
const hstB = new wasm.HalfSpaceTrees(mins, maxes, 10, 5, 16, 42);
const batch = new Float64Array([0.1, -0.2, 0.0, 0.3, -0.1, 0.2, 8.0, 8.0]);
const batchScores = hstA.fitScoreBatch(batch, 4, 2);
assert.equal(batchScores.length, 4);
for (let i = 0; i < 4; i++) {
  const s = hstB.fitScorePartial(batch.subarray(i * 2, (i + 1) * 2));
  assert.ok(Number.isFinite(s));
  assert.ok(Math.abs(batchScores[i] - s) < 1e-12);
}
const snap = hstA.toBytes();
const restored = wasm.HalfSpaceTrees.fromBytes(snap);
const probe = new Float64Array([7.5, -7.5]);
assert.ok(Math.abs(restored.scorePartial(probe) - hstA.scorePartial(probe)) < 1e-12);

// NaN input throws
assert.throws(() => hstA.scorePartial(new Float64Array([Number.NaN, 0.0])));

// 2. Smoke other core detectors
const rrcf = new wasm.Rrcf(8, 1, 32, 0.01, 7);
const loda = new wasm.Loda(8, 12, 16, 7);
const damp = new wasm.Damp(4, 32, 8);
const storm = new wasm.ExactStorm(16, 2.0, 8, 0.1);
const teda = new wasm.Teda();
for (let i = 0; i < 20; i++) {
  const pt = new Float64Array([Math.sin(i), Math.cos(i)]);
  assert.ok(Number.isFinite(rrcf.fitScorePartial(pt)));
  assert.ok(Number.isFinite(loda.fitScorePartial(pt)));
  assert.ok(Number.isFinite(storm.fitScorePartial(pt)));
  assert.ok(Number.isFinite(teda.fitScorePartial(pt)));
  assert.ok(Number.isFinite(damp.fitScorePartial(new Float64Array([Math.sin(i)]))));
}

// 3. Drift detection
const adwin = new wasm.Adwin(0.05, 5);
const ph = new wasm.PageHinkley(0.01, 5.0, 10);
let adwinDrift = false;
let phDrift = false;
for (let i = 0; i < 40; i++) {
  adwin.update(0.1);
  ph.update(0.0);
}
for (let i = 0; i < 40; i++) {
  adwin.update(0.95);
  ph.update(5.0);
  if (adwin.driftDetected) adwinDrift = true;
  if (ph.driftDetected) phDrift = true;
}
assert.ok(adwinDrift, "Expected ADWIN drift detection on mean shift");
assert.ok(phDrift, "Expected PageHinkley drift detection on mean shift");

// 4. Preprocessors, postprocessors, calibration, Drain, STL, and metrics
const scaler = new wasm.StandardScaler();
const scaled = scaler.fitTransformBatch(batch, 4, 2);
assert.equal(scaled.length, 8);

const zpost = new wasm.ZScorePostprocessor(10);
const zOut = zpost.fitTransformBatch(new Float64Array([1.0, 1.2, 0.9, 5.0]));
assert.equal(zOut.length, 4);

const conf = new wasm.ConformalCalibrator(16);
const cal = conf.fitTransformBatch(new Float64Array([0.1, 0.2, 0.5, 2.0]));
assert.equal(cal.length, 4);

const drain = new wasm.DrainLogParser(4, 0.4, 50);
const id1 = drain.fitTransformPartial("User admin logged in from 10.0.0.1");
const id2 = drain.transformPartial("User admin logged in from 10.0.0.2");
assert.equal(id1, id2);

const stl = new wasm.OneShotStl(12, 1.0, 3, 4, 2, 5.0);
const res = stl.fitTransformBatch(new Float64Array(Array.from({ length: 48 }, (_, i) => Math.sin(i))));
assert.equal(res.length, 48);

const auroc = new wasm.TimeDecayedAuroc(0.95);
auroc.updateBatch(new Int32Array([0, 0, 1, 1]), new Float64Array([0.1, 0.2, 0.8, 0.9]));
assert.ok(auroc.hasBothClasses());
assert.ok(Math.abs(auroc.get() - 1.0) < 1e-12);

// 5. Tier-1 ODDS detectors
const tier1Batch = new Float64Array([0.0, 0.1, 0.2, -0.1, -0.2, 0.2, 0.1, -0.1, 5.0, 5.0]);
const tier1Models = [
  new wasm.ThreshLeap(32, undefined, 4, 16, 0.05),
  new wasm.Nets(32, undefined, 16, 0.05),
  new wasm.Mcod(32, undefined, 4, 16, 0.05),
  new wasm.Cpod(32, undefined, 16, 0.05),
  new wasm.Kelos(32, 0.5, 4),
  new wasm.Stare(20, 4, 2, 0.5, 0.1),
  new wasm.AnyOut(undefined, "mean", 8, 0.001, 100),
  new wasm.ApproxStorm(40, undefined, 4, 0.1, 16, 0.05, 42),
  new wasm.D3(32, 0.1, 0.5, 42),
  new wasm.OnlineKMeans(2, 8, 42),
];
for (const det of tier1Models) {
  const scores = det.fitScoreBatch(tier1Batch, 5, 2);
  assert.equal(scores.length, 5);
  for (const s of scores) {
    assert.ok(Number.isFinite(s));
  }
  const single = det.fitScorePartial(new Float64Array([0.05, -0.05]));
  assert.ok(Number.isFinite(single));
}

const mcodOrig = new wasm.Mcod(32, undefined, 4, 16, 0.05);
mcodOrig.fitScoreBatch(tier1Batch, 5, 2);
const mcodRestored = wasm.Mcod.fromBytes(mcodOrig.toBytes());
assert.ok(Math.abs(mcodRestored.scorePartial(probe) - mcodOrig.scorePartial(probe)) < 1e-12);

const okmOrig = new wasm.OnlineKMeans(2, 8, 42);
okmOrig.fitScoreBatch(tier1Batch, 5, 2);
const okmRestored = wasm.OnlineKMeans.fromBytes(okmOrig.toBytes());
assert.ok(Math.abs(okmRestored.scorePartial(probe) - okmOrig.scorePartial(probe)) < 1e-12);

// 6. Wave F preprocessors, projectors, postprocessors, and calibrators
const wfData = new Float64Array([0.2, 0.5, 0.8, 0.4, 0.7, 1.0, 0.1, 0.3, 0.6]);
const wfScores = new Float64Array([0.1, 0.2, 0.5, 0.8, 0.9, 1.5, 0.3, 0.4]);

const mm = new wasm.MinMaxScaler();
assert.equal(mm.fitTransformBatch(wfData, 3, 3).length, 9);
assert.equal(wasm.MinMaxScaler.fromBytes(mm.toBytes()).transformPartial(new Float64Array([0.2, 0.5, 0.8])).length, 3);

const iss = new wasm.InstanceStandardScaler();
assert.equal(iss.fitTransformBatch(wfData, 3, 3).length, 9);
assert.equal(wasm.InstanceStandardScaler.fromBytes(iss.toBytes()).transformPartial(new Float64Array([0.2, 0.5, 0.8])).length, 3);

const iun = new wasm.InstanceUnitNormScaler(2.0);
assert.equal(iun.fitTransformBatch(wfData, 3, 3).length, 9);
assert.equal(wasm.InstanceUnitNormScaler.fromBytes(iun.toBytes()).transformPartial(new Float64Array([0.2, 0.5, 0.8])).length, 3);

const sh = new wasm.ShingleTransformer(2);
assert.equal(sh.fitTransformBatch(wfData, 3, 3).length, 18);
assert.equal(wasm.ShingleTransformer.fromBytes(sh.toBytes()).transformPartial(new Float64Array([0.2, 0.5, 0.8])).length, 6);

const dec = new wasm.SeasonalTrendDecomposer(2, undefined);
assert.equal(dec.fitTransformBatch(wfData, 3, 3).length, 9);
assert.equal(wasm.SeasonalTrendDecomposer.fromBytes(dec.toBytes()).transformPartial(new Float64Array([0.2, 0.5, 0.8])).length, 3);

const sp = new wasm.StreamhashProjector(2, 1.0 / 3.0);
assert.equal(sp.fitTransformBatch(wfData, 3, 3).length, 6);
assert.equal(wasm.StreamhashProjector.fromBytes(sp.toBytes()).transformPartial(new Float64Array([0.2, 0.5, 0.8])).length, 2);

const med = new wasm.MedianPostprocessor(4);
assert.equal(med.fitTransformBatch(wfScores).length, wfScores.length);
assert.ok(Number.isFinite(wasm.MedianPostprocessor.fromBytes(med.toBytes()).transformPartial()));

const thr = new wasm.ThresholdFilter(0.5);
assert.equal(thr.fitTransformPartial(0.8), 1.0);
assert.equal(wasm.ThresholdFilter.fromBytes(thr.toBytes()).transformPartial(0.2), 0.0);

const qf = new wasm.QuantileFilter(0.8);
assert.equal(qf.fitTransformBatch(wfScores).length, wfScores.length);
assert.ok(Number.isFinite(wasm.QuantileFilter.fromBytes(qf.toBytes()).transformPartial(0.9)));

const ndt = new wasm.NonparametricDynamicThresholdPostprocessor(16, 4.0, 0.13, undefined);
assert.equal(ndt.fitTransformBatch(wfScores).length, wfScores.length);
assert.ok(Number.isFinite(wasm.NonparametricDynamicThresholdPostprocessor.fromBytes(ndt.toBytes()).transformPartial()));

const gt = new wasm.GaussianTailProbabilityCalibrator(16, 2);
assert.equal(gt.fitTransformBatch(wfScores).length, wfScores.length);
assert.ok(Number.isFinite(wasm.GaussianTailProbabilityCalibrator.fromBytes(gt.toBytes()).transformPartial(0.7)));

const al = new wasm.AnomalyLikelihoodProbabilityCalibrator(2, 2, 8, 2, 2);
assert.equal(al.fitTransformBatch(wfScores).length, wfScores.length);
assert.ok(Number.isFinite(wasm.AnomalyLikelihoodProbabilityCalibrator.fromBytes(al.toBytes()).transformPartial(0.7)));

const spot = new wasm.SPOTProbabilityCalibrator(0.01, 4, 0.95, 0, 20);
assert.equal(spot.fitTransformBatch(wfScores).length, wfScores.length);
assert.ok(Number.isFinite(wasm.SPOTProbabilityCalibrator.fromBytes(spot.toBytes()).transformPartial(0.7)));

const ctsfm = new wasm.ConformalTSFMCalibrator(0.1, 0.05, 8, "simple", 0.95, true);
assert.equal(ctsfm.fitTransformBatch(wfScores).length, wfScores.length);
assert.ok(Number.isFinite(wasm.ConformalTSFMCalibrator.fromBytes(ctsfm.toBytes()).transformPartial(0.7)));

console.log("pysad-wasm npm smoke tests passed");
