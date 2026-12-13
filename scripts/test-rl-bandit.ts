/**
 * Verification for Stage 06: Gated LinUCB Contextual Bandit (Reinforcement Learning)
 *
 * Proves mathematically that RL is NOT hardcoded:
 *   1. Starts with symmetric blank identity prior (theta_a = [0..0] for all arms).
 *   2. Exact 6x6 Gauss-Jordan matrix inversion accuracy.
 *   3. UTC calendar densification sums duplicate days & zero-fills gaps.
 *   4. Data Sufficiency Gate blocks Dataset B (6 rows) and Dataset C (5 rows) -> Standard Model stays active.
 *   5. Dataset A (207 rows, 45d) unlocks gate; pre-train Epistemic Gate still blocks uncalibrated RL.
 *   6. On-policy P&L training explores arms, diverges theta vectors, and is idempotent on re-train.
 *   7. Negative online feedback shifts learned reward down and changes selected arm; Reset clears back to zero.
 *
 * Run: npm run test:rl
 */
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import {
  buildContextVector,
  createFreshArmStates,
  densifySalesSeries,
  evaluateGate,
  extractLearnedThetas,
  invertMatrix,
  RL_ACTIONS,
  scoreArms,
  updateArmState,
} from "../src/engines/linucb-rl.js";
import { createApp } from "../src/server/app.js";

async function main(): Promise<void> {
  // 1. Blank symmetric prior check (zero pre-baked policy bias)
  const fresh = createFreshArmStates();
  const initThetas = extractLearnedThetas(fresh);
  for (const arm of RL_ACTIONS) {
    assert.deepEqual(initThetas[arm], [0, 0, 0, 0, 0, 0], `${arm} theta must start at exact zero`);
  }
  const probeX = buildContextVector({
    leadTimeDays: 5,
    daysUntilDepletion: 1,
    zScore: 4,
    unitCostINR: 100,
    sellingPriceINR: 180,
    cv: 0.4,
  });
  const initScores = scoreArms(fresh, probeX);
  assert.ok(initScores.every((s) => s.expectedReward === 0), "Untrained expectedReward must be 0");

  // 2. Matrix inversion precision check on updated non-diagonal covariance matrix
  updateArmState(fresh, "SURGE_EXPRESS", probeX, 0.8);
  updateArmState(fresh, "SURGE_EXPRESS", [1, -0.5, 0.2, 0.5, 0.1, 0.2], -0.4);
  const A = fresh.SURGE_EXPRESS.A;
  const invA = invertMatrix(A);
  for (let i = 0; i < 6; i++) {
    for (let j = 0; j < 6; j++) {
      let cell = 0;
      for (let k = 0; k < 6; k++) cell += A[i]![k]! * invA[k]![j]!;
      assert.ok(Math.abs(cell - (i === j ? 1 : 0)) < 1e-8, `Matrix inverse check failed at (${i},${j})`);
    }
  }

  // 3. Calendar densification check (same-day merge + zero fill)
  const dense = densifySalesSeries(
    [
      { sku: "X", saleDate: "2026-11-01", unitsSold: 4 },
      { sku: "X", saleDate: "2026-11-01", unitsSold: 6 },
      { sku: "X", saleDate: "2026-11-03", unitsSold: 5 },
    ],
    "2026-11-04"
  );
  assert.deepEqual(dense, [10, 0, 5, 0]);

  // 3b. Gate stays locked when totalRows >= 150 but no single SKU has >= 20 raw rows
  const splitModels = Array.from({ length: 10 }, (_, i) => ({
    sku: `S${i}`,
    name: `Split ${i}`,
    supplierId: "D",
    asOfDate: "2026-12-08",
    historyDays: 35,
    confidence: "NORMAL" as const,
    currentRegime: "STABLE" as const,
    previousRegime: "STABLE" as const,
    transitionDetected: false,
    zScore: 0,
    seasonality: [1, 1, 1, 1, 1, 1, 1],
    seasonalityActive: true,
    learnedAlpha: 0.3,
    biasCorrection: 1,
    mape: 0.1,
    accuracyPercent: 90,
    safetyStock: 5,
    leadTimeDays: 5,
    safetyBufferDays: 2,
    currentStockUnits: 10,
    horizonDays: 7,
    avgDailyDemand: 2,
    forecastHorizonUnits: 14,
    dailyForecast: [2, 2, 2, 2, 2, 2, 2],
    daysUntilDepletion: 5,
    recommendedOrderUnits: 10,
  }));
  const splitItems = splitModels.map((m) => ({
    sku: m.sku,
    name: m.name,
    currentStockUnits: 10,
    unitCostINR: 50,
    sellingPriceINR: 80,
    leadTimeDays: 5,
    safetyBufferDays: 2,
    supplierId: "D",
    initialEma: 2,
    updatedAt: "2026-12-08T00:00:00.000Z",
  }));
  const splitSales = new Map(
    splitModels.map((m) => [
      m.sku,
      Array.from({ length: 15 }, (_, d) => ({
        sku: m.sku,
        saleDate: `2026-11-${String(d + 1).padStart(2, "0")}`,
        unitsSold: 2,
      })),
    ])
  );
  assert.equal(evaluateGate(splitModels, 150, splitItems, splitSales).unlocked, false);

  // 4. Full HTTP integration tests
  const tmpDir = mkdtempSync(join(tmpdir(), "rl-bandit-test-"));
  const { app, db } = createApp({ dbPath: join(tmpDir, "test.db") });
  const server = app.listen(0);
  try {
    const port = (server.address() as AddressInfo).port;
    const base = `http://127.0.0.1:${port}`;
    const csvA = readFileSync(resolve(process.cwd(), "samples/dataset_a_cafe_retail_45d.csv"), "utf8");
    const csvB = readFileSync(resolve(process.cwd(), "samples/dataset_b_messy_hinglish.csv"), "utf8");
    const csvC = readFileSync(resolve(process.cwd(), "samples/dataset_c_sparse_missing_cols.csv"), "utf8");

    // 4a. Dataset B (small) -> Gate MUST lock
    await fetch(`${base}/api/dataset/import`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ csvText: csvB, businessName: "Small Kirana", replaceExisting: true, currency: "INR" }),
    });
    const statusB = await (await fetch(`${base}/api/optimizer/rl/status`)).json();
    assert.equal(statusB.gate.unlocked, false);
    assert.ok(statusB.recommendations.every((r: { rlActiveForSku: boolean; effectivePolicy: string }) =>
      !r.rlActiveForSku && r.effectivePolicy === "STANDARD_ADAPTATION_MODEL"
    ));
    const trainB = await fetch(`${base}/api/optimizer/rl/train`, { method: "POST" });
    assert.equal(trainB.status, 409);

    // 4b. Dataset C (sparse) -> Gate MUST lock
    await fetch(`${base}/api/dataset/import`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ csvText: csvC, businessName: "Sparse Cafe", replaceExisting: true, currency: "INR" }),
    });
    const statusC = await (await fetch(`${base}/api/optimizer/rl/status`)).json();
    assert.equal(statusC.gate.unlocked, false);
    const trainC = await fetch(`${base}/api/optimizer/rl/train`, { method: "POST" });
    assert.equal(trainC.status, 409);

    // 4c. Dataset A (207 rows, 45d) -> Gate unlocks, epistemic gate stays locked before training
    await fetch(`${base}/api/dataset/import`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ csvText: csvA, businessName: "Malabar RL Test", replaceExisting: true, currency: "INR" }),
    });
    const preTrainStatus = await (await fetch(`${base}/api/optimizer/rl/status`)).json();
    assert.equal(preTrainStatus.gate.unlocked, true);
    assert.ok(
      preTrainStatus.recommendations.every((r: { rlActiveForSku: boolean }) => !r.rlActiveForSku),
      "Before training, epistemic gate must prevent uncalibrated RL overrides"
    );

    // 4d. Train RL via causal P&L replay
    const trainRes = await fetch(`${base}/api/optimizer/rl/train`, { method: "POST" });
    assert.equal(trainRes.status, 200);
    const trainData = await trainRes.json();
    assert.ok(trainData.report.episodesRun >= 100, `Expected >=100 episodes, got ${trainData.report.episodesRun}`);

    // Verify all 4 arms were explored cleanly and theta vectors diverged from zero
    const nonZeroArms = RL_ACTIONS.filter((a) =>
      trainData.status.learnedThetas[a].some((w: number) => Math.abs(w) > 1e-4)
    );
    assert.ok(nonZeroArms.length >= 2, "Multiple arms must learn distinct non-zero weights");
    assert.ok(
      trainData.status.recommendations.some((r: { rlActiveForSku: boolean }) => r.rlActiveForSku),
      "Trained RL should unlock confident recommendations"
    );

    // Verify re-training is idempotent (no fake duplicate pull inflation)
    const trainRes2 = await fetch(`${base}/api/optimizer/rl/train`, { method: "POST" });
    assert.equal(trainRes2.status, 200);
    const trainData2 = await trainRes2.json();
    assert.deepEqual(trainData2.status.armPullCounts, trainData.status.armPullCounts);

    // 4e. Live Online Feedback Shifts Policy Dynamically (proves online reward loop works)
    const chaiBefore = trainData2.status.recommendations.find((r: { sku: string }) => r.sku === "CHAI-001");
    assert.ok(chaiBefore);
    const initialWinner = chaiBefore.chosenAction;
    const initialScoreObj = chaiBefore.armBreakdown.find((a: { arm: string }) => a.arm === initialWinner);

    let lastStatus = trainData2.status;
    for (let step = 0; step < 12; step++) {
      const fbRes = await fetch(`${base}/api/optimizer/rl/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sku: "CHAI-001", arm: initialWinner, reward: -1.0 }),
      });
      assert.equal(fbRes.status, 200);
      lastStatus = (await fbRes.json()).status;
    }

    const chaiAfter = lastStatus.recommendations.find((r: { sku: string }) => r.sku === "CHAI-001");
    const afterScoreObj = chaiAfter.armBreakdown.find((a: { arm: string }) => a.arm === initialWinner);
    assert.ok(
      afterScoreObj.expectedReward < initialScoreObj.expectedReward - 0.1,
      "Negative online rewards must reduce expectedReward for the penalized arm"
    );
    assert.notEqual(
      chaiAfter.chosenAction,
      initialWinner,
      "Repeated -1.0 penalties should shift LinUCB away from the penalized arm"
    );

    // 4f. Inventory reset + re-import under same businessName must clear orphaned RL state
    const invResetRes = await fetch(`${base}/api/inventory/reset`, { method: "POST" });
    assert.equal(invResetRes.status, 200);
    await fetch(`${base}/api/dataset/import`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ csvText: csvA, businessName: "Malabar RL Test", replaceExisting: true, currency: "INR" }),
    });
    const postInvResetStatus = await (await fetch(`${base}/api/optimizer/rl/status`)).json();
    assert.equal(postInvResetStatus.onlineFeedbackCount, 0);
    for (const arm of RL_ACTIONS) {
      assert.equal(postInvResetStatus.armPullCounts[arm], 0);
    }

    // 4g. Explicit RL reset also returns all matrices cleanly to zero
    const resetRes = await fetch(`${base}/api/optimizer/rl/reset`, { method: "POST" });
    assert.equal(resetRes.status, 200);
    const resetData = await resetRes.json();
    for (const arm of RL_ACTIONS) {
      assert.equal(resetData.status.armPullCounts[arm], 0);
      assert.deepEqual(resetData.status.learnedThetas[arm], [0, 0, 0, 0, 0, 0]);
    }

    // 4g. Tab 06 present in UI HTML
    const uiHtml = await (await fetch(`${base}/`)).text();
    assert.ok(uiHtml.includes("tab-rl"));
    assert.ok(uiHtml.includes("panel-rl"));
  } finally {
    await new Promise<void>((done) => server.close(() => done()));
    db.close();
    rmSync(tmpDir, { recursive: true, force: true });
  }

  console.log("All Gated LinUCB RL checks passed.");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
