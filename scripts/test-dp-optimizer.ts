/**
 * Verification for Stage 05: 2D Multi-Choice Knapsack DP Budget Allocator
 * and POST /api/optimizer/dp route.
 *
 * Run: npm run test:dp
 */
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import type { AdaptationModel } from "../src/engines/adaptationengine.js";
import type { InventoryItemRecord } from "../src/db/database.js";
import { solveBudgetDp } from "../src/engines/dp-allocator.js";
import { createApp } from "../src/server/app.js";

function makeModel(overrides: Partial<AdaptationModel>): AdaptationModel {
  return {
    sku: "SKU-1",
    name: "Sample Item",
    supplierId: "SUP-MAIN",
    asOfDate: "2026-12-08",
    historyDays: 30,
    confidence: "NORMAL",
    currentRegime: "STABLE",
    previousRegime: "STABLE",
    transitionDetected: false,
    zScore: 0.1,
    seasonality: [1, 1, 1, 1, 1, 1, 1],
    seasonalityActive: true,
    learnedAlpha: 0.3,
    biasCorrection: 1,
    mape: 0.1,
    accuracyPercent: 90,
    safetyStock: 10,
    leadTimeDays: 5,
    safetyBufferDays: 2,
    currentStockUnits: 15,
    horizonDays: 7,
    avgDailyDemand: 10,
    forecastHorizonUnits: 70,
    dailyForecast: [10, 10, 10, 10, 10, 10, 10],
    daysUntilDepletion: 1.5,
    recommendedOrderUnits: 100,
    ...overrides,
  };
}

function makeItem(overrides: Partial<InventoryItemRecord>): InventoryItemRecord {
  return {
    sku: "SKU-1",
    name: "Sample Item",
    currentStockUnits: 15,
    unitCostINR: 100,
    sellingPriceINR: 150,
    leadTimeDays: 5,
    safetyBufferDays: 2,
    supplierId: "SUP-MAIN",
    initialEma: 10,
    updatedAt: "2026-12-08T00:00:00.000Z",
    ...overrides,
  };
}

async function main(): Promise<void> {
  // 1. Tight budget edge case (budget < DP_BUCKETS = 400): must strictly obey sum(spend) <= budgetINR
  const tightModels = [
    makeModel({ sku: "A", name: "Item A", recommendedOrderUnits: 10, daysUntilDepletion: 6 }),
    makeModel({ sku: "B", name: "Item B", recommendedOrderUnits: 10, daysUntilDepletion: 6 }),
  ];
  const tightItems = [
    makeItem({ sku: "A", name: "Item A", unitCostINR: 20, sellingPriceINR: 35 }),
    makeItem({ sku: "B", name: "Item B", unitCostINR: 20, sellingPriceINR: 35 }),
  ];
  const smallBudgetRes = solveBudgetDp(tightModels, tightItems, 200);
  assert.ok(
    smallBudgetRes.dpTotalSpendINR <= 200,
    `Spend (${smallBudgetRes.dpTotalSpendINR}) must never exceed budget (200)`
  );
  assert.ok(smallBudgetRes.telemetry.dpBuckets <= 200);

  // 2. Zero budget -> zero spend, all skipped
  const zeroRes = solveBudgetDp(tightModels, tightItems, 0);
  assert.equal(zeroRes.dpTotalSpendINR, 0);
  assert.equal(zeroRes.skusSkipped, 2);

  // 3. Zero-cost SKU exclusion (no synthetic ₹100 invention)
  const zeroCostRes = solveBudgetDp(
    [makeModel({ sku: "NOCOST", name: "Free Sample", recommendedOrderUnits: 25 })],
    [makeItem({ sku: "NOCOST", name: "Free Sample", unitCostINR: 0, sellingPriceINR: 0 })],
    5000
  );
  assert.equal(zeroCostRes.skusTotalNeedingRestock, 0);
  assert.equal(zeroCostRes.excludedZeroCostSkus.length, 1);

  // 4. Multi-SKU supplier trade-off & budget stretch proof
  // Uncapped cost = 100 * 100 + 100 * 50 = 15,000. Give budget = 8,500.
  const tradeModels = [
    makeModel({
      sku: "CHAI",
      name: "Masala Chai",
      currentRegime: "SURGING",
      recommendedOrderUnits: 100,
      daysUntilDepletion: 12, // ample runway -> BudgetMart (10d, 0.88x) saves cash cleanly
      leadTimeDays: 5,
    }),
    makeModel({
      sku: "COFF",
      name: "Filter Coffee",
      currentRegime: "STABLE",
      recommendedOrderUnits: 100,
      daysUntilDepletion: 12,
      leadTimeDays: 5,
    }),
  ];
  const tradeItems = [
    makeItem({ sku: "CHAI", name: "Masala Chai", unitCostINR: 100, sellingPriceINR: 160 }),
    makeItem({ sku: "COFF", name: "Filter Coffee", unitCostINR: 50, sellingPriceINR: 85 }),
  ];
  const tradeRes = solveBudgetDp(tradeModels, tradeItems, 8500);
  assert.ok(tradeRes.dpTotalSpendINR <= 8500);
  assert.equal(
    tradeRes.skusFundedFull + tradeRes.skusFundedPartial,
    2,
    "DP should stretch Rs. 8500 across BOTH SKUs via partial/cheaper-supplier splits instead of starving Coffee"
  );

  // 4b. Thin-margin SKU must never route to loss-making Express (cost 106.4 > sell 100)
  const thinRes = solveBudgetDp(
    [makeModel({ sku: "MILK", name: "Thin Margin Milk", currentRegime: "SURGING", daysUntilDepletion: 0.5, recommendedOrderUnits: 100 })],
    [makeItem({ sku: "MILK", name: "Thin Margin Milk", unitCostINR: 95, sellingPriceINR: 100 })],
    12000
  );
  assert.ok((thinRes.decisions[0]?.chosenUnitCostINR ?? 0) <= 100);
  assert.ok(thinRes.dpTotalSpendINR <= thinRes.uncappedTotalCostINR);
  assert.equal(thinRes.skusUpgradedSupplier, 0);

  // 4c. Residual pass recovers small SKUs left behind by 400-bucket ceil quantization
  const quantModels = [
    ...Array.from({ length: 20 }, (_, i) =>
      makeModel({ sku: `M${i}`, name: `Item ${i}`, recommendedOrderUnits: 1, currentRegime: "SURGING" })
    ),
    makeModel({ sku: "SMALL", name: "Small Item", recommendedOrderUnits: 1, daysUntilDepletion: 10, currentRegime: "STABLE" }),
  ];
  const quantItems = [
    ...Array.from({ length: 20 }, (_, i) =>
      makeItem({ sku: `M${i}`, name: `Item ${i}`, unitCostINR: 480, sellingPriceINR: 700 })
    ),
    makeItem({ sku: "SMALL", name: "Small Item", unitCostINR: 100, sellingPriceINR: 200 }),
  ];
  const quantRes = solveBudgetDp(quantModels, quantItems, 10000);
  assert.equal(quantRes.skusFundedFull, 21);
  assert.ok(quantRes.dpTotalSpendINR <= 10000);

  // 5. Integration test over HTTP with Dataset A
  const tmpDir = mkdtempSync(join(tmpdir(), "dp-opt-test-"));
  const { app, db } = createApp({ dbPath: join(tmpDir, "test.db") });
  const server = app.listen(0);
  try {
    const port = (server.address() as AddressInfo).port;
    const base = `http://127.0.0.1:${port}`;
    const datasetA = readFileSync(resolve(process.cwd(), "samples/dataset_a_cafe_retail_45d.csv"), "utf8");

    const impRes = await fetch(`${base}/api/dataset/import`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        csvText: datasetA,
        businessName: "DP Test Cafe",
        replaceExisting: true,
        currency: "INR",
      }),
    });
    assert.equal(impRes.status, 200);

    // Invalid budget rejected cleanly
    const badRes = await fetch(`${base}/api/optimizer/dp`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ budgetINR: -100 }),
    });
    assert.equal(badRes.status, 400);

    // Default 50% DP solve
    const defRes = await fetch(`${base}/api/optimizer/dp`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    assert.equal(defRes.status, 200);
    const dp = (await defRes.json()) as ReturnType<typeof solveBudgetDp>;
    assert.ok(dp.skusTotalNeedingRestock >= 2);
    assert.ok(dp.dpTotalSpendINR <= dp.budgetINR + 0.01);
    assert.ok(dp.totalProtectedProfitINR > 0);
    assert.ok(dp.telemetry.dpStatesComputed > 0);
    assert.equal(dp.telemetry.algorithm, "2D Multi-Choice Knapsack Dynamic Programming");

    // Existing UI check must still load Tab 05
    const uiRes = await fetch(`${base}/`);
    assert.equal(uiRes.status, 200);
    const uiHtml = await uiRes.text();
    assert.ok(uiHtml.includes("tab-optimizer"));
    assert.ok(uiHtml.includes("panel-optimizer"));
  } finally {
    await new Promise<void>((done) => server.close(() => done()));
    db.close();
    rmSync(tmpDir, { recursive: true, force: true });
  }

  console.log("All DP Optimizer checks passed.");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
