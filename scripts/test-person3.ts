/**
 * Run: npx tsx scripts/test-person3.ts
 * Checks the Person 3 "done definition": SURGING boost, ranking, and weights shifting on feedback.
 */
import assert from "node:assert/strict";
import { adaptSku, type SkuInput } from "../src/engines/adaptationengine.js";
import {
  DEFAULT_WEIGHTS,
  applyFeedback,
  boostSpeedIfUrgent,
  buildRecommendation,
  rankSuppliers,
  roundWeights,
  type SupplierQuote,
} from "../src/engines/decisionweights.js";

// 30 days: stable ~5/day for 23 days, then a surge ~20/day for the last 7. Stock is low.
const sales = Array.from({ length: 30 }, (_, i) => {
  const d = new Date(Date.UTC(2026, 0, 1 + i)).toISOString().slice(0, 10);
  return { saleDate: d, unitsSold: i < 23 ? 5 : 20 };
});
const input: SkuInput = {
  sku: "SKU-1", name: "Cold Coffee", supplierId: "S1",
  currentStockUnits: 30, leadTimeDays: 7, safetyBufferDays: 3, sales,
};
const model = adaptSku(input);
console.log("regime:", model.currentRegime, "depletion:", model.daysUntilDepletion);

const quotes: SupplierQuote[] = [
  { supplierId: "CHEAP", name: "Cheap Slow Co", unitCostINR: 8, leadTimeDays: 14, reliabilityRating: 0.9 },
  { supplierId: "FAST", name: "Rush Co", unitCostINR: 12, leadTimeDays: 2, reliabilityRating: 0.85 },
  { supplierId: "SAFE", name: "Steady Co", unitCostINR: 10, leadTimeDays: 6, reliabilityRating: 0.99 },
];

// 1. weights sum to 1
const rounded = roundWeights(DEFAULT_WEIGHTS);
assert.ok(Math.abs(rounded.costWeight + rounded.speedWeight + rounded.reliabilityWeight - 1) < 0.001);

// 2. surge + imminent stockout boosts speed (only when condition holds)
const boost = boostSpeedIfUrgent(DEFAULT_WEIGHTS, { currentRegime: "SURGING", daysUntilDepletion: 3, leadTimeDays: 7 });
assert.ok(boost.boosted && boost.weights.speedWeight > DEFAULT_WEIGHTS.speedWeight);
assert.equal(boostSpeedIfUrgent(DEFAULT_WEIGHTS, { currentRegime: "STABLE", daysUntilDepletion: 3, leadTimeDays: 7 }).boosted, false);

// 3. rejecting the slow cheap vendor raises speedWeight and can change the top pick
let w = { ...DEFAULT_WEIGHTS, costWeight: 0.7, speedWeight: 0.15, reliabilityWeight: 0.15 };
const before = rankSuppliers(quotes, w);
console.log("before:", before.map((s) => `${s.supplierId}:${s.score}`).join(" "));
assert.equal(before[0]!.supplierId, "CHEAP");
for (let i = 0; i < 6; i++) {
  const ranked = rankSuppliers(quotes, w);
  const cheap = ranked.find((s) => s.supplierId === "CHEAP")!;
  w = applyFeedback(w, "REJECT", cheap);
}
const after = rankSuppliers(quotes, w);
console.log("after:", after.map((s) => `${s.supplierId}:${s.score}`).join(" "), roundWeights(w));
assert.ok(w.speedWeight > 0.15, "speedWeight should rise after rejecting a slow vendor");
assert.notEqual(after[0]!.supplierId, "CHEAP", "top recommendation should change");

// 4. full recommendation does not crash, empty quotes handled
console.log(buildRecommendation(model, quotes, DEFAULT_WEIGHTS).summary);
assert.equal(buildRecommendation(model, [], DEFAULT_WEIGHTS).recommendedOrder.supplierId, null);

console.log("All Person 3 checks passed.");