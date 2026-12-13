/**
 * Multi-Choice Knapsack Dynamic Programming Budget Allocator (Stage 05)
 *
 * Pure TypeScript optimization engine (zero database, zero network, zero AI calls).
 * Reads AdaptationEngine outputs + SQLite inventory pricing and solves:
 *   "Given an owner's limited cash budget today (INR), choose at most one
 *    (supplier, order quantity) bundle per SKU to maximize expected stockout-adjusted
 *    profit/utility such that sum(spend) <= budgetINR."
 */
import type { AdaptationModel, Regime } from "./adaptationengine.js";
import type { InventoryItemRecord } from "../db/database.js";
import { buildDefaultIndianQuotes } from "./decisionweights.js";

export interface DpCandidateBundle {
  sku: string;
  supplierId: string;
  supplierName: string;
  tierLabel: "SKIP" | "25%" | "50%" | "100%";
  units: number;
  unitCostINR: number;
  totalCostINR: number;
  leadTimeDays: number;
  reliabilityRating: number;
  onTimeRatio: number;
  protectedRevenueINR: number;
  protectedProfitINR: number;
  utilityScore: number;
  bucketCost: number;
}

export interface DpSkuDecision {
  sku: string;
  name: string;
  regime: Regime;
  daysUntilDepletion: number | null;
  uncappedUnits: number;
  uncappedSupplierId: string;
  uncappedSupplierName: string;
  uncappedCostINR: number;
  chosenTier: "SKIP" | "25%" | "50%" | "100%";
  chosenUnits: number;
  chosenSupplierId: string | null;
  chosenSupplierName: string | null;
  chosenUnitCostINR: number | null;
  chosenCostINR: number;
  leadTimeDays: number | null;
  protectedRevenueINR: number;
  protectedProfitINR: number;
  marginBasis: "actual" | "turnover_score";
  decisionNote: string;
}

export interface DpAllocationResult {
  budgetINR: number;
  uncappedTotalCostINR: number;
  dpTotalSpendINR: number;
  budgetRemainingINR: number;
  budgetUtilizationPct: number;
  totalProtectedRevenueINR: number;
  totalProtectedProfitINR: number;
  uncappedProtectedProfitINR: number;
  profitCoveragePct: number;
  skusTotalNeedingRestock: number;
  skusFundedFull: number;
  skusFundedPartial: number;
  skusDowngradedSupplier: number;
  skusUpgradedSupplier: number;
  skusSkipped: number;
  excludedZeroCostSkus: Array<{ sku: string; name: string; recommendedUnits: number }>;
  decisions: DpSkuDecision[];
  telemetry: {
    algorithm: "2D Multi-Choice Knapsack Dynamic Programming";
    dpBuckets: number;
    stepSizeINR: number;
    skusEvaluated: number;
    bundlesEvaluated: number;
    dpStatesComputed: number;
    solveMs: number;
  };
}

const DP_BUCKETS = 400;
const CONCAVE_EXPONENT = 0.82;

const round2 = (n: number): number => Math.round(n * 100) / 100;

function urgencyMultiplier(regime: Regime): number {
  switch (regime) {
    case "SURGING":
      return 1.3;
    case "VOLATILE":
      return 1.15;
    case "STABLE":
      return 1.0;
    case "DECAYING":
      return 0.85;
    case "DORMANT":
      return 0.7;
  }
}

function buildDecisionNote(
  chosen: DpCandidateBundle,
  uncappedUnits: number,
  primarySupplierId: string,
  primaryCostINR: number,
  budgetINR: number
): string {
  if (chosen.units === 0) {
    return budgetINR <= 0
      ? "Zero cash budget allocated — deferred purchase."
      : "Skipped by DP — remaining rupee budget yielded higher protected value on other SKUs.";
  }

  const switchedSupplier = chosen.supplierId !== primarySupplierId;
  const pct = Math.round((chosen.units / Math.max(1, uncappedUnits)) * 100);
  const fullPrimary = !switchedSupplier && chosen.units >= uncappedUnits;

  if (fullPrimary) {
    return "Funded 100% on primary CSV/default supplier.";
  }
  if (switchedSupplier && chosen.units >= uncappedUnits) {
    const saved = round2(primaryCostINR - chosen.totalCostINR);
    if (saved > 0) {
      return `Switched to ${chosen.supplierName} (${chosen.leadTimeDays}d) to free Rs. ${saved.toFixed(2)} for other SKUs.`;
    }
    return `Upgraded to ${chosen.supplierName} (${chosen.leadTimeDays}d) to cut stockout delay.`;
  }
  if (switchedSupplier) {
    return `Scaled to ${pct}% via ${chosen.supplierName} to stretch tight budget across more SKUs.`;
  }
  return `Scaled to ${pct}% batch on primary supplier to preserve cash for other urgent SKUs.`;
}

export function solveBudgetDp(
  models: AdaptationModel[],
  items: InventoryItemRecord[],
  requestedBudgetINR?: number
): DpAllocationResult {
  const startedAt = performance.now();
  const itemBySku = new Map(items.map((item) => [item.sku, item]));

  const excludedZeroCostSkus: Array<{ sku: string; name: string; recommendedUnits: number }> = [];
  const activeEntries: Array<{
    model: AdaptationModel;
    item: InventoryItemRecord;
    primarySupplierId: string;
    primarySupplierName: string;
    primaryUnitCostINR: number;
    primaryFullCostINR: number;
    uncappedSupplierId: string;
    uncappedSupplierName: string;
    uncappedCostINR: number;
    uncappedProfitINR: number;
    hasRealMargin: boolean;
    allLossMaking: boolean;
    candidateBundles: DpCandidateBundle[];
    bundles: DpCandidateBundle[];
  }> = [];

  let totalBundles = 0;

  for (const model of models) {
    if (model.recommendedOrderUnits <= 0) continue;
    const item = itemBySku.get(model.sku);
    if (!item || !Number.isFinite(item.unitCostINR) || item.unitCostINR <= 0) {
      excludedZeroCostSkus.push({
        sku: model.sku,
        name: model.name,
        recommendedUnits: model.recommendedOrderUnits,
      });
      continue;
    }

    const quotes = buildDefaultIndianQuotes(item.unitCostINR, model.leadTimeDays, item.supplierId);
    if (quotes.length === 0) {
      excludedZeroCostSkus.push({
        sku: model.sku,
        name: model.name,
        recommendedUnits: model.recommendedOrderUnits,
      });
      continue;
    }

    const primaryQuote = quotes[0]!;
    const uncappedUnits = model.recommendedOrderUnits;
    const primaryFullCostINR = round2(uncappedUnits * primaryQuote.unitCostINR);
    const hasRetailPrice = Number.isFinite(item.sellingPriceINR) && item.sellingPriceINR > 0;
    const horizonWindow = Math.max(model.horizonDays || 7, model.leadTimeDays + 7);
    const urgency = urgencyMultiplier(model.currentRegime);

    const computeOnTimeRatio = (leadDays: number): number => {
      const stockoutDays =
        model.daysUntilDepletion !== null ? Math.max(0, leadDays - model.daysUntilDepletion) : 0;
      return horizonWindow / (horizonWindow + stockoutDays);
    };

    const skipBundle: DpCandidateBundle = {
      sku: model.sku,
      supplierId: "",
      supplierName: "",
      tierLabel: "SKIP",
      units: 0,
      unitCostINR: 0,
      totalCostINR: 0,
      leadTimeDays: 0,
      reliabilityRating: 1,
      onTimeRatio: 1,
      protectedRevenueINR: 0,
      protectedProfitINR: 0,
      utilityScore: 0,
      bucketCost: 0,
    };

    const candidateBundles: DpCandidateBundle[] = [];
    const seenKeys = new Set<string>(["SKIP:0"]);
    let uncappedBest: DpCandidateBundle | null = null;
    let entryHasRealMargin = false;

    const tierSpecs: Array<{ label: "25%" | "50%" | "100%"; ratio: number }> =
      uncappedUnits >= 4
        ? [
            { label: "25%", ratio: 0.25 },
            { label: "50%", ratio: 0.5 },
            { label: "100%", ratio: 1.0 },
          ]
        : [{ label: "100%", ratio: 1.0 }];

    for (const quote of quotes) {
      const quoteMargin = hasRetailPrice ? item.sellingPriceINR - quote.unitCostINR : 0;
      // Never fund a quote whose wholesale cost >= selling price when retail price is known.
      if (hasRetailPrice && quoteMargin <= 0) continue;

      const hasPositiveMargin = hasRetailPrice && quoteMargin > 0;
      if (hasPositiveMargin) entryHasRealMargin = true;
      const unitUtility = hasPositiveMargin ? quoteMargin : item.unitCostINR * 0.25;
      const onTimeRatio = computeOnTimeRatio(quote.leadTimeDays);

      for (const spec of tierSpecs) {
        const units =
          spec.ratio === 1.0 ? uncappedUnits : Math.max(1, Math.ceil(uncappedUnits * spec.ratio));
        const dedupeKey = `${quote.supplierId}:${units}`;
        if (seenKeys.has(dedupeKey)) continue;
        seenKeys.add(dedupeKey);

        const totalCostINR = round2(units * quote.unitCostINR);
        const concaveUnits = Math.pow(units / uncappedUnits, CONCAVE_EXPONENT) * uncappedUnits;
        const utilityScore = round2(
          concaveUnits * unitUtility * onTimeRatio * quote.reliabilityRating * urgency
        );
        const protectedProfitINR = hasPositiveMargin
          ? round2(units * quoteMargin * onTimeRatio)
          : 0;
        const protectedRevenueINR = hasRetailPrice
          ? round2(units * item.sellingPriceINR * onTimeRatio)
          : 0;

        const bundle: DpCandidateBundle = {
          sku: model.sku,
          supplierId: quote.supplierId,
          supplierName: quote.name ?? quote.supplierId,
          tierLabel: units >= uncappedUnits ? "100%" : spec.label,
          units,
          unitCostINR: quote.unitCostINR,
          totalCostINR,
          leadTimeDays: quote.leadTimeDays,
          reliabilityRating: quote.reliabilityRating,
          onTimeRatio,
          protectedRevenueINR,
          protectedProfitINR,
          utilityScore,
          bucketCost: 0,
        };
        candidateBundles.push(bundle);

        if (
          bundle.tierLabel === "100%" &&
          (!uncappedBest ||
            bundle.utilityScore > uncappedBest.utilityScore ||
            (bundle.utilityScore === uncappedBest.utilityScore &&
              bundle.totalCostINR < uncappedBest.totalCostINR))
        ) {
          uncappedBest = bundle;
        }
      }
    }

    activeEntries.push({
      model,
      item,
      primarySupplierId: primaryQuote.supplierId,
      primarySupplierName: primaryQuote.name ?? primaryQuote.supplierId,
      primaryUnitCostINR: primaryQuote.unitCostINR,
      primaryFullCostINR,
      uncappedSupplierId: uncappedBest?.supplierId ?? primaryQuote.supplierId,
      uncappedSupplierName: uncappedBest?.supplierName ?? primaryQuote.name ?? primaryQuote.supplierId,
      uncappedCostINR: uncappedBest ? uncappedBest.totalCostINR : 0,
      uncappedProfitINR: uncappedBest ? uncappedBest.protectedProfitINR : 0,
      hasRealMargin: entryHasRealMargin || hasRetailPrice,
      allLossMaking: hasRetailPrice && candidateBundles.length === 0,
      candidateBundles,
      bundles: [skipBundle],
    });
  }

  const rawUncappedTotal = activeEntries.reduce((s, e) => round2(s + e.uncappedCostINR), 0);
  const safeBudget =
    requestedBudgetINR === undefined
      ? round2(rawUncappedTotal * 0.5)
      : Number.isFinite(requestedBudgetINR)
        ? Math.max(0, round2(requestedBudgetINR))
        : 0;
  const maxB =
    safeBudget > 0 ? Math.min(DP_BUCKETS, Math.max(1, Math.floor(safeBudget))) : 0;
  const stepINR = maxB > 0 ? safeBudget / maxB : 1;

  for (const entry of activeEntries) {
    for (const bundle of entry.candidateBundles) {
      if (maxB <= 0 || bundle.totalCostINR > safeBudget + 1e-6) continue;
      const bucketCost = Math.max(1, Math.ceil((bundle.totalCostINR - 1e-9) / stepINR));
      if (bucketCost > maxB) continue;
      entry.bundles.push({ ...bundle, bucketCost });
    }
    totalBundles += entry.bundles.length;
  }

  const n = activeEntries.length;
  const effectiveB = n > 0 ? maxB : 0;
  const stepSizeINR = effectiveB > 0 ? round2(stepINR) : 0;

  // Rolling 2-row DP utility buffer; choice[i][b] retains backtrack indices.
  let prevRow = new Float64Array(effectiveB + 1);
  let currRow = new Float64Array(effectiveB + 1);
  const choice: Int32Array[] = Array.from({ length: n + 1 }, () => new Int32Array(effectiveB + 1));
  let statesComputed = 0;

  for (let i = 1; i <= n; i++) {
    const choiceRow = choice[i]!;
    const bundles = activeEntries[i - 1]!.bundles;

    for (let b = 0; b <= effectiveB; b++) {
      let bestVal = prevRow[b]!; // k = 0 corresponds to SKIP (bucketCost = 0, utility = 0)
      let bestK = 0;

      for (let k = 1; k < bundles.length; k++) {
        const bundle = bundles[k]!;
        if (bundle.bucketCost > b) continue;
        const cand = prevRow[b - bundle.bucketCost]! + bundle.utilityScore;
        if (cand > bestVal) {
          bestVal = cand;
          bestK = k;
        }
      }

      currRow[b] = bestVal;
      choiceRow[b] = bestK;
      statesComputed++;
    }
    const tmp = prevRow;
    prevRow = currRow;
    currRow = tmp;
  }

  // Pick highest utility, breaking ties in favor of lowest spend (smallest b)
  let bestB = 0;
  let bestUtility = -1;
  for (let b = 0; b <= effectiveB; b++) {
    if (prevRow[b]! > bestUtility + 1e-9) {
      bestUtility = prevRow[b]!;
      bestB = b;
    }
  }

  const selectedBundleByIdx: DpCandidateBundle[] = new Array(n);
  let cursorB = bestB;
  for (let i = n; i >= 1; i--) {
    const k = choice[i]![cursorB]!;
    const bundle = activeEntries[i - 1]!.bundles[k]!;
    selectedBundleByIdx[i - 1] = bundle;
    cursorB = Math.max(0, cursorB - bundle.bucketCost);
  }

  // Residual pass recovers small savings left behind by Math.ceil bucket quantization.
  let spendSoFar = selectedBundleByIdx.reduce((s, b) => round2(s + b.totalCostINR), 0);
  while (spendSoFar < safeBudget - 1e-6) {
    let bestIdx = -1;
    let bestCand: DpCandidateBundle | null = null;
    let bestGainPerRupee = 0;
    for (let i = 0; i < n; i++) {
      const cur = selectedBundleByIdx[i]!;
      for (const cand of activeEntries[i]!.bundles) {
        const extraCost = round2(cand.totalCostINR - cur.totalCostINR);
        const extraUtil = cand.utilityScore - cur.utilityScore;
        if (extraUtil <= 1e-6 || spendSoFar + extraCost > safeBudget + 1e-6) continue;
        const ratio = extraCost > 0 ? extraUtil / extraCost : extraUtil;
        if (ratio > bestGainPerRupee) {
          bestGainPerRupee = ratio;
          bestIdx = i;
          bestCand = cand;
        }
      }
    }
    if (bestIdx === -1 || !bestCand) break;
    spendSoFar = round2(spendSoFar - selectedBundleByIdx[bestIdx]!.totalCostINR + bestCand.totalCostINR);
    selectedBundleByIdx[bestIdx] = bestCand;
  }

  let uncappedTotalCostINR = 0;
  let dpTotalSpendINR = 0;
  let totalProtectedRevenueINR = 0;
  let totalProtectedProfitINR = 0;
  let uncappedProtectedProfitINR = 0;
  let skusFundedFull = 0;
  let skusFundedPartial = 0;
  let skusDowngradedSupplier = 0;
  let skusUpgradedSupplier = 0;
  let skusSkipped = 0;

  const decisions: DpSkuDecision[] = activeEntries.map((entry, idx) => {
    const chosen = selectedBundleByIdx[idx]!;
    uncappedTotalCostINR = round2(uncappedTotalCostINR + entry.uncappedCostINR);
    dpTotalSpendINR = round2(dpTotalSpendINR + chosen.totalCostINR);
    totalProtectedRevenueINR = round2(totalProtectedRevenueINR + chosen.protectedRevenueINR);
    totalProtectedProfitINR = round2(totalProtectedProfitINR + chosen.protectedProfitINR);
    uncappedProtectedProfitINR = round2(uncappedProtectedProfitINR + entry.uncappedProfitINR);

    if (chosen.units === 0) {
      skusSkipped++;
    } else {
      if (chosen.units >= entry.model.recommendedOrderUnits) skusFundedFull++;
      else skusFundedPartial++;
      if (chosen.supplierId !== entry.primarySupplierId) {
        if (chosen.unitCostINR > entry.primaryUnitCostINR) skusUpgradedSupplier++;
        else skusDowngradedSupplier++;
      }
    }

    return {
      sku: entry.model.sku,
      name: entry.model.name,
      regime: entry.model.currentRegime,
      daysUntilDepletion: entry.model.daysUntilDepletion,
      uncappedUnits: entry.model.recommendedOrderUnits,
      uncappedSupplierId: entry.uncappedSupplierId,
      uncappedSupplierName: entry.uncappedSupplierName,
      uncappedCostINR: entry.uncappedCostINR,
      chosenTier: chosen.tierLabel,
      chosenUnits: chosen.units,
      chosenSupplierId: chosen.units > 0 ? chosen.supplierId : null,
      chosenSupplierName: chosen.units > 0 ? chosen.supplierName : null,
      chosenUnitCostINR: chosen.units > 0 ? chosen.unitCostINR : null,
      chosenCostINR: chosen.totalCostINR,
      leadTimeDays: chosen.units > 0 ? chosen.leadTimeDays : null,
      protectedRevenueINR: chosen.protectedRevenueINR,
      protectedProfitINR: chosen.protectedProfitINR,
      marginBasis: entry.hasRealMargin ? "actual" : "turnover_score",
      decisionNote: entry.allLossMaking
        ? "Skipped — selling price is at or below every supplier quote."
        : buildDecisionNote(
            chosen,
            entry.model.recommendedOrderUnits,
            entry.primarySupplierId,
            entry.primaryFullCostINR,
            safeBudget
          ),
    };
  });

  // Order funded SKUs first (highest spend first), skipped at bottom
  decisions.sort((a, b) => b.chosenCostINR - a.chosenCostINR || b.uncappedCostINR - a.uncappedCostINR);

  const budgetRemainingINR = round2(Math.max(0, safeBudget - dpTotalSpendINR));
  const budgetUtilizationPct =
    safeBudget > 0 ? round2(Math.min(100, (dpTotalSpendINR / safeBudget) * 100)) : 0;
  const profitCoveragePct =
    uncappedProtectedProfitINR > 0
      ? round2(Math.min(100, (totalProtectedProfitINR / uncappedProtectedProfitINR) * 100))
      : 0;

  return {
    budgetINR: safeBudget,
    uncappedTotalCostINR,
    dpTotalSpendINR,
    budgetRemainingINR,
    budgetUtilizationPct,
    totalProtectedRevenueINR,
    totalProtectedProfitINR,
    uncappedProtectedProfitINR,
    profitCoveragePct,
    skusTotalNeedingRestock: n,
    skusFundedFull,
    skusFundedPartial,
    skusDowngradedSupplier,
    skusUpgradedSupplier,
    skusSkipped,
    excludedZeroCostSkus,
    decisions,
    telemetry: {
      algorithm: "2D Multi-Choice Knapsack Dynamic Programming",
      dpBuckets: effectiveB,
      stepSizeINR,
      skusEvaluated: n,
      bundlesEvaluated: totalBundles,
      dpStatesComputed: statesComputed,
      solveMs: round2(performance.now() - startedAt),
    },
  };
}
