/**
 * DecisionWeightEngine (Person 3, P3.2 + P3.3)
 *
 * Pure functions only: no database, no network.
 * - rankSuppliers: score quotes using [cost, speed, reliability] weights
 * - boostSpeedIfUrgent: temporary speed boost for SURGING + imminent stockout (never persisted)
 * - applyFeedback: learn from owner APPROVE / REJECT
 * - buildRecommendation: ties AdaptationModel + quotes + weights together
 */
import type { AdaptationModel } from "./adaptationengine.js";

export type Trait = "cost" | "speed" | "reliability";

/** Frozen API contract uses upper-case traits (COST | SPEED | RELIABILITY); engine uses lower-case internally. */
export type ApiTrait = "COST" | "SPEED" | "RELIABILITY";
export const fromApiTrait = (t: ApiTrait | null | undefined): Trait | null =>
  t ? (t.toLowerCase() as Trait) : null;

export interface DecisionWeights {
  costWeight: number;
  speedWeight: number;
  reliabilityWeight: number;
}

export interface SupplierQuote {
  supplierId: string;
  name?: string;
  unitCostINR: number; // price per unit
  leadTimeDays: number; // delivery time
  reliabilityRating: number; // 0..1 (on-time / fill rate)
  phone?: string; // optional WhatsApp number
}

export interface RankedSupplier {
  rank: number;
  supplierId: string;
  name: string;
  score: number; // 0..1
  unitCostINR: number;
  totalCostINR: number;
  leadTimeDays: number;
  reliabilityRating: number;
  breakdown: { cost: number; speed: number; reliability: number }; // normalized 0..1 (1 = best)
  topStrength: Trait;
  weakestTrait: Trait;
  arrivesBeforeStockout: boolean | null;
}

export interface Recommendation {
  recommendedOrder: {
    sku: string;
    units: number;
    supplierId: string | null;
    supplierName: string | null;
    estimatedCost: number | null;
    expectedArrivalDays: number | null;
  };
  rankedSuppliers: RankedSupplier[];
  weightsUsed: DecisionWeights;
  speedBoostApplied: boolean;
  summary: string;
  whatsappMessage: string | null;
  whatsappUrl: string | null;
}

export const DEFAULT_WEIGHTS: DecisionWeights = {
  costWeight: 0.34,
  speedWeight: 0.33,
  reliabilityWeight: 0.33,
};

const MIN_WEIGHT = 0.05;
const SURGE_SPEED_BOOST = 0.25;
const APPROVE_DELTA = 0.05;
const REJECT_DELTA = 0.08;
const TRAITS: Trait[] = ["cost", "speed", "reliability"];

const r = (n: number, d = 4): number => {
  const p = 10 ** d;
  return Math.round(n * p) / p;
};

// ---------- weights ----------
export function normalizeWeights(w: DecisionWeights): DecisionWeights {
  const c = Math.max(0, Number(w.costWeight) || 0);
  const s = Math.max(0, Number(w.speedWeight) || 0);
  const l = Math.max(0, Number(w.reliabilityWeight) || 0);
  const total = c + s + l;
  if (total <= 0) return { ...DEFAULT_WEIGHTS };
  return { costWeight: c / total, speedWeight: s / total, reliabilityWeight: l / total };
}

/** Normalize and make sure no trait collapses below MIN_WEIGHT. */
function normalizeWithFloor(w: DecisionWeights): DecisionWeights {
  let cur = normalizeWeights(w);
  for (let i = 0; i < 4; i++) {
    cur = normalizeWeights({
      costWeight: Math.max(MIN_WEIGHT, cur.costWeight),
      speedWeight: Math.max(MIN_WEIGHT, cur.speedWeight),
      reliabilityWeight: Math.max(MIN_WEIGHT, cur.reliabilityWeight),
    });
  }
  return cur;
}

export function roundWeights(w: DecisionWeights): DecisionWeights {
  return { costWeight: r(w.costWeight), speedWeight: r(w.speedWeight), reliabilityWeight: r(w.reliabilityWeight) };
}

function bump(w: DecisionWeights, trait: Trait, delta: number): DecisionWeights {
  const next = { ...w };
  if (trait === "cost") next.costWeight += delta;
  else if (trait === "speed") next.speedWeight += delta;
  else next.reliabilityWeight += delta;
  return normalizeWithFloor(next);
}

// ---------- surge boost (temporary, per request) ----------
export function boostSpeedIfUrgent(
  weights: DecisionWeights,
  model: Pick<AdaptationModel, "currentRegime" | "daysUntilDepletion" | "leadTimeDays"> | null | undefined
): { weights: DecisionWeights; boosted: boolean } {
  const base = normalizeWeights(weights);
  if (
    model &&
    model.currentRegime === "SURGING" &&
    model.daysUntilDepletion !== null &&
    model.daysUntilDepletion <= model.leadTimeDays
  ) {
    return { weights: bump(base, "speed", SURGE_SPEED_BOOST), boosted: true };
  }
  return { weights: base, boosted: false };
}

// ---------- ranking ----------
/** Min-max score where 1 = best. If all values equal, everyone gets 1. */
function minMax(values: number[], higherIsBetter: boolean): number[] {
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  if (hi === lo) return values.map(() => 1);
  return values.map((v) => (higherIsBetter ? (v - lo) / (hi - lo) : (hi - v) / (hi - lo)));
}

export function rankSuppliers(
  quotes: SupplierQuote[],
  weights: DecisionWeights,
  opts: { units?: number; daysUntilDepletion?: number | null } = {}
): RankedSupplier[] {
  const valid = quotes.filter(
    (q) => q && q.supplierId && Number.isFinite(q.unitCostINR) && Number.isFinite(q.leadTimeDays)
  );
  if (valid.length === 0) return [];

  const w = normalizeWeights(weights);
  const units = Math.max(0, opts.units ?? 0);
  const cost = minMax(valid.map((q) => q.unitCostINR), false);
  const speed = minMax(valid.map((q) => q.leadTimeDays), false);
  const rel = minMax(valid.map((q) => clampRel(q.reliabilityRating)), true);

  const rows = valid.map((q, i) => {
    const breakdown = { cost: cost[i]!, speed: speed[i]!, reliability: rel[i]! };
    const score = w.costWeight * breakdown.cost + w.speedWeight * breakdown.speed + w.reliabilityWeight * breakdown.reliability;
    const wByTrait: Record<Trait, number> = { cost: w.costWeight, speed: w.speedWeight, reliability: w.reliabilityWeight };
    // strength: best normalized score (ties -> the trait the owner weights highest); weakness: lowest (ties -> highest weight)
    const sorted = [...TRAITS].sort((a, b) => breakdown[b] - breakdown[a] || wByTrait[b] - wByTrait[a]);
    const weakSorted = [...TRAITS].sort((a, b) => breakdown[a] - breakdown[b] || wByTrait[b] - wByTrait[a]);
    const d = opts.daysUntilDepletion;
    return {
      rank: 0,
      supplierId: q.supplierId,
      name: q.name ?? q.supplierId,
      score: r(score),
      unitCostINR: q.unitCostINR,
      totalCostINR: r(q.unitCostINR * units, 2),
      leadTimeDays: q.leadTimeDays,
      reliabilityRating: clampRel(q.reliabilityRating),
      breakdown: { cost: r(breakdown.cost), speed: r(breakdown.speed), reliability: r(breakdown.reliability) },
      topStrength: sorted[0]!,
      weakestTrait: weakSorted[0]!,
      arrivesBeforeStockout: d === undefined || d === null ? null : q.leadTimeDays <= d,
    } as RankedSupplier;
  });

  rows.sort((a, b) => b.score - a.score || a.unitCostINR - b.unitCostINR || a.leadTimeDays - b.leadTimeDays);
  rows.forEach((row, i) => (row.rank = i + 1));
  return rows;
}

function clampRel(v: number): number {
  return Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : 0.5;
}

// ---------- feedback (P3.3) ----------
export function applyFeedback(
  weights: DecisionWeights,
  action: "APPROVE" | "REJECT",
  chosen: Pick<RankedSupplier, "topStrength" | "weakestTrait"> | null,
  preferredTrait?: Trait | null
): DecisionWeights {
  const base = normalizeWeights(weights);
  if (action === "APPROVE") {
    // reinforce the approved supplier's top strength
    return chosen ? bump(base, chosen.topStrength, APPROVE_DELTA) : base;
  }
  // REJECT: explicit preference wins; otherwise penalize the rejected supplier's weakest trait
  // (rejects slow option -> speed up, rejects pricey option -> cost up).
  const trait = preferredTrait ?? chosen?.weakestTrait ?? null;
  return trait ? bump(base, trait, REJECT_DELTA) : base;
}

// ---------- recommendation ----------
export function buildRecommendation(
  model: AdaptationModel,
  quotes: SupplierQuote[],
  storedWeights: DecisionWeights
): Recommendation {
  const { weights, boosted } = boostSpeedIfUrgent(storedWeights, model);
  const units = model.recommendedOrderUnits;
  const ranked = rankSuppliers(quotes, weights, { units, daysUntilDepletion: model.daysUntilDepletion });
  const best = ranked[0] ?? null;

  let summary: string;
  if (units === 0) {
    summary = `${model.name} (${model.sku}) does not need a restock right now (regime ${model.currentRegime}).`;
  } else if (!best) {
    summary = `${model.name} needs about ${units} units but no valid supplier quotes were given.`;
  } else {
    summary =
      `Order ${units} units of ${model.name} from ${best.name} ` +
      `(${best.leadTimeDays}d delivery, Rs. ${best.unitCostINR}/unit, total Rs. ${best.totalCostINR}). ` +
      `Demand is ${model.currentRegime}` +
      (model.daysUntilDepletion !== null ? ` and stock lasts ${model.daysUntilDepletion} days. ` : ". ") +
      (boosted ? "Speed was weighted higher because a surge could cause a stockout before delivery. " : "") +
      (best.arrivesBeforeStockout === false ? "Warning: even the top pick arrives after stock runs out." : "");
    summary = summary.trim();
  }

  const bestQuote = best ? quotes.find((q) => q.supplierId === best.supplierId) : undefined;
  const { whatsappMessage, whatsappUrl } = buildWhatsappReorder(model, best, units, bestQuote?.phone);

  return {
    recommendedOrder: {
      sku: model.sku,
      units,
      supplierId: best?.supplierId ?? null,
      supplierName: best?.name ?? null,
      estimatedCost: best?.totalCostINR ?? null,
      expectedArrivalDays: best?.leadTimeDays ?? null,
    },
    rankedSuppliers: ranked,
    weightsUsed: roundWeights(weights),
    speedBoostApplied: boosted,
    summary,
    whatsappMessage,
    whatsappUrl,
  };
}

export const SUPPLIER_TIERS = {
  budget: { id: "SUP-CHEAP", name: "BudgetMart Wholesale", costMult: 0.88, leadDelta: 5, reliability: 0.84 },
  primary: { fallbackId: "SUP-BAL", fallbackName: "TrustedTraders India", reliability: 0.94 },
  express: { id: "SUP-FAST", name: "QuickSupply Express", costMult: 1.12, leadTimeDays: 1, reliability: 0.96 },
} as const;

export function buildDefaultIndianQuotes(
  baseCostINR: number | null | undefined,
  baseLeadDays: number,
  primarySupplierId?: string | null
): SupplierQuote[] {
  if (baseCostINR === null || baseCostINR === undefined || !Number.isFinite(baseCostINR) || baseCostINR <= 0) {
    return [];
  }
  const cost = r(baseCostINR, 2);
  const exactLead = Math.max(1, Math.round(baseLeadDays || 5));
  const rawId = primarySupplierId?.trim();
  const hasRealCsvSupplier = Boolean(rawId && rawId !== "DEFAULT-SUPPLIER");
  const primaryId = hasRealCsvSupplier ? rawId! : SUPPLIER_TIERS.primary.fallbackId;
  const primaryName = hasRealCsvSupplier ? `${rawId!} (CSV Supplier)` : SUPPLIER_TIERS.primary.fallbackName;

  const quotes: SupplierQuote[] = [
    {
      supplierId: primaryId,
      name: primaryName,
      unitCostINR: cost,
      leadTimeDays: exactLead,
      reliabilityRating: SUPPLIER_TIERS.primary.reliability,
    },
  ];

  if (primaryId !== SUPPLIER_TIERS.budget.id) {
    quotes.push({
      supplierId: SUPPLIER_TIERS.budget.id,
      name: SUPPLIER_TIERS.budget.name,
      unitCostINR: r(cost * SUPPLIER_TIERS.budget.costMult, 2),
      leadTimeDays: exactLead + SUPPLIER_TIERS.budget.leadDelta,
      reliabilityRating: SUPPLIER_TIERS.budget.reliability,
    });
  }

  if (primaryId !== SUPPLIER_TIERS.express.id) {
    quotes.push({
      supplierId: SUPPLIER_TIERS.express.id,
      name: SUPPLIER_TIERS.express.name,
      unitCostINR: r(cost * SUPPLIER_TIERS.express.costMult, 2),
      leadTimeDays: SUPPLIER_TIERS.express.leadTimeDays,
      reliabilityRating: SUPPLIER_TIERS.express.reliability,
    });
  }

  return quotes;
}

function buildWhatsappReorder(
  model: AdaptationModel,
  best: RankedSupplier | null,
  units: number,
  phone?: string
): { whatsappMessage: string | null; whatsappUrl: string | null } {
  if (units <= 0 || !best) return { whatsappMessage: null, whatsappUrl: null };
  const msg =
    `Hi ${best.name}, please send ${units} units of ${model.name} (${model.sku}) ` +
    `at Rs. ${best.unitCostINR}/unit (Total: Rs. ${best.totalCostINR}). ` +
    `Expected delivery: ${best.leadTimeDays} day(s). Thank you!`;
  const rawDigits = phone ? phone.replace(/\D/g, "") : "";
  const digits = rawDigits.length === 10 ? `91${rawDigits}` : rawDigits;
  const url = `https://wa.me/${digits}?text=${encodeURIComponent(msg)}`;
  return { whatsappMessage: msg, whatsappUrl: url };
}