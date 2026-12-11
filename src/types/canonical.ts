import { z } from "zod";

/**
 * Frozen Phase 0 Canonical 10-Field Inventory Standard (INR only).
 * Every messy CSV/JSON shop export normalizes into this exact shape.
 */
export const CANONICAL_FIELDS = [
  "sku",
  "name",
  "saleDate",
  "unitsSold",
  "currentStockUnits",
  "unitCostINR",
  "sellingPriceINR",
  "leadTimeDays",
  "safetyBufferDays",
  "supplierId",
] as const;

export type CanonicalField = (typeof CANONICAL_FIELDS)[number];

export const CanonicalInventoryRowSchema = z.object({
  sku: z.string().min(1),
  name: z.string().min(1),
  saleDate: z.string().regex(/^\d{4}-\d{2}-\d{2}$/, "Expected ISO YYYY-MM-DD date"),
  unitsSold: z.number().nonnegative(),
  currentStockUnits: z.number().nonnegative(),
  unitCostINR: z.number().nonnegative(),
  sellingPriceINR: z.number().nonnegative(),
  leadTimeDays: z.number().int().positive(),
  safetyBufferDays: z.number().int().nonnegative(),
  supplierId: z.string().min(1),
});

export type CanonicalInventoryRow = z.infer<typeof CanonicalInventoryRowSchema>;

/**
 * Demand regimes classified by AdaptationEngine (Mechanism A).
 */
export const DemandRegimeSchema = z.enum([
  "DORMANT",
  "DECAYING",
  "STABLE",
  "SURGING",
  "VOLATILE",
]);

export type DemandRegime = z.infer<typeof DemandRegimeSchema>;

/**
 * Supplier decision weights (sum = 1.0) stored in `supplier_decision_weights`.
 */
export const SupplierDecisionWeightsSchema = z
  .object({
    costWeight: z.number().min(0).max(1),
    speedWeight: z.number().min(0).max(1),
    reliabilityWeight: z.number().min(0).max(1),
    updatedAt: z.string().optional(),
  })
  .refine(
    (w) => Math.abs(w.costWeight + w.speedWeight + w.reliabilityWeight - 1) < 0.01,
    "Decision weights must sum to 1.0"
  );

export type SupplierDecisionWeights = z.infer<typeof SupplierDecisionWeightsSchema>;

/**
 * Competing supplier quote used by DecisionWeightEngine (Option A built-in + custom).
 */
export const SupplierQuoteSchema = z.object({
  supplierId: z.string().min(1),
  name: z.string().min(1),
  unitCostINR: z.number().positive(),
  leadTimeDays: z.number().int().positive(),
  reliabilityRating: z.number().min(0).max(1),
});

export type SupplierQuote = z.infer<typeof SupplierQuoteSchema>;

/**
 * AI Column Mapping response (validated against real CSV headers to prevent hallucination).
 */
export const ColumnMappingResponseSchema = z.object({
  mapping: z.record(z.enum(CANONICAL_FIELDS), z.string().nullable()),
  detectedDateFormat: z.enum(["DD/MM/YYYY", "YYYY-MM-DD", "DD-MM-YYYY"]).optional(),
  confidence: z.number().min(0).max(1).optional(),
});

export type ColumnMappingResponse = z.infer<typeof ColumnMappingResponseSchema>;

/**
 * Owner's Second Brain Q&A + Restock Feedback Contracts.
 */
export const BrainAskRequestSchema = z.object({
  query: z.string().min(1),
  ownerHabits: z.string().optional(),
});

export const BrainAskResponseSchema = z.object({
  intent: z.enum([
    "STOCKOUT_CHECK",
    "RESTOCK_RECOMMENDATION",
    "DEMAND_EXPLANATION",
    "PREFERENCE_UPDATE",
  ]),
  targetSkuOrName: z.string().nullable(),
  horizonDays: z.number().int().positive(),
  urgencyOverride: z.enum(["NONE", "SPEED_FIRST", "COST_FIRST"]),
  rememberedHabitNote: z.string().nullable(),
  answer: z.string().optional(),
});

export const RestockFeedbackRequestSchema = z.object({
  sku: z.string().min(1),
  action: z.enum(["APPROVE", "REJECT"]),
  chosenSupplierId: z.string().min(1),
  preferredTrait: z.enum(["COST", "SPEED", "RELIABILITY"]).optional(),
});
