/**
 * Person 3 routes: weights, restock recommend/feedback, alerts.
 * Express-style (app.get / app.post with (req, res)). Call once from app.ts:
 *
 *   registerPerson3Routes(app, {
 *     db: appDb.raw,                      // your better-sqlite3 handle
 *     getModels: () => adaptDataset(loadSkuInputsFromSqlite()),
 *   });
 */
import { buildAlerts, type AdaptationModel } from "../engines/adaptationengine.js";
import {
  applyFeedback,
  buildRecommendation,
  normalizeWeights,
  rankSuppliers,
  roundWeights,
  boostSpeedIfUrgent,
  type RankedSupplier,
  type SupplierQuote,
  fromApiTrait,
  type ApiTrait,
} from "../engines/decisionweights.js";
import { getStoredWeights, saveWeights, type SqlDb } from "../db/weights-repo.js";

interface AppLike {
  get(path: string, handler: (req: any, res: any) => void): unknown;
  post(path: string, handler: (req: any, res: any) => void): unknown;
}

export interface Person3Deps {
  db: SqlDb;
  getModels: () => AdaptationModel[];
  rankingCache?: Map<string, RankedSupplier[]>;
}

export function validateQuotesPayload(quotes: unknown): string | null {
  if (!Array.isArray(quotes)) {
    return "quotes must be an array";
  }
  const hasInvalidQuote = quotes.some((q) => {
    const item = q as Partial<SupplierQuote> | null;
    return (
      !item ||
      typeof item.supplierId !== "string" ||
      item.supplierId.trim() === "" ||
      typeof item.unitCostINR !== "number" ||
      !Number.isFinite(item.unitCostINR) ||
      item.unitCostINR <= 0 ||
      typeof item.leadTimeDays !== "number" ||
      !Number.isFinite(item.leadTimeDays) ||
      item.leadTimeDays <= 0
    );
  });
  return hasInvalidQuote ? "Each quote requires supplierId, unitCostINR > 0, and leadTimeDays > 0" : null;
}

const isApiTrait = (t: unknown): t is ApiTrait => t === "COST" || t === "SPEED" || t === "RELIABILITY";

export function registerPerson3Routes(app: AppLike, deps: Person3Deps): void {
  // Remember the last ranking per SKU so feedback can find the chosen supplier's strengths
  // (the API contract for /feedback has no quotes). Lost on restart, which is fine: weights are in SQLite.
  const lastRankedBySku = deps.rankingCache ?? new Map<string, RankedSupplier[]>();

  app.get("/api/inventory/alerts", (_req, res) => {
    try {
      res.json(buildAlerts(deps.getModels()));
    } catch (e) {
      res.status(500).json({ error: String((e as Error).message) });
    }
  });

  app.get("/api/weights", (_req, res) => {
    const w = getStoredWeights(deps.db);
    res.json({
      costWeight: w.costWeight,
      speedWeight: w.speedWeight,
      reliabilityWeight: w.reliabilityWeight,
      updatedAt: w.updatedAt,
      feedbackCount: w.feedbackCount,
    });
  });

  app.post("/api/weights/update", (req, res) => {
    const { costWeight, speedWeight, reliabilityWeight } = req.body ?? {};
    const nums = [costWeight, speedWeight, reliabilityWeight];
    if (!nums.every((n) => typeof n === "number" && Number.isFinite(n) && n >= 0) || nums.every((n) => n === 0)) {
      return res.status(400).json({ error: "costWeight, speedWeight, reliabilityWeight must be non-negative numbers, not all zero" });
    }
    const saved = saveWeights(deps.db, { costWeight, speedWeight, reliabilityWeight });
    res.json(saved);
  });

  app.post("/api/restock/recommend", (req, res) => {
    const { sku, quotes } = req.body ?? {};
    if (typeof sku !== "string" || !Array.isArray(quotes)) {
      return res.status(400).json({ error: "Body must be { sku: string, quotes: SupplierQuote[] }" });
    }
    const quoteErr = validateQuotesPayload(quotes);
    if (quoteErr) {
      return res.status(400).json({ error: quoteErr });
    }
    const model = deps.getModels().find((m) => m.sku === sku);
    if (!model) return res.status(404).json({ error: `Unknown sku ${sku}` });

    const stored = getStoredWeights(deps.db);
    const rec = buildRecommendation(model, quotes as SupplierQuote[], stored);
    lastRankedBySku.set(sku, rec.rankedSuppliers);
    res.json(rec);
  });

  app.post("/api/restock/feedback", (req, res) => {
    const { action, chosenSupplierId, preferredTrait, sku, quotes } = req.body ?? {};
    if (typeof sku !== "string" || typeof chosenSupplierId !== "string") {
      return res.status(400).json({ error: "sku and chosenSupplierId are required" });
    }
    if (action !== "APPROVE" && action !== "REJECT") {
      return res.status(400).json({ error: 'action must be "APPROVE" or "REJECT"' });
    }
    if (preferredTrait != null && !isApiTrait(preferredTrait)) {
      return res.status(400).json({ error: 'preferredTrait must be "COST", "SPEED" or "RELIABILITY"' });
    }

    const stored = getStoredWeights(deps.db);
    let ranked = lastRankedBySku.get(sku) ?? [];
    // Optional: caller can resend sku + quotes to rank fresh instead of using the cached ranking.
    if (quotes !== undefined) {
      const quoteErr = validateQuotesPayload(quotes);
      if (quoteErr) {
        return res.status(400).json({ error: quoteErr });
      }
      const model = deps.getModels().find((m) => m.sku === sku);
      const w = model ? boostSpeedIfUrgent(stored, model).weights : normalizeWeights(stored);
      ranked = rankSuppliers(quotes as SupplierQuote[], w, { units: model?.recommendedOrderUnits ?? 0 });
    }
    const chosen = ranked.find((s) => s.supplierId === chosenSupplierId) ?? null;

    const next = applyFeedback(stored, action, chosen, fromApiTrait(preferredTrait as ApiTrait | undefined));
    const saved = saveWeights(deps.db, next, true);
    res.json({
      updatedWeights: roundWeights(saved),
      feedbackCount: saved.feedbackCount,
      updatedAt: saved.updatedAt,
      note: chosen || preferredTrait ? undefined : "No cached ranking or preferredTrait found, weights unchanged.",
    });
  });
}