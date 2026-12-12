import type { InventoryItemRecord, SalesHistoryRecord } from "../db/database.js";
import { getStoredWeights, type SqlDb } from "../db/weights-repo.js";
import { buildAlerts, type AdaptationModel } from "../engines/adaptationengine.js";
import {
  adaptionClient,
  type GroundedOwnerSnapshot,
  type RestockConclusion,
} from "../engines/adaption-client.js";
import {
  buildRecommendation,
  type DecisionWeights,
  type Recommendation,
  type SupplierQuote,
} from "../engines/decisionweights.js";
import { BrainAskRequestSchema } from "../types/canonical.js";

interface AppLike {
  get(path: string, handler: (req: any, res: any) => void): unknown;
  post(path: string, handler: (req: any, res: any) => void): unknown;
}

export interface BrainRoutesDeps {
  db: SqlDb;
  getModels: () => AdaptationModel[];
  getItemCostINR: (sku: string) => number | null;
  getItems?: () => InventoryItemRecord[];
  getSalesHistory?: (sku?: string) => SalesHistoryRecord[];
  getBusinessName?: () => string | null;
}

const WEEKDAY_NAMES = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"] as const;

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}

function initHabitsTable(db: SqlDb): void {
  db.exec(`
    CREATE TABLE IF NOT EXISTS owner_habits (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      note TEXT NOT NULL,
      created_at TEXT NOT NULL
    );
  `);
}

function listHabits(db: SqlDb, limit = 10): string[] {
  initHabitsTable(db);
  const stmt = db.prepare(`SELECT note FROM owner_habits ORDER BY id DESC LIMIT ?`) as {
    all?: (...args: unknown[]) => Array<{ note: string }>;
    get: (...args: unknown[]) => { note: string } | undefined;
  };
  if (typeof stmt.all === "function") {
    return stmt.all(limit).map((r) => r.note);
  }
  const single = stmt.get(limit);
  return single ? [single.note] : [];
}

function saveHabit(db: SqlDb, note: string): void {
  const clean = note.trim();
  if (!clean) return;
  initHabitsTable(db);
  const existing = db.prepare(`SELECT id FROM owner_habits WHERE lower(note) = lower(?) LIMIT 1`).get(clean);
  if (existing) return;
  db.prepare(`INSERT INTO owner_habits (note, created_at) VALUES (?, ?)`).run(clean, new Date().toISOString());
}

/** Option A built-in competing Indian wholesale quotes derived from SKU baseline. */
export function buildDefaultIndianQuotes(baseCostINR: number, baseLeadDays: number): SupplierQuote[] {
  const cost = Math.max(10, Math.round(baseCostINR));
  const lead = Math.max(2, Math.round(baseLeadDays));
  return [
    {
      supplierId: "SUP-CHEAP",
      name: "BudgetMart Wholesale",
      unitCostINR: Math.round(cost * 0.88),
      leadTimeDays: lead + 5,
      reliabilityRating: 0.84,
    },
    {
      supplierId: "SUP-BAL",
      name: "TrustedTraders India",
      unitCostINR: cost,
      leadTimeDays: lead + 1,
      reliabilityRating: 0.96,
    },
    {
      supplierId: "SUP-FAST",
      name: "QuickSupply Express",
      unitCostINR: Math.round(cost * 1.12),
      leadTimeDays: 1,
      reliabilityRating: 0.95,
    },
  ];
}

function buildStoreSnapshot(deps: BrainRoutesDeps): {
  snapshot: GroundedOwnerSnapshot;
  models: AdaptationModel[];
  alerts: ReturnType<typeof buildAlerts>;
  weights: ReturnType<typeof getStoredWeights>;
} {
  const models = deps.getModels();
  const items = deps.getItems?.() ?? [];
  const sales = deps.getSalesHistory?.() ?? [];
  const alerts = buildAlerts(models);
  const weights = getStoredWeights(deps.db);
  const savedHabits = listHabits(deps.db, 10);
  const businessName = deps.getBusinessName?.() ?? null;

  const itemBySku = new Map(items.map((it) => [it.sku, it]));
  const totalSoldBySku = new Map<string, number>();
  for (const s of sales) {
    totalSoldBySku.set(s.sku, (totalSoldBySku.get(s.sku) ?? 0) + (Number(s.unitsSold) || 0));
  }

  let totalStockValueCostINR = 0;
  let totalStockValueRetailINR = 0;
  let totalDailyRevenueINR = 0;
  let totalDailyProfitINR = 0;

  const urgentSet = new Set(alerts.urgentSkus.map((u) => u.sku));

  const enrichedSkus = models.map((m) => {
    const item = itemBySku.get(m.sku);
    const unitCostINR = item?.unitCostINR ?? deps.getItemCostINR(m.sku) ?? 100;
    const sellingPriceINR = item?.sellingPriceINR ?? Math.round(unitCostINR / 0.7);
    const marginPerUnitINR = round2(sellingPriceINR - unitCostINR);
    const marginPercent = sellingPriceINR > 0 ? round2((marginPerUnitINR / sellingPriceINR) * 100) : 0;

    const avgDailyDemand = round2(m.avgDailyDemand);
    const dailyRevenueINR = round2(avgDailyDemand * sellingPriceINR);
    const dailyProfitINR = round2(avgDailyDemand * marginPerUnitINR);

    const totalHistoricalUnitsSold = round2(totalSoldBySku.get(m.sku) ?? 0);
    const totalHistoricalRevenueINR = round2(totalHistoricalUnitsSold * sellingPriceINR);

    totalStockValueCostINR += m.currentStockUnits * unitCostINR;
    totalStockValueRetailINR += m.currentStockUnits * sellingPriceINR;
    totalDailyRevenueINR += dailyRevenueINR;
    totalDailyProfitINR += dailyProfitINR;

    let peakWeekday: string | null = null;
    let slowestWeekday: string | null = null;
    if (m.seasonalityActive && m.seasonality.length === 7) {
      let maxIdx = 0;
      let minIdx = 0;
      for (let i = 1; i < 7; i++) {
        if ((m.seasonality[i] ?? 1) > (m.seasonality[maxIdx] ?? 1)) maxIdx = i;
        if ((m.seasonality[i] ?? 1) < (m.seasonality[minIdx] ?? 1)) minIdx = i;
      }
      peakWeekday = `${WEEKDAY_NAMES[maxIdx]} (${Number(m.seasonality[maxIdx] ?? 1).toFixed(2)}x)`;
      slowestWeekday = `${WEEKDAY_NAMES[minIdx]} (${Number(m.seasonality[minIdx] ?? 1).toFixed(2)}x)`;
    }

    let restockOptions: GroundedOwnerSnapshot["skus"][number]["restockOptions"] = null;
    if (m.recommendedOrderUnits > 0) {
      const quotes = buildDefaultIndianQuotes(unitCostINR, m.leadTimeDays);
      const rec = buildRecommendation(m, quotes, weights);
      const cheap = rec.rankedSuppliers.find((s) => s.supplierId === "SUP-CHEAP") ?? rec.rankedSuppliers[0]!;
      const fast = rec.rankedSuppliers.find((s) => s.supplierId === "SUP-FAST") ?? rec.rankedSuppliers[0]!;
      restockOptions = {
        recommendedSupplier: rec.recommendedOrder.supplierName,
        estimatedTotalINR: rec.recommendedOrder.estimatedCost,
        fastestSupplier: `${fast.name} (${fast.supplierId}, ${fast.leadTimeDays}d)`,
        fastestTotalINR: round2(fast.totalCostINR),
        cheapestSupplier: `${cheap.name} (${cheap.supplierId}, ${cheap.leadTimeDays}d)`,
        cheapestTotalINR: round2(cheap.totalCostINR),
      };
    }

    return {
      sku: m.sku,
      name: m.name,
      supplierId: m.supplierId,
      currentStockUnits: m.currentStockUnits,
      unitCostINR: round2(unitCostINR),
      sellingPriceINR: round2(sellingPriceINR),
      marginPerUnitINR,
      marginPercent,
      avgDailyDemand,
      dailyRevenueINR,
      dailyProfitINR,
      totalHistoricalUnitsSold,
      totalHistoricalRevenueINR,
      currentRegime: m.currentRegime,
      zScore: m.zScore,
      daysUntilDepletion: m.daysUntilDepletion,
      leadTimeDays: m.leadTimeDays,
      safetyBufferDays: m.safetyBufferDays,
      recommendedOrderUnits: m.recommendedOrderUnits,
      accuracyPercent: m.accuracyPercent,
      peakWeekday,
      slowestWeekday,
      restockOptions,
    };
  });

  const pickTopLabel = <T,>(arr: T[], scoreFn: (x: T) => number, labelFn: (x: T) => string): string | null => {
    if (arr.length === 0) return null;
    let best = arr[0]!;
    let bestScore = scoreFn(best);
    for (let i = 1; i < arr.length; i++) {
      const sc = scoreFn(arr[i]!);
      if (sc > bestScore) {
        best = arr[i]!;
        bestScore = sc;
      }
    }
    return bestScore > 0 ? labelFn(best) : null;
  };

  const withDepletion = enrichedSkus.filter((s) => s.daysUntilDepletion !== null);
  withDepletion.sort((a, b) => (a.daysUntilDepletion ?? Infinity) - (b.daysUntilDepletion ?? Infinity));
  const fastestDepletingSku = withDepletion[0]
    ? `${withDepletion[0].sku} (${withDepletion[0].name}, ${withDepletion[0].daysUntilDepletion}d left)`
    : null;

  const sortedForContext = [...enrichedSkus]
    .sort((a, b) => {
      const urgDiff = Number(urgentSet.has(b.sku)) - Number(urgentSet.has(a.sku));
      return urgDiff !== 0 ? urgDiff : b.dailyRevenueINR - a.dailyRevenueINR;
    })
    .slice(0, 40);

  return {
    snapshot: {
      businessName,
      asOfDate: models[0]?.asOfDate ?? null,
      storeSummary: {
        totalSkus: enrichedSkus.length,
        urgentCount: alerts.urgentSkus.length,
        totalStockValueCostINR: round2(totalStockValueCostINR),
        totalStockValueRetailINR: round2(totalStockValueRetailINR),
        totalDailyRevenueINR: round2(totalDailyRevenueINR),
        totalDailyProfitINR: round2(totalDailyProfitINR),
        topByDailyRevenueSku: pickTopLabel(
          enrichedSkus,
          (s) => s.dailyRevenueINR,
          (s) => `${s.sku} (${s.name}, ₹${s.dailyRevenueINR}/day)`
        ),
        topByUnitsPerDaySku: pickTopLabel(
          enrichedSkus,
          (s) => s.avgDailyDemand,
          (s) => `${s.sku} (${s.name}, ${s.avgDailyDemand} units/day)`
        ),
        topByDailyProfitSku: pickTopLabel(
          enrichedSkus,
          (s) => s.dailyProfitINR,
          (s) => `${s.sku} (${s.name}, ₹${s.dailyProfitINR}/day profit)`
        ),
        topByMarginPercentSku: pickTopLabel(
          enrichedSkus,
          (s) => s.marginPercent,
          (s) => `${s.sku} (${s.name}, ${s.marginPercent}% margin / ₹${s.marginPerUnitINR})`
        ),
        topByHistoricalRevenueSku: pickTopLabel(
          enrichedSkus,
          (s) => s.totalHistoricalRevenueINR,
          (s) => `${s.sku} (${s.name}, ₹${s.totalHistoricalRevenueINR} over ${s.totalHistoricalUnitsSold} units)`
        ),
        fastestDepletingSku,
      },
      decisionWeights: {
        costWeight: weights.costWeight,
        speedWeight: weights.speedWeight,
        reliabilityWeight: weights.reliabilityWeight,
        feedbackCount: weights.feedbackCount,
      },
      savedHabits,
      skus: sortedForContext,
    },
    models,
    alerts,
    weights,
  };
}

function findMatchingModel(models: AdaptationModel[], target: string | null, query: string): AdaptationModel | null {
  const candidates = [target, query].filter((s): s is string => Boolean(s && s.trim()));
  for (const raw of candidates) {
    const needle = raw.trim().toLowerCase();
    const bySku = models.find((m) => m.sku.toLowerCase() === needle || needle.includes(m.sku.toLowerCase()));
    if (bySku) return bySku;

    const byFullName = models.find(
      (m) => m.name.toLowerCase().includes(needle) || needle.includes(m.name.toLowerCase())
    );
    if (byFullName) return byFullName;

    // Token match on words >= 4 chars to avoid spurious short-word collisions
    const tokens = needle.split(/[^a-z0-9]+/).filter((t) => t.length >= 4);
    let bestModel: AdaptationModel | null = null;
    let bestHits = 0;
    for (const m of models) {
      const mText = m.name.toLowerCase();
      const hits = tokens.filter((t) => mText.includes(t)).length;
      if (hits > bestHits) {
        bestHits = hits;
        bestModel = m;
      }
    }
    if (bestModel) return bestModel;
  }
  return null;
}

async function enrichWithAIBriefing(model: AdaptationModel, rec: Recommendation): Promise<RestockConclusion | null> {
  if (rec.recommendedOrder.units <= 0 || rec.rankedSuppliers.length === 0) return null;
  return adaptionClient.generateOwnerBriefing({
    sku: model.sku,
    name: model.name,
    currentStockUnits: model.currentStockUnits,
    daysUntilDepletion: model.daysUntilDepletion,
    regime: model.currentRegime,
    recommendedUnits: rec.recommendedOrder.units,
    weights: rec.weightsUsed,
    rankedSuppliers: rec.rankedSuppliers.map((s) => ({
      supplierId: s.supplierId,
      name: s.name,
      unitCostINR: s.unitCostINR,
      leadTimeDays: s.leadTimeDays,
      reliabilityRating: s.reliabilityRating,
      score: s.score,
    })),
  });
}

function applyUrgencyWeights(stored: DecisionWeights, override: "NONE" | "SPEED_FIRST" | "COST_FIRST"): DecisionWeights {
  if (override === "SPEED_FIRST") return { costWeight: 0.15, speedWeight: 0.65, reliabilityWeight: 0.2 };
  if (override === "COST_FIRST") return { costWeight: 0.65, speedWeight: 0.15, reliabilityWeight: 0.2 };
  return stored;
}

export function registerBrainRoutes(app: AppLike, deps: BrainRoutesDeps): void {
  initHabitsTable(deps.db);

  app.get("/api/brain/habits", (_req, res) => {
    res.json({ habits: listHabits(deps.db) });
  });

  app.post("/api/brain/ask", async (req, res) => {
    const parsedReq = BrainAskRequestSchema.safeParse(req.body ?? {});
    if (!parsedReq.success) {
      return res.status(400).json({ error: "Body must include non-empty { query: string }" });
    }

    if (!adaptionClient.isConfigured()) {
      return res.status(503).json({
        error: "ADAPTION_API_KEY is missing. Accuracy-first mode does not allow offline keyword fallbacks.",
      });
    }

    const { query, ownerHabits } = parsedReq.data;
    const { snapshot, models, alerts, weights } = buildStoreSnapshot(deps);

    const aiParsed = await adaptionClient.answerOwnerQuery(query, snapshot, ownerHabits);
    if (!aiParsed || !aiParsed.answer) {
      return res.status(502).json({
        error: "Adaption AI did not return a verified answer. Please retry (no silent fallback used).",
      });
    }

    if (aiParsed.rememberedHabitNote) {
      saveHabit(deps.db, aiParsed.rememberedHabitNote);
    }

    const targetModel = findMatchingModel(models, aiParsed.targetSkuOrName, query);
    let data: unknown = { storeSummary: snapshot.storeSummary };

    if (aiParsed.intent === "PREFERENCE_UPDATE") {
      data = { habits: listHabits(deps.db) };
    } else if (aiParsed.intent === "RESTOCK_RECOMMENDATION") {
      const m =
        targetModel ??
        (alerts.urgentSkus[0] ? models.find((x) => x.sku === alerts.urgentSkus[0]!.sku) : models[0]) ??
        null;
      if (m) {
        const appliedWeights = applyUrgencyWeights(weights, aiParsed.urgencyOverride);
        const baseCost = deps.getItemCostINR(m.sku) ?? 100;
        const rec = buildRecommendation(m, buildDefaultIndianQuotes(baseCost, m.leadTimeDays), appliedWeights);
        data = { recommendation: rec, storeSummary: snapshot.storeSummary };
      }
    } else if (aiParsed.intent === "STOCKOUT_CHECK") {
      const allActive = [...alerts.urgentSkus, ...alerts.healthySkus]
        .filter((u) => u.daysUntilDepletion !== null && u.daysUntilDepletion <= aiParsed.horizonDays)
        .sort((a, b) => (a.daysUntilDepletion ?? Infinity) - (b.daysUntilDepletion ?? Infinity));
      data = { urgentSkus: allActive.length > 0 ? allActive : alerts.urgentSkus, storeSummary: snapshot.storeSummary };
    } else if (targetModel) {
      data = { targetModel, storeSummary: snapshot.storeSummary };
    }

    res.json({
      intent: aiParsed.intent,
      targetSkuOrName: aiParsed.targetSkuOrName,
      horizonDays: aiParsed.horizonDays,
      urgencyOverride: aiParsed.urgencyOverride,
      rememberedHabitNote: aiParsed.rememberedHabitNote,
      usedAI: true,
      answer: aiParsed.answer,
      data,
    });
  });

  app.post("/api/restock/explain", async (req, res) => {
    const { sku, quotes } = req.body ?? {};
    if (typeof sku !== "string" || !sku.trim()) {
      return res.status(400).json({ error: "sku is required" });
    }
    const model = deps.getModels().find((m) => m.sku === sku.trim());
    if (!model) return res.status(404).json({ error: `Unknown sku ${sku}` });

    const baseCost = deps.getItemCostINR(model.sku) ?? 100;
    const candidateQuotes =
      Array.isArray(quotes) && quotes.length > 0
        ? (quotes as SupplierQuote[])
        : buildDefaultIndianQuotes(baseCost, model.leadTimeDays);

    const rec = buildRecommendation(model, candidateQuotes, getStoredWeights(deps.db));
    const aiBrief = await enrichWithAIBriefing(model, rec);

    res.json({
      ...rec,
      usedAI: aiBrief !== null,
      summary: aiBrief?.ownerBriefing ?? rec.summary,
      confidenceReason: aiBrief?.confidenceReason ?? null,
    });
  });
}
