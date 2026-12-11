import { getStoredWeights, type SqlDb } from "../db/weights-repo.js";
import { buildAlerts, type AdaptationModel } from "../engines/adaptationengine.js";
import { adaptionClient, type RestockConclusion } from "../engines/adaption-client.js";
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

function offlineFallbackParse(query: string) {
  const q = query.toLowerCase();
  const urgencyOverride = /fast|urgent|jaldi|speed|rush|today|sunday|kal/i.test(q)
    ? ("SPEED_FIRST" as const)
    : /cheap|low cost|sasta|kam/i.test(q)
      ? ("COST_FIRST" as const)
      : ("NONE" as const);
  const intent = /remember|prefer|always|habit/i.test(q)
    ? ("PREFERENCE_UPDATE" as const)
    : /why|explain|kyun|surge|decay|pattern|trend/i.test(q)
      ? ("DEMAND_EXPLANATION" as const)
      : /order|restock|supplier|buy|khareed/i.test(q)
        ? ("RESTOCK_RECOMMENDATION" as const)
        : ("STOCKOUT_CHECK" as const);
  return {
    intent,
    targetSkuOrName: null,
    horizonDays: 7,
    urgencyOverride,
    rememberedHabitNote: intent === "PREFERENCE_UPDATE" ? query.trim() : null,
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

    const { query, ownerHabits } = parsedReq.data;
    const savedHabits = listHabits(deps.db, 5);
    const habitContext = [ownerHabits, ...savedHabits].filter(Boolean).join("; ") || undefined;

    const aiParsed = await adaptionClient.parseOwnerQuery(query, habitContext);
    const usedAI = aiParsed !== null;
    const parsed = aiParsed ?? offlineFallbackParse(query);

    if (parsed.rememberedHabitNote) {
      saveHabit(deps.db, parsed.rememberedHabitNote);
    }

    const models = deps.getModels();
    const alerts = buildAlerts(models);
    const targetModel = findMatchingModel(models, parsed.targetSkuOrName, query);

    let answer = "";
    let data: unknown = null;

    if (parsed.intent === "PREFERENCE_UPDATE") {
      const savedNote = parsed.rememberedHabitNote ?? query.trim();
      answer = `Saved to your business memory: "${savedNote}".`;
      data = { habits: listHabits(deps.db) };
    } else if (parsed.intent === "DEMAND_EXPLANATION") {
      const m = targetModel ?? models.find((x) => x.currentRegime === "SURGING") ?? models[0] ?? null;
      if (!m) {
        answer = "No inventory data loaded yet. Upload a CSV or JSON file first.";
      } else {
        const acc =
          m.accuracyPercent !== null ? `${m.accuracyPercent}% walk-forward accuracy` : "short history (<14d)";
        const zPart = m.zScore !== null ? ` (Z-score ${m.zScore})` : "";
        const depletePart =
          m.daysUntilDepletion !== null ? ` Stock lasts ~${m.daysUntilDepletion} days.` : "";
        answer = `${m.name} (${m.sku}) is ${m.currentRegime}${zPart} with avg demand ${m.avgDailyDemand}/day (${acc}). Current stock: ${m.currentStockUnits} units.${depletePart}`;
        data = m;
      }
    } else if (parsed.intent === "RESTOCK_RECOMMENDATION") {
      const m =
        targetModel ??
        (alerts.urgentSkus[0] ? models.find((x) => x.sku === alerts.urgentSkus[0]!.sku) : models[0]) ??
        null;
      if (!m) {
        answer = "No inventory items found to recommend a restock.";
      } else {
        const weights = applyUrgencyWeights(getStoredWeights(deps.db), parsed.urgencyOverride);
        const baseCost = deps.getItemCostINR(m.sku) ?? 100;
        const rec = buildRecommendation(m, buildDefaultIndianQuotes(baseCost, m.leadTimeDays), weights);
        const aiBrief = await enrichWithAIBriefing(m, rec);
        answer = aiBrief?.ownerBriefing ?? rec.summary;
        data = { recommendation: rec, aiBriefing: aiBrief };
      }
    } else {
      // STOCKOUT_CHECK across both urgent and healthy SKUs within horizonDays
      const allActive = [...alerts.urgentSkus, ...alerts.healthySkus]
        .filter((u) => u.daysUntilDepletion !== null && u.daysUntilDepletion <= parsed.horizonDays)
        .sort((a, b) => (a.daysUntilDepletion ?? Infinity) - (b.daysUntilDepletion ?? Infinity));
      const list = allActive.length > 0 ? allActive : alerts.urgentSkus;
      answer =
        list.length === 0
          ? `All items look healthy over the next ${parsed.horizonDays} days.`
          : `${list.length} item(s) need attention within ${parsed.horizonDays} days: ` +
            list.map((u) => `${u.name} (${u.daysUntilDepletion}d left, order ${u.recommendedOrderUnits} units)`).join("; ");
      data = { urgentSkus: list };
    }

    res.json({
      ...parsed,
      usedAI,
      answer,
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
