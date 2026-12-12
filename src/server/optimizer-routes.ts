import type { Express, Request, Response } from "express";
import type { AdaptationModel } from "../engines/adaptationengine.js";
import type { InventoryItemRecord, SalesHistoryRecord } from "../db/database.js";
import type { SqlDb } from "../db/weights-repo.js";
import { solveBudgetDp } from "../engines/dp-allocator.js";
import {
  createFreshArmStates,
  evaluateGate,
  extractLearnedThetas,
  FEATURE_NAMES,
  recommendWithLinUcb,
  RL_ACTIONS,
  trainLinUcbOnHistory,
  updateArmState,
  type RlAction,
  type RlTrainingReport,
} from "../engines/linucb-rl.js";
import {
  appendRlFeedbackEvent,
  listRlFeedbackEvents,
  loadRlArmStates,
  loadRlTrainingRun,
  resetRlStore,
  saveRlArmStates,
  saveRlTrainingRun,
} from "../db/rl-repo.js";

export interface OptimizerRouteDeps {
  db: SqlDb;
  getModels: () => AdaptationModel[];
  getItems: () => InventoryItemRecord[];
  getSalesHistory: (sku: string) => SalesHistoryRecord[];
  getBusinessName: () => string | null;
}

function getTotalSalesRowCount(db: SqlDb): number {
  const row = db.prepare(`SELECT COUNT(*) AS cnt FROM sales_history`).get() as { cnt: number };
  return Number(row?.cnt ?? 0);
}

function buildRlContext(deps: OptimizerRouteDeps) {
  const models = deps.getModels();
  const items = deps.getItems();
  const businessName = deps.getBusinessName() || "__default__";
  const totalSalesRows = getTotalSalesRowCount(deps.db);

  // Keep RL state clean when inventory has been cleared
  if (totalSalesRows === 0 || items.length === 0) {
    resetRlStore(deps.db, businessName);
  }

  const salesBySku = new Map<string, SalesHistoryRecord[]>();
  for (const item of items) {
    salesBySku.set(item.sku, deps.getSalesHistory(item.sku));
  }

  const gate = evaluateGate(models, totalSalesRows);
  const arms = loadRlArmStates(deps.db, businessName);
  const feedbackEvents = listRlFeedbackEvents(deps.db, businessName);
  const lastTrain = loadRlTrainingRun<RlTrainingReport>(deps.db, businessName);
  const recommendations = recommendWithLinUcb(arms, models, items, salesBySku, gate);

  const armPullCounts = {} as Record<RlAction, number>;
  const armAvgReward = {} as Record<RlAction, number>;
  for (const arm of RL_ACTIONS) {
    armPullCounts[arm] = arms[arm].pulls;
    armAvgReward[arm] =
      arms[arm].pulls > 0
        ? Math.round((arms[arm].rewardSum / arms[arm].pulls) * 10000) / 10000
        : 0;
  }

  return {
    models,
    items,
    businessName,
    salesBySku,
    gate,
    arms,
    payload: {
      businessName: deps.getBusinessName(),
      gate,
      featureNames: FEATURE_NAMES,
      actions: RL_ACTIONS,
      armPullCounts,
      armAvgReward,
      learnedThetas: extractLearnedThetas(arms),
      onlineFeedbackCount: feedbackEvents.length,
      lastTrainingReport: lastTrain,
      recommendations,
    },
  };
}

export function registerOptimizerRoutes(app: Express, deps: OptimizerRouteDeps): void {
  // Stage 05: 2D Multi-Choice Knapsack DP Budget Allocator
  app.post("/api/optimizer/dp", (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as { budgetINR?: unknown };
      const models = deps.getModels();
      const items = deps.getItems();

      let budgetINR: number;
      if (body.budgetINR === undefined || body.budgetINR === null || body.budgetINR === "") {
        const probe = solveBudgetDp(models, items, 0);
        budgetINR = Math.round(probe.uncappedTotalCostINR * 0.5 * 100) / 100;
      } else {
        if (
          typeof body.budgetINR !== "number" ||
          !Number.isFinite(body.budgetINR) ||
          body.budgetINR < 0
        ) {
          res.status(400).json({ error: "budgetINR must be a non-negative finite number." });
          return;
        }
        budgetINR = body.budgetINR;
      }

      const result = solveBudgetDp(models, items, budgetINR);
      res.json(result);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  // Stage 06: Gated LinUCB Contextual Bandit (RL)
  app.get("/api/optimizer/rl/status", (_req: Request, res: Response) => {
    try {
      const ctx = buildRlContext(deps);
      res.json(ctx.payload);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.post("/api/optimizer/rl/train", (_req: Request, res: Response) => {
    try {
      const ctx = buildRlContext(deps);
      if (!ctx.gate.unlocked) {
        res.status(409).json({ error: ctx.gate.reason, gate: ctx.gate });
        return;
      }

      // Fresh matrix rebuild + replay stored online owner feedback for idempotency
      const fresh = createFreshArmStates();
      const storeLastDate = ctx.models[0]?.asOfDate;
      const report = trainLinUcbOnHistory(fresh, ctx.items, ctx.salesBySku, storeLastDate);

      if (report.episodesRun === 0) {
        res.status(409).json({
          error:
            "No SKUs met both positive margin (sellingPriceINR > unitCostINR) and >=30d dense calendar history for RL training.",
        });
        return;
      }

      const onlineEvents = listRlFeedbackEvents(deps.db, ctx.businessName);
      for (const ev of onlineEvents) {
        updateArmState(fresh, ev.arm, ev.contextVector, ev.reward);
      }

      report.learnedThetas = extractLearnedThetas(fresh);
      for (const arm of RL_ACTIONS) report.armPullCounts[arm] = fresh[arm].pulls;

      saveRlArmStates(deps.db, ctx.businessName, fresh);
      saveRlTrainingRun(deps.db, ctx.businessName, report);

      const updated = buildRlContext(deps);
      res.json({ report, status: updated.payload });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.post("/api/optimizer/rl/feedback", (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as { sku?: unknown; arm?: unknown; reward?: unknown };
      if (typeof body.sku !== "string" || !body.sku.trim()) {
        res.status(400).json({ error: "sku is required." });
        return;
      }
      if (typeof body.arm !== "string" || !RL_ACTIONS.includes(body.arm as RlAction)) {
        res.status(400).json({ error: `arm must be one of: ${RL_ACTIONS.join(", ")}` });
        return;
      }
      if (
        typeof body.reward !== "number" ||
        !Number.isFinite(body.reward) ||
        body.reward < -1 ||
        body.reward > 1
      ) {
        res.status(400).json({ error: "reward must be a number in [-1, 1]." });
        return;
      }

      const ctx = buildRlContext(deps);
      if (!ctx.gate.unlocked) {
        res.status(409).json({ error: ctx.gate.reason, gate: ctx.gate });
        return;
      }

      const reqSku = body.sku.trim();
      const skuRec = ctx.payload.recommendations.find((r) => r.sku === reqSku);
      if (!skuRec) {
        res.status(404).json({ error: `Unknown sku "${body.sku}".` });
        return;
      }
      if (!skuRec.pricedForRl) {
        res.status(400).json({ error: `SKU "${skuRec.sku}" lacks positive unitCostINR/sellingPriceINR margin.` });
        return;
      }

      const arm = body.arm as RlAction;
      updateArmState(ctx.arms, arm, skuRec.contextVector, body.reward);
      appendRlFeedbackEvent(deps.db, ctx.businessName, {
        sku: skuRec.sku,
        arm,
        contextVector: skuRec.contextVector,
        reward: body.reward,
        createdAt: new Date().toISOString(),
      });
      saveRlArmStates(deps.db, ctx.businessName, ctx.arms);

      const updated = buildRlContext(deps);
      res.json({ updated: true, status: updated.payload });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.post("/api/optimizer/rl/reset", (_req: Request, res: Response) => {
    try {
      const businessName = deps.getBusinessName() || "__default__";
      resetRlStore(deps.db, businessName);
      const updated = buildRlContext(deps);
      res.json({ reset: true, status: updated.payload });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });
}
