import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import express, { type Express, type NextFunction, type Request, type Response } from "express";
import { AppDatabase, DEFAULT_DB_PATH } from "../db/database.js";
import { adaptDataset, type AdaptationModel } from "../engines/adaptationengine.js";
import { adaptionClient } from "../engines/adaption-client.js";
import {
  DatasetIngestorEngine,
  IngestorError,
  isValidUtcDate,
  type AiColumnMapper,
} from "../engines/dataset-ingestor.js";
import { registerPerson3Routes } from "./weights-routes.js";
import { registerBrainRoutes } from "./brain-routes.js";
import { registerOptimizerRoutes } from "./optimizer-routes.js";
import type { RankedSupplier } from "../engines/decisionweights.js";
import type { CanonicalField } from "../types/canonical.js";

export interface CreateAppOptions {
  dbPath?: string;
  aiMapper?: AiColumnMapper;
}

export interface AppInstance {
  app: Express;
  db: AppDatabase;
  ingestor: DatasetIngestorEngine;
}

function toForecastSummary(m: AdaptationModel) {
  return {
    sku: m.sku,
    name: m.name,
    asOfDate: m.asOfDate,
    avgDailyDemand: m.avgDailyDemand,
    forecastHorizonUnits: m.forecastHorizonUnits,
    dailyForecast: m.dailyForecast,
    safetyStock: m.safetyStock,
    daysUntilDepletion: m.daysUntilDepletion,
    recommendedOrderUnits: m.recommendedOrderUnits,
  };
}

function sendError(res: Response, err: unknown): void {
  if (err instanceof IngestorError) {
    res.status(err.statusCode).json({ error: err.message });
    return;
  }
  const message = err instanceof Error ? err.message : String(err);
  if (message.startsWith("Unknown sku ")) {
    res.status(404).json({ error: message });
    return;
  }
  res.status(500).json({ error: message });
}

export function createApp(options: CreateAppOptions = {}): AppInstance {
  const app = express();
  const db = new AppDatabase(options.dbPath ?? DEFAULT_DB_PATH);
  const ingestor = new DatasetIngestorEngine();

  app.use(express.json({ limit: "10mb" }));

  // Return clean JSON on malformed JSON request bodies
  app.use((err: unknown, _req: Request, res: Response, next: NextFunction) => {
    if (err instanceof SyntaxError && "body" in err) {
      res.status(400).json({ error: "Invalid JSON request body." });
      return;
    }
    next(err);
  });

  app.get("/", (_req, res) => {
    const moduleDir = dirname(fileURLToPath(import.meta.url));
    const candidates = [
      resolve(process.cwd(), "src/server/ui.html"),
      resolve(moduleDir, "ui.html"),
    ];
    const uiPath = candidates.find((p) => existsSync(p));
    if (!uiPath) {
      res.status(404).send("ui.html not found");
      return;
    }
    res.type("html").send(readFileSync(uiPath, "utf8"));
  });

  app.get("/api/samples/:name", (req, res) => {
    const sampleMap: Record<string, { file: string; label: string; businessName: string }> = {
      a: {
        file: "samples/dataset_a_cafe_retail_45d.csv",
        label: "Dataset A — 45d Cafe & Retail",
        businessName: "Malabar Roast & Chai",
      },
      b: {
        file: "samples/dataset_b_messy_hinglish.csv",
        label: "Dataset B — Messy Hinglish Export",
        businessName: "Sharma Kirana & Traders",
      },
      c: {
        file: "samples/dataset_c_sparse_missing_cols.csv",
        label: "Dataset C — Sparse 4-Column Sheet",
        businessName: "Express Corner Cafe",
      },
    };
    const key = String(req.params.name ?? "").toLowerCase();
    const spec = sampleMap[key];
    if (!spec) {
      res.status(404).json({ error: "Unknown sample name. Use a, b, or c." });
      return;
    }
    const fullPath = resolve(process.cwd(), spec.file);
    if (!existsSync(fullPath)) {
      res.status(404).json({ error: `Sample file missing: ${spec.file}` });
      return;
    }
    res.json({
      name: key,
      label: spec.label,
      businessName: spec.businessName,
      csvText: readFileSync(fullPath, "utf8"),
    });
  });

  app.get("/api/health", (_req, res) => {
    const aiStatus = adaptionClient.getStatus();
    res.json({
      status: "ok",
      currency: "INR",
      businessName: db.getBusinessName(),
      skuCount: db.listInventoryItems().length,
      aiConfigured: aiStatus.aiConfigured,
      stackConfigured: aiStatus.stackConfigured,
      adaptionModel: aiStatus.adaptionModel,
      timestamp: new Date().toISOString(),
    });
  });

  app.post("/api/dataset/preview", async (req, res) => {
    try {
      const body = (req.body ?? {}) as {
        csvText?: string;
        data?: unknown;
        currency?: string;
        columnOverrides?: Partial<Record<CanonicalField, string | null>>;
        defaultDate?: string;
      };

      const result = await ingestor.preview({
        csvText: body.csvText,
        data: body.data,
        currency: body.currency,
        columnOverrides: body.columnOverrides,
        aiMapper: options.aiMapper,
        defaultDate: body.defaultDate,
      });

      res.json(result);
    } catch (err) {
      sendError(res, err);
    }
  });

  app.post("/api/dataset/import", async (req, res) => {
    try {
      const body = (req.body ?? {}) as {
        csvText?: string;
        data?: unknown;
        businessName?: string;
        currency?: string;
        replaceExisting?: boolean;
        columnOverrides?: Partial<Record<CanonicalField, string | null>>;
        defaultDate?: string;
      };

      const replaceExisting = body.replaceExisting !== false;

      const businessName =
        typeof body.businessName === "string" && body.businessName.trim() !== ""
          ? body.businessName.trim()
          : !replaceExisting
            ? (db.getBusinessName() ?? "Default Store")
            : "Default Store";

      const ingested = await ingestor.ingest({
        csvText: body.csvText,
        data: body.data,
        currency: body.currency,
        columnOverrides: body.columnOverrides,
        aiMapper: options.aiMapper,
        defaultDate: body.defaultDate,
      });

      const previousRegimes = replaceExisting ? {} : db.getPreviousRegimes();

      const { importId, importedAt } = db.importDataset({
        businessName,
        sourceFormat: ingested.sourceFormat,
        items: ingested.items,
        salesRows: ingested.salesRows,
        warnings: ingested.warnings,
        usedAI: ingested.usedAI,
        totalRawRows: ingested.totalRawRows,
        replaceExisting,
      });

      const adaptationModels = adaptDataset(db.loadSkuInputs(), previousRegimes);
      db.saveAdaptationModels(adaptationModels);

      res.json({
        importId,
        importedAt,
        businessName,
        replaceExisting,
        currency: "INR",
        itemsImported: ingested.items.length,
        salesRowsImported: ingested.salesRows.length,
        usedAI: ingested.usedAI,
        warnings: ingested.warnings,
        initialEmas: ingested.initialEmas,
        adaptationModels,
      });
    } catch (err) {
      sendError(res, err);
    }
  });

  app.get("/api/dataset/imports", (_req, res) => {
    try {
      res.json({ imports: db.getImportHistory() });
    } catch (err) {
      sendError(res, err);
    }
  });

  app.get("/api/dataset/sales", (req, res) => {
    try {
      const skuParam =
        typeof req.query.sku === "string" && req.query.sku.trim() !== ""
          ? req.query.sku.trim()
          : undefined;

      if (skuParam && !db.getInventoryItem(skuParam)) {
        res.status(404).json({ error: `Unknown sku ${skuParam}` });
        return;
      }

      res.json({
        sku: skuParam ?? null,
        sales: db.getSalesHistory(skuParam),
      });
    } catch (err) {
      sendError(res, err);
    }
  });

  app.get("/api/inventory/items", (_req, res) => {
    try {
      res.json({
        businessName: db.getBusinessName(),
        items: db.listInventoryItems(),
      });
    } catch (err) {
      sendError(res, err);
    }
  });

  app.get("/api/adaptation/models", (_req, res) => {
    try {
      const models = db.getAdaptationModels();
      const forecasts = models.map(toForecastSummary);
      res.json({ models, forecasts });
    } catch (err) {
      sendError(res, err);
    }
  });

  app.post("/api/inventory/sale", (req, res) => {
    try {
      const body = (req.body ?? {}) as {
        sku?: unknown;
        unitsSold?: unknown;
        saleDate?: unknown;
      };

      if (typeof body.sku !== "string" || body.sku.trim() === "") {
        res.status(400).json({ error: "sku must be a non-empty string." });
        return;
      }
      if (
        typeof body.unitsSold !== "number" ||
        !Number.isFinite(body.unitsSold) ||
        body.unitsSold <= 0
      ) {
        res.status(400).json({ error: "unitsSold must be a positive number." });
        return;
      }

      let saleDate: string | undefined;
      if (body.saleDate !== undefined) {
        if (typeof body.saleDate !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(body.saleDate)) {
          res.status(400).json({ error: "saleDate must be formatted as YYYY-MM-DD." });
          return;
        }
        const [y, m, d] = body.saleDate.split("-").map(Number);
        if (!isValidUtcDate(y!, m!, d!)) {
          res.status(400).json({ error: `Invalid calendar date "${body.saleDate}".` });
          return;
        }
        saleDate = body.saleDate;
      }

      const previousRegimes = db.getPreviousRegimes();
      const { updatedItem } = db.recordSale(body.sku.trim(), body.unitsSold, saleDate);

      const models = adaptDataset(db.loadSkuInputs(), previousRegimes);
      db.saveAdaptationModels(models);

      const adaptedModel = models.find((m) => m.sku === updatedItem.sku) ?? null;
      const adaptedForecast = adaptedModel ? toForecastSummary(adaptedModel) : null;

      res.json({ updatedItem, adaptedModel, adaptedForecast });
    } catch (err) {
      sendError(res, err);
    }
  });

  app.post("/api/inventory/reset", (_req, res) => {
    try {
      db.resetInventory();
      res.json({ reset: true });
    } catch (err) {
      sendError(res, err);
    }
  });

  const rankingCache = new Map<string, RankedSupplier[]>();

  registerPerson3Routes(app, {
    db: db.raw,
    getModels: () => db.getAdaptationModels(),
    rankingCache,
  });

  registerBrainRoutes(app, {
    db: db.raw,
    getModels: () => db.getAdaptationModels(),
    getItemCostINR: (sku) => db.getInventoryItem(sku)?.unitCostINR ?? null,
    getItems: () => db.listInventoryItems(),
    getSalesHistory: (sku) => db.getSalesHistory(sku),
    getBusinessName: () => db.getBusinessName(),
    rankingCache,
  });

  registerOptimizerRoutes(app, {
    db: db.raw,
    getModels: () => db.getAdaptationModels(),
    getItems: () => db.listInventoryItems(),
    getSalesHistory: (sku) => db.getSalesHistory(sku),
    getBusinessName: () => db.getBusinessName(),
  });

  return { app, db, ingestor };
}
