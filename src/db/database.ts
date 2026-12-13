import { mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import {
  adaptDataset,
  type AdaptationModel,
  type Regime,
  type SkuInput,
} from "../engines/adaptationengine.js";
import { initWeightsTable, type SqlDb } from "./weights-repo.js";
import { initRlTables } from "./rl-repo.js";

export const DEFAULT_DB_PATH = process.env.DB_PATH?.trim()
  ? resolve(process.cwd(), process.env.DB_PATH.trim())
  : resolve(process.cwd(), "data", "agenticpay.db");

export interface InventoryItemRecord {
  sku: string;
  name: string;
  currentStockUnits: number;
  unitCostINR: number;
  sellingPriceINR: number;
  leadTimeDays: number;
  safetyBufferDays: number;
  supplierId: string;
  initialEma: number;
  updatedAt: string;
}

export interface SalesHistoryRecord {
  sku: string;
  saleDate: string;
  unitsSold: number;
}

export interface DatasetImportRecord {
  id: number;
  businessName: string;
  sourceFormat: string;
  currency: string;
  rowCount: number;
  skuCount: number;
  usedAI: boolean;
  warnings: string[];
  importedAt: string;
}

export interface ImportDatasetInput {
  businessName: string;
  sourceFormat: "csv" | "json";
  items: Omit<InventoryItemRecord, "updatedAt">[];
  salesRows: SalesHistoryRecord[];
  warnings: string[];
  usedAI: boolean;
  totalRawRows: number;
  replaceExisting: boolean;
}

export interface RecordedSaleResult {
  updatedItem: InventoryItemRecord;
  saleDate: string;
  totalDayUnitsSold: number;
}

export class AppDatabase {
  private readonly db: DatabaseSync;

  constructor(dbPath: string = DEFAULT_DB_PATH) {
    if (dbPath !== ":memory:") {
      mkdirSync(dirname(dbPath), { recursive: true });
    }
    this.db = new DatabaseSync(dbPath);
    this.initSchema();
  }

  /** Expose the underlying synchronous SQLite handle for Person 3's weights repository. */
  get raw(): SqlDb {
    return this.db as unknown as SqlDb;
  }

  private initSchema(): void {
    this.db.exec(`
      PRAGMA journal_mode = WAL;
      PRAGMA foreign_keys = ON;

      CREATE TABLE IF NOT EXISTS inventory_items (
        sku TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        current_stock_units REAL NOT NULL,
        unit_cost_inr REAL NOT NULL,
        selling_price_inr REAL NOT NULL,
        lead_time_days INTEGER NOT NULL,
        safety_buffer_days INTEGER NOT NULL,
        supplier_id TEXT NOT NULL,
        initial_ema REAL NOT NULL DEFAULT 0,
        updated_at TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS sales_history (
        sku TEXT NOT NULL,
        sale_date TEXT NOT NULL,
        units_sold REAL NOT NULL,
        PRIMARY KEY (sku, sale_date),
        FOREIGN KEY (sku) REFERENCES inventory_items(sku) ON DELETE CASCADE
      );

      CREATE INDEX IF NOT EXISTS idx_sales_history_sku_date
        ON sales_history (sku, sale_date);

      CREATE TABLE IF NOT EXISTS dataset_imports (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        business_name TEXT NOT NULL,
        source_format TEXT NOT NULL,
        currency TEXT NOT NULL DEFAULT 'INR',
        row_count INTEGER NOT NULL,
        sku_count INTEGER NOT NULL,
        used_ai INTEGER NOT NULL DEFAULT 0,
        warnings_json TEXT NOT NULL,
        imported_at TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS sku_adaptation_models (
        sku TEXT PRIMARY KEY,
        as_of_date TEXT NOT NULL,
        current_regime TEXT NOT NULL,
        previous_regime TEXT,
        transition_detected INTEGER NOT NULL,
        days_until_depletion REAL,
        recommended_order_units INTEGER NOT NULL,
        model_json TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (sku) REFERENCES inventory_items(sku) ON DELETE CASCADE
      );

      CREATE TABLE IF NOT EXISTS store_meta (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        business_name TEXT NOT NULL,
        updated_at TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS owner_habits (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        note TEXT NOT NULL,
        created_at TEXT NOT NULL
      );
    `);

    initWeightsTable(this.raw);
    initRlTables(this.raw);
  }

  private runInTransaction<T>(fn: () => T): T {
    this.db.exec("BEGIN IMMEDIATE");
    try {
      const result = fn();
      this.db.exec("COMMIT");
      return result;
    } catch (error) {
      try {
        this.db.exec("ROLLBACK");
      } catch {
        // Ignore rollback failure when already aborted.
      }
      throw error;
    }
  }

  upsertInventoryItem(
    item: Omit<InventoryItemRecord, "updatedAt">,
    updatedAt: string = new Date().toISOString()
  ): void {
    this.db
      .prepare(
        `INSERT INTO inventory_items (
          sku, name, current_stock_units, unit_cost_inr, selling_price_inr,
          lead_time_days, safety_buffer_days, supplier_id, initial_ema, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(sku) DO UPDATE SET
          name = excluded.name,
          current_stock_units = excluded.current_stock_units,
          unit_cost_inr = excluded.unit_cost_inr,
          selling_price_inr = excluded.selling_price_inr,
          lead_time_days = excluded.lead_time_days,
          safety_buffer_days = excluded.safety_buffer_days,
          supplier_id = excluded.supplier_id,
          initial_ema = excluded.initial_ema,
          updated_at = excluded.updated_at`
      )
      .run(
        item.sku,
        item.name,
        item.currentStockUnits,
        item.unitCostINR,
        item.sellingPriceINR,
        item.leadTimeDays,
        item.safetyBufferDays,
        item.supplierId,
        item.initialEma,
        updatedAt
      );
  }

  upsertSalesRows(rows: SalesHistoryRecord[], mode: "set" | "accumulate"): void {
    if (rows.length === 0) return;

    const sql =
      mode === "accumulate"
        ? `INSERT INTO sales_history (sku, sale_date, units_sold)
           VALUES (?, ?, ?)
           ON CONFLICT(sku, sale_date) DO UPDATE SET
             units_sold = sales_history.units_sold + excluded.units_sold`
        : `INSERT INTO sales_history (sku, sale_date, units_sold)
           VALUES (?, ?, ?)
           ON CONFLICT(sku, sale_date) DO UPDATE SET
             units_sold = excluded.units_sold`;

    const stmt = this.db.prepare(sql);
    for (const row of rows) {
      stmt.run(row.sku, row.saleDate, row.unitsSold);
    }
  }

  importDataset(input: ImportDatasetInput): { importId: number; importedAt: string } {
    const now = new Date().toISOString();

    return this.runInTransaction(() => {
      const prevBusiness = input.replaceExisting ? this.getBusinessName() : null;

      if (input.replaceExisting) {
        this.db.exec(`
          DELETE FROM sku_adaptation_models;
          DELETE FROM sales_history;
          DELETE FROM inventory_items;
          DELETE FROM rl_bandit_arms;
          DELETE FROM rl_feedback_events;
          DELETE FROM rl_training_runs;
        `);
        if (prevBusiness && prevBusiness !== input.businessName) {
          this.db.exec("DELETE FROM owner_habits;");
        }
      }

      const incomingLatestBySku = new Map<string, string>();
      if (!input.replaceExisting) {
        for (const s of input.salesRows) {
          const prev = incomingLatestBySku.get(s.sku);
          if (!prev || s.saleDate > prev) incomingLatestBySku.set(s.sku, s.saleDate);
        }
      }

      for (const item of input.items) {
        if (!input.replaceExisting) {
          const existing = this.getInventoryItem(item.sku);
          if (existing) {
            const latestRow = this.db
              .prepare("SELECT MAX(sale_date) AS latest_date FROM sales_history WHERE sku = ?")
              .get(item.sku) as { latest_date: string | null } | undefined;
            const existingLatest = latestRow?.latest_date ?? null;
            const incomingLatest = incomingLatestBySku.get(item.sku) ?? null;
            const isOlderSnapshot = Boolean(existingLatest && incomingLatest && incomingLatest < existingLatest);

            this.upsertInventoryItem(
              {
                sku: item.sku,
                name: item.name,
                currentStockUnits: isOlderSnapshot ? existing.currentStockUnits : item.currentStockUnits,
                unitCostINR: item.unitCostINR > 0 ? item.unitCostINR : existing.unitCostINR,
                sellingPriceINR: item.sellingPriceINR > 0 ? item.sellingPriceINR : existing.sellingPriceINR,
                leadTimeDays: item.leadTimeDays,
                safetyBufferDays: item.safetyBufferDays,
                supplierId:
                  item.supplierId !== "DEFAULT-SUPPLIER" ? item.supplierId : existing.supplierId,
                initialEma: item.initialEma,
              },
              now
            );
            continue;
          }
        }
        this.upsertInventoryItem(item, now);
      }

      // Uploaded sheets already aggregate per-(sku, saleDate); idempotent "set" avoids double-counting re-imports.
      this.upsertSalesRows(input.salesRows, "set");

      this.db
        .prepare(
          `INSERT INTO store_meta (id, business_name, updated_at)
           VALUES (1, ?, ?)
           ON CONFLICT(id) DO UPDATE SET
             business_name = excluded.business_name,
             updated_at = excluded.updated_at`
        )
        .run(input.businessName, now);

      const result = this.db
        .prepare(
          `INSERT INTO dataset_imports (
            business_name, source_format, currency, row_count, sku_count,
            used_ai, warnings_json, imported_at
          ) VALUES (?, ?, 'INR', ?, ?, ?, ?, ?)`
        )
        .run(
          input.businessName,
          input.sourceFormat,
          input.totalRawRows,
          input.items.length,
          input.usedAI ? 1 : 0,
          JSON.stringify(input.warnings),
          now
        );

      return {
        importId: Number(result.lastInsertRowid),
        importedAt: now,
      };
    });
  }

  saveAdaptationModels(models: AdaptationModel[]): void {
    const now = new Date().toISOString();
    const stmt = this.db.prepare(
      `INSERT INTO sku_adaptation_models (
        sku, as_of_date, current_regime, previous_regime, transition_detected,
        days_until_depletion, recommended_order_units, model_json, updated_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(sku) DO UPDATE SET
        as_of_date = excluded.as_of_date,
        current_regime = excluded.current_regime,
        previous_regime = excluded.previous_regime,
        transition_detected = excluded.transition_detected,
        days_until_depletion = excluded.days_until_depletion,
        recommended_order_units = excluded.recommended_order_units,
        model_json = excluded.model_json,
        updated_at = excluded.updated_at`
    );

    this.runInTransaction(() => {
      if (models.length === 0) {
        this.db.exec("DELETE FROM sku_adaptation_models");
        return;
      }

      const activeSkus = new Set(models.map((m) => m.sku));
      const existingRows = this.db
        .prepare("SELECT sku FROM sku_adaptation_models")
        .all() as Array<{ sku: string }>;
      const delStmt = this.db.prepare("DELETE FROM sku_adaptation_models WHERE sku = ?");
      for (const row of existingRows) {
        if (!activeSkus.has(row.sku)) {
          delStmt.run(row.sku);
        }
      }

      for (const model of models) {
        stmt.run(
          model.sku,
          model.asOfDate,
          model.currentRegime,
          model.previousRegime,
          model.transitionDetected ? 1 : 0,
          model.daysUntilDepletion,
          model.recommendedOrderUnits,
          JSON.stringify(model),
          now
        );
      }
    });
  }

  getPreviousRegimes(): Record<string, Regime> {
    const rows = this.db
      .prepare("SELECT sku, current_regime FROM sku_adaptation_models")
      .all() as Array<{ sku: string; current_regime: Regime }>;

    const result: Record<string, Regime> = {};
    for (const row of rows) {
      result[row.sku] = row.current_regime;
    }
    return result;
  }

  getAdaptationModels(): AdaptationModel[] {
    const rows = this.db
      .prepare("SELECT model_json FROM sku_adaptation_models ORDER BY sku ASC")
      .all() as Array<{ model_json: string }>;

    if (rows.length > 0) {
      return rows.map((row) => JSON.parse(row.model_json) as AdaptationModel);
    }

    const inputs = this.loadSkuInputs();
    if (inputs.length === 0) return [];
    const computed = adaptDataset(inputs);
    this.saveAdaptationModels(computed);
    return computed;
  }

  loadSkuInputs(): SkuInput[] {
    const items = this.listInventoryItems();
    if (items.length === 0) return [];

    const salesRows = this.db
      .prepare("SELECT sku, sale_date, units_sold FROM sales_history ORDER BY sku ASC, sale_date ASC")
      .all() as Array<{ sku: string; sale_date: string; units_sold: number }>;

    const salesBySku = new Map<string, Array<{ saleDate: string; unitsSold: number }>>();
    for (const row of salesRows) {
      let list = salesBySku.get(row.sku);
      if (!list) {
        list = [];
        salesBySku.set(row.sku, list);
      }
      list.push({ saleDate: row.sale_date, unitsSold: Number(row.units_sold) });
    }

    return items.map((item) => ({
      sku: item.sku,
      name: item.name,
      supplierId: item.supplierId,
      currentStockUnits: item.currentStockUnits,
      leadTimeDays: item.leadTimeDays,
      safetyBufferDays: item.safetyBufferDays,
      sales: salesBySku.get(item.sku) ?? [],
    }));
  }

  getInventoryItem(sku: string): InventoryItemRecord | null {
    const row = this.db
      .prepare("SELECT * FROM inventory_items WHERE sku = ?")
      .get(sku) as Record<string, unknown> | undefined;

    return row ? mapInventoryRow(row) : null;
  }

  listInventoryItems(): InventoryItemRecord[] {
    const rows = this.db
      .prepare("SELECT * FROM inventory_items ORDER BY sku ASC")
      .all() as Array<Record<string, unknown>>;

    return rows.map(mapInventoryRow);
  }

  getSalesHistory(sku?: string): SalesHistoryRecord[] {
    const rows = sku
      ? (this.db
          .prepare("SELECT sku, sale_date, units_sold FROM sales_history WHERE sku = ? ORDER BY sale_date ASC")
          .all(sku) as Array<{ sku: string; sale_date: string; units_sold: number }>)
      : (this.db
          .prepare("SELECT sku, sale_date, units_sold FROM sales_history ORDER BY sku ASC, sale_date ASC")
          .all() as Array<{ sku: string; sale_date: string; units_sold: number }>);

    return rows.map((row) => ({
      sku: row.sku,
      saleDate: row.sale_date,
      unitsSold: Number(row.units_sold),
    }));
  }

  getImportHistory(limit = 50): DatasetImportRecord[] {
    const rows = this.db
      .prepare("SELECT * FROM dataset_imports ORDER BY id DESC LIMIT ?")
      .all(limit) as Array<Record<string, unknown>>;

    return rows.map((row) => ({
      id: Number(row.id),
      businessName: String(row.business_name),
      sourceFormat: String(row.source_format),
      currency: String(row.currency),
      rowCount: Number(row.row_count),
      skuCount: Number(row.sku_count),
      usedAI: Number(row.used_ai) === 1,
      warnings: JSON.parse(String(row.warnings_json)) as string[],
      importedAt: String(row.imported_at),
    }));
  }

  getBusinessName(): string | null {
    const row = this.db
      .prepare("SELECT business_name FROM store_meta WHERE id = 1")
      .get() as { business_name: string } | undefined;

    return row ? row.business_name : null;
  }

  recordSale(sku: string, unitsSold: number, saleDate?: string): RecordedSaleResult {
    const now = new Date().toISOString();

    return this.runInTransaction(() => {
      const existing = this.getInventoryItem(sku);
      if (!existing) {
        throw new Error(`Unknown sku ${sku}`);
      }

      let effectiveDate = saleDate;
      if (!effectiveDate) {
        const latestRow = this.db
          .prepare("SELECT MAX(sale_date) AS latest_date FROM sales_history")
          .get() as { latest_date: string | null } | undefined;
        effectiveDate = latestRow?.latest_date ?? now.slice(0, 10);
      }

      this.db
        .prepare(
          `UPDATE inventory_items
           SET current_stock_units = MAX(0, current_stock_units - ?),
               updated_at = ?
           WHERE sku = ?`
        )
        .run(unitsSold, now, sku);

      this.upsertSalesRows([{ sku, saleDate: effectiveDate, unitsSold }], "accumulate");

      const updatedItem = this.getInventoryItem(sku)!;
      const dayRow = this.db
        .prepare("SELECT units_sold FROM sales_history WHERE sku = ? AND sale_date = ?")
        .get(sku, effectiveDate) as { units_sold: number } | undefined;

      return {
        updatedItem,
        saleDate: effectiveDate,
        totalDayUnitsSold: Number(dayRow?.units_sold ?? unitsSold),
      };
    });
  }

  resetInventory(): void {
    this.runInTransaction(() => {
      this.db.exec(`
        DELETE FROM sku_adaptation_models;
        DELETE FROM sales_history;
        DELETE FROM inventory_items;
        DELETE FROM dataset_imports;
        DELETE FROM store_meta;
        DELETE FROM owner_habits;
        DELETE FROM rl_bandit_arms;
        DELETE FROM rl_feedback_events;
        DELETE FROM rl_training_runs;
      `);
    });
  }

  close(): void {
    this.db.close();
  }
}

function mapInventoryRow(row: Record<string, unknown>): InventoryItemRecord {
  return {
    sku: String(row.sku),
    name: String(row.name),
    currentStockUnits: Number(row.current_stock_units),
    unitCostINR: Number(row.unit_cost_inr),
    sellingPriceINR: Number(row.selling_price_inr),
    leadTimeDays: Number(row.lead_time_days),
    safetyBufferDays: Number(row.safety_buffer_days),
    supplierId: String(row.supplier_id),
    initialEma: Number(row.initial_ema ?? 0),
    updatedAt: String(row.updated_at),
  };
}
