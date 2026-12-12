/**
 * Person 2 verification harness:
 * Covers P2.1 (SQLite schema, pragmas, upserts, transactions, reset),
 * P2.2 (DatasetIngestorEngine across Datasets A/B/C, JSON wrappers, INR-only,
 * overrides, AI hook, dates, AUTO-* hashes, non-destructive EMA),
 * P2.3 (Express HTTP endpoints + error handling + Person 3 integration),
 * real HTTP server restarts across Datasets A/B/C + live sales, and real index.ts boot.
 *
 * Run: npm run test:person2
 */
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { createServer, type AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { AppDatabase } from "../src/db/database.js";
import { getStoredWeights, saveWeights } from "../src/db/weights-repo.js";
import { adaptDataset } from "../src/engines/adaptationengine.js";
import { DatasetIngestorEngine, IngestorError } from "../src/engines/dataset-ingestor.js";
import { createApp } from "../src/server/app.js";

const datasetA = readFileSync(resolve(process.cwd(), "samples/dataset_a_cafe_retail_45d.csv"), "utf8");
const datasetB = readFileSync(resolve(process.cwd(), "samples/dataset_b_messy_hinglish.csv"), "utf8");
const datasetC = readFileSync(resolve(process.cwd(), "samples/dataset_c_sparse_missing_cols.csv"), "utf8");

async function httpJson(url: string, init?: RequestInit): Promise<{ status: number; json: any }> {
  const resp = await fetch(url, init);
  return { status: resp.status, json: (await resp.json()) as any };
}

async function withServer<T>(
  dbPath: string,
  fn: (baseUrl: string) => Promise<T>,
  aiMapper?: NonNullable<Parameters<typeof createApp>[0]>["aiMapper"]
): Promise<T> {
  const { app, db } = createApp({ dbPath, aiMapper });
  const server = await new Promise<ReturnType<typeof app.listen>>((resolveListen) => {
    const s = app.listen(0, () => resolveListen(s));
  });
  try {
    const port = (server.address() as AddressInfo).port;
    return await fn(`http://127.0.0.1:${port}`);
  } finally {
    await new Promise<void>((resolveClose) => server.close(() => resolveClose()));
    db.close();
  }
}

async function main(): Promise<void> {
  const ingestor = new DatasetIngestorEngine();

  // ---------------- P2.2: DatasetIngestorEngine ----------------
  // 1. Dataset A: 45-day POS CSV, same-day CHAI-001 summation, closing stock snapshot intact
  const resA = await ingestor.ingest({ csvText: datasetA });
  assert.equal(resA.items.length, 5);
  const chaiItem = resA.items.find((i) => i.sku === "CHAI-001")!;
  assert.equal(chaiItem.currentStockUnits, 22, "CHAI-001 closing stock must remain 22");
  assert.ok(chaiItem.initialEma > 0, "CHAI-001 non-destructive initialEma should be > 0");

  const chaiSales = resA.salesRows.filter((s) => s.sku === "CHAI-001");
  assert.equal(chaiSales.length, 45, "CHAI-001 split morning+evening rows must collapse to 45 daily records");
  assert.equal(chaiSales[0]!.unitsSold, 14, "Day 0 CHAI-001 morning+evening bills (5 + 9) must sum to 14");

  // Exact initial EMA math check (alpha = 0.3): [10, 20] -> 0.3 * 20 + 0.7 * 10 = 13
  const emaCheck = await ingestor.ingest({
    data: [
      { sku: "EMA-1", name: "EMA Test", saleDate: "2026-12-01", unitsSold: 10, currentStockUnits: 50 },
      { sku: "EMA-1", name: "EMA Test", saleDate: "2026-12-02", unitsSold: 20, currentStockUnits: 40 },
    ],
  });
  assert.equal(emaCheck.items[0]!.initialEma, 13);
  assert.equal(emaCheck.items[0]!.currentStockUnits, 40, "Closing stock must stay untouched by EMA calculation");

  // 2. Dataset B: Hinglish headers stay unmapped by local dictionary offline
  const previewBUnmapped = await ingestor.preview({ csvText: datasetB });
  assert.equal(previewBUnmapped.usedAI, false);
  assert.equal(previewBUnmapped.unmappedHeaders.length, 10, "All 10 Hinglish headers must remain unmapped offline");

  const hinglishOverrides = {
    sku: "Item_Code",
    name: "Maal_Ka_Naam",
    saleDate: "Bill_Tarikh",
    unitsSold: "Bikri_Qty",
    currentStockUnits: "Godaam_Bacha_Stock",
    unitCostINR: "Khareed_Bhav",
    sellingPriceINR: "Bechne_Ka_MRP",
    leadTimeDays: "Aane_Me_Din",
    safetyBufferDays: "Suraksha_Din",
    supplierId: "Vyapari_ID",
  } as const;

  const resB = await ingestor.ingest({ csvText: datasetB, columnOverrides: hinglishOverrides });
  assert.equal(resB.items.length, 5);
  const kir101 = resB.items.find((i) => i.sku === "KIR-101")!;
  assert.equal(kir101.name, 'Assam Gold Chai, "Kadak" Blend (1kg)');
  assert.equal(kir101.currentStockUnits, 18, "KIR-101 closing stock must remain 18");
  assert.equal(kir101.unitCostINR, 320);
  assert.equal(kir101.sellingPriceINR, 480);

  const kir101Sales = resB.salesRows.filter((s) => s.sku === "KIR-101");
  assert.equal(kir101Sales.length, 1);
  assert.equal(kir101Sales[0]!.saleDate, "2026-12-01");
  assert.equal(kir101Sales[0]!.unitsSold, 20, "Same-day KIR-101 rows (14 + 6) must sum to 20");

  const elc301 = resB.items.find((i) => i.sku === "ELC-301")!;
  assert.equal(elc301.unitCostINR, 1250);
  assert.equal(elc301.sellingPriceINR, 1799);

  // Override precedence over automatic dictionary mapping
  const overridePrev = await ingestor.preview({
    data: [{ sku: "S1", name: "Short Name", Product_Title: "Preferred Title", unitsSold: 3, currentStockUnits: 9 }],
    columnOverrides: { name: "Product_Title" },
  });
  assert.equal(overridePrev.mapping.name, "Product_Title");
  assert.equal(overridePrev.sampleMappedRows[0]!.name, "Preferred Title");

  // AI mapper hook + anti-hallucination validation
  const resBAI = await ingestor.ingest({
    csvText: datasetB,
    aiMapper: async () => ({
      mapping: {
        ...hinglishOverrides,
        supplierId: "FAKE_HALLUCINATED_COL",
      },
      detectedDateFormat: "DD/MM/YYYY",
      confidence: 0.96,
    }),
  });
  assert.equal(resBAI.usedAI, true);
  assert.ok(resBAI.warnings.some((w) => w.includes("hallucinated AI header")));

  // 3. INR-only enforcement + invalid date + malformed CSV checks
  await assert.rejects(
    () => ingestor.preview({ csvText: datasetA, currency: "USD" }),
    (err: unknown) => err instanceof IngestorError && err.statusCode === 400
  );
  await assert.rejects(
    () =>
      ingestor.ingest({
        data: [{ sku: "X1", name: "Coffee", saleDate: "2026-12-01", unitsSold: 2, currentStockUnits: 10, unitCostINR: "$5", sellingPriceINR: "$10" }],
      }),
    (err: unknown) => err instanceof IngestorError && err.statusCode === 400
  );
  await assert.rejects(
    () =>
      ingestor.preview({
        data: [
          { sku: "D1", name: "1", saleDate: "2026-12-01", unitsSold: 1, currentStockUnits: 1 },
          { sku: "D2", name: "2", saleDate: "2026-12-01", unitsSold: 1, currentStockUnits: 1 },
          { sku: "D3", name: "3", saleDate: "2026-12-01", unitsSold: 1, currentStockUnits: 1 },
          { sku: "D4", name: "4", saleDate: "2026-12-01", unitsSold: 1, currentStockUnits: 1 },
          { sku: "D5", name: "5", saleDate: "2026-12-01", unitsSold: 1, currentStockUnits: 1 },
          { sku: "D6", name: "6", saleDate: "31/02/2026", unitsSold: 1, currentStockUnits: 1 },
        ],
      }),
    (err: unknown) => err instanceof IngestorError && err.message.includes("Invalid DD/MM/YYYY")
  );
  await assert.rejects(
    () => ingestor.preview({ csvText: 'sku,name\n"unterminated,oops' }),
    (err: unknown) => err instanceof IngestorError && err.statusCode === 400
  );

  // YYYY/MM/DD support
  const ymdSlash = await ingestor.ingest({
    data: [{ sku: "DT-1", name: "Date Test", saleDate: "2026/12/05", unitsSold: 2, currentStockUnits: 8 }],
  });
  assert.equal(ymdSlash.salesRows[0]!.saleDate, "2026-12-05");

  // 4. Dataset C: Sparse sheet defaults + blank row skipping + warnings + AUTO-* uniqueness/determinism
  const resC = await ingestor.ingest({ csvText: datasetC, defaultDate: "2026-12-10" });
  assert.equal(resC.items.length, 4, "Blank row in Dataset C must be skipped");
  assert.ok(resC.warnings.some((w) => w.includes("Skipped 1 blank row")));
  assert.ok(resC.warnings.some((w) => w.includes("0.65 * sellingPriceINR")));
  const coldBrew = resC.items.find((i) => i.name === "Cold Brew Bottle 250ml")!;
  assert.equal(coldBrew.unitCostINR, 91, "0.65 * 140 MRP = 91 INR");
  assert.equal(coldBrew.leadTimeDays, 5);
  assert.equal(coldBrew.safetyBufferDays, 2);
  assert.equal(coldBrew.supplierId, "DEFAULT-SUPPLIER");

  // AUTO-* uniqueness & determinism for long shared prefixes & non-ASCII names
  const autoRes1 = await ingestor.ingest({
    data: [
      { Product_Title: "Organic Single Origin Arabica 250g", Sold_Today: 2, Stock_Left: 10, MRP: 400 },
      { Product_Title: "Organic Single Origin Arabica 500g", Sold_Today: 1, Stock_Left: 5, MRP: 750 },
      { Product_Title: "चाय मसाला", Sold_Today: 4, Stock_Left: 20, MRP: 100 },
    ],
  });
  const autoRes2 = await ingestor.ingest({
    data: [
      { Product_Title: "चाय मसाला", Sold_Today: 4, Stock_Left: 20, MRP: 100 },
      { Product_Title: "Organic Single Origin Arabica 500g", Sold_Today: 1, Stock_Left: 5, MRP: 750 },
      { Product_Title: "Organic Single Origin Arabica 250g", Sold_Today: 2, Stock_Left: 10, MRP: 400 },
    ],
  });
  assert.equal(autoRes1.items.length, 3, "Long prefix products must not collide");
  assert.deepEqual(
    autoRes1.items.map((i) => i.sku).sort(),
    autoRes2.items.map((i) => i.sku).sort(),
    "AUTO-* SKUs must be deterministic regardless of row order"
  );

  // Blank cell in a mapped supplierId column must warn
  const blankSupplier = await ingestor.ingest({
    data: [{ sku: "SUP-1", name: "Item", saleDate: "2026-12-01", unitsSold: 1, currentStockUnits: 5, supplierId: "" }],
  });
  assert.ok(blankSupplier.warnings.some((w) => w.includes("DEFAULT-SUPPLIER")));

  // 5. JSON wrappers: array, { rows }, { data }, { items }
  for (const wrapper of [
    [{ sku: "J1", name: "A", saleDate: "05/12/2026", unitsSold: 1, currentStockUnits: 5, unitCostINR: "₹120.50", sellingPriceINR: "Rs. 210" }],
    { rows: [{ sku: "J1", name: "A", saleDate: "05/12/2026", unitsSold: 1, currentStockUnits: 5, unitCostINR: "₹120.50", sellingPriceINR: "Rs. 210" }] },
    { data: [{ sku: "J1", name: "A", saleDate: "05/12/2026", unitsSold: 1, currentStockUnits: 5, unitCostINR: "₹120.50", sellingPriceINR: "Rs. 210" }] },
    { items: [{ sku: "J1", name: "A", saleDate: "05/12/2026", unitsSold: 1, currentStockUnits: 5, unitCostINR: "₹120.50", sellingPriceINR: "Rs. 210" }] },
  ]) {
    const r = await ingestor.ingest({ data: wrapper });
    assert.equal(r.sourceFormat, "json");
    assert.equal(r.items[0]!.unitCostINR, 120.5);
    assert.equal(r.items[0]!.sellingPriceINR, 210);
  }

  // ---------------- P2.1: SQLite Pragmas, Upserts, Rollback, Reset ----------------
  const tempDir = mkdtempSync(join(tmpdir(), "smart-inv-p2-"));
  const dbPath = join(tempDir, "agenticpay.db");

  try {
    {
      const db = new AppDatabase(dbPath);
      const jm = db.raw.prepare("PRAGMA journal_mode").get() as { journal_mode: string };
      assert.equal(jm.journal_mode.toLowerCase(), "wal", "WAL mode must be enabled");
      const fk = db.raw.prepare("PRAGMA foreign_keys").get() as { foreign_keys: number };
      assert.equal(fk.foreign_keys, 1, "Foreign keys must be enabled");
      assert.throws(
        () => db.raw.prepare("INSERT INTO sales_history (sku, sale_date, units_sold) VALUES ('NOPE', '2026-12-01', 1)").run(),
        /FOREIGN KEY constraint failed/
      );

      db.importDataset({
        businessName: "Test Store",
        sourceFormat: "csv",
        items: resA.items,
        salesRows: resA.salesRows,
        warnings: resA.warnings,
        usedAI: false,
        totalRawRows: resA.totalRawRows,
        replaceExisting: true,
      });

      // Upserting existing SKU updates attributes in place without creating duplicates
      db.upsertInventoryItem({ ...chaiItem, name: "Masala Chai Updated", currentStockUnits: 99 });
      assert.equal(db.listInventoryItems().length, 5);
      assert.equal(db.getInventoryItem("CHAI-001")!.name, "Masala Chai Updated");
      assert.equal(db.getInventoryItem("CHAI-001")!.currentStockUnits, 99);

      // Failed replaceExisting import must roll back completely (not leave empty tables)
      assert.throws(() =>
        db.importDataset({
          businessName: "Broken Import",
          sourceFormat: "csv",
          items: [],
          salesRows: [{ sku: "MISSING-FK-SKU", saleDate: "2026-12-01", unitsSold: 1 }],
          warnings: [],
          usedAI: false,
          totalRawRows: 1,
          replaceExisting: true,
        })
      );
      assert.equal(db.listInventoryItems().length, 5, "Failed replaceExisting import must roll back");
      assert.equal(db.getBusinessName(), "Test Store");

      // resetInventory must preserve supplier_decision_weights
      saveWeights(db.raw, { costWeight: 0.2, speedWeight: 0.6, reliabilityWeight: 0.2 }, true);
      db.resetInventory();
      assert.equal(db.listInventoryItems().length, 0);
      assert.equal(db.getSalesHistory().length, 0);
      const preservedWeights = getStoredWeights(db.raw);
      assert.equal(preservedWeights.speedWeight, 0.6);
      assert.equal(preservedWeights.feedbackCount, 1);
      db.close();
    }

    // ---------------- P2.3 + Restart Persistence (Datasets A/B/C + live sale + re-import) ----------------
    const httpDbPath = join(tempDir, "http-restart.db");

    // Boot 1: preview (no DB mutation), import Dataset C, then replaceExisting: true with Dataset A, feedback on weights
    await withServer(httpDbPath, async (base) => {
      const prevA = await httpJson(`${base}/api/dataset/preview`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ csvText: datasetA }),
      });
      assert.equal(prevA.status, 200);
      assert.equal((await httpJson(`${base}/api/inventory/items`)).json.items.length, 0, "Preview must not write to DB");

      // Load Dataset C first as starter data
      const impC = await httpJson(`${base}/api/dataset/import`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ csvText: datasetC, businessName: "Starter C", replaceExisting: true, defaultDate: "2026-12-10" }),
      });
      assert.equal(impC.status, 200);
      assert.equal(impC.json.itemsImported, 4);

      // Replace starter data with Dataset A
      const impA = await httpJson(`${base}/api/dataset/import`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ csvText: datasetA, businessName: "Cafe Malabar", replaceExisting: true }),
      });
      assert.equal(impA.status, 200);
      assert.equal(impA.json.itemsImported, 5);
      assert.equal((await httpJson(`${base}/api/inventory/items`)).json.items.length, 5, "Starter Dataset C SKUs must be replaced");

      // Shift supplier weights via Person 3 feedback endpoint
      await httpJson(`${base}/api/restock/recommend`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sku: "CHAI-001",
          quotes: [
            { supplierId: "CHEAP", name: "Slow Co", unitCostINR: 130, leadTimeDays: 10, reliabilityRating: 0.9 },
            { supplierId: "FAST", name: "Express Co", unitCostINR: 155, leadTimeDays: 2, reliabilityRating: 0.95 },
          ],
        }),
      });
      const fb = await httpJson(`${base}/api/restock/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sku: "CHAI-001", action: "REJECT", chosenSupplierId: "CHEAP", preferredTrait: "SPEED" }),
      });
      assert.ok(fb.json.updatedWeights.speedWeight > 0.33);

      // Error handling checks (400 / 404, no uncaught exceptions)
      const unknownSales = await httpJson(`${base}/api/dataset/sales?sku=NO_SUCH_SKU`);
      assert.equal(unknownSales.status, 404);

      const badCalendarDate = await httpJson(`${base}/api/inventory/sale`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sku: "CHAI-001", unitsSold: 2, saleDate: "2026-02-31" }),
      });
      assert.equal(badCalendarDate.status, 400);

      const malformedJson = await fetch(`${base}/api/dataset/preview`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{bad json",
      });
      assert.equal(malformedJson.status, 400);

      const badCsv = await httpJson(`${base}/api/dataset/import`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ csvText: 'sku,name\n"broken' }),
      });
      assert.equal(badCsv.status, 400);
    });

    // Boot 2: Verify Dataset A inventory, sales, models, weights survived restart; record live sale WITHOUT saleDate
    await withServer(httpDbPath, async (base) => {
      const itemsRes = await httpJson(`${base}/api/inventory/items`);
      assert.equal(itemsRes.json.businessName, "Cafe Malabar");
      assert.equal(itemsRes.json.items.length, 5);
      assert.equal((await httpJson(`${base}/api/dataset/sales?sku=CHAI-001`)).json.sales.length, 45);
      assert.equal((await httpJson(`${base}/api/adaptation/models`)).json.models.length, 5);
      assert.ok((await httpJson(`${base}/api/weights`)).json.speedWeight > 0.33);

      // Live sale WITHOUT saleDate must keep other SKUs non-dormant
      const saleRes = await httpJson(`${base}/api/inventory/sale`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sku: "CHAI-001", unitsSold: 5 }),
      });
      assert.equal(saleRes.status, 200);
      assert.equal(saleRes.json.updatedItem.currentStockUnits, 17);

      const modelsAfterSale = (await httpJson(`${base}/api/adaptation/models`)).json.models as Array<{ sku: string; currentRegime: string }>;
      assert.equal(modelsAfterSale.find((m) => m.sku === "BISC-003")!.currentRegime, "STABLE");
    });

    // Boot 3: Verify live sale stock persisted across restart; re-import Dataset A (no duplicates); test replaceExisting: false
    await withServer(httpDbPath, async (base) => {
      const itemsAfterRestart = (await httpJson(`${base}/api/inventory/items`)).json.items as Array<{ sku: string; currentStockUnits: number }>;
      assert.equal(itemsAfterRestart.find((i) => i.sku === "CHAI-001")!.currentStockUnits, 17);

      await httpJson(`${base}/api/dataset/import`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ csvText: datasetA, businessName: "Cafe Malabar", replaceExisting: true }),
      });
      assert.equal((await httpJson(`${base}/api/dataset/sales?sku=CHAI-001`)).json.sales.length, 45, "Re-import after restart must not duplicate sales rows");

      // Incremental HTTP import preserves existing 5 SKUs
      const incRes = await httpJson(`${base}/api/dataset/import`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          data: [{ sku: "NEW-INC-1", name: "Incremental Tea", saleDate: "2026-12-08", unitsSold: 4, currentStockUnits: 12 }],
          replaceExisting: false,
        }),
      });
      assert.equal(incRes.status, 200);
      assert.equal((await httpJson(`${base}/api/inventory/items`)).json.items.length, 6);
    });

    // Boot 4 & 5: Dataset B restart survival (using AI mapper in preview & overrides on import)
    await withServer(
      httpDbPath,
      async (base) => {
        const prevB = await httpJson(`${base}/api/dataset/preview`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ csvText: datasetB }),
        });
        assert.equal(prevB.json.usedAI, true);

        const impB = await httpJson(`${base}/api/dataset/import`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ csvText: datasetB, businessName: "Hinglish Kirana", replaceExisting: true }),
        });
        assert.equal(impB.status, 200);
      },
      async () => ({ mapping: hinglishOverrides, detectedDateFormat: "DD/MM/YYYY", confidence: 0.99 })
    );

    await withServer(httpDbPath, async (base) => {
      const kirSales = (await httpJson(`${base}/api/dataset/sales?sku=KIR-101`)).json.sales;
      assert.equal(kirSales.length, 1);
      assert.equal(kirSales[0].unitsSold, 20);
      const kirItem = (await httpJson(`${base}/api/inventory/items`)).json.items.find((i: any) => i.sku === "KIR-101");
      assert.equal(kirItem.currentStockUnits, 18);
    });

    // Boot 6 & 7: Dataset C restart survival
    await withServer(httpDbPath, async (base) => {
      await httpJson(`${base}/api/dataset/import`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ csvText: datasetC, businessName: "Sparse Cafe", replaceExisting: true, defaultDate: "2026-12-10" }),
      });
    });

    await withServer(httpDbPath, async (base) => {
      const items = (await httpJson(`${base}/api/inventory/items`)).json.items as Array<any>;
      assert.equal(items.length, 4);
      const cb = items.find((i) => i.name === "Cold Brew Bottle 250ml");
      assert.equal(cb.unitCostINR, 91);
      assert.equal(cb.leadTimeDays, 5);
    });

    // Verify getPreviousRegimes() detects regime transitions across sequential saves
    {
      const transDb = new AppDatabase(":memory:");
      const baseSales = Array.from({ length: 21 }, (_, idx) => ({
        saleDate: new Date(Date.UTC(2026, 10, 1 + idx)).toISOString().slice(0, 10),
        unitsSold: 5,
      }));
      transDb.importDataset({
        businessName: "Transition Test",
        sourceFormat: "json",
        items: [{ sku: "TR-1", name: "Chai", currentStockUnits: 10, unitCostINR: 10, sellingPriceINR: 20, leadTimeDays: 3, safetyBufferDays: 1, supplierId: "S1", initialEma: 5 }],
        salesRows: baseSales.map((s) => ({ sku: "TR-1", ...s })),
        warnings: [],
        usedAI: false,
        totalRawRows: baseSales.length,
        replaceExisting: true,
      });
      const m1 = adaptDataset(transDb.loadSkuInputs(), transDb.getPreviousRegimes());
      transDb.saveAdaptationModels(m1);
      assert.equal(m1[0]!.currentRegime, "STABLE");

      // Append 7 surge days -> getPreviousRegimes() supplies "STABLE", transitionDetected becomes true
      const surgeSales = Array.from({ length: 7 }, (_, idx) => ({
        sku: "TR-1",
        saleDate: new Date(Date.UTC(2026, 10, 22 + idx)).toISOString().slice(0, 10),
        unitsSold: 30,
      }));
      transDb.upsertSalesRows(surgeSales, "accumulate");
      const m2 = adaptDataset(transDb.loadSkuInputs(), transDb.getPreviousRegimes());
      assert.equal(m2[0]!.previousRegime, "STABLE");
      assert.equal(m2[0]!.currentRegime, "SURGING");
      assert.equal(m2[0]!.transitionDetected, true);
      transDb.close();
    }

    // Real server entrypoint boot check (dist/server/index.js when built, else tsx src/server/index.ts)
    const distEntry = resolve(process.cwd(), "dist/server/index.js");
    const spawnArgs = existsSync(distEntry)
      ? [distEntry]
      : ["--import", import.meta.resolve("tsx"), resolve(process.cwd(), "src/server/index.ts")];
    const bootPort = await new Promise<number>((resolvePort, rejectPort) => {
      const probe = createServer();
      probe.once("error", rejectPort);
      probe.listen(0, "127.0.0.1", () => {
        const addr = probe.address() as AddressInfo;
        const port = addr.port;
        probe.close(() => resolvePort(port));
      });
    });
    const child = spawn(process.execPath, spawnArgs, {
      cwd: tempDir,
      env: { ...process.env, PORT: String(bootPort) },
      stdio: ["ignore", "pipe", "pipe"],
    });

    try {
      let ready = false;
      for (let attempt = 0; attempt < 30; attempt++) {
        if (child.exitCode !== null) break;
        try {
          const resp = await fetch(`http://127.0.0.1:${bootPort}/api/health`);
          if (resp.ok) {
            const payload = (await resp.json()) as { status: string; currency: string };
            assert.equal(payload.status, "ok");
            assert.equal(payload.currency, "INR");
            ready = true;
            break;
          }
        } catch {
          await new Promise((r) => setTimeout(r, 150));
        }
      }
      assert.ok(ready, `Standalone server entrypoint failed to respond on /api/health (exitCode=${child.exitCode})`);
    } finally {
      if (child.exitCode === null && child.signalCode === null) {
        child.kill();
        await new Promise((r) => child.once("exit", () => r(undefined)));
      }
    }
  } finally {
    rmSync(tempDir, { recursive: true, force: true });
  }

  console.log("All Person 2 checks passed.");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
