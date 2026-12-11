/**
 * P3.1 validation: run Dataset A (canonical CSV) through adaptDataset + buildAlerts.
 * Run: npx tsx scripts/run-datasets.ts [samples/dataset_a_cafe_retail_45d.csv]
 *
 * Only handles clean canonical CSVs (no quoted commas). Datasets B/C need Person 2's
 * DatasetIngestorEngine first; feed its output (SkuInput[]) into adaptDataset the same way.
 */
import { readFileSync } from "node:fs";
import { adaptDataset, buildAlerts, type SkuInput } from "../src/engines/adaptationengine.js";

const file = process.argv[2] ?? "samples/dataset_a_cafe_retail_45d.csv";
const lines = readFileSync(file, "utf8").replace(/^\uFEFF/, "").trim().split(/\r?\n/);
const header = lines[0]!.split(",");
const col = (name: string) => header.indexOf(name);

const bySku = new Map<string, SkuInput>();
const lastDate = new Map<string, string>();
for (const line of lines.slice(1)) {
  const c = line.split(",");
  const sku = c[col("sku")]!;
  const date = c[col("saleDate")]!;
  let item = bySku.get(sku);
  if (!item) {
    item = {
      sku,
      name: c[col("name")]!,
      supplierId: c[col("supplierId")]!,
      currentStockUnits: 0,
      leadTimeDays: Number(c[col("leadTimeDays")]),
      safetyBufferDays: Number(c[col("safetyBufferDays")]),
      sales: [],
    };
    bySku.set(sku, item);
  }
  item.sales.push({ saleDate: date, unitsSold: Number(c[col("unitsSold")]) });
  // stock is a snapshot repeated on every row: take it from the latest date, never sum it
  if (!lastDate.has(sku) || date >= lastDate.get(sku)!) {
    lastDate.set(sku, date);
    item.currentStockUnits = Number(c[col("currentStockUnits")]);
  }
}

const models = adaptDataset([...bySku.values()]);
console.table(
  models.map((m) => ({
    sku: m.sku,
    asOf: m.asOfDate,
    days: m.historyDays,
    regime: m.currentRegime,
    prev: m.previousRegime,
    transition: m.transitionDetected,
    z: m.zScore,
    alpha: m.learnedAlpha,
    bias: m.biasCorrection,
    acc: m.accuracyPercent,
    safety: m.safetyStock,
    avgDemand: m.avgDailyDemand,
    stock: m.currentStockUnits,
    depletion: m.daysUntilDepletion,
    order: m.recommendedOrderUnits,
  }))
);

for (const m of models) {
  const mean = m.seasonality.reduce((s, v) => s + v, 0) / 7;
  console.log(`${m.sku} seasonality [Sun..Sat]`, m.seasonality.join(" "), `mean=${mean.toFixed(3)} active=${m.seasonalityActive}`);
}

const alerts = buildAlerts(models);
console.log("\nURGENT :", alerts.urgentSkus.map((a) => `${a.sku} (slack ${a.slackDays})`).join(", ") || "none");
console.log("HEALTHY:", alerts.healthySkus.map((a) => a.sku).join(", ") || "none");
console.log("DORMANT:", alerts.dormantSkus.map((a) => a.sku).join(", ") || "none");

// Expectations from the generator's comments
const get = (s: string) => models.find((m) => m.sku === s);
const check = (label: string, ok: boolean | undefined) => console.log(`${ok ? "PASS" : "FAIL"}  ${label}`);
if (file.includes("dataset_a")) {
  check("CHAI-001 is SURGING", get("CHAI-001")?.currentRegime === "SURGING");
  check("CHAI-001 is in urgent queue", alerts.urgentSkus.some((a) => a.sku === "CHAI-001"));
  check("SYRP-005 is DORMANT", get("SYRP-005")?.currentRegime === "DORMANT");
  check("BISC-003 weekend factors > weekday (Sat & Sun)", (() => {
    const s = get("BISC-003")!.seasonality;
    return s[0]! > 1.2 && s[6]! > 1.2 && s[2]! < 1;
  })());
  check("All seasonality means = 1.000", models.every((m) => Math.abs(m.seasonality.reduce((a, b) => a + b, 0) / 7 - 1) < 0.001));
  check("COFF-002 85-unit spike did not wreck forecast (avg demand < 25)", (get("COFF-002")?.avgDailyDemand ?? 99) < 25);
}