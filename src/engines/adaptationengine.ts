/**
 * AdaptationEngine (Person 3)
 *
 * Pure functions only: no database, no network, no npm packages.
 * Input is per-SKU sales rows; output is one AdaptationModel per SKU.
 *
 * Mechanism A: Z-score regime (last 7 days vs the 7-14 days before them)
 * Mechanism B: UTC weekday seasonality (>=14 days, shrinkage k=4, 2-pass clamp, mean 1.000)
 * Mechanism C: walk-forward learnedAlpha / biasCorrection / MAPE, safety stock
 *
 * Rules baked in (from Dataset A/B/C):
 *  - Missing dates are zero sales: every SKU is zero-filled up to the dataset's LAST date,
 *    never the wall-clock date.
 *  - Same-day rows for one SKU are summed.
 *  - currentStockUnits is a snapshot (taken as given), never rebuilt from sales.
 *  - Under 14 days of history: flat seasonality, no walk-forward, confidence "LOW".
 *  - daysUntilDepletion is null (not Infinity) when demand is 0, so JSON stays valid.
 *
 * Note: seasonality is fitted on the full history, while alpha/bias/MAPE are walk-forward.
 */

export type Regime = "DORMANT" | "DECAYING" | "STABLE" | "SURGING" | "VOLATILE";

export interface SalesRow {
  saleDate: string; // YYYY-MM-DD
  unitsSold: number;
}

export interface SkuInput {
  sku: string;
  name: string;
  supplierId: string;
  currentStockUnits: number;
  leadTimeDays: number;
  safetyBufferDays: number;
  sales: SalesRow[];
}

export interface AdaptationModel {
  sku: string;
  name: string;
  supplierId: string;
  asOfDate: string;
  historyDays: number;
  confidence: "LOW" | "NORMAL";
  currentRegime: Regime;
  previousRegime: Regime | null;
  transitionDetected: boolean;
  zScore: number | null;
  seasonality: number[]; // index 0 = Sunday .. 6 = Saturday
  seasonalityActive: boolean;
  learnedAlpha: number;
  biasCorrection: number;
  mape: number | null;
  accuracyPercent: number | null;
  safetyStock: number;
  leadTimeDays: number;
  safetyBufferDays: number;
  currentStockUnits: number;
  horizonDays: number;
  avgDailyDemand: number;
  forecastHorizonUnits: number;
  dailyForecast: number[];
  daysUntilDepletion: number | null;
  recommendedOrderUnits: number;
}

export interface AlertItem {
  sku: string;
  name: string;
  regime: Regime;
  currentStockUnits: number;
  daysUntilDepletion: number | null;
  leadTimeDays: number;
  safetyBufferDays: number;
  slackDays: number | null; // daysUntilDepletion - leadTimeDays (negative = stockout before delivery)
  stockoutBeforeArrival: boolean;
  recommendedOrderUnits: number;
  reason: string;
}

export interface AlertQueue {
  urgentSkus: AlertItem[];
  healthySkus: AlertItem[];
  dormantSkus: AlertItem[];
}

// ---------- constants ----------
const WINDOW = 7;
const GATE_DAYS = 14;
const Z_THRESHOLD = 3;
const CHANGE_RATIO = 0.25;
const VOLATILE_CV = 1.0;
const OUTLIER_SIGMA = 2.5;
const OUTLIER_NEIGHBOURS = 7;
const OUTLIER_FLOOR = 5;
const SHRINKAGE_K = 4;
const CLAMP_MIN = 0.5;
const CLAMP_MAX = 2.5;
const ALPHA_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
const DEFAULT_ALPHA = 0.3;
const SERVICE_Z = 1.65;

// ---------- small math helpers ----------
const sum = (a: number[]): number => a.reduce((s, v) => s + v, 0);
const mean = (a: number[]): number => (a.length === 0 ? 0 : sum(a) / a.length);
const std = (a: number[]): number => {
  if (a.length === 0) return 0;
  const m = mean(a);
  return Math.sqrt(mean(a.map((v) => (v - m) ** 2)));
};
const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));
const round = (n: number, digits = 2): number => {
  const p = 10 ** digits;
  return Math.round(n * p) / p;
};

// ---------- UTC date helpers (day number = days since 1970-01-01) ----------
function toDayNumber(iso: string): number {
  const [y, m, d] = iso.split("-").map(Number);
  return Math.round(Date.UTC(y!, m! - 1, d!) / 86400000);
}
function dayNumberToIso(day: number): string {
  return new Date(day * 86400000).toISOString().slice(0, 10);
}
function weekdayOf(day: number): number {
  return new Date(day * 86400000).getUTCDay(); // 0=Sun..6=Sat
}

// ---------- step 1: daily series (sum same-day rows, zero-fill gaps) ----------
function buildDailySeries(
  sales: SalesRow[],
  requestedEndDay: number
): { startDay: number; endDay: number; values: number[] } {
  const byDay = new Map<number, number>();
  for (const row of sales) {
    const day = toDayNumber(row.saleDate);
    if (!Number.isFinite(day) || !Number.isFinite(row.unitsSold)) continue;
    byDay.set(day, (byDay.get(day) ?? 0) + Math.max(0, row.unitsSold));
  }

  if (byDay.size === 0) {
    const end = Number.isFinite(requestedEndDay) ? requestedEndDay : Math.floor(Date.now() / 86400000);
    return { startDay: end, endDay: end, values: [] };
  }

  let startDay = Infinity;
  let endDay = -Infinity;
  for (const day of byDay.keys()) {
    if (day < startDay) startDay = day;
    if (day > endDay) endDay = day;
  }
  if (Number.isFinite(requestedEndDay) && requestedEndDay > endDay) endDay = requestedEndDay;

  const values: number[] = [];
  for (let day = startDay; day <= endDay; day++) values.push(byDay.get(day) ?? 0);
  return { startDay, endDay, values };
}

// ---------- step 2: outlier cap (local mu + 2.5 sigma, so real surges are not capped) ----------
function capOutliers(values: number[]): number[] {
  return values.map((v, i) => {
    const neighbours: number[] = [];
    for (let j = i - OUTLIER_NEIGHBOURS; j <= i + OUTLIER_NEIGHBOURS; j++) {
      if (j !== i && j >= 0 && j < values.length) neighbours.push(values[j]!);
    }
    if (neighbours.length < OUTLIER_NEIGHBOURS) return v;
    const cap = Math.max(mean(neighbours) + OUTLIER_SIGMA * std(neighbours), OUTLIER_FLOOR);
    return v > cap ? cap : v;
  });
}

// ---------- Mechanism A: Z-score regime ----------
function classifyRegime(values: number[]): { regime: Regime; z: number | null } {
  const n = values.length;
  if (n === 0 || sum(values) === 0) return { regime: "DORMANT", z: null };
  if (n >= WINDOW && sum(values.slice(n - WINDOW)) === 0) return { regime: "DORMANT", z: null };
  if (n < GATE_DAYS) return { regime: "STABLE", z: null }; // too little history

  const recent = values.slice(n - WINDOW);
  const priorLen = Math.min(14, Math.floor((n - WINDOW) / WINDOW) * WINDOW);
  const prior = values.slice(n - WINDOW - priorLen, n - WINDOW);

  const recentMean = mean(recent);
  const priorMean = mean(prior);
  if (priorMean === 0 && recentMean > 0) return { regime: "SURGING", z: null };

  const spread = Math.max(std(prior), 0.25 * priorMean, 0.5);
  const z = (recentMean - priorMean) / (spread / Math.sqrt(WINDOW));

  if (z >= Z_THRESHOLD && recentMean >= priorMean * (1 + CHANGE_RATIO)) {
    return { regime: "SURGING", z: round(z) };
  }
  if (z <= -Z_THRESHOLD && recentMean <= priorMean * (1 - CHANGE_RATIO)) {
    return { regime: "DECAYING", z: round(z) };
  }

  const last14 = values.slice(n - WINDOW - Math.min(priorLen, WINDOW));
  const m = mean(last14);
  if (m > 0 && std(last14) / m > VOLATILE_CV) return { regime: "VOLATILE", z: round(z) };
  return { regime: "STABLE", z: round(z) };
}

// ---------- Mechanism B: weekday seasonality ----------
function computeSeasonality(values: number[], startDay: number): { factors: number[]; active: boolean } {
  const flat = [1, 1, 1, 1, 1, 1, 1];
  const nonZeroDays = values.filter((v) => v > 0).length;
  if (values.length < GATE_DAYS || nonZeroDays < WINDOW) return { factors: flat, active: false };

  const sums = new Array<number>(7).fill(0);
  const counts = new Array<number>(7).fill(0);
  const blocks = Math.floor(values.length / WINDOW);

  // Each full 7-day block is divided by its own mean, so level shifts (a surge) don't distort weekday factors.
  for (let b = 0; b < blocks; b++) {
    const block = values.slice(b * WINDOW, b * WINDOW + WINDOW);
    const blockMean = mean(block);
    if (blockMean <= 0) continue;
    for (let j = 0; j < WINDOW; j++) {
      const wd = weekdayOf(startDay + b * WINDOW + j);
      sums[wd] = sums[wd]! + block[j]! / blockMean;
      counts[wd] = counts[wd]! + 1;
    }
  }
  if (sum(counts) === 0) return { factors: flat, active: false };

  let factors = sums.map((s, wd) => {
    const c = counts[wd]!;
    if (c === 0) return 1;
    return (c * (s / c) + SHRINKAGE_K * 1) / (c + SHRINKAGE_K); // Bayesian shrinkage toward 1
  });

  for (let pass = 0; pass < 2; pass++) {
    factors = factors.map((f) => clamp(f, CLAMP_MIN, CLAMP_MAX));
    const m = mean(factors);
    factors = factors.map((f) => f / m); // mean exactly 1.000
  }
  return { factors: factors.map((f) => round(f, 4)), active: true };
}

// ---------- Mechanism C: walk-forward alpha, bias, MAPE ----------
function walkForward(
  values: number[],
  factors: number[],
  startDay: number
): {
  alpha: number;
  biasCorrection: number;
  mape: number | null;
  accuracyPercent: number | null;
  errorStd: number;
  finalLevel: number;
} {
  const n = values.length;
  const adj = values.map((v, i) => v / factors[weekdayOf(startDay + i)]!);

  const run = (alpha: number) => {
    let level = mean(adj.slice(0, WINDOW));
    const actual: number[] = [];
    const pred: number[] = [];
    for (let t = WINDOW; t < n; t++) {
      pred.push(level * factors[weekdayOf(startDay + t)]!); // forecast made BEFORE seeing day t
      actual.push(values[t]!);
      level = alpha * adj[t]! + (1 - alpha) * level;
    }
    return { actual, pred, level };
  };

  let bestAlpha = DEFAULT_ALPHA;
  let bestMae = Infinity;
  for (const alpha of ALPHA_GRID) {
    const r = run(alpha);
    const mae = mean(r.actual.map((a, i) => Math.abs(a - r.pred[i]!)));
    if (mae < bestMae) {
      bestMae = mae;
      bestAlpha = alpha;
    }
  }

  const best = run(bestAlpha);
  const errors = best.actual.map((a, i) => a - best.pred[i]!);
  const totalActual = sum(best.actual);
  const biasRatio = totalActual > 0 ? sum(errors) / totalActual : 0;

  const pctErrors: number[] = [];
  best.actual.forEach((a, i) => {
    if (a > 0) pctErrors.push(Math.abs(a - best.pred[i]!) / a);
  });
  const mape = pctErrors.length > 0 ? mean(pctErrors) : null;

  return {
    alpha: bestAlpha,
    biasCorrection: round(clamp(1 + biasRatio, 0.8, 1.2), 3),
    mape: mape === null ? null : round(mape, 4),
    accuracyPercent: mape === null ? null : round(Math.max(0, 1 - mape) * 100, 1),
    errorStd: std(errors),
    finalLevel: best.level,
  };
}

// ---------- one SKU ----------
export function adaptSku(
  input: SkuInput,
  asOfDate?: string,
  previousRegime?: Regime | null
): AdaptationModel {
  const requestedEnd = asOfDate ? toDayNumber(asOfDate) : -Infinity;
  const { startDay, endDay, values: rawValues } = buildDailySeries(input.sales, requestedEnd);
  const values = capOutliers(rawValues);
  const n = values.length;

  const lead = Math.max(0, input.leadTimeDays);
  const buffer = Math.max(0, input.safetyBufferDays);
  const stock = Math.max(0, input.currentStockUnits);
  const horizonDays = Math.max(1, Math.round(lead + buffer));

  const { regime, z } = classifyRegime(values);
  let prevRegime: Regime | null = previousRegime ?? null;
  if (prevRegime === null && n - WINDOW >= GATE_DAYS) {
    prevRegime = classifyRegime(values.slice(0, n - WINDOW)).regime;
  }
  const transitionDetected = prevRegime !== null && prevRegime !== regime;

  const season = computeSeasonality(values, startDay);
  const wf = n >= GATE_DAYS ? walkForward(values, season.factors, startDay) : null;
  const bias = wf ? wf.biasCorrection : 1;

  let level = wf ? wf.finalLevel : mean(values.slice(-WINDOW));
  if (regime === "DORMANT") level = 0;

  const dailyForecast: number[] = [];
  for (let i = 0; i < horizonDays; i++) {
    const wd = weekdayOf(endDay + 1 + i);
    dailyForecast.push(round(Math.max(0, level * season.factors[wd]! * bias)));
  }
  const forecastHorizonUnits = round(sum(dailyForecast));
  const avgDailyDemand = round(forecastHorizonUnits / horizonDays);

  // Safety stock: 1.65 * sigma * sqrt(leadTime). Falls back to buffer days * demand when sigma is 0.
  let safetyStock = 0;
  if (regime !== "DORMANT") {
    const sigma = wf ? wf.errorStd : std(values);
    safetyStock =
      sigma > 0 ? Math.ceil(SERVICE_Z * sigma * Math.sqrt(lead)) : Math.ceil(buffer * avgDailyDemand);
  }

  const daysUntilDepletion = avgDailyDemand > 0 ? round(stock / avgDailyDemand, 1) : null;
  const recommendedOrderUnits =
    regime === "DORMANT" ? 0 : Math.max(0, Math.ceil(forecastHorizonUnits + safetyStock - stock));

  return {
    sku: input.sku,
    name: input.name,
    supplierId: input.supplierId,
    asOfDate: dayNumberToIso(endDay),
    historyDays: n,
    confidence: wf ? "NORMAL" : "LOW",
    currentRegime: regime,
    previousRegime: prevRegime,
    transitionDetected,
    zScore: z,
    seasonality: season.factors,
    seasonalityActive: season.active,
    learnedAlpha: wf ? wf.alpha : DEFAULT_ALPHA,
    biasCorrection: bias,
    mape: wf ? wf.mape : null,
    accuracyPercent: wf ? wf.accuracyPercent : null,
    safetyStock,
    leadTimeDays: lead,
    safetyBufferDays: buffer,
    currentStockUnits: stock,
    horizonDays,
    avgDailyDemand,
    forecastHorizonUnits,
    dailyForecast,
    daysUntilDepletion,
    recommendedOrderUnits,
  };
}

// ---------- whole store ----------
/**
 * Adapts every SKU against ONE shared "as of" date (the latest sale date in the dataset),
 * so a SKU that stopped selling is correctly seen as dormant.
 * previousRegimes (optional) = regimes saved last time, keyed by sku, for persisted transitions.
 */
export function adaptDataset(inputs: SkuInput[], previousRegimes?: Record<string, Regime>): AdaptationModel[] {
  let lastDay = -Infinity;
  for (const input of inputs) {
    for (const row of input.sales) {
      const day = toDayNumber(row.saleDate);
      if (Number.isFinite(day) && day > lastDay) lastDay = day;
    }
  }
  const asOf = Number.isFinite(lastDay) ? dayNumberToIso(lastDay) : undefined;
  return inputs.map((input) => adaptSku(input, asOf, previousRegimes?.[input.sku] ?? null));
}

// ---------- P3.4: stockout and reorder alert queue ----------
function toAlertItem(m: AdaptationModel): AlertItem {
  const slack = m.daysUntilDepletion === null ? null : round(m.daysUntilDepletion - m.leadTimeDays, 1);
  const before = slack !== null && slack <= 0;
  let reason: string;
  if (m.currentRegime === "DORMANT") {
    reason = "No recent sales, so no restock needed.";
  } else if (m.daysUntilDepletion === null) {
    reason = "No demand forecast yet.";
  } else if (before) {
    reason = `Stock lasts ${m.daysUntilDepletion} days but delivery takes ${m.leadTimeDays}. Reorder today.`;
  } else if (m.daysUntilDepletion <= m.leadTimeDays + m.safetyBufferDays) {
    reason = `Stock lasts ${m.daysUntilDepletion} days, inside lead time + buffer (${m.leadTimeDays + m.safetyBufferDays}). Reorder soon.`;
  } else {
    reason = `Stock lasts ${m.daysUntilDepletion} days. Enough for now.`;
  }
  return {
    sku: m.sku,
    name: m.name,
    regime: m.currentRegime,
    currentStockUnits: m.currentStockUnits,
    daysUntilDepletion: m.daysUntilDepletion,
    leadTimeDays: m.leadTimeDays,
    safetyBufferDays: m.safetyBufferDays,
    slackDays: slack,
    stockoutBeforeArrival: before,
    recommendedOrderUnits: m.recommendedOrderUnits,
    reason,
  };
}

export function buildAlerts(models: AdaptationModel[]): AlertQueue {
  const urgent: AlertItem[] = [];
  const healthy: AlertItem[] = [];
  const dormant: AlertItem[] = [];

  for (const model of models) {
    const item = toAlertItem(model);
    if (model.currentRegime === "DORMANT") dormant.push(item);
    else if (
      model.daysUntilDepletion !== null &&
      model.daysUntilDepletion <= model.leadTimeDays + model.safetyBufferDays
    ) {
      urgent.push(item);
    } else healthy.push(item);
  }

  urgent.sort((a, b) => (a.slackDays ?? Infinity) - (b.slackDays ?? Infinity));
  healthy.sort((a, b) => (a.daysUntilDepletion ?? Infinity) - (b.daysUntilDepletion ?? Infinity));
  return { urgentSkus: urgent, healthySkus: healthy, dormantSkus: dormant };
}