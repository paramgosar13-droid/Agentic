/**
 * Gated LinUCB Contextual Bandit (Reinforcement Learning — Stage 06)
 *
 * Pure TypeScript + Gauss-Jordan 6x6 matrix inversion (zero AI APIs, zero hardcoded rules).
 *
 * Self-audit safeguards built in:
 *   1. Identical UTC calendar zero-fill + same-day aggregation for training and inference.
 *   2. Symmetric unbiased start: A_a = I_6, b_a = 0 (initial theta_a = [0..0] for all arms).
 *   3. Unrounded UCB selection with fair tie-break toward least-pulled arm.
 *   4. Strictly causal historical replay (x_t uses <= t; P&L simulates >= t+1 daily sales).
 *   5. Only real priced SKUs (unitCostINR > 0 && sellingPriceINR > unitCostINR) participate.
 *   6. Two-layer reliability gate: Data Gate (>=150 rows & >=30d) + Epistemic Gate (pulls & uncertainty).
 */
import type { AdaptationModel } from "./adaptationengine.js";
import type { InventoryItemRecord, SalesHistoryRecord } from "../db/database.js";
import { SUPPLIER_TIERS } from "./decisionweights.js";

export type RlAction = "HOLD" | "LEAN_ECONOMY" | "BALANCED_REORDER" | "SURGE_EXPRESS";
export const RL_ACTIONS: RlAction[] = [
  "HOLD",
  "LEAN_ECONOMY",
  "BALANCED_REORDER",
  "SURGE_EXPRESS",
];

export const DIM = 6;
export const RL_MIN_TOTAL_ROWS = 150;
export const RL_MIN_HISTORY_DAYS = 30;
export const RL_MIN_SKU_RAW_ROWS = 20;
export const RL_MIN_PULLS_PER_ARM = 8;
export const RL_MAX_UNCERTAINTY = 0.35;
export const RL_ALPHA = 0.35;

export const FEATURE_NAMES = [
  "Bias (1.0)",
  "Stock Deficit",
  "Demand Z-Score",
  "Margin Ratio",
  "Volatility (CV)",
  "Lead Exposure",
] as const;

export interface ArmState {
  arm: RlAction;
  A: number[][];
  b: number[];
  pulls: number;
  rewardSum: number;
}

export interface RlGateStatus {
  unlocked: boolean;
  totalSalesRows: number;
  maxSkuHistoryDays: number;
  minRequiredRows: number;
  minRequiredDays: number;
  reason: string;
}

export interface RlArmScore {
  arm: RlAction;
  expectedReward: number;
  uncertaintyBonus: number;
  ucbScore: number;
  pulls: number;
}

export interface RlSkuRecommendation {
  sku: string;
  name: string;
  pricedForRl: boolean;
  rlActiveForSku: boolean;
  chosenAction: RlAction;
  effectivePolicy: string;
  confident: boolean;
  confidenceReason: string;
  contextVector: number[];
  winningUcb: number;
  winningUncertainty: number;
  armBreakdown: RlArmScore[];
}

export interface RlTrainingEpisode {
  episode: number;
  sku: string;
  dayIndex: number;
  chosenArm: RlAction;
  reward: number;
  movingAvgReward: number;
}

export interface RlTrainingReport {
  episodesRun: number;
  avgRewardEarly: number;
  avgRewardLate: number;
  rewardGain: number;
  armPullCounts: Record<RlAction, number>;
  learnedThetas: Record<RlAction, number[]>;
  sampleCurve: RlTrainingEpisode[];
}

export interface OnlineFeedbackEvent {
  sku: string;
  arm: RlAction;
  contextVector: number[];
  reward: number;
  createdAt: string;
}

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));
const round4 = (n: number): number => Math.round(n * 10000) / 10000;

function isoToDayNum(iso: string): number {
  const [y, m, d] = iso.split("-").map(Number);
  return Math.floor(Date.UTC(y ?? 1970, (m ?? 1) - 1, d ?? 1) / 86_400_000);
}

/** Sum same-day rows and zero-fill missing calendar days up to endDate. */
export function densifySalesSeries(
  rows: SalesHistoryRecord[],
  endIso?: string
): number[] {
  if (rows.length === 0) return [];
  const byDay = new Map<number, number>();
  let minDay = Infinity;
  let maxDay = -Infinity;

  for (const r of rows) {
    const day = isoToDayNum(r.saleDate);
    if (!Number.isFinite(day)) continue;
    byDay.set(day, (byDay.get(day) ?? 0) + Math.max(0, r.unitsSold));
    if (day < minDay) minDay = day;
    if (day > maxDay) maxDay = day;
  }

  if (endIso) {
    const endDay = isoToDayNum(endIso);
    if (Number.isFinite(endDay) && endDay > maxDay) maxDay = endDay;
  }

  if (!Number.isFinite(minDay) || maxDay < minDay) return [];
  const len = maxDay - minDay + 1;
  return Array.from({ length: len }, (_, i) => byDay.get(minDay + i) ?? 0);
}

export function createIdentity(dim = DIM): number[][] {
  return Array.from({ length: dim }, (_, r) =>
    Array.from({ length: dim }, (_, c) => (r === c ? 1 : 0))
  );
}

export function createFreshArmStates(): Record<RlAction, ArmState> {
  return {
    HOLD: { arm: "HOLD", A: createIdentity(), b: new Array(DIM).fill(0), pulls: 0, rewardSum: 0 },
    LEAN_ECONOMY: { arm: "LEAN_ECONOMY", A: createIdentity(), b: new Array(DIM).fill(0), pulls: 0, rewardSum: 0 },
    BALANCED_REORDER: { arm: "BALANCED_REORDER", A: createIdentity(), b: new Array(DIM).fill(0), pulls: 0, rewardSum: 0 },
    SURGE_EXPRESS: { arm: "SURGE_EXPRESS", A: createIdentity(), b: new Array(DIM).fill(0), pulls: 0, rewardSum: 0 },
  };
}

/** Exact 6x6 Gauss-Jordan elimination with partial pivoting. */
export function invertMatrix(mat: number[][]): number[][] {
  const n = mat.length;
  const aug = mat.map((row, i) => [
    ...row.map((v) => v),
    ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  ]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(aug[col]![col]!);
    for (let r = col + 1; r < n; r++) {
      const val = Math.abs(aug[r]![col]!);
      if (val > maxAbs) {
        maxAbs = val;
        pivotRow = r;
      }
    }
    if (pivotRow !== col) {
      const tmp = aug[col]!;
      aug[col] = aug[pivotRow]!;
      aug[pivotRow] = tmp;
    }
    const diag = Math.abs(aug[col]![col]!) < 1e-10 ? 1e-10 : aug[col]![col]!;
    for (let j = 0; j < 2 * n; j++) aug[col]![j]! /= diag;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = aug[r]![col]!;
      if (factor === 0) continue;
      for (let j = 0; j < 2 * n; j++) {
        aug[r]![j]! -= factor * aug[col]![j]!;
      }
    }
  }
  return aug.map((row) => row.slice(n));
}

function matVec(mat: number[][], vec: number[]): number[] {
  return mat.map((row) => row.reduce((sum, val, idx) => sum + val * (vec[idx] ?? 0), 0));
}

function dot(a: number[], b: number[]): number {
  return a.reduce((sum, val, idx) => sum + val * (b[idx] ?? 0), 0);
}

export function extractLearnedThetas(arms: Record<RlAction, ArmState>): Record<RlAction, number[]> {
  const out = {} as Record<RlAction, number[]>;
  for (const armName of RL_ACTIONS) {
    const state = arms[armName];
    out[armName] = matVec(invertMatrix(state.A), state.b).map(round4);
  }
  return out;
}

export function evaluateGate(
  models: AdaptationModel[],
  totalSalesRows: number,
  items?: InventoryItemRecord[],
  salesBySku?: Map<string, SalesHistoryRecord[]>
): RlGateStatus {
  const maxSkuHistoryDays = models.reduce((m, s) => Math.max(m, s.historyDays), 0);
  const storeLastDate = models[0]?.asOfDate;
  const hasEligibleSku =
    !items || !salesBySku
      ? true
      : items.some((item) => {
          if (item.unitCostINR <= 0 || item.sellingPriceINR <= item.unitCostINR) return false;
          const raw = salesBySku.get(item.sku) ?? [];
          if (raw.length < RL_MIN_SKU_RAW_ROWS) return false;
          return densifySalesSeries(raw, storeLastDate).length >= RL_MIN_HISTORY_DAYS;
        });

  const unlocked =
    totalSalesRows >= RL_MIN_TOTAL_ROWS &&
    maxSkuHistoryDays >= RL_MIN_HISTORY_DAYS &&
    hasEligibleSku;

  const reason = unlocked
    ? `RL Gate Unlocked (${totalSalesRows} sales rows >= ${RL_MIN_TOTAL_ROWS} & ${maxSkuHistoryDays}d history >= ${RL_MIN_HISTORY_DAYS}d).`
    : totalSalesRows >= RL_MIN_TOTAL_ROWS && maxSkuHistoryDays >= RL_MIN_HISTORY_DAYS && !hasEligibleSku
      ? `Gate Locked — Standard AdaptationEngine Active (no priced SKU has >= ${RL_MIN_SKU_RAW_ROWS} sales rows across >= ${RL_MIN_HISTORY_DAYS}d history).`
      : `Gate Locked — Standard AdaptationEngine Active (need >= ${RL_MIN_TOTAL_ROWS} rows and >= ${RL_MIN_HISTORY_DAYS}d history; currently ${totalSalesRows} rows, ${maxSkuHistoryDays}d).`;

  return {
    unlocked,
    totalSalesRows,
    maxSkuHistoryDays,
    minRequiredRows: RL_MIN_TOTAL_ROWS,
    minRequiredDays: RL_MIN_HISTORY_DAYS,
    reason,
  };
}

export function buildContextVector(input: {
  leadTimeDays: number;
  daysUntilDepletion: number | null;
  zScore: number | null;
  unitCostINR: number;
  sellingPriceINR: number;
  cv: number;
}): number[] {
  const lead = Math.max(1, input.leadTimeDays);
  const dep = input.daysUntilDepletion ?? 999;
  const deficitPressure = clamp((lead - dep) / lead, -1, 1);
  const zMom = clamp((input.zScore ?? 0) / 5, -1, 1);
  const marginRatio =
    input.sellingPriceINR > input.unitCostINR && input.sellingPriceINR > 0
      ? clamp((input.sellingPriceINR - input.unitCostINR) / input.sellingPriceINR, 0, 1)
      : 0;
  const vol = clamp(input.cv, 0, 2) / 2;
  const leadExposure = clamp(lead / 14, 0, 1);
  return [1.0, round4(deficitPressure), round4(zMom), round4(marginRatio), round4(vol), round4(leadExposure)];
}

function scoreArmsRaw(
  arms: Record<RlAction, ArmState>,
  x: number[],
  alpha = RL_ALPHA
): Array<RlArmScore & { rawUcb: number }> {
  return RL_ACTIONS.map((armName) => {
    const state = arms[armName];
    const AInv = invertMatrix(state.A);
    const theta = matVec(AInv, state.b);
    const expectedRaw = dot(theta, x);
    const quad = Math.max(0, dot(x, matVec(AInv, x)));
    const uncRaw = alpha * Math.sqrt(quad);
    const rawUcb = expectedRaw + uncRaw;
    return {
      arm: armName,
      expectedReward: round4(expectedRaw),
      uncertaintyBonus: round4(uncRaw),
      ucbScore: round4(rawUcb),
      pulls: state.pulls,
      rawUcb,
    };
  });
}

function pickWinningArm(
  scored: Array<RlArmScore & { rawUcb: number }>
): RlArmScore & { rawUcb: number } {
  return scored.reduce((best, cur) => {
    if (cur.rawUcb > best.rawUcb + 1e-9) return cur;
    if (Math.abs(cur.rawUcb - best.rawUcb) <= 1e-9 && cur.pulls < best.pulls) return cur;
    return best;
  }, scored[0]!);
}

export function scoreArms(
  arms: Record<RlAction, ArmState>,
  x: number[],
  alpha = RL_ALPHA
): RlArmScore[] {
  return scoreArmsRaw(arms, x, alpha).map(({ rawUcb: _raw, ...rest }) => rest);
}

export function updateArmState(
  arms: Record<RlAction, ArmState>,
  arm: RlAction,
  x: number[],
  reward: number
): void {
  const state = arms[arm];
  const r = clamp(reward, -1, 1);
  for (let i = 0; i < DIM; i++) {
    state.b[i] = (state.b[i] ?? 0) + r * (x[i] ?? 0);
    for (let j = 0; j < DIM; j++) {
      state.A[i]![j] = (state.A[i]![j] ?? 0) + (x[i] ?? 0) * (x[j] ?? 0);
    }
  }
  state.pulls += 1;
  state.rewardSum = round4(state.rewardSum + r);
}

/**
 * Pure financial P&L trajectory reward on actual CSV future days.
 * Evaluates real inventory physics with zero hardcoded rules.
 */
function simulateActionPnL(params: {
  action: RlAction;
  startingStock: number;
  recommendedQty: number;
  futureSales: number[];
  unitCostINR: number;
  sellingPriceINR: number;
  baseLeadDays: number;
}): number {
  const unitMargin = params.sellingPriceINR - params.unitCostINR;
  const spec = {
    HOLD: { qtyMult: 0, costMult: 1.0, leadDelta: 0 },
    LEAN_ECONOMY: { qtyMult: 0.5, costMult: SUPPLIER_TIERS.budget.costMult, leadDelta: 4 },
    BALANCED_REORDER: { qtyMult: 1.0, costMult: 1.0, leadDelta: 0 },
    SURGE_EXPRESS: { qtyMult: 1.25, costMult: SUPPLIER_TIERS.express.costMult, leadDelta: -2 },
  }[params.action];

  const orderQty = spec.qtyMult > 0 ? Math.max(1, Math.round(params.recommendedQty * spec.qtyMult)) : 0;
  const arrivalDay = Math.max(1, Math.round(params.baseLeadDays + spec.leadDelta));
  const unitProcureCost = params.unitCostINR * spec.costMult;

  let stock = Math.max(0, params.startingStock);
  let fulfilled = 0;
  let lostSales = 0;

  for (let d = 0; d < params.futureSales.length; d++) {
    if (d + 1 === arrivalDay && orderQty > 0) {
      stock += orderQty;
    }
    const demand = Math.max(0, params.futureSales[d] ?? 0);
    const sold = Math.min(stock, demand);
    fulfilled += sold;
    lostSales += Math.max(0, demand - sold);
    stock -= sold;
  }

  const priceDeltaCost = (unitProcureCost - params.unitCostINR) * orderQty;
  const avgDailyFuture =
    params.futureSales.reduce((s, v) => s + v, 0) / Math.max(1, params.futureSales.length);
  const excessUnits = Math.max(0, stock - avgDailyFuture * 5);
  const holdingPenalty = excessUnits * params.unitCostINR * 0.08;

  const netPnL =
    fulfilled * unitMargin -
    lostSales * unitMargin * 1.25 -
    priceDeltaCost -
    holdingPenalty;

  const totalWindowDemand = Math.max(
    1,
    params.futureSales.reduce((s, v) => s + v, 0) + params.recommendedQty * 0.25
  );
  const scale = Math.max(10, totalWindowDemand * unitMargin);
  return round4(clamp(netPnL / scale, -1, 1));
}

/**
 * Genuine On-Policy Contextual Bandit Training over Causal UTC Calendar History.
 */
export function trainLinUcbOnHistory(
  arms: Record<RlAction, ArmState>,
  items: InventoryItemRecord[],
  salesBySku: Map<string, SalesHistoryRecord[]>,
  storeLastDate?: string
): RlTrainingReport {
  const episodes: RlTrainingEpisode[] = [];
  let episodeCounter = 0;
  let runningRewardSum = 0;

  for (const item of items) {
    if (item.unitCostINR <= 0 || item.sellingPriceINR <= item.unitCostINR) continue;
    const rawSales = salesBySku.get(item.sku) ?? [];
    if (rawSales.length < RL_MIN_SKU_RAW_ROWS) continue;

    const qtyByDay = densifySalesSeries(rawSales, storeLastDate);
    if (qtyByDay.length < RL_MIN_HISTORY_DAYS) continue;

    const horizon = 12;
    const maxLead = item.leadTimeDays + 4;
    if (qtyByDay.length < 15 + horizon) continue;

    for (let t = 14; t <= qtyByDay.length - horizon - 1; t++) {
      // Strictly causal slice [0..t]
      const past = qtyByDay.slice(0, t + 1);
      const last7 = past.slice(-7);
      const prev7 = past.slice(-14, -7);
      const meanLast7 = last7.reduce((s, v) => s + v, 0) / last7.length;
      const meanPrev7 = prev7.reduce((s, v) => s + v, 0) / Math.max(1, prev7.length);
      const varPrev7 =
        prev7.reduce((s, v) => s + (v - meanPrev7) ** 2, 0) / Math.max(1, prev7.length);
      const causalZ = (meanLast7 - meanPrev7) / Math.max(1, Math.sqrt(varPrev7));

      const avgAll = past.reduce((s, v) => s + v, 0) / past.length;
      const stdAll = Math.sqrt(
        past.reduce((s, v) => s + (v - avgAll) ** 2, 0) / Math.max(1, past.length)
      );
      const cv = avgAll > 0 ? stdAll / avgAll : 0;

      const futureWindow = qtyByDay.slice(
        t + 1,
        Math.min(qtyByDay.length, t + 1 + Math.max(horizon, maxLead))
      );
      if (futureWindow.length < 7) continue;

      const stockCoverFactors = [0.4, 1.0, 2.2];
      for (const factor of stockCoverFactors) {
        const simStock = Math.round(Math.max(0, meanLast7 * item.leadTimeDays * factor));
        const depDays = meanLast7 > 0 ? simStock / meanLast7 : null;
        const recQty = Math.max(
          1,
          Math.round(meanLast7 * (7 + item.leadTimeDays + item.safetyBufferDays) - simStock)
        );

        const x = buildContextVector({
          leadTimeDays: item.leadTimeDays,
          daysUntilDepletion: depDays,
          zScore: causalZ,
          unitCostINR: item.unitCostINR,
          sellingPriceINR: item.sellingPriceINR,
          cv,
        });

        // On-policy LinUCB decision + single-arm P&L update
        const scored = scoreArmsRaw(arms, x);
        const chosen = pickWinningArm(scored);
        const reward = simulateActionPnL({
          action: chosen.arm,
          startingStock: simStock,
          recommendedQty: recQty,
          futureSales: futureWindow,
          unitCostINR: item.unitCostINR,
          sellingPriceINR: item.sellingPriceINR,
          baseLeadDays: item.leadTimeDays,
        });

        updateArmState(arms, chosen.arm, x, reward);

        episodeCounter++;
        runningRewardSum += reward;
        episodes.push({
          episode: episodeCounter,
          sku: item.sku,
          dayIndex: t,
          chosenArm: chosen.arm,
          reward,
          movingAvgReward: round4(runningRewardSum / episodeCounter),
        });
      }
    }
  }

  const qSize = Math.max(1, Math.floor(episodes.length * 0.25));
  const avgRewardEarly =
    episodes.length > 0
      ? round4(episodes.slice(0, qSize).reduce((s, e) => s + e.reward, 0) / qSize)
      : 0;
  const avgRewardLate =
    episodes.length > 0
      ? round4(episodes.slice(-qSize).reduce((s, e) => s + e.reward, 0) / qSize)
      : 0;

  const armPullCounts = {} as Record<RlAction, number>;
  for (const armName of RL_ACTIONS) {
    armPullCounts[armName] = arms[armName].pulls;
  }

  const stride = Math.max(1, Math.floor(episodes.length / 24));
  const sampleCurve = episodes.filter(
    (_, idx) => idx % stride === 0 || idx === episodes.length - 1
  );

  return {
    episodesRun: episodeCounter,
    avgRewardEarly,
    avgRewardLate,
    rewardGain: round4(avgRewardLate - avgRewardEarly),
    armPullCounts,
    learnedThetas: extractLearnedThetas(arms),
    sampleCurve,
  };
}

export function recommendWithLinUcb(
  arms: Record<RlAction, ArmState>,
  models: AdaptationModel[],
  items: InventoryItemRecord[],
  salesBySku: Map<string, SalesHistoryRecord[]>,
  gate: RlGateStatus
): RlSkuRecommendation[] {
  const itemBySku = new Map(items.map((i) => [i.sku, i]));
  const storeLastDate = models[0]?.asOfDate;

  return models.map((model) => {
    const item = itemBySku.get(model.sku);
    const pricedForRl = Boolean(
      item && item.unitCostINR > 0 && item.sellingPriceINR > item.unitCostINR
    );
    const denseSales = densifySalesSeries(salesBySku.get(model.sku) ?? [], storeLastDate);
    const avg =
      denseSales.length > 0
        ? denseSales.reduce((s, v) => s + v, 0) / denseSales.length
        : 0;
    const variance =
      denseSales.length > 0
        ? denseSales.reduce((s, v) => s + (v - avg) ** 2, 0) / denseSales.length
        : 0;
    const cv = avg > 0 ? Math.sqrt(variance) / avg : 0;

    const x = buildContextVector({
      leadTimeDays: model.leadTimeDays,
      daysUntilDepletion: model.daysUntilDepletion,
      zScore: model.zScore,
      unitCostINR: item?.unitCostINR ?? 0,
      sellingPriceINR: item?.sellingPriceINR ?? 0,
      cv,
    });

    const scoredRaw = scoreArmsRaw(arms, x);
    const winner = pickWinningArm(scoredRaw);

    let confidenceReason = "LinUCB confident & active.";
    let confident = false;
    if (!gate.unlocked) {
      confidenceReason = "Data gate locked (<150 rows or <30d history) — using Standard Model.";
    } else if (!pricedForRl) {
      confidenceReason = "Missing positive cost/selling margin — using Standard Model.";
    } else if (winner.pulls < RL_MIN_PULLS_PER_ARM) {
      confidenceReason = `Winning arm has only ${winner.pulls}/${RL_MIN_PULLS_PER_ARM} pulls — train or gather feedback.`;
    } else if (winner.uncertaintyBonus > RL_MAX_UNCERTAINTY) {
      confidenceReason = `High UCB uncertainty (${winner.uncertaintyBonus.toFixed(3)} > ${RL_MAX_UNCERTAINTY}) — deferring to Standard Model.`;
    } else {
      confident = true;
    }

    return {
      sku: model.sku,
      name: model.name,
      pricedForRl,
      rlActiveForSku: confident,
      chosenAction: winner.arm,
      effectivePolicy: confident ? winner.arm : "STANDARD_ADAPTATION_MODEL",
      confident,
      confidenceReason,
      contextVector: x,
      winningUcb: winner.ucbScore,
      winningUncertainty: winner.uncertaintyBonus,
      armBreakdown: scoredRaw.map(({ rawUcb: _raw, ...rest }) => rest),
    };
  });
}
