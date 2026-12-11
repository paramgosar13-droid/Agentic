/**
 * supplier_decision_weights persistence (P3.2).
 * Works with any better-sqlite3-style handle: exec(sql), prepare(sql).get/run.
 * Call initWeightsTable(db) once from AppDatabase's constructor/migration step.
 * Single row (id = 1), updated in place, so it survives restarts.
 */
import { DEFAULT_WEIGHTS, normalizeWeights, roundWeights, type DecisionWeights } from "../engines/decisionweights.js";

export interface SqlDb {
  exec(sql: string): unknown;
  prepare(sql: string): { get(...args: unknown[]): any; run(...args: unknown[]): unknown };
}

export interface StoredWeights extends DecisionWeights {
  feedbackCount: number;
  updatedAt: string;
}

export function initWeightsTable(db: SqlDb): void {
  db.exec(`
    CREATE TABLE IF NOT EXISTS supplier_decision_weights (
      id INTEGER PRIMARY KEY CHECK (id = 1),
      cost_weight REAL NOT NULL,
      speed_weight REAL NOT NULL,
      reliability_weight REAL NOT NULL,
      feedback_count INTEGER NOT NULL DEFAULT 0,
      updated_at TEXT NOT NULL
    );
  `);
  db.prepare(
    `INSERT INTO supplier_decision_weights (id, cost_weight, speed_weight, reliability_weight, feedback_count, updated_at)
     VALUES (1, ?, ?, ?, 0, ?) ON CONFLICT(id) DO NOTHING`
  ).run(DEFAULT_WEIGHTS.costWeight, DEFAULT_WEIGHTS.speedWeight, DEFAULT_WEIGHTS.reliabilityWeight, new Date().toISOString());
}

export function getStoredWeights(db: SqlDb): StoredWeights {
  let row: any;
  try {
    row = db.prepare(`SELECT * FROM supplier_decision_weights WHERE id = 1`).get();
  } catch {
    initWeightsTable(db);
    row = db.prepare(`SELECT * FROM supplier_decision_weights WHERE id = 1`).get();
  }
  if (!row) {
    initWeightsTable(db);
    return { ...DEFAULT_WEIGHTS, feedbackCount: 0, updatedAt: new Date().toISOString() };
  }
  return {
    costWeight: row.cost_weight,
    speedWeight: row.speed_weight,
    reliabilityWeight: row.reliability_weight,
    feedbackCount: row.feedback_count,
    updatedAt: row.updated_at,
  };
}

export function saveWeights(db: SqlDb, weights: DecisionWeights, countFeedback = false): StoredWeights {
  initWeightsTable(db);
  const w = roundWeights(normalizeWeights(weights));
  const delta = countFeedback ? 1 : 0;
  db.prepare(
    `INSERT INTO supplier_decision_weights (id, cost_weight, speed_weight, reliability_weight, feedback_count, updated_at)
     VALUES (1, ?, ?, ?, ?, ?)
     ON CONFLICT(id) DO UPDATE SET
       cost_weight = excluded.cost_weight,
       speed_weight = excluded.speed_weight,
       reliability_weight = excluded.reliability_weight,
       feedback_count = supplier_decision_weights.feedback_count + ?,
       updated_at = excluded.updated_at`
  ).run(w.costWeight, w.speedWeight, w.reliabilityWeight, delta, new Date().toISOString(), delta);
  return getStoredWeights(db);
}