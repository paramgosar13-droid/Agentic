import type { SqlDb } from "./weights-repo.js";
import {
  createFreshArmStates,
  RL_ACTIONS,
  type ArmState,
  type OnlineFeedbackEvent,
  type RlAction,
} from "../engines/linucb-rl.js";

function prepareAll<T>(db: SqlDb, sql: string, ...args: unknown[]): T[] {
  const stmt = db.prepare(sql) as { all?: (...a: unknown[]) => T[] };
  return typeof stmt.all === "function" ? stmt.all(...args) : [];
}

export function initRlTables(db: SqlDb): void {
  db.exec(`
    CREATE TABLE IF NOT EXISTS rl_bandit_arms (
      business_name TEXT NOT NULL,
      arm TEXT NOT NULL,
      a_matrix_json TEXT NOT NULL,
      b_vector_json TEXT NOT NULL,
      pulls INTEGER NOT NULL DEFAULT 0,
      reward_sum REAL NOT NULL DEFAULT 0,
      updated_at TEXT NOT NULL,
      PRIMARY KEY (business_name, arm)
    );

    CREATE TABLE IF NOT EXISTS rl_feedback_events (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      business_name TEXT NOT NULL,
      sku TEXT NOT NULL,
      arm TEXT NOT NULL,
      context_json TEXT NOT NULL,
      reward REAL NOT NULL,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS rl_training_runs (
      business_name TEXT PRIMARY KEY,
      report_json TEXT NOT NULL,
      trained_at TEXT NOT NULL
    );
  `);
}

function storeKey(businessName: string): string {
  return businessName.trim() || "__default__";
}

export function loadRlArmStates(db: SqlDb, businessName: string): Record<RlAction, ArmState> {
  initRlTables(db);
  const rows = prepareAll<{
    arm: RlAction;
    a_matrix_json: string;
    b_vector_json: string;
    pulls: number;
    reward_sum: number;
  }>(
    db,
    `SELECT arm, a_matrix_json, b_vector_json, pulls, reward_sum
     FROM rl_bandit_arms WHERE business_name = ?`,
    storeKey(businessName)
  );

  const states = createFreshArmStates();
  for (const row of rows) {
    if (!RL_ACTIONS.includes(row.arm)) continue;
    states[row.arm] = {
      arm: row.arm,
      A: JSON.parse(row.a_matrix_json) as number[][],
      b: JSON.parse(row.b_vector_json) as number[],
      pulls: Number(row.pulls),
      rewardSum: Number(row.reward_sum),
    };
  }
  return states;
}

export function saveRlArmStates(
  db: SqlDb,
  businessName: string,
  states: Record<RlAction, ArmState>
): void {
  initRlTables(db);
  const key = storeKey(businessName);
  const now = new Date().toISOString();
  const stmt = db.prepare(`
    INSERT INTO rl_bandit_arms (business_name, arm, a_matrix_json, b_vector_json, pulls, reward_sum, updated_at)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(business_name, arm) DO UPDATE SET
      a_matrix_json = excluded.a_matrix_json,
      b_vector_json = excluded.b_vector_json,
      pulls = excluded.pulls,
      reward_sum = excluded.reward_sum,
      updated_at = excluded.updated_at
  `);

  for (const arm of RL_ACTIONS) {
    const s = states[arm];
    stmt.run(key, arm, JSON.stringify(s.A), JSON.stringify(s.b), s.pulls, s.rewardSum, now);
  }
}

export function appendRlFeedbackEvent(
  db: SqlDb,
  businessName: string,
  event: OnlineFeedbackEvent
): void {
  initRlTables(db);
  db.prepare(`
    INSERT INTO rl_feedback_events (business_name, sku, arm, context_json, reward, created_at)
    VALUES (?, ?, ?, ?, ?, ?)
  `).run(
    storeKey(businessName),
    event.sku,
    event.arm,
    JSON.stringify(event.contextVector),
    event.reward,
    event.createdAt
  );
}

export function listRlFeedbackEvents(
  db: SqlDb,
  businessName: string
): OnlineFeedbackEvent[] {
  initRlTables(db);
  const rows = prepareAll<{
    sku: string;
    arm: RlAction;
    context_json: string;
    reward: number;
    created_at: string;
  }>(
    db,
    `SELECT sku, arm, context_json, reward, created_at
     FROM rl_feedback_events WHERE business_name = ? ORDER BY id ASC`,
    storeKey(businessName)
  );

  return rows
    .filter((r) => RL_ACTIONS.includes(r.arm))
    .map((r) => ({
      sku: r.sku,
      arm: r.arm,
      contextVector: JSON.parse(r.context_json) as number[],
      reward: Number(r.reward),
      createdAt: r.created_at,
    }));
}

export function saveRlTrainingRun(db: SqlDb, businessName: string, report: unknown): void {
  initRlTables(db);
  db.prepare(`
    INSERT INTO rl_training_runs (business_name, report_json, trained_at)
    VALUES (?, ?, ?)
    ON CONFLICT(business_name) DO UPDATE SET
      report_json = excluded.report_json,
      trained_at = excluded.trained_at
  `).run(storeKey(businessName), JSON.stringify(report), new Date().toISOString());
}

export function loadRlTrainingRun<T>(db: SqlDb, businessName: string): T | null {
  initRlTables(db);
  const row = db
    .prepare(`SELECT report_json FROM rl_training_runs WHERE business_name = ?`)
    .get(storeKey(businessName)) as { report_json: string } | undefined;
  return row ? (JSON.parse(row.report_json) as T) : null;
}

export function resetRlStore(db: SqlDb, businessName: string): void {
  initRlTables(db);
  const key = storeKey(businessName);
  db.prepare(`DELETE FROM rl_bandit_arms WHERE business_name = ?`).run(key);
  db.prepare(`DELETE FROM rl_feedback_events WHERE business_name = ?`).run(key);
  db.prepare(`DELETE FROM rl_training_runs WHERE business_name = ?`).run(key);
}
