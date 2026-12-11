import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { adaptionClient } from "../../src/engines/adaption-client.js";
import { CANONICAL_FIELDS, type CanonicalField } from "../../src/types/canonical.js";

const HOLDOUT_FILE = resolve(process.cwd(), "data/adaption/holdout.jsonl");

interface HoldoutRow {
  prompt: string;
  completion: string;
}

interface TaskStats {
  total: number;
  validJson: number;
  exactMatch: number;
  totalMs: number;
}

function parseLimit(): number {
  if (process.argv.includes("--all")) return Infinity;
  const arg = process.argv.find((a) => a.startsWith("--limit="));
  const n = arg ? Number(arg.split("=")[1]) : 12;
  return Number.isFinite(n) && n > 0 ? Math.floor(n) : 12;
}

async function main(): Promise<void> {
  if (!existsSync(HOLDOUT_FILE)) {
    throw new Error(`Missing ${HOLDOUT_FILE}. Run prepare-dataset.ts first.`);
  }
  if (!adaptionClient.isConfigured()) {
    throw new Error("No Adaption or Hugging Face credentials configured in .env");
  }

  const limit = parseLimit();
  const lines = readFileSync(HOLDOUT_FILE, "utf8")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .slice(0, limit);

  const stats: Record<"csv_map" | "owner_query" | "restock_brief", TaskStats> = {
    csv_map: { total: 0, validJson: 0, exactMatch: 0, totalMs: 0 },
    owner_query: { total: 0, validJson: 0, exactMatch: 0, totalMs: 0 },
    restock_brief: { total: 0, validJson: 0, exactMatch: 0, totalMs: 0 },
  };

  for (let i = 0; i < lines.length; i++) {
    const row = JSON.parse(lines[i]!) as HoldoutRow;
    const inp = JSON.parse(row.prompt) as Record<string, any>;
    const exp = JSON.parse(row.completion) as Record<string, any>;
    const t0 = Date.now();

    if (inp.task === "map_csv_columns") {
      const s = stats.csv_map;
      s.total++;
      const res = await adaptionClient.mapColumnsWithAI(inp.headers, inp.sampleRows);
      s.totalMs += Date.now() - t0;
      if (res) {
        s.validJson++;
        const expMap = exp.mapping as Record<CanonicalField, string | null>;
        const allMatch = CANONICAL_FIELDS.every((f) => res.mapping[f] === (expMap[f] ?? null));
        if (allMatch) s.exactMatch++;
      }
    } else if (inp.task === "parse_owner_query") {
      const s = stats.owner_query;
      s.total++;
      const res = await adaptionClient.parseOwnerQuery(inp.query, inp.ownerHabits);
      s.totalMs += Date.now() - t0;
      if (res) {
        s.validJson++;
        if (res.intent === exp.intent && res.urgencyOverride === exp.urgencyOverride) {
          s.exactMatch++;
        }
      }
    } else if (inp.task === "restock_conclusion") {
      const s = stats.restock_brief;
      s.total++;
      const sortedInput = {
        ...inp,
        rankedSuppliers: [...(inp.rankedSuppliers as Array<{ score: number }>)].sort((a, b) => b.score - a.score),
      };
      const res = await adaptionClient.generateOwnerBriefing(sortedInput as any);
      s.totalMs += Date.now() - t0;
      if (res) {
        s.validJson++;
        if (
          res.recommendedSupplierId === exp.recommendedSupplierId &&
          res.orderUnits === exp.orderUnits &&
          res.estimatedTotalINR === exp.estimatedTotalINR &&
          res.ownerBriefing.length > 20
        ) {
          s.exactMatch++;
        }
      }
    }
  }

  const rows = Object.entries(stats).map(([task, s]) => ({
    task,
    tested: s.total,
    jsonValid: s.total ? `${s.validJson}/${s.total}` : "0/0",
    exactMatch: s.total ? `${s.exactMatch}/${s.total} (${Math.round((s.exactMatch / s.total) * 100)}%)` : "0/0",
    avgMs: s.total ? Math.round(s.totalMs / s.total) : 0,
  }));

  console.table(rows);
}

await main();
