import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import net from "node:net";
import { resolve } from "node:path";

net.setDefaultAutoSelectFamily(false);

function loadDotEnv(): void {
  const envPath = resolve(process.cwd(), ".env");
  if (!existsSync(envPath)) return;
  for (const line of readFileSync(envPath, "utf8").split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const m = trimmed.match(/^([A-Z0-9_]+)\s*=\s*(.*)$/);
    if (m && m[1] && !process.env[m[1]]) {
      process.env[m[1]] = (m[2] ?? "").trim().replace(/^['"]|['"]$/g, "");
    }
  }
}

loadDotEnv();

const API_KEY = process.env.ADAPTION_API_KEY?.trim();
const BASE_URL = (process.env.ADAPTION_BASE_URL?.trim() || "https://api.prod.adaptionlabs.ai").replace(/\/$/, "");

if (!API_KEY) {
  throw new Error("Missing ADAPTION_API_KEY in .env");
}

const OUT_DIR = resolve(process.cwd(), "data/adaption");
const JOBS_FILE = resolve(OUT_DIR, "invent-jobs.json");
mkdirSync(OUT_DIR, { recursive: true });

type JobKey = "csv_map" | "owner_query" | "restock_brief";

interface InventSpec {
  key: JobKey;
  name: string;
  rows: number;
  prompt: string;
}

interface InventResponse {
  id: string | null;
  name: string;
  status: string | null;
  rows: number;
  estimated_credits?: number;
  available_credits?: number;
  constraints_status?: string | null;
}

interface SavedJob {
  key: JobKey;
  name: string;
  datasetId: string;
  rows: number;
  createdAt: string;
}

const SPECS: InventSpec[] = [
  {
    key: "csv_map",
    name: "smart-inventory-inr-csv-map-v2",
    rows: 550,
    prompt: `Generate JSON-to-JSON training pairs ONLY for messy Indian shop CSV column mapping (INR currency only, never USD).

STRICT OUTPUT RULES:
- Output MUST be raw valid JSON only (no markdown fences, no prose).
- The "mapping" object MUST have ONLY these EXACT 10 keys:
  "sku", "name", "saleDate", "unitsSold", "currentStockUnits", "unitCostINR", "sellingPriceINR", "leadTimeDays", "safetyBufferDays", "supplierId"
- NEVER rename keys to product_id, product_name, cost_price, mapped_columns, etc.
- Every non-null mapped header MUST appear verbatim in input "headers". Missing fields MUST be null.
- Include both full 10-column Hinglish exports (Maal_Naam, Bikri_Qty, Khareed_Rate, MRP_Rs, Bill_Tarikh, Closing_Qty, Dukaan_Vendor) AND sparse 3-to-6-column exports where missing fields map to null.

Input JSON schema:
{"task":"map_csv_columns","headers":["..."],"sampleRows":[{"...":"..."}]}

Output JSON schema:
{"mapping":{"sku":string|null,"name":string|null,"saleDate":string|null,"unitsSold":string|null,"currentStockUnits":string|null,"unitCostINR":string|null,"sellingPriceINR":string|null,"leadTimeDays":string|null,"safetyBufferDays":string|null,"supplierId":string|null},"detectedDateFormat":"DD/MM/YYYY"|"YYYY-MM-DD"|"DD-MM-YYYY","confidence":0.95}`,
  },
  {
    key: "owner_query",
    name: "smart-inventory-inr-owner-query-v2",
    rows: 550,
    prompt: `Generate JSON-to-JSON training pairs ONLY for parsing Indian retail/wholesale shop owner inventory questions into structured intent JSON (INR only, no payments).

STRICT OUTPUT RULES:
- Output MUST be raw valid JSON only (no markdown fences, no prose).
- Output MUST have ONLY these EXACT 5 keys:
  "intent", "targetSkuOrName", "horizonDays", "urgencyOverride", "rememberedHabitNote"
- "intent" MUST be strictly one of: "STOCKOUT_CHECK", "RESTOCK_RECOMMENDATION", "DEMAND_EXPLANATION", "PREFERENCE_UPDATE".
- "urgencyOverride" MUST be strictly one of: "NONE", "SPEED_FIRST", "COST_FIRST".
- "horizonDays" MUST be a positive integer (default 7).
- Cover kirana, cafe, pharmacy, and electronics shops in English and light Hinglish.

Input JSON schema:
{"task":"parse_owner_query","query":"<owner question>","ownerHabits":"<string or null>"}

Output JSON schema:
{"intent":"STOCKOUT_CHECK"|"RESTOCK_RECOMMENDATION"|"DEMAND_EXPLANATION"|"PREFERENCE_UPDATE","targetSkuOrName":string|null,"horizonDays":7,"urgencyOverride":"NONE"|"SPEED_FIRST"|"COST_FIRST","rememberedHabitNote":string|null}`,
  },
  {
    key: "restock_brief",
    name: "smart-inventory-inr-restock-brief-v2",
    rows: 550,
    prompt: `Generate JSON-to-JSON training pairs ONLY for Indian Smart Inventory restock conclusions in INR (₹).

STRICT OUTPUT RULES:
- Output MUST be raw valid JSON only (no markdown fences, no prose).
- Output MUST have ONLY these EXACT 5 keys:
  "recommendedSupplierId", "orderUnits", "estimatedTotalINR", "confidenceReason", "ownerBriefing"
- "recommendedSupplierId" MUST be the supplierId with the highest "score" in input "rankedSuppliers".
- "orderUnits" MUST exactly equal input "recommendedUnits".
- "estimatedTotalINR" MUST exactly equal orderUnits * selectedSupplier.unitCostINR.
- Explain in INR (₹) only; never use USD or payment/checkout terms.

Input JSON schema:
{"task":"restock_conclusion","sku":"...","name":"...","currentStockUnits":12,"daysUntilDepletion":2.4,"regime":"STABLE"|"SURGING"|"DECAYING"|"VOLATILE"|"DORMANT","recommendedUnits":60,"weights":{"costWeight":0.3,"speedWeight":0.5,"reliabilityWeight":0.2},"rankedSuppliers":[{"supplierId":"SUP-FAST","name":"QuickSupply","unitCostINR":130,"leadTimeDays":2,"reliabilityRating":0.94,"score":0.88},{"supplierId":"SUP-BAL","name":"TrustedTraders","unitCostINR":118,"leadTimeDays":5,"reliabilityRating":0.98,"score":0.79},{"supplierId":"SUP-CHEAP","name":"BudgetMart","unitCostINR":105,"leadTimeDays":10,"reliabilityRating":0.85,"score":0.61}]}

Output JSON schema:
{"recommendedSupplierId":"SUP-FAST","orderUnits":60,"estimatedTotalINR":7800,"confidenceReason":"<1 short sentence>","ownerBriefing":"<2-3 clear sentences in INR explaining quantity + supplier choice from regime and weights>"}`,
  },
];

async function callInvent(spec: InventSpec, estimate: boolean): Promise<InventResponse> {
  const res = await fetch(`${BASE_URL}/api/v1/datasets/invent`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${API_KEY}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      name: spec.name,
      dataset_prompt: spec.prompt,
      rows: spec.rows,
      format: "instruction_dataset",
      estimate,
      ...(estimate ? {} : { idempotency_key: `${spec.name}-${Date.now()}` }),
    }),
  });

  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`Invent API failed (${res.status}) for ${spec.name}: ${errText}`);
  }
  return (await res.json()) as InventResponse;
}

async function runEstimate(): Promise<{ totalEstimated: number; available: number }> {
  let totalEstimated = 0;
  let available = 0;
  for (const spec of SPECS) {
    const est = await callInvent(spec, true);
    const credits = est.estimated_credits ?? 0;
    available = est.available_credits ?? available;
    totalEstimated += credits;
    console.log(`[ESTIMATE] ${spec.name} (${spec.rows} rows) -> ${credits} credits`);
  }
  console.log(`[SUMMARY] Total estimated: ${totalEstimated} credits | Available: ${available} credits`);
  return { totalEstimated, available };
}

async function runJobs(): Promise<void> {
  const { totalEstimated, available } = await runEstimate();
  if (totalEstimated > available) {
    throw new Error(`Insufficient credits: need ${totalEstimated}, available ${available}`);
  }

  const jobs: SavedJob[] = [];
  for (const spec of SPECS) {
    const resp = await callInvent(spec, false);
    if (!resp.id) {
      throw new Error(`No dataset id returned for ${spec.name}`);
    }
    jobs.push({
      key: spec.key,
      name: spec.name,
      datasetId: resp.id,
      rows: spec.rows,
      createdAt: new Date().toISOString(),
    });
    console.log(`[STARTED] ${spec.name} -> id=${resp.id} status=${resp.status} constraints=${resp.constraints_status}`);
  }

  writeFileSync(JOBS_FILE, JSON.stringify({ jobs }, null, 2), "utf8");
  console.log(`Saved job manifest to ${JOBS_FILE}`);
}

async function downloadCompleted(): Promise<void> {
  if (!existsSync(JOBS_FILE)) {
    throw new Error(`No ${JOBS_FILE} found. Run with --run first.`);
  }
  const { jobs } = JSON.parse(readFileSync(JOBS_FILE, "utf8")) as { jobs: SavedJob[] };

  for (const job of jobs) {
    const stRes = await fetch(`${BASE_URL}/api/v1/datasets/${job.datasetId}/status`, {
      headers: { Authorization: `Bearer ${API_KEY}` },
    });
    if (!stRes.ok) {
      console.error(`[STATUS ERROR] ${job.name}: ${stRes.status}`);
      continue;
    }
    const st = (await stRes.json()) as { status: string; row_count?: number | null };
    console.log(`[STATUS] ${job.name} (${job.datasetId}): ${st.status} (rows=${st.row_count ?? "pending"})`);

    if (st.status === "succeeded" || st.status === "completed") {
      const dlRes = await fetch(`${BASE_URL}/api/v1/datasets/${job.datasetId}/download`, {
        headers: { Authorization: `Bearer ${API_KEY}` },
      });
      if (!dlRes.ok) {
        console.error(`[DOWNLOAD ERROR] ${job.name}: ${dlRes.status}`);
        continue;
      }
      const utf8Csv = new TextDecoder("utf-8").decode(await dlRes.arrayBuffer());
      const suffix = job.name.endsWith("-v2") ? "_v2" : "";
      const outPath = resolve(OUT_DIR, `raw_${job.key}${suffix}.csv`);
      writeFileSync(outPath, utf8Csv, "utf8");
      console.log(`[SAVED] ${outPath} (${utf8Csv.length} chars)`);
    }
  }
}

const mode = process.argv.includes("--run")
  ? "run"
  : process.argv.includes("--download")
    ? "download"
    : "estimate";

if (mode === "estimate") {
  await runEstimate();
} else if (mode === "run") {
  await runJobs();
} else {
  await downloadCompleted();
}
