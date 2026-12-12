import { execFileSync } from "node:child_process";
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
if (!API_KEY) throw new Error("Missing ADAPTION_API_KEY in .env");

const DATA_DIR = resolve(process.cwd(), "data/adaption");
const TRAIN_FILE = resolve(DATA_DIR, "train.jsonl");
const STATE_FILE = resolve(DATA_DIR, "autoscientist-state.json");
const CHECKPOINT_TGZ = resolve(DATA_DIR, "best-checkpoint.tgz");
const CHECKPOINT_DIR = resolve(DATA_DIR, "checkpoint");
const BASE_MODEL = "Qwen/Qwen3.5-4B";

interface AutoScientistState {
  uploadedDatasetId?: string;
  runId?: string;
  baseModel?: string;
}

function loadState(): AutoScientistState {
  return existsSync(STATE_FILE) ? (JSON.parse(readFileSync(STATE_FILE, "utf8")) as AutoScientistState) : {};
}

function saveState(state: AutoScientistState): void {
  mkdirSync(DATA_DIR, { recursive: true });
  writeFileSync(STATE_FILE, JSON.stringify(state, null, 2), "utf8");
}

async function apiJson<T>(path: string, init?: RequestInit): Promise<T> {
  let lastErr: unknown;
  for (let attempt = 0; attempt < 2; attempt++) {
    let res: Response;
    try {
      res = await fetch(`${BASE_URL}${path}`, {
        ...init,
        headers: {
          Authorization: `Bearer ${API_KEY}`,
          "Content-Type": "application/json",
          ...(init?.headers ?? {}),
        },
      });
    } catch (err) {
      lastErr = err;
      if (attempt === 0) await new Promise((r) => setTimeout(r, 500));
      continue;
    }
    if (!res.ok) {
      const body = await res.text();
      if (res.status >= 500 && attempt === 0) {
        lastErr = new Error(`${init?.method ?? "GET"} ${path} failed (${res.status}): ${body}`);
        await new Promise((r) => setTimeout(r, 500));
        continue;
      }
      throw new Error(`${init?.method ?? "GET"} ${path} failed (${res.status}): ${body}`);
    }
    return (await res.json()) as T;
  }
  throw lastErr;
}

async function uploadTrainDataset(): Promise<string> {
  if (!existsSync(TRAIN_FILE)) throw new Error(`Missing ${TRAIN_FILE}. Run prepare-dataset.ts first.`);
  const bytes = readFileSync(TRAIN_FILE);
  const name = `smart-inventory-inr-clean-${Date.now()}`;

  const initResp = await apiJson<{ upload_url: string; s3_key?: string }>("/api/v1/datasets/upload/initiate", {
    method: "POST",
    body: JSON.stringify({ name, file_format: "jsonl" }),
  });

  const s3Key = initResp.s3_key ?? new URL(initResp.upload_url).pathname.replace(/^\/+/, "");

  const putResp = await fetch(initResp.upload_url, {
    method: "PUT",
    body: bytes,
  });
  if (!putResp.ok) {
    throw new Error(`S3 upload PUT failed (${putResp.status}): ${await putResp.text()}`);
  }

  const complete = await apiJson<{ dataset_id: string; status: string }>("/api/v1/datasets/upload/complete", {
    method: "POST",
    body: JSON.stringify({
      s3_key: s3Key,
      name,
      file_format: "jsonl",
      file_size_bytes: bytes.byteLength,
    }),
  });

  console.log(`[UPLOADED] dataset_id=${complete.dataset_id} status=${complete.status}`);
  const state = loadState();
  state.uploadedDatasetId = complete.dataset_id;
  saveState(state);

  await finalizeRawDataset(complete.dataset_id);
  return complete.dataset_id;
}

async function finalizeRawDataset(datasetId: string): Promise<void> {
  const st = await apiJson<{ status: string }>(`/api/v1/datasets/${datasetId}/status`);
  if (st.status === "succeeded" || st.status === "completed") return;

  // Wait briefly while initial upload verification moves pending -> awaiting_input
  let current = st.status;
  for (let i = 0; i < 10 && current === "pending"; i++) {
    await new Promise((r) => setTimeout(r, 2000));
    current = (await apiJson<{ status: string }>(`/api/v1/datasets/${datasetId}/status`)).status;
  }

  if (current === "awaiting_input") {
    const adaptResp = await apiJson<{ dataset_id?: string; run_id?: string }>(
      `/api/v1/datasets/${datasetId}/adapt`,
      {
        method: "POST",
        body: JSON.stringify({
          processing_mode: "raw",
          column_mapping: { prompt: "prompt", completion: "completion" },
        }),
      }
    );
    console.log(`[ADAPT RAW STARTED] dataset_id=${datasetId} run_id=${adaptResp.run_id ?? "ok"}`);
  }
}

async function startTraining(): Promise<void> {
  const state = loadState();
  const datasetId = state.uploadedDatasetId ?? (await uploadTrainDataset());
  await finalizeRawDataset(datasetId);

  let readyStatus = "";
  for (let i = 0; i < 12; i++) {
    const st = await apiJson<{ status: string }>(`/api/v1/datasets/${datasetId}/status`);
    readyStatus = st.status;
    console.log(`[DATASET STATUS] ${datasetId}: ${st.status}`);
    if (st.status === "succeeded" || st.status === "completed" || st.status === "ready") break;
    if (st.status === "failed" || st.status === "error") {
      throw new Error(`Dataset processing failed for ${datasetId}`);
    }
    await new Promise((r) => setTimeout(r, 3000));
  }

  if (readyStatus !== "succeeded" && readyStatus !== "completed" && readyStatus !== "ready") {
    console.log(`[WAIT] Dataset ${datasetId} is still "${readyStatus}". Re-run --train once it reports "ready" or "succeeded".`);
    return;
  }

  const run = await apiJson<{
    id?: string;
    run_id?: string;
    experiment_id?: string;
    status?: string;
  }>("/api/v1/autoscientist", {
    method: "POST",
    body: JSON.stringify({
      dataset_id: datasetId,
      model: BASE_MODEL,
      max_iterations: 2,
    }),
  });

  const runId = run.id ?? run.run_id ?? run.experiment_id;
  if (!runId) {
    throw new Error(`Unexpected AutoScientist response (no run id): ${JSON.stringify(run)}`);
  }

  saveState({ ...state, uploadedDatasetId: datasetId, runId, baseModel: BASE_MODEL });
  console.log(`[AUTOSCIENTIST STARTED] runId=${runId} model=${BASE_MODEL} status=${run.status ?? "submitted"}`);
}

async function checkAndDownload(): Promise<void> {
  const state = loadState();
  if (!state.runId) throw new Error("No runId in autoscientist-state.json. Run with --train first.");

  const run = await apiJson<{ id?: string; status: string; download_available?: boolean; error?: unknown }>(
    `/api/v1/autoscientist/${state.runId}`
  );
  console.log(`[AUTOSCIENTIST] runId=${state.runId} status=${run.status} download_available=${run.download_available}`);

  if (run.status !== "succeeded" || !run.download_available) return;

  const dl = await fetch(`${BASE_URL}/api/v1/autoscientist/${state.runId}/download`, {
    headers: { Authorization: `Bearer ${API_KEY}` },
  });
  if (!dl.ok) throw new Error(`Download failed (${dl.status}): ${await dl.text()}`);

  const buf = Buffer.from(await dl.arrayBuffer());
  writeFileSync(CHECKPOINT_TGZ, buf);
  mkdirSync(CHECKPOINT_DIR, { recursive: true });
  execFileSync("tar", ["-xzf", CHECKPOINT_TGZ, "-C", CHECKPOINT_DIR], { stdio: "inherit" });
  console.log(`[EXTRACTED] Checkpoint unpacked to ${CHECKPOINT_DIR}`);
}

if (process.argv.includes("--upload")) {
  await uploadTrainDataset();
} else if (process.argv.includes("--train")) {
  await startTraining();
} else {
  await checkAndDownload();
}
