import { existsSync, readFileSync, writeFileSync } from "node:fs";
import net from "node:net";
import { resolve } from "node:path";

net.setDefaultAutoSelectFamily(false);

const ENV_PATH = resolve(process.cwd(), ".env");

function loadDotEnv(): void {
  if (!existsSync(ENV_PATH)) return;
  for (const line of readFileSync(ENV_PATH, "utf8").split(/\r?\n/)) {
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

const STACK_NAME = "Smart Inventory Brain";
const HOSTED_MODEL = "qwen3.8-27b";

interface StackRecord {
  id?: string;
  name?: string;
  model_id?: string;
  slug?: string;
  agentic_memory?: boolean;
}

function upsertEnvVar(key: string, value: string): void {
  if (!existsSync(ENV_PATH)) return;
  const raw = readFileSync(ENV_PATH, "utf8");
  const lines = raw.split(/\r?\n/);
  const idx = lines.findIndex((l) => l.trim().startsWith(`${key}=`));
  if (idx >= 0) {
    lines[idx] = `${key}=${value}`;
  } else {
    lines.push(`${key}=${value}`);
  }
  writeFileSync(ENV_PATH, lines.join("\n").replace(/\n*$/, "\n"), "utf8");
}

async function main(): Promise<void> {
  const listRes = await fetch(`${BASE_URL}/api/v1/stacks`, {
    headers: { Authorization: `Bearer ${API_KEY}` },
  });
  if (!listRes.ok) throw new Error(`GET /api/v1/stacks failed (${listRes.status}): ${await listRes.text()}`);

  const listJson = (await listRes.json()) as { data?: StackRecord[] };
  let stack = listJson.data?.find((s) => s.name === STACK_NAME);

  if (stack) {
    console.log(`[FOUND EXISTING STACK] name="${stack.name}" model_id=${stack.model_id}`);
  } else {
    const createRes = await fetch(`${BASE_URL}/api/v1/stacks`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${API_KEY}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        name: STACK_NAME,
        model: HOSTED_MODEL,
        agentic_memory: true,
      }),
    });
    if (!createRes.ok) {
      throw new Error(`POST /api/v1/stacks failed (${createRes.status}): ${await createRes.text()}`);
    }
    stack = (await createRes.json()) as StackRecord;
    console.log(`[CREATED STACK]`, JSON.stringify(stack));
  }

  const stackModelId = stack.model_id ?? (stack.slug ? `stack/${stack.slug}` : undefined);
  if (!stackModelId) throw new Error(`Stack created but no model_id returned: ${JSON.stringify(stack)}`);

  upsertEnvVar("ADAPTION_STACK_MODEL", stackModelId);
  console.log(`[UPDATED .env] ADAPTION_STACK_MODEL=${stackModelId}`);
}

await main();
