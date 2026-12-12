/**
 * Offline verification for AdaptionClient, brain-routes, shared rankingCache,
 * quote validation on /explain, Devanagari SKU matching, duplicate header disambiguation,
 * owner_habits cleanup on store switch, and UI/sample serving.
 *
 * Run: npm run test:brain
 */
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { z } from "zod";
import { AdaptionClient, adaptionClient, extractJsonObject } from "../src/engines/adaption-client.js";
import { DatasetIngestorEngine } from "../src/engines/dataset-ingestor.js";
import { createApp } from "../src/server/app.js";

const datasetA = readFileSync(resolve(process.cwd(), "samples/dataset_a_cafe_retail_45d.csv"), "utf8");

async function main(): Promise<void> {
  // 1. extractJsonObject handles <think> blocks and markdown fences
  const rawThought = '<think>reasoning...</think>\n```json\n{"ok":true,"n":7}\n```';
  assert.deepEqual(JSON.parse(extractJsonObject(rawThought)), { ok: true, n: 7 });

  // 2. Duplicate CSV header collision check: ["Price", "Price", "Price (2)"]
  const ingestor = new DatasetIngestorEngine();
  const dupPrev = await ingestor.preview({
    csvText: "sku,name,Price,Price,Price (2),unitsSold,currentStockUnits\nS1,Tea,10,20,30,1,5",
  });
  assert.equal(new Set(dupPrev.headers).size, 7, "Disambiguated CSV headers must all be unique");

  // 3. AdaptionClient 3-tier fallback & deterministic winner lock (with mocked fetch)
  const stackClient = new AdaptionClient({ adaptionApiKey: "k", adaptionModel: "stack/smart-inventory-brain" });
  assert.equal(stackClient.getStatus().stackConfigured, true);

  const origFetch = globalThis.fetch;
  try {
    const calls: string[] = [];
    globalThis.fetch = (async (input: string | URL | Request) => {
      const url = String(input);
      calls.push(url);
      if (url.includes("hf.example")) return new Response("down", { status: 500 });
      return new Response(JSON.stringify({ output_text: JSON.stringify({ ok: true }) }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }) as typeof fetch;

    const tiered = new AdaptionClient({
      hfEndpointUrl: "https://hf.example",
      hfApiToken: "tok",
      adaptionApiKey: "adp",
      adaptionBaseUrl: "https://adp.example",
      adaptionModel: "stack/demo",
    });
    const res = await tiered.generateJson("test", z.object({ ok: z.boolean() }));
    assert.equal(res?.provider, "adaption");
    assert.ok(calls.some((u) => u.includes("hf.example")));

    globalThis.fetch = (async () =>
      new Response(
        JSON.stringify({
          output_text: JSON.stringify({
            recommendedSupplierId: "WRONG-SUP",
            orderUnits: 999,
            estimatedTotalINR: 999999,
            confidenceReason: "fake",
            ownerBriefing: "fake briefing",
          }),
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      )) as typeof fetch;

    const badBrief = await stackClient.generateOwnerBriefing({
      sku: "S1",
      name: "Chai",
      currentStockUnits: 5,
      daysUntilDepletion: 1,
      regime: "SURGING",
      recommendedUnits: 40,
      weights: { costWeight: 0.34, speedWeight: 0.33, reliabilityWeight: 0.33 },
      rankedSuppliers: [
        { supplierId: "REAL-SUP", name: "Real Vendor", unitCostINR: 100, leadTimeDays: 2, reliabilityRating: 0.95, score: 0.9 },
      ],
    });
    assert.equal(badBrief, null, "Hallucinated recommendedSupplierId must be rejected");
  } finally {
    globalThis.fetch = origFetch;
  }

  // 4. Server routes: UI, samples, /api/restock/quotes/:sku, quote validation on /explain, shared rankingCache, /api/brain/ask
  const tempDir = mkdtempSync(join(tmpdir(), "smart-inv-brain-"));
  const { app, db } = createApp({ dbPath: join(tempDir, "brain.db") });
  const server = await new Promise<ReturnType<typeof app.listen>>((resolveListen) => {
    const s = app.listen(0, () => resolveListen(s));
  });

  try {
    const port = (server.address() as AddressInfo).port;
    const base = `http://127.0.0.1:${port}`;

    const uiResp = await fetch(`${base}/`);
    assert.equal(uiResp.status, 200);
    const uiHtml = await uiResp.text();
    assert.ok(uiHtml.includes("Vyapar Ledger"));
    assert.ok(uiHtml.includes("* 100"), "MAPE x 100 fix must be present in ui.html");
    const htmlIds = new Set([...uiHtml.matchAll(/\bid=["']([^"']+)["']/g)].map((m) => m[1]));
    const missingDomIds = [
      ...new Set([...uiHtml.matchAll(/getElementById\(["']([^"']+)["']\)/g)].map((m) => m[1])),
    ].filter((id) => !htmlIds.has(id));
    assert.deepEqual(missingDomIds, [], `ui.html references missing DOM IDs: ${missingDomIds.join(", ")}`);

    const sampleA = await fetch(`${base}/api/samples/a`);
    assert.equal(sampleA.status, 200);
    assert.ok(((await sampleA.json()) as { csvText: string }).csvText.includes("CHAI-001"));

    await fetch(`${base}/api/dataset/import`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ csvText: datasetA, businessName: "Store One", replaceExisting: true }),
    });

    const quotesRes = await fetch(`${base}/api/restock/quotes/CHAI-001`);
    assert.equal(quotesRes.status, 200);
    const quotesData = (await quotesRes.json()) as { quotes: Array<{ supplierId: string }> };
    assert.ok(quotesData.quotes.some((q) => q.supplierId === "SUP-CHAI"));

    // /api/restock/explain rejects invalid quotes with 400
    const badExplain = await fetch(`${base}/api/restock/explain`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sku: "CHAI-001",
        quotes: [{ supplierId: "BAD", unitCostINR: -5, leadTimeDays: 0, reliabilityRating: 0.9 }],
      }),
    });
    assert.equal(badExplain.status, 400);

    // /api/restock/explain -> /api/restock/feedback WITHOUT resending quotes (tests shared rankingCache)
    const expRes = await fetch(`${base}/api/restock/explain`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sku: "CHAI-001" }),
    });
    assert.equal(expRes.status, 200);

    const fbRes = await fetch(`${base}/api/restock/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sku: "CHAI-001", action: "APPROVE", chosenSupplierId: "SUP-CHEAP" }),
    });
    const fbJson = (await fbRes.json()) as { note?: string; feedbackCount: number };
    assert.equal(fbJson.note, undefined, "Shared rankingCache must let /feedback find supplier from /explain");
    assert.equal(fbJson.feedbackCount, 1);

    // /api/brain/ask returns 503 when unconfigured
    const origIsCfg = adaptionClient.isConfigured.bind(adaptionClient);
    (adaptionClient as unknown as { isConfigured: () => boolean }).isConfigured = () => false;
    const uncfgRes = await fetch(`${base}/api/brain/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: "Which items stock out?" }),
    });
    assert.equal(uncfgRes.status, 503);

    // Devanagari SKU matching + habit cleanup when switching stores
    await fetch(`${base}/api/dataset/import`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        data: [
          { sku: "DEV-1", name: "मसाला चाय", saleDate: "2026-12-08", unitsSold: 5, currentStockUnits: 40, unitCostINR: 50, sellingPriceINR: 80, leadTimeDays: 3, safetyBufferDays: 1, supplierId: "S-1" },
        ],
        businessName: "Store Two",
        replaceExisting: true,
      }),
    });

    (adaptionClient as unknown as { isConfigured: () => boolean }).isConfigured = () => true;
    const origAnswer = adaptionClient.answerOwnerQuery.bind(adaptionClient);
    (adaptionClient as unknown as { answerOwnerQuery: typeof adaptionClient.answerOwnerQuery }).answerOwnerQuery = async () => ({
      intent: "DEMAND_EXPLANATION",
      targetSkuOrName: "चाय स्टॉक",
      horizonDays: 7,
      urgencyOverride: "NONE",
      rememberedHabitNote: "Always keep 2 days extra chai buffer",
      answer: "मसाला चाय has 40 units in stock.",
    });

    try {
      const askRes = await fetch(`${base}/api/brain/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: "मसाला चाय का स्टॉक बताओ" }),
      });
      assert.equal(askRes.status, 200);
      const askJson = (await askRes.json()) as { data: { targetModel?: { sku: string } } };
      assert.equal(askJson.data.targetModel?.sku, "DEV-1", "Unicode matcher must resolve Devanagari token");

      const habits1 = (await (await fetch(`${base}/api/brain/habits`)).json()) as { habits: string[] };
      assert.equal(habits1.habits.length, 1);

      await fetch(`${base}/api/dataset/import`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ csvText: datasetA, businessName: "Store Three", replaceExisting: true }),
      });
      const habits2 = (await (await fetch(`${base}/api/brain/habits`)).json()) as { habits: string[] };
      assert.equal(habits2.habits.length, 0, "Switching store on replaceExisting: true must clear old owner_habits");
    } finally {
      (adaptionClient as unknown as { isConfigured: () => boolean }).isConfigured = origIsCfg;
      (adaptionClient as unknown as { answerOwnerQuery: typeof adaptionClient.answerOwnerQuery }).answerOwnerQuery = origAnswer;
    }
  } finally {
    await new Promise<void>((resolveClose) => server.close(() => resolveClose()));
    db.close();
    rmSync(tempDir, { recursive: true, force: true });
  }

  console.log("All Brain & AdaptionClient checks passed.");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
