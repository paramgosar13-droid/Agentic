# Vyapar Ledger — Smart Autonomous Inventory & Owner's Second Brain (INR)

An INR-only (`₹`) autonomous inventory management and decision-learning workspace for Indian retail and wholesale businesses, powered by **deterministic local SQLite adaptation (`<5 ms`)** and **Adaption AI** (Invent dataset generation, AutoScientist fine-tuning, and Adaption Stack inference with `agentic_memory`).

---

## Core Architecture

1. **Messy CSV / JSON Ingestion & AI Column Mapping ([`dataset-ingestor.ts`](src/engines/dataset-ingestor.ts), [`canonical.ts`](src/types/canonical.ts))**
   - Normalizes heterogeneous store exports into a strict **10-field INR canonical schema** (`sku`, `name`, `saleDate`, `unitsSold`, `currentStockUnits`, `unitCostINR`, `sellingPriceINR`, `leadTimeDays`, `safetyBufferDays`, `supplierId`).
   - Uses a two-stage funnel: instant dictionary matching for standard English POS columns, falling back to Adaption AI (`stack/smart-inventory-brain`) for unseen or Hinglish headers (e.g., `Maal_Ka_Naam`, `Khareed_Bhav`, `Vyapari_ID`), plus user override dropdowns before SQLite import.
   - Rejects `$` / `USD` values strictly and strips `₹`, `INR`, `Rs.` formatting cleanly.

2. **Demand Regimes, Weekday Seasonality & Walk-Forward Calibration ([`adaptationengine.ts`](src/engines/adaptationengine.ts), [`database.ts`](src/db/database.ts))**
   - **Z-Score Regime Detection:** Classifies every SKU as `SURGING`, `DECAYING`, `STABLE`, `VOLATILE`, or `DORMANT`.
   - **7-Day UTC Seasonality (`[Sun..Sat]`):** Shrinkage-regularized (`>= 14` days history gate, normalized mean `1.000`).
   - **Walk-Forward EMA & Safety Stock:** Fits `learnedAlpha`, `biasCorrection`, `mape`, `accuracyPercent`, `daysUntilDepletion`, and urgent stockout queues (`stockoutBeforeArrival`).
   - **Live POS Sale Entry (`POST /api/inventory/sale`):** Deducts stock and re-adapts SQLite models in place.

3. **Supplier Ranking & Decision Weight Learning ([`decisionweights.ts`](src/engines/decisionweights.ts), [`weights-routes.ts`](src/server/weights-routes.ts))**
   - Ranks competing Indian wholesale quotes across `[costWeight, speedWeight, reliabilityWeight]` with temporary surge-speed boosts for urgent SKUs.
   - Persists preference shifts directly to SQLite from owner **Approve** / **Reject** feedback (`POST /api/restock/feedback`) and manual slider normalization (`POST /api/weights/update`).
   - Enriches recommendations with Adaption AI INR restock briefings (`POST /api/restock/explain`).

4. **Grounded Owner's Second Brain ([`brain-routes.ts`](src/server/brain-routes.ts), [`adaption-client.ts`](src/engines/adaption-client.ts))**
   - Answers open English and Hinglish business queries (`POST /api/brain/ask`) over a pre-computed, verified SQLite `STORE_SNAPSHOT` (per-SKU INR margins, daily/historical revenue, profit, weekday peaks, depletion horizon, and wholesale supplier quotes) with zero silent fallbacks.
   - Extracts and persists recurring owner rules (`owner_habits` table in SQLite + Adaption Stack `agentic_memory: true`).

5. **4-Tab Editorial Web UI ([`ui.html`](src/server/ui.html))**
   - **01 Upload & AI Map:** Sample quick-loaders (`Dataset A/B/C`), file upload/paste, mapping override selectors, and responsive INR preview table.
   - **02 Demand & Seasonality:** Urgent queue, SKU inspector, 7-day seasonality bars, historical sparkline, 7-day forecast, and live POS sale simulation.
   - **03 Restock & Weights:** `[Cost, Speed, Reliability]` sliders, editable wholesale quotes, Adaption AI briefing, and Approve/Reject learning loop.
   - **04 Owner's Second Brain:** Hinglish/English ledger Q&A and remembered business habits viewer.

---

## Quick Start

### Prerequisites
- Node.js `>= 24.0.0` (uses built-in `node:sqlite`)
- An Adaption Labs API key in `.env`

### Setup & Run
```bash
npm install
cp .env.example .env
# Add your ADAPTION_API_KEY and ADAPTION_STACK_MODEL in .env
npm run dev
```

Open **`http://localhost:3000`** in your browser.

### Environment Variables (`.env.example`)
| Variable | Purpose |
|---|---|
| `PORT` | Server port (defaults to `3000`) |
| `ADAPTION_API_KEY` | Adaption Labs API key (required for Invent, AutoScientist, and Stack inference) |
| `ADAPTION_BASE_URL` | Adaption API base URL (`https://api.prod.adaptionlabs.ai`) |
| `ADAPTION_STACK_MODEL` | Live Adaption Stack model identifier (e.g., `stack/smart-inventory-brain`) |
| `HF_API_TOKEN` / `HF_ENDPOINT_URL` / `HF_MODEL_NAME` | Optional Tier-1 Hugging Face Dedicated Endpoint overrides (unused when running 100% on Adaption AI) |

---

## Key API Endpoints

- `GET /` — Serves the 4-tab web workspace (`ui.html`)
- `GET /api/health` — SQLite readiness, loaded store name, SKU count, and AI key status
- `GET /api/samples/:name` — Built-in sample CSVs (`a` Clean 45d Café, `b` Messy Hinglish, `c` Sparse Partial)
- `POST /api/dataset/preview` & `POST /api/dataset/import` — Column mapping, INR normalization, and SQLite load
- `GET /api/adaptation/models`, `GET /api/inventory/alerts`, `GET /api/inventory/items`, `GET /api/dataset/sales` — Adapted demand models, alerts, and sales history
- `POST /api/inventory/sale` & `POST /api/inventory/reset` — Record live POS sale or reset store inventory (preserving learned weights)
- `GET /api/weights`, `POST /api/weights/update`, `POST /api/restock/recommend`, `POST /api/restock/explain`, `POST /api/restock/feedback` — Weight persistence, ranking, AI briefing, and feedback learning
- `POST /api/brain/ask`, `GET /api/brain/habits` — Grounded English/Hinglish Second Brain Q&A and SQLite habit memory

---

## Verification & Adaption AI Evaluation

- **Typecheck & Build:** `npm run typecheck` and `npm run build` (`tsc`) pass with `0` errors.
- **Engine & Dataset Checks:**
  - `npm run test:person2` — Canonical CSV/JSON ingestion, INR validation, Hinglish override & edge cases passed.
  - `npx tsx scripts/test-person3.ts` — Surge speed-boost and feedback weight shift checks passed.
  - `npx tsx scripts/run-datasets.ts` — 45-day adaptation invariants (`6/6`) passed.
- **AutoScientist Fine-Tuning (`togethercomputer/Qwen3.5-4B`, `1,285` train pairs):**
  - Training loss: `0.7729` (step 1) → `0.4680` (step 66); validation `eval_loss` improved across all 5 checkpoints (`0.5703` → `0.4966`), LoRA checkpoint downloaded locally.
- **Unseen Holdout Benchmark (`eval-holdout.ts` / 60 holdout samples on live Adaption Stack):**
  - `restock_brief`: `19/19` JSON valid, `19/19` (**100%**) exact winner/units/INR match
  - `csv_map`: `18/18` JSON valid, `17/18` (**94%**) exact 10-column match
  - `owner_query` (classifier): `23/23` JSON valid, **`23/23` (100%) intent accuracy**, **`21/23` (91%) exact intent + urgency match** (improved from `78%` via explicit classification boundary rules)
