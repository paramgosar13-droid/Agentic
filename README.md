# Vyapar Ledger — Smart Inventory & Owner's Second Brain

An autonomous inventory, restock, and budget planning workspace for Indian retail and wholesale businesses (`INR / ₹` only). Powered by **deterministic local SQLite math**, **Dynamic Programming + LinUCB optimization**, and **Adaption AI** for Hinglish column mapping, restock briefings, and grounded store Q&A.

- **Live Website:** https://vyapar-ledger.onrender.com/
- **No Database Install Needed:** Uses Node.js built-in `node:sqlite` (`>= 24.0.0`).
- **Works With or Without AI Keys:** Demand forecasting, supplier ranking, Budget Planner, and Smart Advisor run 100% locally; adding `ADAPTION_API_KEY` enables live AI Hinglish mapping and Second Brain answers.

---

## How to Use the Website (6-Step Walkthrough)

Open the live link (or `http://localhost:3000` locally) and follow tabs **01 → 06** from left to right:

### `01` Upload Dataset
1. **Quick start:** Click one of the built-in sample buttons (**Dataset A — Cafe** for a full 45-day store, **Dataset B — Hinglish** for messy Hinglish headers, or **Dataset C — Sparse Dataset** for minimal 4-column data), or upload/paste your own `.csv` / `.json` file.
2. **Enter Store Name & Preview:** Click **Preview Dataset** to auto-map headers into the canonical 10-column INR ledger (and optionally tweak any column dropdowns).
3. **Import:** Pick **Replace current store** (fresh start) or **Add / merge into store**, then click **Confirm**.

### `02` Demand Planning
- Review **Need Order Soon**, **Healthy**, and **Dormant** SKU counts at a glance.
- Pick any SKU in the inspector to see its **demand regime** (`SURGING`, `STABLE`, `VOLATILE`, `DECAYING`, or `DORMANT`), **weekday seasonality chart**, and **7-day forecast**.
- Try **Record Live POS Sale** to log units sold today — SQLite deducts stock and re-adapts demand predictions immediately.

### `03` Restock
- Set your store priorities using the **Price / Speed / Reliability** sliders and edit competing supplier quotes (`Unit Cost INR`, `Lead Time`, `Reliability`).
- Click **Rank Suppliers & Get AI Briefing** to see the #1 supplier, order quantity, INR total, and plain-English explanation.
- Click **Send Reorder on WhatsApp** to open a pre-filled reorder message, or click **Approve / Reject** on any supplier row so the app learns your future weights.

### `04` Ask Away (Owner's Second Brain)
- Ask open questions in English or Hinglish using the quick prompt chips or your own text (for example: *"Mera sabse acha hero item konsa hai?"* or *"Which items will stock out in the next 7 days?"*).
- Type rules starting with **"Remember..."** or **"Prefer..."** to save persistent store preferences in SQLite (`Saved Store Preferences`) and Adaption Stack memory.

### `05` Budget Planner (Dynamic Programming)
- Enter today's available **Cash Limit (`₹`)** or click **25% / 50% / 75% / 100%** to allocate limited cash across restocks.
- The 2D Multi-Choice Knapsack DP solver chooses exact order quantities and switches suppliers where helpful to protect maximum gross profit without ever exceeding your cash cap.

### `06` Smart Advisor (Gated LinUCB RL)
- **Safety Gate:** Automatically stays in **Standard Rules** on small stores and unlocks once your store has enough sales history (`>= 150` sales rows and `>= 30` days with at least one eligible priced SKU having `>= 20` sales rows).
- Load **Dataset A — Cafe** in Tab `01`, open Tab `06`, and click **Learn From Store History** to train on past P&L outcomes, then log **Stocked Right**, **Bought Too Much**, or **Ran Out** to refine recommendations online.

---

## Run Locally (Developer Setup)

### Prerequisites
- **Node.js `>= 24.0.0`** (required for built-in `node:sqlite` and `process.loadEnvFile`)

### Quick Start
```bash
npm install
cp .env.example .env   # Windows PowerShell: Copy-Item .env.example .env
# Optional: add ADAPTION_API_KEY and ADAPTION_STACK_MODEL in .env
npm run dev
```

Open **`http://localhost:3000`** in your browser.

For production build and start:
```bash
npm run build
npm start
```

### Environment Variables (`.env.example`)
| Variable | Purpose |
|---|---|
| `PORT` | HTTP server port (defaults to `3000`) |
| `ADAPTION_API_KEY` | Optional Adaption Labs API key for live Hinglish mapping, Second Brain Q&A, and restock briefings |
| `ADAPTION_BASE_URL` | Adaption API base URL (defaults to `https://api.prod.adaptionlabs.ai`) |
| `ADAPTION_STACK_MODEL` | Live Adaption Stack model ID (e.g. `stack/smart-inventory-brain`) for `agentic_memory` |
| `HF_API_TOKEN` / `HF_ENDPOINT_URL` / `HF_MODEL_NAME` | Optional Hugging Face Dedicated Endpoint overrides (Tier 1 before Adaption API) |

---

## Architecture & Files

- **Ingestion & Canonical Schema ([`dataset-ingestor.ts`](src/engines/dataset-ingestor.ts), [`canonical.ts`](src/types/canonical.ts)):** Normalizes CSV/JSON uploads into 10 canonical INR fields (`sku`, `name`, `saleDate`, `unitsSold`, `currentStockUnits`, `unitCostINR`, `sellingPriceINR`, `leadTimeDays`, `safetyBufferDays`, `supplierId`), rejects USD/non-INR data, and applies documented defaults with warnings when optional columns are missing.
- **SQLite Storage ([`database.ts`](src/db/database.ts), [`weights-repo.ts`](src/db/weights-repo.ts), [`rl-repo.ts`](src/db/rl-repo.ts)):** Stores `inventory_items`, `sales_history`, `dataset_imports`, `sku_adaptation_models`, `store_meta`, `owner_habits`, `supplier_decision_weights`, and RL bandit tables (`rl_bandit_arms`, `rl_feedback_events`, `rl_training_runs`) in WAL mode with foreign keys enabled.
- **Adaptation & Optimization Engines ([`adaptationengine.ts`](src/engines/adaptationengine.ts), [`decisionweights.ts`](src/engines/decisionweights.ts), [`dp-allocator.ts`](src/engines/dp-allocator.ts), [`linucb-rl.ts`](src/engines/linucb-rl.ts)):** Z-score regime classification, 7-day UTC seasonality, walk-forward EMA calibration, weighted supplier ranking + WhatsApp links, 2D knapsack budget optimization, and gated 6-feature LinUCB contextual bandit learning.
- **API & Web UI ([`app.ts`](src/server/app.ts), [`weights-routes.ts`](src/server/weights-routes.ts), [`brain-routes.ts`](src/server/brain-routes.ts), [`optimizer-routes.ts`](src/server/optimizer-routes.ts), [`ui.html`](src/server/ui.html)):** Express server + 6-tab single-page dashboard.

---

## Key API Endpoints

- `GET /` — Serves the 6-tab web workspace ([`ui.html`](src/server/ui.html))
- `GET /api/health` — SQLite readiness, store name, SKU count, and AI key/stack status
- `GET /api/samples/:name` — Built-in sample CSVs (`a`, `b`, `c`)
- `POST /api/dataset/preview` & `POST /api/dataset/import` — Column mapping, INR validation, and SQLite import
- `GET /api/adaptation/models`, `GET /api/inventory/alerts`, `GET /api/inventory/items`, `GET /api/dataset/sales` — Adapted demand models, alerts, items, and sales history
- `POST /api/inventory/sale` & `POST /api/inventory/reset` — Record live POS sale or reset store data (preserving supplier decision weights)
- `GET /api/weights`, `POST /api/weights/update`, `GET /api/restock/quotes/:sku`, `POST /api/restock/recommend`, `POST /api/restock/explain`, `POST /api/restock/feedback` — Supplier weights, quotes, rankings, AI briefing, and approval learning
- `POST /api/brain/ask`, `GET /api/brain/habits` — Grounded English/Hinglish Q&A and saved store preferences
- `POST /api/optimizer/dp` — Cash-constrained 2D Knapsack DP restock plan
- `GET /api/optimizer/rl/status`, `POST /api/optimizer/rl/train`, `POST /api/optimizer/rl/feedback`, `POST /api/optimizer/rl/reset` — Smart Advisor (LinUCB RL) gate, training, online outcomes, and reset

---

## Verification & Model Benchmarks

Run all checks locally:
```bash
npm run typecheck
npm run build
npm run test:person2
npm run test:brain
npm run test:dp
npm run test:rl
npx tsx scripts/test-person3.ts
npx tsx scripts/run-datasets.ts
```

### AutoScientist & Holdout Evaluation
- **AutoScientist Fine-Tuning (`togethercomputer/Qwen3.5-4B`, `1,285` train pairs):** Training loss `0.7729` (step 1) → `0.4680` (step 66); validation `eval_loss` improved across all 5 checkpoints (`0.5703` → `0.4966`).
- **Unseen Holdout Benchmark (`eval-holdout.ts` / 60 holdout samples on live Adaption Stack):**
  - `restock_brief`: `19/19` JSON valid, `19/19` (**100%**) exact winner/units/INR match
  - `csv_map`: `18/18` JSON valid, `17/18` (**94%**) exact 10-column match
  - `owner_query`: `23/23` JSON valid, **`23/23` (100%)** intent accuracy, **`21/23` (91%)** exact intent + urgency match
