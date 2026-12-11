import { mkdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const SAMPLES_DIR = resolve(process.cwd(), "samples");
mkdirSync(SAMPLES_DIR, { recursive: true });

function formatISODateUTC(baseDate: Date, offsetDays: number): string {
  const d = new Date(Date.UTC(baseDate.getUTCFullYear(), baseDate.getUTCMonth(), baseDate.getUTCDate() + offsetDays));
  return d.toISOString().slice(0, 10);
}

function getUtcWeekday(isoDate: string): number {
  const [y, m, d] = isoDate.split("-").map(Number);
  return new Date(Date.UTC(y!, m! - 1, d!)).getUTCDay(); // 0=Sun..6=Sat
}

/**
 * Dataset A: 45-Day Indian Cafe/Retail POS (Clean Canonical Headers, INR)
 * Edge cases covered:
 * - Sat/Sun weekend demand spikes (~2x) for UTC weekday seasonality
 * - Zero-sale store-open days (rows omitted for slow SKUs on days other SKUs sold)
 * - Same-day duplicate POS transactions (morning + evening bills for CHAI-001)
 * - STABLE -> SURGING regime shift (CHAI-001 days 38..45) with low stock
 * - DECAYING / DORMANT regime shift (SYRP-005)
 * - One-off corporate bulk outlier spike on COFF-002 (tests mu + 2.5*sigma cap)
 */
function generateDatasetA(): string {
  const headers = [
    "sku",
    "name",
    "saleDate",
    "unitsSold",
    "currentStockUnits",
    "unitCostINR",
    "sellingPriceINR",
    "leadTimeDays",
    "safetyBufferDays",
    "supplierId",
  ];

  const rows: string[] = [headers.join(",")];
  const start = new Date(Date.UTC(2026, 9, 25)); // 2026-10-25 -> ~45 days up to Dec 2026

  const skus = [
    { sku: "CHAI-001", name: "Masala Chai Premix (500g)", cost: 145, price: 240, lead: 4, buf: 2, sup: "SUP-CHAI", stock: 22 },
    { sku: "COFF-002", name: "South Indian Filter Coffee (500g)", cost: 210, price: 360, lead: 5, buf: 2, sup: "SUP-COFF", stock: 68 },
    { sku: "BISC-003", name: "Irani Osmania Biscuits (Box)", cost: 55, price: 110, lead: 3, buf: 1, sup: "SUP-BAKERY", stock: 190 },
    { sku: "OATM-004", name: "Barista Oat Milk (1L)", cost: 165, price: 280, lead: 6, buf: 2, sup: "SUP-DAIRY", stock: 18 },
    { sku: "SYRP-005", name: "Roasted Hazelnut Syrup (750ml)", cost: 340, price: 590, lead: 7, buf: 3, sup: "SUP-SYRUP", stock: 42 },
  ];

  for (let day = 0; day < 45; day++) {
    const date = formatISODateUTC(start, day);
    const weekday = getUtcWeekday(date);
    const isWeekend = weekday === 0 || weekday === 6;
    const weekendMult = isWeekend ? 2.0 : 1.0;

    for (const item of skus) {
      let units = 0;

      if (item.sku === "CHAI-001") {
        // Days 0..36 STABLE (~10/day), Days 37..44 SURGING (~28-34/day)
        const base = day >= 37 ? 28 + (day % 4) * 2 : 9 + (day % 3);
        units = Math.round(base * (isWeekend ? 1.6 : 1.0));

        // Same-day split transaction edge case on every 5th day
        if (day % 5 === 0) {
          const morning = Math.floor(units * 0.4);
          const evening = units - morning;
          rows.push(
            [item.sku, item.name, date, morning, item.stock, item.cost, item.price, item.lead, item.buf, item.sup].join(",")
          );
          rows.push(
            [item.sku, item.name, date, evening, item.stock, item.cost, item.price, item.lead, item.buf, item.sup].join(",")
          );
          continue;
        }
      } else if (item.sku === "COFF-002") {
        // Volatile with 1 huge corporate bulk spike on day 20 (tests outlier cap)
        if (day === 20) {
          units = 85;
        } else {
          units = Math.round((7 + ((day * 3) % 7)) * weekendMult);
        }
      } else if (item.sku === "BISC-003") {
        // Very steady baseline + clear weekend bump
        units = Math.round((12 + (day % 2)) * weekendMult);
      } else if (item.sku === "OATM-004") {
        // Zero-sale store-open days: skip every 3rd day completely
        if (day % 3 === 0) continue;
        units = Math.round((4 + (day % 3)) * weekendMult);
      } else if (item.sku === "SYRP-005") {
        // Decaying -> Dormant in last 12 days (zero sales)
        if (day >= 33) continue;
        units = Math.max(1, Math.round((6 - Math.floor(day / 7)) * (isWeekend ? 1.5 : 1)));
      }

      rows.push(
        [item.sku, item.name, date, units, item.stock, item.cost, item.price, item.lead, item.buf, item.sup].join(",")
      );
    }
  }

  return rows.join("\n") + "\n";
}

/**
 * Dataset B: Messy Hinglish Tally/Vyapar/Excel Export (INR)
 * Edge cases covered:
 * - UTF-8 BOM prefix (\uFEFF)
 * - Unrecognized Hinglish column names requiring Adaption AI mapping
 * - Quoted INR amounts with commas & symbols ("₹1,250.00", "Rs. 480", "INR 95")
 * - Quoted commas & escaped "" double quotes inside product names
 * - Mixed DD/MM/YYYY and DD-MM-YYYY date formats
 * - Same-day duplicate rows for the same SKU
 */
function generateDatasetB(): string {
  const bom = "\uFEFF";
  const headers = [
    "Item_Code",
    "Maal_Ka_Naam",
    "Bill_Tarikh",
    "Bikri_Qty",
    "Godaam_Bacha_Stock",
    "Khareed_Bhav",
    "Bechne_Ka_MRP",
    "Aane_Me_Din",
    "Suraksha_Din",
    "Vyapari_ID",
  ];

  const dataRows = [
    [
      "KIR-101",
      '"Assam Gold Chai, ""Kadak"" Blend (1kg)"',
      "01/12/2026",
      "14",
      "18",
      '"₹320.00"',
      '"₹480.00"',
      "3",
      "2",
      "VYAPARI-NORTH",
    ],
    [
      "KIR-101",
      '"Assam Gold Chai, ""Kadak"" Blend (1kg)"',
      "01-12-2026",
      "6",
      "18",
      '"Rs. 320"',
      '"Rs. 480"',
      "3",
      "2",
      "VYAPARI-NORTH",
    ],
    [
      "KIR-102",
      '"Fortune Kachi Ghani Mustard Oil, 5L Jar"',
      "02/12/2026",
      "9",
      "11",
      '"₹780.50"',
      '"₹945.00"',
      "5",
      "2",
      "VYAPARI-OIL",
    ],
    [
      "PHR-201",
      '"Dolo 650mg Strip, ""15 Tabs"""',
      "03-12-2026",
      "42",
      "25",
      '"INR 21"',
      '"INR 34"',
      "2",
      "1",
      "MED-EXPRESS",
    ],
    [
      "ELC-301",
      '"boAt Type-C Braided Cable, 1.5m"',
      "04/12/2026",
      "11",
      "9",
      '"₹1,250.00"',
      '"₹1,799.00"',
      "6",
      "2",
      "TECH-BAZAAR",
    ],
    [
      "KIR-103",
      '"Amul Taaza Milk, 1L Tetrapack"',
      "05/12/2026",
      "35",
      "14",
      '"₹58"',
      '"₹72"',
      "1",
      "1",
      "DAIRY-DIRECT",
    ],
  ];

  return bom + headers.join(",") + "\n" + dataRows.map((r) => r.join(",")).join("\n") + "\n";
}

/**
 * Dataset C: Sparse Sheet Missing 6 of the 10 Canonical Columns (INR)
 * Present: Product_Title, Sold_Today, Stock_Left, MRP
 * Missing: sku, saleDate, unitCostINR, leadTimeDays, safetyBufferDays, supplierId
 * Edge cases covered:
 * - Tests how AI maps available columns to canonical fields and returns `null` for missing ones
 * - Tests deterministic fallbacks & explicit preview warnings (generated SKU, estimated 0.65*MRP cost, default leadTime=5)
 * - Tests < 14 day gate (seasonality locked flat [1,1,1,1,1,1,1])
 * - Includes 1 blank row and 0-sold item
 */
function generateDatasetC(): string {
  const headers = ["Product_Title", "Sold_Today", "Stock_Left", "MRP"];
  const rows = [
    ['"Cold Brew Bottle 250ml"', "18", "7", '"₹140"'],
    ['"Paneer Tikka Sandwich"', "12", "5", '"Rs. 160"'],
    ['"Classic Masala Bun"', "0", "30", '"₹45"'],
    ["", "", "", ""], // empty row edge case
    ['"Belgian Dark Hot Chocolate"', "9", "4", '"₹220"'],
  ];

  return headers.join(",") + "\n" + rows.map((r) => r.join(",")).join("\n") + "\n";
}

writeFileSync(resolve(SAMPLES_DIR, "dataset_a_cafe_retail_45d.csv"), generateDatasetA(), "utf8");
writeFileSync(resolve(SAMPLES_DIR, "dataset_b_messy_hinglish.csv"), generateDatasetB(), "utf8");
writeFileSync(resolve(SAMPLES_DIR, "dataset_c_sparse_missing_cols.csv"), generateDatasetC(), "utf8");

console.log("Generated 3 INR test datasets in ./samples/:");
console.log(" - dataset_a_cafe_retail_45d.csv");
console.log(" - dataset_b_messy_hinglish.csv");
console.log(" - dataset_c_sparse_missing_cols.csv");
