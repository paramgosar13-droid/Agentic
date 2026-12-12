import { createHash } from "node:crypto";
import {
  CANONICAL_FIELDS,
  CanonicalInventoryRowSchema,
  ColumnMappingResponseSchema,
  type CanonicalField,
  type CanonicalInventoryRow,
  type ColumnMappingResponse,
} from "../types/canonical.js";
import type { InventoryItemRecord, SalesHistoryRecord } from "../db/database.js";
import type { SkuInput } from "./adaptationengine.js";

export type AiColumnMapper = (
  headers: string[],
  sampleRows: Record<string, unknown>[]
) => Promise<ColumnMappingResponse | null>;

export interface DatasetIngestOptions {
  csvText?: string;
  data?: unknown;
  currency?: string;
  columnOverrides?: Partial<Record<CanonicalField, string | null>>;
  aiMapper?: AiColumnMapper;
  defaultDate?: string;
}

export interface DatasetPreviewResult {
  headers: string[];
  mapping: Record<CanonicalField, string | null>;
  unmappedHeaders: string[];
  usedAI: boolean;
  detectedDateFormat: "DD/MM/YYYY" | "YYYY-MM-DD" | "DD-MM-YYYY" | "MIXED" | null;
  currency: "INR";
  sourceFormat: "csv" | "json";
  totalRows: number;
  sampleMappedRows: CanonicalInventoryRow[];
  warnings: string[];
}

export interface DatasetIngestResult extends DatasetPreviewResult {
  items: Omit<InventoryItemRecord, "updatedAt">[];
  salesRows: SalesHistoryRecord[];
  skuInputs: SkuInput[];
  initialEmas: Record<string, number>;
  totalRawRows: number;
}

export class IngestorError extends Error {
  readonly statusCode: number;

  constructor(message: string, statusCode = 400) {
    super(message);
    this.name = "IngestorError";
    this.statusCode = statusCode;
  }
}

const DEFAULT_LEAD_TIME_DAYS = 5;
const DEFAULT_SAFETY_BUFFER_DAYS = 2;
const DEFAULT_SUPPLIER_ID = "DEFAULT-SUPPLIER";
const INITIAL_EMA_ALPHA = 0.3;

/**
 * Strict English POS/Shopify/canonical dictionary.
 * Hinglish headers (e.g. Dataset B) are intentionally omitted so Person 1's AI mapper
 * or explicit preview `columnOverrides` handle them.
 */
const DICTIONARY_ALIASES: Record<CanonicalField, readonly string[]> = {
  sku: ["sku", "productsku", "itemsku", "skucode", "productcode", "productid", "barcode"],
  name: ["name", "productname", "producttitle", "itemname", "title", "description", "sku_name"],
  saleDate: ["saledate", "date", "orderdate", "transactiondate", "txndate", "billdate", "invoicedate"],
  unitsSold: ["unitssold", "soldtoday", "qtysold", "quantitysold", "sold", "qty", "quantity", "salesqty"],
  currentStockUnits: [
    "currentstockunits",
    "stockleft",
    "currentstock",
    "closingstock",
    "stock",
    "onhand",
    "qtyonhand",
    "inventory",
    "availableqty",
  ],
  unitCostINR: ["unitcostinr", "unitcost", "costprice", "cost", "purchaseprice", "costinr", "buyprice"],
  sellingPriceINR: [
    "sellingpriceinr",
    "sellingprice",
    "mrp",
    "price",
    "unitprice",
    "retailprice",
    "priceinr",
    "saleprice",
  ],
  leadTimeDays: ["leadtimedays", "leadtime", "deliverydays", "restockdays"],
  safetyBufferDays: ["safetybufferdays", "safetybuffer", "bufferdays", "safetystockdays"],
  supplierId: ["supplierid", "supplier", "vendorid", "vendor", "suppliercode"],
};

function normalizeHeaderKey(header: string): string {
  return header.toLowerCase().replace(/[^a-z0-9]/g, "");
}

function round(value: number, digits = 2): number {
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
}

function slugifySku(name: string): string {
  const normalized = name.trim().toLowerCase();
  const hash = createHash("sha256").update(normalized).digest("hex").slice(0, 6).toUpperCase();
  const slug = name
    .toUpperCase()
    .replace(/[^A-Z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 18)
    .replace(/-+$/, "");
  return slug ? `AUTO-${slug}-${hash}` : `AUTO-SKU-${hash}`;
}

function unwrapJsonPayload(parsed: unknown): Record<string, unknown>[] {
  let rows: unknown = parsed;
  if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
    const obj = parsed as Record<string, unknown>;
    rows = obj.rows ?? obj.data ?? obj.items;
  }
  if (!Array.isArray(rows)) {
    throw new IngestorError("JSON input must be an array or an object with a rows, data, or items array.");
  }
  return rows.map((entry, idx) => {
    if (!entry || typeof entry !== "object" || Array.isArray(entry)) {
      throw new IngestorError(`JSON record at index ${idx} must be an object.`);
    }
    return entry as Record<string, unknown>;
  });
}

export function parseCsvMatrix(csvText: string): string[][] {
  const rows: string[][] = [];
  let currentRow: string[] = [];
  let currentField = "";
  let inQuotes = false;

  for (let i = 0; i < csvText.length; i++) {
    const ch = csvText[i]!;
    if (inQuotes) {
      if (ch === '"') {
        if (csvText[i + 1] === '"') {
          currentField += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        currentField += ch;
      }
      continue;
    }

    if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      currentRow.push(currentField);
      currentField = "";
    } else if (ch === "\r") {
      if (csvText[i + 1] === "\n") i++;
      currentRow.push(currentField);
      rows.push(currentRow);
      currentRow = [];
      currentField = "";
    } else if (ch === "\n") {
      currentRow.push(currentField);
      rows.push(currentRow);
      currentRow = [];
      currentField = "";
    } else {
      currentField += ch;
    }
  }

  if (inQuotes) {
    throw new IngestorError("Malformed CSV: unterminated quoted field.");
  }

  if (currentField.length > 0 || currentRow.length > 0) {
    currentRow.push(currentField);
    rows.push(currentRow);
  }

  return rows;
}

interface ParsedInput {
  sourceFormat: "csv" | "json";
  headers: string[];
  rawRows: Record<string, unknown>[];
  warnings: string[];
}

function parseRawInput(options: DatasetIngestOptions): ParsedInput {
  if (options.currency && options.currency.trim().toUpperCase() !== "INR") {
    throw new IngestorError(`Unsupported currency "${options.currency}". This system supports INR only.`);
  }

  if (options.data !== undefined) {
    const records = unwrapJsonPayload(options.data);
    const warnings: string[] = [];
    const headerSet = new Set<string>();
    const nonEmpty: Record<string, unknown>[] = [];
    let skipped = 0;

    for (const rec of records) {
      const keys = Object.keys(rec);
      const hasAnyValue = keys.some((k) => rec[k] !== null && rec[k] !== undefined && String(rec[k]).trim() !== "");
      if (!hasAnyValue) {
        skipped++;
        continue;
      }
      keys.forEach((k) => headerSet.add(k));
      nonEmpty.push(rec);
    }

    if (skipped > 0) warnings.push(`Skipped ${skipped} blank row(s).`);
    if (nonEmpty.length === 0) throw new IngestorError("Dataset contains no non-empty rows.");

    return {
      sourceFormat: "json",
      headers: [...headerSet],
      rawRows: nonEmpty,
      warnings,
    };
  }

  if (typeof options.csvText !== "string" || options.csvText.trim() === "") {
    throw new IngestorError("Provide either csvText or data to preview or import.");
  }

  const cleanText = options.csvText.replace(/^\uFEFF/, "").trim();
  if (cleanText.startsWith("[") || cleanText.startsWith("{")) {
    try {
      const parsed = JSON.parse(cleanText);
      return parseRawInput({ ...options, data: parsed, csvText: undefined });
    } catch (err) {
      if (err instanceof IngestorError) throw err;
      // Fall through to CSV if text happens to start with '[' or '{' but isn't valid JSON.
    }
  }

  const matrix = parseCsvMatrix(cleanText);
  const nonEmptyRows = matrix.filter((row) => row.some((cell) => cell.trim() !== ""));
  const blankCount = matrix.length - nonEmptyRows.length;

  if (nonEmptyRows.length < 2) {
    throw new IngestorError("CSV must contain a header row and at least one data row.");
  }

  const rawHeaders = nonEmptyRows[0]!.map((h) => h.replace(/^\uFEFF/, "").trim());
  if (rawHeaders.some((h) => h === "")) {
    throw new IngestorError("CSV header row contains an empty column name.");
  }

  const warnings: string[] = [];
  const usedHeaders = new Set<string>();
  const headers = rawHeaders.map((h) => {
    if (!usedHeaders.has(h)) {
      usedHeaders.add(h);
      return h;
    }
    let suffix = 2;
    let renamed = `${h} (${suffix})`;
    while (usedHeaders.has(renamed)) {
      suffix++;
      renamed = `${h} (${suffix})`;
    }
    usedHeaders.add(renamed);
    warnings.push(`Disambiguated duplicate CSV column "${h}" as "${renamed}".`);
    return renamed;
  });

  const rawRows: Record<string, unknown>[] = [];
  for (const cells of nonEmptyRows.slice(1)) {
    const obj: Record<string, unknown> = {};
    for (let c = 0; c < headers.length; c++) {
      obj[headers[c]!] = (cells[c] ?? "").trim();
    }
    rawRows.push(obj);
  }

  if (blankCount > 0) {
    warnings.push(`Skipped ${blankCount} blank row(s).`);
  }

  return {
    sourceFormat: "csv",
    headers,
    rawRows,
    warnings,
  };
}

function parseInrNumber(raw: unknown, fieldName: string): number | null {
  if (raw === null || raw === undefined) return null;
  if (typeof raw === "number") {
    return Number.isFinite(raw) ? raw : null;
  }

  const text = String(raw).trim();
  if (text === "") return null;

  if (/\$|\bUSD\b/i.test(text)) {
    throw new IngestorError(`USD currency marker detected in "${fieldName}" (${text}). Only INR values are supported.`);
  }

  const cleaned = text
    .replace(/₹/g, "")
    .replace(/\b(?:INR|Rs)\b\.?/gi, "")
    .replace(/,/g, "")
    .trim();

  if (cleaned === "") return null;
  const num = Number(cleaned);
  if (!Number.isFinite(num)) {
    throw new IngestorError(`Invalid numeric value "${text}" for field "${fieldName}".`);
  }
  return num;
}

export function isValidUtcDate(year: number, month: number, day: number): boolean {
  if (month < 1 || month > 12 || day < 1 || day > 31) return false;
  const dt = new Date(Date.UTC(year, month - 1, day));
  return (
    dt.getUTCFullYear() === year &&
    dt.getUTCMonth() === month - 1 &&
    dt.getUTCDate() === day
  );
}

function normalizeDateToIso(
  raw: unknown
): { iso: string; format: "YYYY-MM-DD" | "DD/MM/YYYY" | "DD-MM-YYYY" } | null {
  if (raw === null || raw === undefined) return null;
  const text = String(raw).trim();
  if (text === "") return null;

  let match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(text);
  if (match) {
    const y = Number(match[1]);
    const m = Number(match[2]);
    const d = Number(match[3]);
    if (!isValidUtcDate(y, m, d)) {
      throw new IngestorError(`Invalid calendar date "${text}".`);
    }
    return { iso: text, format: "YYYY-MM-DD" };
  }

  match = /^(\d{2})\/(\d{2})\/(\d{4})$/.exec(text);
  if (match) {
    const d = Number(match[1]);
    const m = Number(match[2]);
    const y = Number(match[3]);
    if (!isValidUtcDate(y, m, d)) {
      throw new IngestorError(`Invalid DD/MM/YYYY date "${text}".`);
    }
    return {
      iso: `${String(y).padStart(4, "0")}-${String(m).padStart(2, "0")}-${String(d).padStart(2, "0")}`,
      format: "DD/MM/YYYY",
    };
  }

  match = /^(\d{2})-(\d{2})-(\d{4})$/.exec(text);
  if (match) {
    const d = Number(match[1]);
    const m = Number(match[2]);
    const y = Number(match[3]);
    if (!isValidUtcDate(y, m, d)) {
      throw new IngestorError(`Invalid DD-MM-YYYY date "${text}".`);
    }
    return {
      iso: `${String(y).padStart(4, "0")}-${String(m).padStart(2, "0")}-${String(d).padStart(2, "0")}`,
      format: "DD-MM-YYYY",
    };
  }

  match = /^(\d{4})\/(\d{2})\/(\d{2})$/.exec(text);
  if (match) {
    const y = Number(match[1]);
    const m = Number(match[2]);
    const d = Number(match[3]);
    if (!isValidUtcDate(y, m, d)) {
      throw new IngestorError(`Invalid YYYY/MM/DD date "${text}".`);
    }
    return {
      iso: `${String(y).padStart(4, "0")}-${String(m).padStart(2, "0")}-${String(d).padStart(2, "0")}`,
      format: "YYYY-MM-DD",
    };
  }

  throw new IngestorError(`Unsupported date format "${text}". Expected YYYY-MM-DD, DD/MM/YYYY, or DD-MM-YYYY.`);
}

function computeInitialEma(sales: SalesHistoryRecord[]): number {
  if (sales.length === 0) return 0;
  let ema = sales[0]!.unitsSold;
  for (let i = 1; i < sales.length; i++) {
    ema = INITIAL_EMA_ALPHA * sales[i]!.unitsSold + (1 - INITIAL_EMA_ALPHA) * ema;
  }
  return round(ema, 2);
}

export class DatasetIngestorEngine {
  private async resolveMapping(
    headers: string[],
    rawRows: Record<string, unknown>[],
    options: DatasetIngestOptions,
    warnings: string[]
  ): Promise<{
    mapping: Record<CanonicalField, string | null>;
    unmappedHeaders: string[];
    usedAI: boolean;
    aiDateFormat: "DD/MM/YYYY" | "YYYY-MM-DD" | "DD-MM-YYYY" | null;
  }> {
    const mapping = Object.fromEntries(
      CANONICAL_FIELDS.map((field) => [field, null])
    ) as Record<CanonicalField, string | null>;

    const usedHeader = new Set<string>();
    const normalizedToHeader = new Map<string, string>();
    for (const h of headers) {
      normalizedToHeader.set(normalizeHeaderKey(h), h);
    }

    // 1. Dictionary matching
    for (const field of CANONICAL_FIELDS) {
      for (const alias of DICTIONARY_ALIASES[field]) {
        const matched = normalizedToHeader.get(normalizeHeaderKey(alias));
        if (matched && !usedHeader.has(matched)) {
          mapping[field] = matched;
          usedHeader.add(matched);
          break;
        }
      }
    }

    // 2. Optional AI fallback for unmapped headers (Person 1 AdaptionClient hook)
    let usedAI = false;
    let aiDateFormat: "DD/MM/YYYY" | "YYYY-MM-DD" | "DD-MM-YYYY" | null = null;
    const missingFields = CANONICAL_FIELDS.filter((f) => mapping[f] === null);
    const remainingHeaders = headers.filter((h) => !usedHeader.has(h));

    if (missingFields.length > 0 && remainingHeaders.length > 0 && options.aiMapper) {
      const aiRaw = await options.aiMapper(headers, rawRows.slice(0, 5));
      if (aiRaw) {
        const parsed = ColumnMappingResponseSchema.safeParse(aiRaw);
        if (!parsed.success) {
          warnings.push("AI column mapper returned an invalid schema; ignored AI mapping.");
        } else {
          const headerSet = new Set(headers);
          let appliedCount = 0;
          for (const field of CANONICAL_FIELDS) {
            if (mapping[field] !== null) continue;
            const candidate = parsed.data.mapping[field];
            if (candidate === null || candidate === undefined) continue;
            if (!headerSet.has(candidate)) {
              warnings.push(`Ignored hallucinated AI header "${candidate}" for "${field}".`);
              continue;
            }
            mapping[field] = candidate;
            usedHeader.add(candidate);
            appliedCount++;
          }
          if (appliedCount > 0) {
            usedAI = true;
            aiDateFormat = parsed.data.detectedDateFormat ?? null;
          }
        }
      }
    }

    // 3. Explicit user overrides always win (clear prior auto-mappings holding the same column)
    if (options.columnOverrides) {
      const headerSet = new Set(headers);
      for (const field of CANONICAL_FIELDS) {
        if (!(field in options.columnOverrides)) continue;
        const overrideVal = options.columnOverrides[field] ?? null;
        if (overrideVal !== null && !headerSet.has(overrideVal)) {
          throw new IngestorError(`columnOverrides.${field} references unknown header "${overrideVal}".`);
        }
        if (overrideVal !== null) {
          for (const otherField of CANONICAL_FIELDS) {
            if (otherField !== field && !(otherField in options.columnOverrides) && mapping[otherField] === overrideVal) {
              mapping[otherField] = null;
            }
          }
        }
        mapping[field] = overrideVal;
      }
    }

    const headerCounts = new Map<string, number>();
    for (const val of Object.values(mapping)) {
      if (val !== null) headerCounts.set(val, (headerCounts.get(val) ?? 0) + 1);
    }
    for (const [hdr, count] of headerCounts) {
      if (count > 1) {
        warnings.push(`Header "${hdr}" is mapped to multiple canonical fields.`);
      }
    }

    const finalMappedHeaders = new Set(
      Object.values(mapping).filter((v): v is string => v !== null)
    );
    const unmappedHeaders = headers.filter((h) => !finalMappedHeaders.has(h));

    if (unmappedHeaders.length > 0) {
      warnings.push(`Unmapped columns: ${unmappedHeaders.join(", ")}.`);
    }

    return { mapping, unmappedHeaders, usedAI, aiDateFormat };
  }

  private normalizeRows(
    rawRows: Record<string, unknown>[],
    mapping: Record<CanonicalField, string | null>,
    options: DatasetIngestOptions,
    warnings: string[]
  ): {
    canonicalRows: CanonicalInventoryRow[];
    detectedFormats: Set<"YYYY-MM-DD" | "DD/MM/YYYY" | "DD-MM-YYYY">;
  } {
    const defaultDate = options.defaultDate ?? new Date().toISOString().slice(0, 10);
    const warned = new Set<string>();
    const warnOnce = (key: string, msg: string) => {
      if (!warned.has(key)) {
        warned.add(key);
        warnings.push(msg);
      }
    };

    const readCell = (row: Record<string, unknown>, field: CanonicalField): unknown => {
      const col = mapping[field];
      return col ? row[col] : undefined;
    };

    const detectedFormats = new Set<"YYYY-MM-DD" | "DD/MM/YYYY" | "DD-MM-YYYY">();
    const canonicalRows: CanonicalInventoryRow[] = [];

    for (let i = 0; i < rawRows.length; i++) {
      const row = rawRows[i]!;

      const rawName = readCell(row, "name");
      const rawSku = readCell(row, "sku");
      const nameStr = rawName !== undefined && rawName !== null ? String(rawName).trim() : "";
      let skuStr = rawSku !== undefined && rawSku !== null ? String(rawSku).trim() : "";

      if (!nameStr && !skuStr) {
        warnOnce("missing_identity", "Skipped row(s) missing both product name and SKU.");
        continue;
      }

      const finalName = nameStr || skuStr;
      if (!skuStr) {
        skuStr = slugifySku(finalName);
        warnOnce(
          "default_sku",
          "Missing 'sku' column or values; generated deterministic SKU slugs from item names."
        );
      }

      const parsedDate = normalizeDateToIso(readCell(row, "saleDate"));
      let saleDate: string;
      if (parsedDate) {
        saleDate = parsedDate.iso;
        detectedFormats.add(parsedDate.format);
      } else {
        saleDate = defaultDate;
        warnOnce("default_date", `Missing 'saleDate'; defaulted to ${defaultDate}.`);
      }

      const unitsSoldRaw = parseInrNumber(readCell(row, "unitsSold"), "unitsSold");
      const unitsSold = unitsSoldRaw ?? 0;
      if (unitsSoldRaw === null) {
        warnOnce("default_units_sold", "Missing 'unitsSold'; defaulted to 0.");
      }

      const stockRaw = parseInrNumber(readCell(row, "currentStockUnits"), "currentStockUnits");
      const currentStockUnits = stockRaw ?? 0;
      if (stockRaw === null) {
        warnOnce("default_stock", "Missing 'currentStockUnits'; defaulted to 0.");
      }

      const rawCost = parseInrNumber(readCell(row, "unitCostINR"), "unitCostINR");
      const rawPrice = parseInrNumber(readCell(row, "sellingPriceINR"), "sellingPriceINR");

      let sellingPriceINR = rawPrice;
      let unitCostINR = rawCost;

      if (unitCostINR === null && sellingPriceINR !== null) {
        unitCostINR = round(sellingPriceINR * 0.65, 2);
        warnOnce("default_cost", "Missing 'unitCostINR'; estimated cost as 0.65 * sellingPriceINR.");
      } else if (unitCostINR === null) {
        unitCostINR = 0;
        warnOnce("default_cost_zero", "Missing both 'unitCostINR' and 'sellingPriceINR'; defaulted cost to 0.");
      }

      if (sellingPriceINR === null) {
        sellingPriceINR = unitCostINR > 0 ? round(unitCostINR * 1.4, 2) : 0;
        warnOnce("default_price", "Missing 'sellingPriceINR'; defaulted from unitCostINR * 1.4 or 0.");
      }

      const leadRaw = parseInrNumber(readCell(row, "leadTimeDays"), "leadTimeDays");
      const leadTimeDays = leadRaw !== null ? Math.max(1, Math.round(leadRaw)) : DEFAULT_LEAD_TIME_DAYS;
      if (leadRaw === null) {
        warnOnce("default_lead", `Missing 'leadTimeDays'; defaulted to ${DEFAULT_LEAD_TIME_DAYS} days.`);
      }

      const bufferRaw = parseInrNumber(readCell(row, "safetyBufferDays"), "safetyBufferDays");
      const safetyBufferDays =
        bufferRaw !== null ? Math.max(0, Math.round(bufferRaw)) : DEFAULT_SAFETY_BUFFER_DAYS;
      if (bufferRaw === null) {
        warnOnce(
          "default_buffer",
          `Missing 'safetyBufferDays'; defaulted to ${DEFAULT_SAFETY_BUFFER_DAYS} days.`
        );
      }

      const supplierRaw = readCell(row, "supplierId");
      const supplierStr =
        supplierRaw !== undefined && supplierRaw !== null ? String(supplierRaw).trim() : "";
      const supplierId = supplierStr !== "" ? supplierStr : DEFAULT_SUPPLIER_ID;
      if (supplierStr === "") {
        warnOnce("default_supplier", `Missing 'supplierId'; defaulted to '${DEFAULT_SUPPLIER_ID}'.`);
      }

      const validated = CanonicalInventoryRowSchema.safeParse({
        sku: skuStr,
        name: finalName,
        saleDate,
        unitsSold,
        currentStockUnits,
        unitCostINR,
        sellingPriceINR,
        leadTimeDays,
        safetyBufferDays,
        supplierId,
      });

      if (!validated.success) {
        const issue = validated.error.issues[0];
        throw new IngestorError(
          `Row ${i + 1} failed canonical validation (${issue?.path.join(".")}: ${issue?.message}).`
        );
      }

      canonicalRows.push(validated.data);
    }

    return { canonicalRows, detectedFormats };
  }

  async preview(options: DatasetIngestOptions): Promise<DatasetPreviewResult> {
    const parsed = parseRawInput(options);
    const warnings = [...parsed.warnings];
    const { mapping, unmappedHeaders, usedAI, aiDateFormat } = await this.resolveMapping(
      parsed.headers,
      parsed.rawRows,
      options,
      warnings
    );

    const { canonicalRows, detectedFormats } = this.normalizeRows(
      parsed.rawRows,
      mapping,
      options,
      warnings
    );

    const detectedDateFormat =
      detectedFormats.size > 1
        ? "MIXED"
        : detectedFormats.size === 1
          ? [...detectedFormats][0]!
          : aiDateFormat;

    return {
      headers: parsed.headers,
      mapping,
      unmappedHeaders,
      usedAI,
      detectedDateFormat,
      currency: "INR",
      sourceFormat: parsed.sourceFormat,
      totalRows: parsed.rawRows.length,
      sampleMappedRows: canonicalRows.slice(0, 5),
      warnings,
    };
  }

  async ingest(options: DatasetIngestOptions): Promise<DatasetIngestResult> {
    const parsed = parseRawInput(options);
    const warnings = [...parsed.warnings];
    const { mapping, unmappedHeaders, usedAI, aiDateFormat } = await this.resolveMapping(
      parsed.headers,
      parsed.rawRows,
      options,
      warnings
    );

    if (!mapping.name && !mapping.sku) {
      throw new IngestorError(
        `Cannot ingest dataset: neither product name nor SKU column is mapped. Unmapped headers: ${unmappedHeaders.join(", ")}`
      );
    }

    const { canonicalRows, detectedFormats } = this.normalizeRows(
      parsed.rawRows,
      mapping,
      options,
      warnings
    );

    if (canonicalRows.length === 0) {
      throw new IngestorError("No valid inventory rows remained after normalization.");
    }

    interface SkuAccumulator {
      latestDate: string;
      item: Omit<InventoryItemRecord, "updatedAt" | "initialEma">;
      salesByDay: Map<string, number>;
    }

    const bySku = new Map<string, SkuAccumulator>();

    for (const row of canonicalRows) {
      let acc = bySku.get(row.sku);
      if (!acc) {
        acc = {
          latestDate: row.saleDate,
          item: {
            sku: row.sku,
            name: row.name,
            currentStockUnits: row.currentStockUnits,
            unitCostINR: row.unitCostINR,
            sellingPriceINR: row.sellingPriceINR,
            leadTimeDays: row.leadTimeDays,
            safetyBufferDays: row.safetyBufferDays,
            supplierId: row.supplierId,
          },
          salesByDay: new Map<string, number>(),
        };
        bySku.set(row.sku, acc);
      } else if (row.saleDate >= acc.latestDate) {
        // Closing stock is a snapshot: take the latest date's reading, never sum across rows,
        // while keeping earlier positive pricing/supplier if a same-day/newer POS row omitted them.
        acc.latestDate = row.saleDate;
        acc.item = {
          sku: row.sku,
          name: row.name,
          currentStockUnits: row.currentStockUnits,
          unitCostINR: row.unitCostINR > 0 ? row.unitCostINR : acc.item.unitCostINR,
          sellingPriceINR: row.sellingPriceINR > 0 ? row.sellingPriceINR : acc.item.sellingPriceINR,
          leadTimeDays: row.leadTimeDays,
          safetyBufferDays: row.safetyBufferDays,
          supplierId: row.supplierId !== DEFAULT_SUPPLIER_ID ? row.supplierId : acc.item.supplierId,
        };
      }

      // Same-day POS transaction summation: never drop duplicate-day sales.
      acc.salesByDay.set(row.saleDate, round((acc.salesByDay.get(row.saleDate) ?? 0) + row.unitsSold, 4));
    }

    const items: Omit<InventoryItemRecord, "updatedAt">[] = [];
    const salesRows: SalesHistoryRecord[] = [];
    const skuInputs: SkuInput[] = [];
    const initialEmas: Record<string, number> = {};

    for (const acc of bySku.values()) {
      const sortedSales: SalesHistoryRecord[] = [...acc.salesByDay.entries()]
        .sort(([a], [b]) => a.localeCompare(b))
        .map(([saleDate, unitsSold]) => ({
          sku: acc.item.sku,
          saleDate,
          unitsSold,
        }));

      // Non-destructive initial EMA: calculated on summed sales without altering currentStockUnits.
      const initialEma = computeInitialEma(sortedSales);
      initialEmas[acc.item.sku] = initialEma;

      items.push({
        ...acc.item,
        initialEma,
      });

      salesRows.push(...sortedSales);

      skuInputs.push({
        sku: acc.item.sku,
        name: acc.item.name,
        supplierId: acc.item.supplierId,
        currentStockUnits: acc.item.currentStockUnits,
        leadTimeDays: acc.item.leadTimeDays,
        safetyBufferDays: acc.item.safetyBufferDays,
        sales: sortedSales.map((s) => ({ saleDate: s.saleDate, unitsSold: s.unitsSold })),
      });
    }

    const detectedDateFormat =
      detectedFormats.size > 1
        ? "MIXED"
        : detectedFormats.size === 1
          ? [...detectedFormats][0]!
          : aiDateFormat;

    return {
      headers: parsed.headers,
      mapping,
      unmappedHeaders,
      usedAI,
      detectedDateFormat,
      currency: "INR",
      sourceFormat: parsed.sourceFormat,
      totalRows: canonicalRows.length,
      totalRawRows: parsed.rawRows.length,
      sampleMappedRows: canonicalRows.slice(0, 5),
      warnings,
      items,
      salesRows,
      skuInputs,
      initialEmas,
    };
  }
}
