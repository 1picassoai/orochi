const crypto = require("crypto");
const net = require("net");
const { TableClient } = require("@azure/data-tables");

const TABLE_NAME = "OrochiRequests";
const CONTACT_EMAIL = (process.env.OROCHI_CONTACT_EMAIL || "").trim();
const MAX_BODY_BYTES = 4096;

const JSON_HEADERS = {
  "Content-Type": "application/json; charset=utf-8",
  "Cache-Control": "no-store",
  "X-Content-Type-Options": "nosniff",
};

function cleanStr(v, maxLen = 240) {
  if (v === undefined || v === null) return "";
  return String(v).replace(/[\x00-\x1f\x7f]+/g, " ").trim().slice(0, maxLen);
}

function checkAuth(req) {
  const expected = (process.env.OROCHI_STATS_KEY || "").trim();
  if (!expected || expected.length < 8) return false;
  const auth = String(req.headers["authorization"] || "");
  const hdr = String(req.headers["x-admin-key"] || "");
  const token = hdr ? hdr.trim() : (auth.startsWith("Bearer ") ? auth.slice(7).trim() : "");
  if (!token) return false;
  const a = crypto.createHash("sha256").update(token, "utf8").digest();
  const b = crypto.createHash("sha256").update(expected, "utf8").digest();
  return crypto.timingSafeEqual(a, b);
}

function getClientIp(req) {
  const raw =
    req.headers["x-azure-clientip"] ||
    req.headers["cf-connecting-ip"] ||
    req.headers["x-forwarded-for"] ||
    "";
  const first = String(raw).split(",")[0].trim();
  const candidate = first.includes(".") && first.includes(":")
    ? first.replace(/:\d+$/, "")
    : first.replace(/^\[|\]$/g, "");
  return net.isIP(candidate) ? candidate : "";
}

function hashIp(ip) {
  const salt = process.env.OROCHI_STATS_SALT || process.env.OROCHI_STATS_KEY || "orochi-default-salt";
  return crypto.createHash("sha256").update(`${ip}|${salt}`).digest("hex").slice(0, 16);
}

function parseBoundedBody(req) {
  const raw = req.rawBody !== undefined ? req.rawBody : req.body;
  if (typeof raw === "string") {
    if (Buffer.byteLength(raw, "utf8") > MAX_BODY_BYTES) return { tooLarge: true, body: {} };
    try {
      const parsed = JSON.parse(raw);
      return { tooLarge: false, body: parsed && typeof parsed === "object" ? parsed : {} };
    } catch (_) {
      return { tooLarge: false, body: {} };
    }
  }
  if (raw && typeof raw === "object") {
    try {
      if (Buffer.byteLength(JSON.stringify(raw), "utf8") > MAX_BODY_BYTES) {
        return { tooLarge: true, body: {} };
      }
    } catch (_) {
      return { tooLarge: false, body: {} };
    }
    return { tooLarge: false, body: raw };
  }
  return { tooLarge: false, body: {} };
}

module.exports = async function (context, req) {
  if (req.method === "OPTIONS") {
    context.res = { status: 204, headers: { "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff" } };
    return;
  }

  const conn = process.env.OROCHI_STATS_STORAGE;

  // Admin GET: list all submitted community model/hardware requests
  if (req.method === "GET") {
    if (!checkAuth(req)) {
      context.res = { status: 401, headers: JSON_HEADERS, body: JSON.stringify({ error: "Unauthorized" }) };
      return;
    }
    if (!conn) {
      context.res = { status: 503, headers: JSON_HEADERS, body: JSON.stringify({ error: "Service unavailable" }) };
      return;
    }
    try {
      const client = TableClient.fromConnectionString(conn, TABLE_NAME);
      await client.createTable().catch(() => {});
      const rows = [];
      for await (const e of client.listEntities()) {
        rows.push({
          ts: e.ts || "",
          model_name: e.model_name || "",
          hf_url: e.hf_url || "",
          gpu_specs: e.gpu_specs || "",
          system_specs: e.system_specs || "",
          contact: e.contact || "",
          use_case: e.use_case || "",
          country: e.country || "",
        });
      }
      rows.sort((a, b) => (b.ts > a.ts ? 1 : -1));
      context.res = { status: 200, headers: JSON_HEADERS, body: JSON.stringify({ count: rows.length, requests: rows }) };
    } catch (err) {
      context.log.error("OrochiRequests read failed:", err && err.message ? err.message : "unknown");
      context.res = { status: 500, headers: JSON_HEADERS, body: JSON.stringify({ error: "Failed to read requests" }) };
    }
    return;
  }

  if (req.method !== "POST") {
    context.res = { status: 405, headers: JSON_HEADERS, body: JSON.stringify({ ok: false, error: "Method not allowed" }) };
    return;
  }

  const parsed = parseBoundedBody(req);
  if (parsed.tooLarge) {
    context.res = { status: 413, headers: JSON_HEADERS, body: JSON.stringify({ ok: false, error: "Payload too large" }) };
    return;
  }
  const body = parsed.body;

  // Honeypot spam trap
  if (body.website && String(body.website).trim().length > 0) {
    context.res = { status: 200, headers: JSON_HEADERS, body: JSON.stringify({ ok: true }) };
    return;
  }

  const model_name   = cleanStr(body.model_name, 140);
  const raw_hf_url   = cleanStr(body.hf_url, 260);
  const gpu_specs    = cleanStr(body.gpu_specs, 180);
  const system_specs = cleanStr(body.system_specs, 200);
  const contact      = cleanStr(body.contact, 120);
  const use_case     = cleanStr(body.use_case, 280);

  if (!model_name || !raw_hf_url || !gpu_specs) {
    context.res = {
      status: 400,
      headers: JSON_HEADERS,
      body: JSON.stringify({
        ok: false,
        error: "Please provide the model name, Hugging Face link, and your GPU/hardware specs.",
      }),
    };
    return;
  }

  // Strictly validate Hugging Face HTTPS URL (reject javascript:/data:/http:)
  let normalizedHfUrl = "";
  try {
    const u = new URL(raw_hf_url.includes("://") ? raw_hf_url : `https://${raw_hf_url}`);
    if (u.protocol === "https:" && /(^|\.)huggingface\.co$/i.test(u.hostname)) {
      normalizedHfUrl = u.toString().slice(0, 260);
    }
  } catch (_) {}

  if (!normalizedHfUrl) {
    context.res = {
      status: 400,
      headers: JSON_HEADERS,
      body: JSON.stringify({
        ok: false,
        error: "Please enter a valid https://huggingface.co model URL (e.g. https://huggingface.co/Qwen/Qwen3.5-35B-A3B).",
      }),
    };
    return;
  }

  const now = new Date();
  const day = now.toISOString().slice(0, 10);
  const rowKey = `${String(now.getTime()).padStart(14, "0")}_${crypto.randomBytes(4).toString("hex")}`;
  const ipHash = hashIp(getClientIp(req) || "unknown");
  const country = cleanStr(req.headers["x-azure-fd-country"] || req.headers["cf-ipcountry"] || "XX", 8)
    .replace(/[^A-Za-z]/g, "")
    .toUpperCase() || "XX";

  let saved = false;
  if (conn) {
    try {
      const client = TableClient.fromConnectionString(conn, TABLE_NAME);
      await client.createTable().catch(() => {});
      await client.createEntity({
        partitionKey: day,
        rowKey,
        ts: now.toISOString(),
        model_name,
        hf_url: normalizedHfUrl,
        gpu_specs,
        system_specs,
        contact,
        use_case,
        ip_hash: ipHash,
        country,
      });
      saved = true;
    } catch (err) {
      context.log.error("OrochiRequests write failed:", err && err.message ? err.message : "unknown");
    }
  }

  context.res = {
    status: 200,
    headers: JSON_HEADERS,
    body: JSON.stringify({
      ok: true,
      saved,
      id: rowKey,
      contact_email: CONTACT_EMAIL,
      message: "Leave it with us — we prioritize models & hardware by community demand and will work to get your setup running.",
    }),
  };
};
