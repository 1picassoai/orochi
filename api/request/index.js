const crypto = require("crypto");
const { TableClient } = require("@azure/data-tables");

const TABLE_NAME = "OrochiRequests";
const CONTACT_EMAIL = "vinn.joseph@Juvina.onmicrosoft.com";

function cleanStr(v, maxLen = 240) {
  if (v === undefined || v === null) return "";
  return String(v).replace(/[\r\n\t]+/g, " ").trim().slice(0, maxLen);
}

function checkAuth(req) {
  const expected = process.env.OROCHI_STATS_KEY || "";
  if (!expected || expected.length < 8) return false;
  const auth = req.headers["authorization"] || "";
  const hdr = req.headers["x-admin-key"] || "";
  const token = auth.startsWith("Bearer ") ? auth.slice(7).trim() : String(hdr).trim();
  if (!token) return false;
  const a = Buffer.from(token);
  const b = Buffer.from(expected);
  if (a.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b);
}

function getClientIp(req) {
  const raw =
    req.headers["x-azure-clientip"] ||
    req.headers["cf-connecting-ip"] ||
    req.headers["x-forwarded-for"] ||
    "";
  return String(raw).split(",")[0].trim().replace(/:\d+$/, "");
}

function hashIp(ip) {
  const salt = process.env.OROCHI_STATS_SALT || process.env.OROCHI_STATS_KEY || "orochi-default-salt";
  return crypto.createHash("sha256").update(`${ip}|${salt}`).digest("hex").slice(0, 16);
}

module.exports = async function (context, req) {
  const headers = {
    "Content-Type": "application/json",
    "Cache-Control": "no-store",
  };

  if (req.method === "OPTIONS") {
    context.res = { status: 204 };
    return;
  }

  const conn = process.env.OROCHI_STATS_STORAGE;

  // Admin GET: list all submitted community model/hardware requests
  if (req.method === "GET") {
    if (!checkAuth(req)) {
      context.res = { status: 401, headers, body: JSON.stringify({ error: "Unauthorized" }) };
      return;
    }
    if (!conn) {
      context.res = { status: 503, headers, body: JSON.stringify({ error: "Storage not configured" }) };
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
      context.res = { status: 200, headers, body: JSON.stringify({ count: rows.length, requests: rows }) };
    } catch (err) {
      context.res = { status: 500, headers, body: JSON.stringify({ error: "Failed to read requests" }) };
    }
    return;
  }

  // Public POST: submit a community model + hardware request
  let body = req.body;
  if (typeof body === "string") {
    try { body = JSON.parse(body); } catch (_) { body = {}; }
  }
  body = body && typeof body === "object" ? body : {};

  // Honeypot spam trap
  if (body.website && String(body.website).trim().length > 0) {
    context.res = { status: 200, headers, body: JSON.stringify({ ok: true }) };
    return;
  }

  const model_name   = cleanStr(body.model_name, 140);
  const hf_url       = cleanStr(body.hf_url, 260);
  const gpu_specs    = cleanStr(body.gpu_specs, 180);
  const system_specs = cleanStr(body.system_specs, 200);
  const contact      = cleanStr(body.contact, 120);
  const use_case     = cleanStr(body.use_case, 280);

  if (!model_name || !hf_url || !gpu_specs) {
    context.res = {
      status: 400,
      headers,
      body: JSON.stringify({
        ok: false,
        error: "Please provide the model name, Hugging Face link, and your GPU/hardware specs.",
      }),
    };
    return;
  }

  // Validate Hugging Face link format
  let validHf = false;
  try {
    const u = new URL(hf_url.startsWith("http") ? hf_url : `https://${hf_url}`);
    validHf = /(^|\.)huggingface\.co$/i.test(u.hostname);
  } catch (_) {
    validHf = false;
  }
  if (!validHf) {
    context.res = {
      status: 400,
      headers,
      body: JSON.stringify({
        ok: false,
        error: "Please enter a valid Hugging Face model URL (e.g. https://huggingface.co/Qwen/Qwen3.5-35B-A3B).",
      }),
    };
    return;
  }

  const now = new Date();
  const day = now.toISOString().slice(0, 10);
  const rowKey = `${String(now.getTime()).padStart(14, "0")}_${crypto.randomBytes(4).toString("hex")}`;
  const ipHash = hashIp(getClientIp(req) || "unknown");
  const country = cleanStr(req.headers["x-azure-fd-country"] || req.headers["cf-ipcountry"] || "XX", 8).toUpperCase();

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
        hf_url,
        gpu_specs,
        system_specs,
        contact,
        use_case,
        ip_hash: ipHash,
        country,
      });
      saved = true;
    } catch (err) {
      context.log.error("OrochiRequests write failed:", err.message);
    }
  }

  context.res = {
    status: 200,
    headers,
    body: JSON.stringify({
      ok: true,
      saved,
      id: rowKey,
      contact_email: CONTACT_EMAIL,
      message: "Leave it with us — we prioritize models & hardware by community demand and will work to get your setup running.",
    }),
  };
};
