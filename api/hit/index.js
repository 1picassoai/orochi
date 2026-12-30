const crypto = require("crypto");
const net = require("net");
const { TableClient } = require("@azure/data-tables");

const TABLE_NAME = "OrochiEvents";
const MAX_BODY_BYTES = 4096;
const GEO_CACHE = new Map();
let tableReady = false;

const NO_STORE_HEADERS = {
  "Cache-Control": "no-store",
  "X-Content-Type-Options": "nosniff",
};

function getClientIp(req) {
  const raw =
    req.headers["x-azure-clientip"] ||
    req.headers["cf-connecting-ip"] ||
    req.headers["x-forwarded-for"] ||
    "";
  const first = String(raw).split(",")[0].trim();
  // Strip IPv4 :port suffix while preserving IPv6 literals
  const candidate = first.includes(".") && first.includes(":")
    ? first.replace(/:\d+$/, "")
    : first.replace(/^\[|\]$/g, "");
  return net.isIP(candidate) ? candidate : "";
}

function isPrivateOrLocalIp(ip) {
  if (!ip) return true;
  if (ip === "127.0.0.1" || ip === "::1" || ip === "0.0.0.0") return true;
  if (
    ip.startsWith("10.") ||
    ip.startsWith("127.") ||
    ip.startsWith("169.254.") ||
    ip.startsWith("192.168.") ||
    /^172\.(1[6-9]|2\d|3[01])\./.test(ip) ||
    /^(fc|fd|fe80)/i.test(ip)
  ) {
    return true;
  }
  return false;
}

function hashIp(ip) {
  const salt = process.env.OROCHI_STATS_SALT || process.env.OROCHI_STATS_KEY || "orochi-default-salt";
  return crypto.createHash("sha256").update(`${ip}|${salt}`).digest("hex").slice(0, 16);
}

function isBotUa(ua) {
  if (!ua || ua.length < 18) return true;
  return /bot|crawl|spider|headless|playwright|puppeteer|selenium|phantom|lighthouse|curl|wget|python|go-http|axios|node-fetch|okhttp|slurp|facebook|twitter|adsbot|mediapartners|bingpreview|applebot|bytespider|gptbot|claudebot|ahrefs|semrush|mj12|datadog|pingdom|uptime|linkedinbot|whatsapp|preview|scraper/i.test(
    ua
  );
}

function isDatacenterIsp(isp, org) {
  const s = `${isp || ""} ${org || ""}`;
  return /amazon|aws|google cloud|google llc|microsoft azure|microsoft corp|digitalocean|hetzner|ovh|linode|akamai|vultr|alibaba|tencent|oracle cloud|cloudflare|fastly|choopa|datacamp|m247|leaseweb|scaleway|contabo|upcloud|fly\.io|render|vercel|heroku/i.test(
    s
  );
}

async function resolveGeo(ip, req) {
  const hdrCc = String(req.headers["x-azure-fd-country"] || req.headers["cf-ipcountry"] || "")
    .replace(/[^A-Za-z]/g, "")
    .slice(0, 4)
    .toUpperCase();
  if (!ip || isPrivateOrLocalIp(ip)) {
    return { country: hdrCc || "XX", country_name: "Unknown", city: "", is_dc: false };
  }
  const cached = GEO_CACHE.get(ip);
  if (cached && Date.now() - cached.at < 86400_000) {
    return cached.geo;
  }
  try {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 1600);
    const r = await fetch(
      `https://ipwho.is/${encodeURIComponent(ip)}?fields=success,country_code,country,city,connection`,
      { signal: ctrl.signal }
    );
    clearTimeout(t);
    if (r.ok) {
      const j = await r.json();
      if (j && j.success && j.country_code) {
        const isp = j.connection && j.connection.isp ? j.connection.isp : "";
        const org = j.connection && j.connection.org ? j.connection.org : "";
        const geo = {
          country: String(j.country_code).replace(/[^A-Za-z]/g, "").slice(0, 4).toUpperCase() || "XX",
          country_name: String(j.country || "").slice(0, 48),
          city: String(j.city || "").slice(0, 48),
          is_dc: isDatacenterIsp(isp, org),
        };
        if (GEO_CACHE.size > 4000) GEO_CACHE.clear();
        GEO_CACHE.set(ip, { at: Date.now(), geo });
        return geo;
      }
    }
  } catch (_) {}
  return { country: hdrCc || "XX", country_name: hdrCc || "Unknown", city: "", is_dc: false };
}

function cleanStr(v, maxLen = 80) {
  if (v === undefined || v === null) return "";
  return String(v).replace(/[\x00-\x1f\x7f]+/g, " ").trim().slice(0, maxLen);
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
    context.res = { status: 204, headers: NO_STORE_HEADERS };
    return;
  }

  if (req.method !== "POST") {
    context.res = { status: 405, headers: NO_STORE_HEADERS };
    return;
  }

  const parsed = parseBoundedBody(req);
  if (parsed.tooLarge) {
    context.res = { status: 413, headers: NO_STORE_HEADERS };
    return;
  }
  const body = parsed.body;

  const conn = process.env.OROCHI_STATS_STORAGE;
  if (!conn) {
    context.res = { status: 204, headers: NO_STORE_HEADERS };
    return;
  }

  const ua = String(req.headers["user-agent"] || "").slice(0, 512);
  if (isBotUa(ua)) {
    context.res = { status: 204, headers: NO_STORE_HEADERS };
    return;
  }

  const ip = getClientIp(req);
  const ipHash = hashIp(ip || "unknown");
  if (ipHash === "7070b3c459bb819f") {
    context.res = { status: 204, headers: NO_STORE_HEADERS };
    return;
  }
  const geo = await resolveGeo(ip, req);
  if (geo.is_dc || (geo.country === "GB" && String(geo.city || "").toLowerCase() === "ipswich")) {
    context.res = { status: 204, headers: NO_STORE_HEADERS };
    return;
  }

  const now = new Date();
  const day = now.toISOString().slice(0, 10);
  const rowKey = `${String(now.getTime()).padStart(14, "0")}_${crypto.randomBytes(4).toString("hex")}`;

  let refHost = "";
  try {
    if (body.ref) {
      const u = new URL(String(body.ref).slice(0, 512));
      if (u.protocol === "https:" || u.protocol === "http:") {
        refHost = u.hostname.replace(/^www\./, "").slice(0, 64);
      }
    }
  } catch (_) {}

  const rawEvent = cleanStr(body.event || "pageview", 32).toLowerCase();
  const safeEvent = /^[a-z0-9_:-]{1,32}$/.test(rawEvent) ? rawEvent : "pageview";
  const rawDevice = cleanStr(body.device, 16).toLowerCase();
  const safeDevice =
    rawDevice === "mobile" || rawDevice === "desktop"
      ? rawDevice
      : /mobile|android|iphone|ipad/i.test(ua)
        ? "mobile"
        : "desktop";

  const entity = {
    partitionKey: day,
    rowKey,
    ts: now.toISOString(),
    country: geo.country,
    country_name: geo.country_name,
    city: geo.city,
    ip_hash: ipHash,
    page: cleanStr(body.page || "/", 64),
    event: safeEvent,
    utm_source: cleanStr(body.utm_source, 48).toLowerCase(),
    utm_campaign: cleanStr(body.utm_campaign, 64).toLowerCase(),
    utm_content: cleanStr(body.utm_content, 64).toLowerCase(),
    ref_host: refHost || "direct",
    device: safeDevice,
  };

  try {
    const client = TableClient.fromConnectionString(conn, TABLE_NAME);
    if (!tableReady) {
      await client.createTable().catch(() => {});
      tableReady = true;
    }
    await client.createEntity(entity);
  } catch (err) {
    context.log.error("hit write failed:", err && err.message ? err.message : "unknown");
  }

  context.res = {
    status: 204,
    headers: NO_STORE_HEADERS,
  };
};
