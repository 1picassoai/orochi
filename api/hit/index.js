const crypto = require("crypto");
const { TableClient } = require("@azure/data-tables");

const TABLE_NAME = "OrochiEvents";
const GEO_CACHE = new Map();
let tableReady = false;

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
  // Check edge country header first if present
  const hdrCc = (req.headers["x-azure-fd-country"] || req.headers["cf-ipcountry"] || "").toUpperCase();
  if (!ip || ip === "127.0.0.1" || ip === "::1") {
    return { country: hdrCc || "XX", country_name: "Unknown", city: "", is_dc: false };
  }
  const cached = GEO_CACHE.get(ip);
  if (cached && Date.now() - cached.at < 86400_000) {
    return cached.geo;
  }
  try {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 1600);
    const r = await fetch(`https://ipwho.is/${encodeURIComponent(ip)}?fields=success,country_code,country,city,connection`, {
      signal: ctrl.signal,
    });
    clearTimeout(t);
    if (r.ok) {
      const j = await r.json();
      if (j && j.success && j.country_code) {
        const isp = j.connection && j.connection.isp ? j.connection.isp : "";
        const org = j.connection && j.connection.org ? j.connection.org : "";
        const geo = {
          country: String(j.country_code).slice(0, 4).toUpperCase(),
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
  return String(v).replace(/[\r\n\t]+/g, " ").trim().slice(0, maxLen);
}

module.exports = async function (context, req) {
  if (req.method === "OPTIONS") {
    context.res = { status: 204 };
    return;
  }

  const conn = process.env.OROCHI_STATS_STORAGE;
  if (!conn) {
    context.res = { status: 204 };
    return;
  }

  let body = req.body;
  if (typeof body === "string") {
    try {
      body = JSON.parse(body);
    } catch (_) {
      body = {};
    }
  }
  body = body && typeof body === "object" ? body : {};

  const ua = req.headers["user-agent"] || "";
  if (isBotUa(ua)) {
    context.res = { status: 204 };
    return;
  }

  const ip = getClientIp(req);
  const ipHash = hashIp(ip || "unknown");
  // Never store founder's own IP or datacenter/cloud click-bots!
  if (ipHash === "7070b3c459bb819f") {
    context.res = { status: 204 };
    return;
  }
  const geo = await resolveGeo(ip, req);
  if (geo.is_dc || (geo.country === "GB" && String(geo.city || "").toLowerCase() === "ipswich")) {
    context.res = { status: 204 };
    return;
  }

  const now = new Date();
  const day = now.toISOString().slice(0, 10);
  const rowKey = `${String(now.getTime()).padStart(14, "0")}_${crypto.randomBytes(4).toString("hex")}`;

  let refHost = "";
  try {
    if (body.ref) refHost = new URL(String(body.ref)).hostname.replace(/^www\./, "").slice(0, 64);
  } catch (_) {}

  const entity = {
    partitionKey: day,
    rowKey,
    ts: now.toISOString(),
    country: geo.country,
    country_name: geo.country_name,
    city: geo.city,
    ip_hash: ipHash,
    page: cleanStr(body.page || "/", 64),
    event: cleanStr(body.event || "pageview", 32),
    utm_source: cleanStr(body.utm_source, 48).toLowerCase(),
    utm_campaign: cleanStr(body.utm_campaign, 64).toLowerCase(),
    utm_content: cleanStr(body.utm_content, 64).toLowerCase(),
    ref_host: refHost || "direct",
    device: cleanStr(body.device || (/mobile|android|iphone|ipad/i.test(ua) ? "mobile" : "desktop"), 16),
  };

  try {
    const client = TableClient.fromConnectionString(conn, TABLE_NAME);
    if (!tableReady) {
      await client.createTable().catch(() => {});
      tableReady = true;
    }
    await client.createEntity(entity);
  } catch (err) {
    context.log.error("hit write failed:", err.message);
  }

  context.res = {
    status: 204,
    headers: { "Cache-Control": "no-store" },
  };
};
