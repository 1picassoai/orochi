const http = require("http");
const https = require("https");

const ALLOWED_ORIGIN = "https://orochi.juvina.ai";
const MAX_BODY_BYTES = 32 * 1024;
const MAX_TOKENS_CAP = 1536;
const DEFAULT_MAX_TOKENS = 1024;
const MAX_MESSAGES = 12;
const MAX_TOTAL_CHARS = 6000;
const RATE_LIMIT_MAX = 12;
const RATE_LIMIT_WINDOW_MS = 60_000;
const CONNECT_TIMEOUT_MS = 12_000;
const TOTAL_TIMEOUT_MS = 42_000;

// Live verified Vast.ai OROCHI GPU endpoint (env OROCHI_LIVE_UPSTREAM always wins)
const DEFAULT_LIVE_CONFIG = {
  upstream: "http://162.157.4.169:40927",
  streamUrl: "https://ceiling-shake-warner-engagement.trycloudflare.com/v1/chat/completions",
  model: "GLM-5.3-Flash (321B-A18B)",
  gpu: "RTX PRO 6000 96GB",
  slots: 1,
  engine: "Vulkan 1.2",
};

const ipBuckets = new Map();

function getUpstreamConfig() {
  const upstream = (process.env.OROCHI_LIVE_UPSTREAM || DEFAULT_LIVE_CONFIG.upstream || "")
    .trim()
    .replace(/\/+$/, "");
  const streamUrl = (process.env.OROCHI_LIVE_STREAM_URL || DEFAULT_LIVE_CONFIG.streamUrl || "").trim();
  return {
    upstream,
    streamUrl,
    model: (process.env.OROCHI_LIVE_MODEL || DEFAULT_LIVE_CONFIG.model).trim(),
    gpu: (process.env.OROCHI_LIVE_GPU || DEFAULT_LIVE_CONFIG.gpu).trim(),
    slots: Number(process.env.OROCHI_LIVE_SLOTS || DEFAULT_LIVE_CONFIG.slots) || 1,
    engine: DEFAULT_LIVE_CONFIG.engine,
  };
}

function baseCorsHeaders(extra) {
  return {
    "X-Powered-By": "OROCHI",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
    "Access-Control-Allow-Origin": ALLOWED_ORIGIN,
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization, x-api-key, anthropic-version",
    "Access-Control-Expose-Headers":
      "X-Powered-By, X-OROCHI-Tok-Per-Sec, X-OROCHI-TTFT-Ms, X-OROCHI-Tokens, X-OROCHI-Model, X-OROCHI-GPU",
    ...(extra || {}),
  };
}

function getClientIp(req) {
  const headers = (req && req.headers) || {};
  const xff = headers["x-forwarded-for"] || headers["X-Forwarded-For"] || "";
  if (xff) {
    const first = String(xff).split(",")[0].trim();
    if (first) return first.replace(/:\d+$/, "");
  }
  const direct =
    headers["x-client-ip"] ||
    headers["client-ip"] ||
    headers["x-real-ip"] ||
    "unknown";
  return String(direct).trim().replace(/:\d+$/, "") || "unknown";
}

function checkRateLimit(ip) {
  const now = Date.now();
  if (ipBuckets.size > 2000) {
    for (const [k, v] of ipBuckets.entries()) {
      if (now - v.windowStart >= RATE_LIMIT_WINDOW_MS) {
        ipBuckets.delete(k);
      }
    }
  }
  let entry = ipBuckets.get(ip);
  if (!entry || now - entry.windowStart >= RATE_LIMIT_WINDOW_MS) {
    entry = { count: 1, windowStart: now };
    ipBuckets.set(ip, entry);
    return { allowed: true, remaining: RATE_LIMIT_MAX - 1, retryAfterSec: 0 };
  }
  if (entry.count >= RATE_LIMIT_MAX) {
    const retryAfterSec = Math.max(1, Math.ceil((RATE_LIMIT_WINDOW_MS - (now - entry.windowStart)) / 1000));
    return { allowed: false, remaining: 0, retryAfterSec };
  }
  entry.count += 1;
  return { allowed: true, remaining: Math.max(0, RATE_LIMIT_MAX - entry.count), retryAfterSec: 0 };
}

function parseJsonBody(req) {
  const raw = req && req.rawBody !== undefined ? req.rawBody : req ? req.body : undefined;
  if (raw === undefined || raw === null || raw === "") {
    return { error: "Request body is required.", status: 400 };
  }
  if (typeof raw === "string") {
    if (Buffer.byteLength(raw, "utf8") > MAX_BODY_BYTES) {
      return { error: "Request body exceeds 32 KiB limit.", status: 413 };
    }
    try {
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        return { error: "Request body must be a JSON object.", status: 400 };
      }
      return { body: parsed };
    } catch (_) {
      return { error: "Invalid JSON request body.", status: 400 };
    }
  }
  if (Buffer.isBuffer(raw)) {
    if (raw.length > MAX_BODY_BYTES) {
      return { error: "Request body exceeds 32 KiB limit.", status: 413 };
    }
    try {
      const parsed = JSON.parse(raw.toString("utf8"));
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        return { error: "Request body must be a JSON object.", status: 400 };
      }
      return { body: parsed };
    } catch (_) {
      return { error: "Invalid JSON request body.", status: 400 };
    }
  }
  if (typeof raw === "object" && !Array.isArray(raw)) {
    try {
      const serialized = JSON.stringify(raw);
      if (Buffer.byteLength(serialized, "utf8") > MAX_BODY_BYTES) {
        return { error: "Request body exceeds 32 KiB limit.", status: 413 };
      }
      return { body: raw };
    } catch (_) {
      return { error: "Invalid JSON request body.", status: 400 };
    }
  }
  return { error: "Invalid JSON request body.", status: 400 };
}

function extractTextFromContent(content) {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    const parts = [];
    for (const block of content) {
      if (typeof block === "string") {
        parts.push(block);
      } else if (block && typeof block === "object" && typeof block.text === "string") {
        parts.push(block.text);
      }
    }
    return parts.join("\n");
  }
  return "";
}

function clampMaxTokens(val) {
  const n = Number(val);
  if (!Number.isFinite(n) || n <= 0) return DEFAULT_MAX_TOKENS;
  return Math.max(1, Math.min(MAX_TOKENS_CAP, Math.floor(n)));
}

function clampTemperature(val) {
  if (val === undefined || val === null) return 0.2;
  const n = Number(val);
  if (!Number.isFinite(n)) return 0.2;
  return Math.max(0, Math.min(1.2, n));
}

function upstreamRequest(urlStr, method, headers, bodyBuf, opts) {
  return new Promise((resolve, reject) => {
    const u = new URL(urlStr);
    const mod = u.protocol === "https:" ? https : http;
    const connectTimeout = (opts && opts.connectTimeoutMs) || CONNECT_TIMEOUT_MS;
    const totalTimeout = (opts && opts.totalTimeoutMs) || TOTAL_TIMEOUT_MS;

    let settled = false;
    let connected = false;
    const chunks = [];
    let totalBytes = 0;

    const req = mod.request(
      {
        protocol: u.protocol,
        hostname: u.hostname,
        port: u.port || (u.protocol === "https:" ? 443 : 80),
        path: `${u.pathname}${u.search}`,
        method,
        headers,
      },
      (res) => {
        connected = true;
        clearTimeout(connectTimer);
        res.on("data", (chunk) => {
          totalBytes += chunk.length;
          if (totalBytes > 4 * 1024 * 1024) {
            if (!settled) {
              settled = true;
              clearTimeout(totalTimer);
              req.destroy(new Error("Upstream response exceeded 4 MiB"));
              reject(new Error("Upstream response exceeded 4 MiB"));
            }
            return;
          }
          chunks.push(chunk);
          if (opts && typeof opts.onChunk === "function") {
            try {
              opts.onChunk(chunk);
            } catch (_) {}
          }
        });
        res.on("end", () => {
          if (settled) return;
          settled = true;
          clearTimeout(connectTimer);
          clearTimeout(totalTimer);
          resolve({
            status: res.statusCode || 502,
            headers: res.headers || {},
            body: Buffer.concat(chunks).toString("utf8"),
          });
        });
        res.on("error", (err) => {
          if (settled) return;
          settled = true;
          clearTimeout(connectTimer);
          clearTimeout(totalTimer);
          reject(err);
        });
      }
    );

    const connectTimer = setTimeout(() => {
      if (!connected && !settled) {
        settled = true;
        clearTimeout(totalTimer);
        req.destroy(new Error("Upstream connect timeout (15s)"));
        reject(new Error("Upstream connect timeout (15s)"));
      }
    }, connectTimeout);

    const totalTimer = setTimeout(() => {
      if (!settled) {
        settled = true;
        clearTimeout(connectTimer);
        req.destroy(new Error("Upstream request timeout"));
        reject(new Error("Upstream request timeout"));
      }
    }, totalTimeout);

    req.on("error", (err) => {
      if (settled) return;
      settled = true;
      clearTimeout(connectTimer);
      clearTimeout(totalTimer);
      reject(err);
    });

    if (bodyBuf && bodyBuf.length > 0) {
      req.write(bodyBuf);
    }
    req.end();
  });
}

module.exports = {
  ALLOWED_ORIGIN,
  MAX_TOKENS_CAP,
  DEFAULT_MAX_TOKENS,
  MAX_MESSAGES,
  MAX_TOTAL_CHARS,
  RATE_LIMIT_MAX,
  getUpstreamConfig,
  baseCorsHeaders,
  getClientIp,
  checkRateLimit,
  parseJsonBody,
  extractTextFromContent,
  clampMaxTokens,
  clampTemperature,
  upstreamRequest,
};
