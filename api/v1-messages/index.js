const {
  MAX_MESSAGES,
  MAX_TOTAL_CHARS,
  getUpstreamConfig,
  baseCorsHeaders,
  getClientIp,
  checkRateLimit,
  parseJsonBody,
  extractTextFromContent,
  clampMaxTokens,
  clampTemperature,
  upstreamRequest,
} = require("../shared/liveProxy");

module.exports = async function (context, req) {
  const method = String((req && req.method) || "POST").toUpperCase();
  const cfg = getUpstreamConfig();

  if (method === "OPTIONS") {
    context.res = { status: 204, headers: baseCorsHeaders(), body: "" };
    return;
  }

  if (!cfg.upstream) {
    context.res = {
      status: 503,
      headers: baseCorsHeaders({ "Content-Type": "application/json; charset=utf-8" }),
      body: JSON.stringify({
        type: "error",
        error: { type: "overloaded_error", message: "Live community GPU endpoint is offline." },
      }),
    };
    return;
  }

  const ip = getClientIp(req);
  const rl = checkRateLimit(ip);
  if (!rl.allowed) {
    context.res = {
      status: 429,
      headers: baseCorsHeaders({
        "Content-Type": "application/json; charset=utf-8",
        "Retry-After": String(rl.retryAfterSec),
      }),
      body: JSON.stringify({
        type: "error",
        error: {
          type: "rate_limit_error",
          message: `Rate limit exceeded (12 req/min per IP). Retry in ${rl.retryAfterSec}s.`,
        },
      }),
    };
    return;
  }

  const parsed = parseJsonBody(req);
  if (parsed.error) {
    context.res = {
      status: parsed.status || 400,
      headers: baseCorsHeaders({ "Content-Type": "application/json; charset=utf-8" }),
      body: JSON.stringify({ type: "error", error: { type: "invalid_request_error", message: parsed.error } }),
    };
    return;
  }

  const body = parsed.body;
  if (!Array.isArray(body.messages) || body.messages.length === 0 || body.messages.length > MAX_MESSAGES) {
    context.res = {
      status: 400,
      headers: baseCorsHeaders({ "Content-Type": "application/json; charset=utf-8" }),
      body: JSON.stringify({
        type: "error",
        error: { type: "invalid_request_error", message: `messages must contain 1 to ${MAX_MESSAGES} turns.` },
      }),
    };
    return;
  }

  let totalChars = 0;
  for (const m of body.messages) {
    totalChars += extractTextFromContent(m && m.content).length;
  }
  if (typeof body.system === "string") {
    totalChars += body.system.length;
  }
  if (totalChars > MAX_TOTAL_CHARS) {
    context.res = {
      status: 400,
      headers: baseCorsHeaders({ "Content-Type": "application/json; charset=utf-8" }),
      body: JSON.stringify({
        type: "error",
        error: { type: "invalid_request_error", message: `Total input exceeds ${MAX_TOTAL_CHARS} characters.` },
      }),
    };
    return;
  }

  const forwardPayload = {
    model: cfg.model,
    messages: body.messages,
    max_tokens: clampMaxTokens(body.max_tokens),
    temperature: clampTemperature(body.temperature),
    stream: Boolean(body.stream),
  };
  if (typeof body.system === "string" && body.system.trim()) {
    forwardPayload.system = body.system.slice(0, 1500);
  } else if (Array.isArray(body.system)) {
    const sysText = extractTextFromContent(body.system).slice(0, 1500);
    if (sysText) forwardPayload.system = sysText;
  }

  const payloadBuf = Buffer.from(JSON.stringify(forwardPayload), "utf8");
  const anthropicVersion = (req.headers && req.headers["anthropic-version"]) || "2023-06-01";

  try {
    const up = await upstreamRequest(
      `${cfg.upstream}/v1/messages`,
      "POST",
      {
        "Content-Type": "application/json",
        "anthropic-version": String(anthropicVersion),
        "Content-Length": String(payloadBuf.length),
      },
      payloadBuf
    );

    const ct =
      (up.headers && up.headers["content-type"]) ||
      (forwardPayload.stream ? "text/event-stream; charset=utf-8" : "application/json; charset=utf-8");

    context.res = {
      status: up.status,
      headers: baseCorsHeaders({
        "Content-Type": ct,
        "X-OROCHI-Model": cfg.model,
        "X-OROCHI-GPU": cfg.gpu,
      }),
      body: up.body,
    };
  } catch (_) {
    context.res = {
      status: 502,
      headers: baseCorsHeaders({ "Content-Type": "application/json; charset=utf-8" }),
      body: JSON.stringify({
        type: "error",
        error: { type: "api_error", message: "Upstream OROCHI node temporarily unreachable." },
      }),
    };
  }
};
