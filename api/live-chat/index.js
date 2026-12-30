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

let healthCache = { ready: false, checkedAt: 0 };

async function checkUpstreamHealth(cfg) {
  if (!cfg.upstream) return false;
  const now = Date.now();
  if (now - healthCache.checkedAt < 10_000) {
    return healthCache.ready;
  }
  try {
    const res = await upstreamRequest(`${cfg.upstream}/health`, "GET", { Accept: "application/json" }, null, {
      connectTimeoutMs: 4000,
      totalTimeoutMs: 5000,
    });
    const ok = res.status === 200;
    healthCache = { ready: ok, checkedAt: now };
    return ok;
  } catch (_) {
    healthCache = { ready: false, checkedAt: now };
    return false;
  }
}

function validateChatMessages(rawMessages) {
  if (!Array.isArray(rawMessages) || rawMessages.length === 0) {
    return { error: "messages must be a non-empty array." };
  }
  if (rawMessages.length > MAX_MESSAGES) {
    return { error: `messages cannot exceed ${MAX_MESSAGES} turns.` };
  }
  const clean = [];
  let totalChars = 0;
  for (const m of rawMessages) {
    if (!m || typeof m !== "object") {
      return { error: "Each message must be an object." };
    }
    const role = String(m.role || "user").toLowerCase();
    if (!["system", "user", "assistant"].includes(role)) {
      return { error: "Message role must be system, user, or assistant." };
    }
    const text = extractTextFromContent(m.content).trim();
    if (!text) continue;
    totalChars += text.length;
    if (totalChars > MAX_TOTAL_CHARS) {
      return { error: `Total prompt length exceeds ${MAX_TOTAL_CHARS} characters.` };
    }
    clean.push({ role, content: text });
  }
  if (clean.length === 0) {
    return { error: "At least one non-empty message is required." };
  }
  return { messages: clean };
}

module.exports = async function (context, req) {
  const method = String((req && req.method) || "GET").toUpperCase();
  const cfg = getUpstreamConfig();

  if (method === "OPTIONS") {
    context.res = { status: 204, headers: baseCorsHeaders(), body: "" };
    return;
  }

  if (method === "GET") {
    const ready = await checkUpstreamHealth(cfg);
    context.res = {
      status: 200,
      headers: baseCorsHeaders({ "Content-Type": "application/json; charset=utf-8" }),
      body: JSON.stringify({
        ok: ready,
        status: ready ? "live" : "offline",
        model: cfg.model,
        gpu: cfg.gpu,
        engine: cfg.engine,
        slots: cfg.slots,
        max_tokens_cap: 1536,
        rate_limit_rpm: 12,
        endpoint: "https://orochi.juvina.ai/api/live-chat",
        stream_url: cfg.streamUrl || "",
        anthropic_base_url: "https://orochi.juvina.ai/api",
      }),
    };
    return;
  }

  if (method !== "POST") {
    context.res = {
      status: 405,
      headers: baseCorsHeaders({ "Content-Type": "application/json; charset=utf-8" }),
      body: JSON.stringify({ error: { message: "Method not allowed.", type: "method_not_allowed" } }),
    };
    return;
  }

  if (!cfg.upstream) {
    context.res = {
      status: 503,
      headers: baseCorsHeaders({ "Content-Type": "application/json; charset=utf-8" }),
      body: JSON.stringify({
        error: { message: "Live community GPU endpoint is currently offline.", type: "service_unavailable" },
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
        error: {
          message: `Rate limit exceeded (12 req/min per IP). Retry in ${rl.retryAfterSec}s.`,
          type: "rate_limit_exceeded",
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
      body: JSON.stringify({ error: { message: parsed.error, type: "invalid_request_error" } }),
    };
    return;
  }

  const body = parsed.body;
  const validated = validateChatMessages(body.messages);
  if (validated.error) {
    context.res = {
      status: 400,
      headers: baseCorsHeaders({ "Content-Type": "application/json; charset=utf-8" }),
      body: JSON.stringify({ error: { message: validated.error, type: "invalid_request_error" } }),
    };
    return;
  }

  const wantsStream = Boolean(body.stream);
  const upstreamPayload = {
    model: cfg.model,
    messages: validated.messages,
    max_tokens: clampMaxTokens(body.max_tokens),
    temperature: clampTemperature(body.temperature),
    enable_thinking: Boolean(body.enable_thinking),
    stream: true,
    n: 1,
  };

  const payloadBuf = Buffer.from(JSON.stringify(upstreamPayload), "utf8");
  const tStart = Date.now();
  let tFirstToken = 0;
  let tLastToken = 0;
  let tokenEvents = 0;
  let assembledText = "";
  let finishReason = "stop";
  let completionId = `chatcmpl-orochi-${tStart}`;
  let sseLineBuf = "";

  const processSseChunk = (chunkBuf) => {
    sseLineBuf += chunkBuf.toString("utf8");
    let nlIdx = sseLineBuf.indexOf("\n");
    while (nlIdx !== -1) {
      const line = sseLineBuf.slice(0, nlIdx).trim();
      sseLineBuf = sseLineBuf.slice(nlIdx + 1);
      if (line.startsWith("data:")) {
        const dataStr = line.slice(5).trim();
        if (dataStr && dataStr !== "[DONE]") {
          try {
            const obj = JSON.parse(dataStr);
            if (obj.id) completionId = obj.id;
            const choice = obj.choices && obj.choices[0];
            if (choice) {
              if (choice.finish_reason) finishReason = choice.finish_reason;
              const delta = choice.delta && choice.delta.content;
              if (typeof delta === "string" && delta.length > 0) {
                const now = Date.now();
                if (!tFirstToken) tFirstToken = now;
                tLastToken = now;
                tokenEvents += 1;
                assembledText += delta;
              }
            }
          } catch (_) {}
        }
      }
      nlIdx = sseLineBuf.indexOf("\n");
    }
  };

  try {
    const up = await upstreamRequest(
      `${cfg.upstream}/v1/chat/completions`,
      "POST",
      {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
        "Content-Length": String(payloadBuf.length),
      },
      payloadBuf,
      { onChunk: processSseChunk }
    );

    if (sseLineBuf.trim()) {
      processSseChunk(Buffer.from("\n", "utf8"));
    }

    if (up.status >= 400) {
      context.res = {
        status: up.status,
        headers: baseCorsHeaders({ "Content-Type": "application/json; charset=utf-8" }),
        body: up.body || JSON.stringify({ error: { message: "Upstream OROCHI error.", type: "upstream_error" } }),
      };
      return;
    }

    const tEnd = tLastToken || Date.now();
    const ttftMs = tFirstToken ? Math.max(1, tFirstToken - tStart) : Math.max(1, tEnd - tStart);
    const decodeSec = tFirstToken && tEnd > tFirstToken ? (tEnd - tFirstToken) / 1000 : Math.max(0.001, (tEnd - tStart) / 1000);
    const tokPerSec = tokenEvents > 1 ? Number(((tokenEvents - 1) / decodeSec).toFixed(1)) : Number((tokenEvents / decodeSec).toFixed(1));

    const metricHeaders = {
      "X-OROCHI-Tok-Per-Sec": String(tokPerSec),
      "X-OROCHI-TTFT-Ms": String(ttftMs),
      "X-OROCHI-Tokens": String(tokenEvents),
      "X-OROCHI-Model": cfg.model,
      "X-OROCHI-GPU": cfg.gpu,
    };

    if (wantsStream) {
      context.res = {
        status: 200,
        headers: baseCorsHeaders({
          "Content-Type": "text/event-stream; charset=utf-8",
          "X-Accel-Buffering": "no",
          ...metricHeaders,
        }),
        body: up.body,
      };
      return;
    }

    context.res = {
      status: 200,
      headers: baseCorsHeaders({
        "Content-Type": "application/json; charset=utf-8",
        ...metricHeaders,
      }),
      body: JSON.stringify({
        id: completionId,
        object: "chat.completion",
        created: Math.floor(tStart / 1000),
        model: cfg.model,
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: assembledText },
            finish_reason: finishReason || "stop",
          },
        ],
        usage: {
          completion_tokens: tokenEvents,
        },
        orochi_metrics: {
          tok_per_sec: tokPerSec,
          ttft_ms: ttftMs,
          tokens: tokenEvents,
          engine: cfg.engine,
          gpu: cfg.gpu,
          model: cfg.model,
        },
      }),
    };
  } catch (err) {
    context.res = {
      status: 502,
      headers: baseCorsHeaders({ "Content-Type": "application/json; charset=utf-8" }),
      body: JSON.stringify({
        error: {
          message: "Live OROCHI GPU node is temporarily unreachable. Please retry shortly.",
          type: "bad_gateway",
        },
      }),
    };
  }
};
