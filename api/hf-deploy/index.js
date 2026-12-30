const crypto = require("crypto");

const HF_WHOAMI_URL = "https://huggingface.co/api/whoami-v2";
const HF_ENDPOINTS_BASE = "https://api.endpoints.huggingface.cloud/v2/endpoint";
const OROCHI_IMAGE_URL = "ghcr.io/1picassoai/orochi-serve-public:latest";

const ALLOWED_INSTANCE_TYPES = new Set([
  "nvidia-l4",
  "nvidia-l40s",
  "nvidia-a10g",
  "nvidia-a100",
  "nvidia-h100",
]);

const ALLOWED_REGIONS = new Set(["us-east-1", "eu-west-1"]);

const MODEL_PRESETS = {
  deepseek: "unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
  deepseek763b: "unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
  devstral: "mistralai/Devstral-2-123B-Instruct-2512",
  llama70b: "bartowski/Llama-3.3-70B-Instruct-GGUF",
  qwen32b: "Qwen/Qwen2.5-32B-Instruct-GGUF",
  qwen7b: "paultimothymooney/Qwen2.5-7B-Instruct-Q4_K_M-GGUF",
};

function jsonRes(status, payload) {
  return {
    status,
    headers: {
      "Content-Type": "application/json",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
    },
    body: JSON.stringify(payload),
  };
}

function cleanStr(v, maxLen = 160) {
  if (v === undefined || v === null) return "";
  return String(v).replace(/[\r\n\t]+/g, " ").trim().slice(0, maxLen);
}

function validateNamespace(ns) {
  return /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/.test(ns);
}

function validateEndpointName(name) {
  return /^[a-z0-9][a-z0-9-]{1,30}[a-z0-9]$/.test(name);
}

function validateModelRepo(repo) {
  return /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(repo);
}

function buildEndpointName(requestedName, modelRepo) {
  if (requestedName) {
    const cleaned = requestedName
      .toLowerCase()
      .replace(/[^a-z0-9-]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 32)
      .replace(/-+$/, "");
    if (cleaned.length >= 3) return cleaned;
  }
  const shortModel = (modelRepo.split("/")[1] || "model")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 16)
    .replace(/-+$/, "");
  const suffix = crypto.randomBytes(2).toString("hex");
  return `orochi-${shortModel || "llm"}-${suffix}`.slice(0, 32).replace(/-+$/, "");
}

function normalizeEndpoint(raw) {
  if (!raw || typeof raw !== "object") return null;
  const statusObj = raw.status && typeof raw.status === "object" ? raw.status : {};
  const modelObj = raw.model && typeof raw.model === "object" ? raw.model : {};
  const computeObj = raw.compute && typeof raw.compute === "object" ? raw.compute : {};
  const providerObj = raw.provider && typeof raw.provider === "object" ? raw.provider : {};
  const scalingObj = computeObj.scaling && typeof computeObj.scaling === "object" ? computeObj.scaling : {};
  const customImg =
    modelObj.image && modelObj.image.custom && typeof modelObj.image.custom === "object"
      ? modelObj.image.custom
      : null;

  return {
    name: raw.name || "",
    type: raw.type || "authenticated",
    state: statusObj.state || raw.state || "pending",
    url: statusObj.url || raw.url || "",
    message: statusObj.message || "",
    readyReplica: typeof statusObj.readyReplica === "number" ? statusObj.readyReplica : 0,
    targetReplica: typeof statusObj.targetReplica === "number" ? statusObj.targetReplica : 0,
    model: modelObj.repository || "",
    accelerator: computeObj.accelerator || "gpu",
    instanceType: computeObj.instanceType || "",
    instanceSize: computeObj.instanceSize || "x1",
    region: providerObj.region || computeObj.geoRegion || "",
    vendor: providerObj.vendor || "aws",
    scaleToZeroTimeout:
      typeof scalingObj.scaleToZeroTimeout === "number" ? scalingObj.scaleToZeroTimeout : null,
    updatedAt: statusObj.updatedAt || raw.updatedAt || "",
    createdAt: statusObj.createdAt || raw.createdAt || "",
    isOrochi: Boolean(customImg && String(customImg.url || "").includes("orochi-serve")),
  };
}

function extractHfError(status, text, parsed) {
  if (status === 401) {
    return "Hugging Face rejected this token. Check that your token is valid and has write permissions for Inference Endpoints.";
  }
  if (status === 402) {
    return "Your Hugging Face account requires an active payment method on huggingface.co/settings/billing to launch dedicated GPU endpoints.";
  }
  if (status === 403) {
    return "This token does not have permission to manage Inference Endpoints in the selected namespace. Create a token with Inference Endpoints write access.";
  }
  const apiMsg =
    (parsed && (parsed.error || parsed.message || (parsed.detail && String(parsed.detail)))) || "";
  if (apiMsg && typeof apiMsg === "string") {
    return apiMsg.slice(0, 320);
  }
  if (text && typeof text === "string") {
    return text.replace(/\s+/g, " ").trim().slice(0, 240);
  }
  return `Hugging Face API returned HTTP ${status}.`;
}

async function hfRequest(url, token, options = {}) {
  const timeoutMs = options.timeoutMs || 20000;
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const headers = {
      Authorization: `Bearer ${token}`,
      Accept: options.accept || "application/json",
    };
    if (options.body !== undefined) {
      headers["Content-Type"] = "application/json";
    }
    const res = await fetch(url, {
      method: options.method || "GET",
      headers,
      body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
      signal: ctrl.signal,
    });
    const text = await res.text();
    let parsed = null;
    try {
      parsed = text ? JSON.parse(text) : null;
    } catch (_) {
      parsed = null;
    }
    return { ok: res.ok, status: res.status, text, parsed };
  } catch (err) {
    if (err && err.name === "AbortError") {
      return { ok: false, status: 504, text: "", parsed: { error: "Upstream request timed out." } };
    }
    return { ok: false, status: 502, text: "", parsed: { error: "Could not reach upstream service." } };
  } finally {
    clearTimeout(timer);
  }
}

module.exports = async function (context, req) {
  if (req.method === "OPTIONS") {
    context.res = { status: 204 };
    return;
  }

  // Strictly zero-storage passthrough: token lives only in local function scope, never logged or persisted.
  const hfToken = cleanStr(req.headers["x-hf-token"] || "", 512);
  if (!hfToken || hfToken.length < 8) {
    context.res = jsonRes(400, {
      ok: false,
      error: "Provide your Hugging Face access token in the X-HF-Token header.",
    });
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

  const action = cleanStr(body.action || "", 32).toLowerCase();
  if (!action) {
    context.res = jsonRes(400, { ok: false, error: "Missing action." });
    return;
  }

  // 1. WHOAMI
  if (action === "whoami") {
    const r = await hfRequest(HF_WHOAMI_URL, hfToken, { timeoutMs: 12000 });
    if (!r.ok || !r.parsed) {
      context.res = jsonRes(r.status === 401 ? 401 : 400, {
        ok: false,
        error: extractHfError(r.status, r.text, r.parsed),
      });
      return;
    }
    const u = r.parsed;
    const username = cleanStr(u.name || "", 96);
    const orgs = Array.isArray(u.orgs)
      ? u.orgs
          .map((o) => ({
            name: cleanStr(o.name || "", 96),
            fullname: cleanStr(o.fullname || o.name || "", 120),
            canPay: Boolean(o.canPay),
            role: cleanStr(o.roleInOrg || "", 32),
          }))
          .filter((o) => o.name)
      : [];
    const namespaces = [username, ...orgs.map((o) => o.name)].filter(Boolean);
    context.res = jsonRes(200, {
      ok: true,
      username,
      fullname: cleanStr(u.fullname || username, 120),
      avatarUrl: cleanStr(u.avatarUrl || "", 260),
      isPro: Boolean(u.isPro),
      canPay: Boolean(u.canPay),
      namespaces,
      orgs,
    });
    return;
  }

  // 2. TEST LIVE ENDPOINT (strictly limited to *.endpoints.huggingface.cloud to prevent SSRF)
  if (action === "test") {
    const rawUrl = cleanStr(body.endpointUrl || "", 260).replace(/\/+$/, "");
    const prompt = cleanStr(
      body.prompt || "Reply in one crisp sentence confirming this private OROCHI endpoint is online.",
      800
    );
    let parsedUrl;
    try {
      parsedUrl = new URL(rawUrl);
    } catch (_) {
      context.res = jsonRes(400, { ok: false, error: "Invalid endpoint URL." });
      return;
    }
    if (
      parsedUrl.protocol !== "https:" ||
      !/\.endpoints\.huggingface\.cloud$/i.test(parsedUrl.hostname)
    ) {
      context.res = jsonRes(400, {
        ok: false,
        error: "Test requests are only permitted against HTTPS Hugging Face Inference Endpoints.",
      });
      return;
    }

    const started = Date.now();
    const r = await hfRequest(`${parsedUrl.origin}/v1/chat/completions`, hfToken, {
      method: "POST",
      timeoutMs: 28000,
      body: {
        model: cleanStr(body.model || "default", 120) || "default",
        messages: [{ role: "user", content: prompt }],
        max_tokens: 180,
        temperature: 0.3,
        stream: false,
      },
    });
    const latencyMs = Date.now() - started;

    if (!r.ok) {
      context.res = jsonRes(r.status >= 400 && r.status < 600 ? r.status : 502, {
        ok: false,
        latencyMs,
        error:
          r.status === 503
            ? "Endpoint is still loading the model. Wait a moment and test again."
            : extractHfError(r.status, r.text, r.parsed),
      });
      return;
    }

    const choice =
      r.parsed && Array.isArray(r.parsed.choices) && r.parsed.choices[0] ? r.parsed.choices[0] : null;
    const reply =
      (choice && choice.message && choice.message.content) ||
      (choice && choice.text) ||
      (r.parsed && r.parsed.generated_text) ||
      "";

    context.res = jsonRes(200, {
      ok: true,
      latencyMs,
      reply: String(reply).trim().slice(0, 4000),
      model: (r.parsed && r.parsed.model) || "default",
      usage: (r.parsed && r.parsed.usage) || null,
    });
    return;
  }

  // Remaining actions require namespace
  const namespace = cleanStr(body.namespace || "", 96);
  if (!validateNamespace(namespace)) {
    context.res = jsonRes(400, { ok: false, error: "Invalid Hugging Face namespace." });
    return;
  }

  // 3. LIST ENDPOINTS
  if (action === "list") {
    const r = await hfRequest(`${HF_ENDPOINTS_BASE}/${encodeURIComponent(namespace)}`, hfToken);
    if (!r.ok) {
      context.res = jsonRes(r.status === 401 || r.status === 403 ? r.status : 400, {
        ok: false,
        error: extractHfError(r.status, r.text, r.parsed),
      });
      return;
    }
    const items = Array.isArray(r.parsed)
      ? r.parsed
      : r.parsed && Array.isArray(r.parsed.items)
        ? r.parsed.items
        : [];
    const endpoints = items
      .map(normalizeEndpoint)
      .filter(Boolean)
      .sort((a, b) => String(b.updatedAt || "").localeCompare(String(a.updatedAt || "")));

    context.res = jsonRes(200, { ok: true, namespace, endpoints });
    return;
  }

  // 4. DEPLOY ONE-CLICK OROCHI ENDPOINT
  if (action === "deploy") {
    const presetKey = cleanStr(body.preset || "", 32).toLowerCase();
    const rawModel = cleanStr(body.model || "", 220);
    const model = rawModel || (MODEL_PRESETS[presetKey] || "");
    if (!validateModelRepo(model)) {
      context.res = jsonRes(400, {
        ok: false,
        error: "Select a model preset or enter a valid Hugging Face model repository (org/model).",
      });
      return;
    }

    const instanceType = cleanStr(body.instanceType || "nvidia-l4", 32).toLowerCase();
    if (!ALLOWED_INSTANCE_TYPES.has(instanceType)) {
      context.res = jsonRes(400, { ok: false, error: "Unsupported GPU instance type." });
      return;
    }

    const region = cleanStr(body.region || "eu-west-1", 32).toLowerCase();
    if (!ALLOWED_REGIONS.has(region)) {
      context.res = jsonRes(400, { ok: false, error: "Unsupported cloud region." });
      return;
    }

    const rawKey = cleanStr(body.licenseKey || "trial", 512) || "trial";
    const endpointName = buildEndpointName(cleanStr(body.name || "", 40), model);
    const parsedTimeout = Number.isFinite(Number(body.scaleToZeroTimeout))
      ? Math.max(0, Math.min(1440, Math.round(Number(body.scaleToZeroTimeout))))
      : 15;
    const accessType = body.accessType === "public" ? "public" : "authenticated";

    const scaling =
      parsedTimeout > 0
        ? { minReplica: 0, maxReplica: 1, scaleToZeroTimeout: parsedTimeout }
        : { minReplica: 1, maxReplica: 1 };

    // Only non-reserved env vars in model.env (NVIDIA_DRIVER_CAPABILITIES & PORT are baked into the Dockerfile)
    const modelEnv = {
      OROCHI_LICENSE_KEY: rawKey,
    };

    const payload = {
      name: endpointName,
      type: accessType,
      provider: {
        vendor: "aws",
        region,
      },
      compute: {
        accelerator: "gpu",
        instanceType,
        instanceSize: "x1",
        scaling,
      },
      model: {
        framework: "custom",
        task: "custom",
        repository: model,
        image: {
          custom: {
            url: OROCHI_IMAGE_URL,
            port: 8000,
            healthRoute: "/health",
          },
        },
        env: modelEnv,
      },
    };

    const r = await hfRequest(`${HF_ENDPOINTS_BASE}/${encodeURIComponent(namespace)}`, hfToken, {
      method: "POST",
      body: payload,
      timeoutMs: 25000,
    });

    if (!r.ok) {
      context.res = jsonRes(r.status >= 400 && r.status < 600 ? r.status : 400, {
        ok: false,
        error: extractHfError(r.status, r.text, r.parsed),
      });
      return;
    }

    context.res = jsonRes(200, {
      ok: true,
      namespace,
      endpoint: normalizeEndpoint(r.parsed) || {
        name: endpointName,
        state: "pending",
        url: "",
        model,
        accelerator: "gpu",
        instanceType,
        instanceSize: "x1",
        region,
        isOrochi: true,
      },
    });
    return;
  }

  // Actions below require an endpoint name
  const name = cleanStr(body.name || "", 64).toLowerCase();
  if (!validateEndpointName(name)) {
    context.res = jsonRes(400, { ok: false, error: "Invalid endpoint name." });
    return;
  }

  const targetUrl = `${HF_ENDPOINTS_BASE}/${encodeURIComponent(namespace)}/${encodeURIComponent(name)}`;

  // 5. STATUS
  if (action === "status") {
    const r = await hfRequest(targetUrl, hfToken, { timeoutMs: 12000 });
    if (!r.ok) {
      context.res = jsonRes(r.status >= 400 && r.status < 600 ? r.status : 400, {
        ok: false,
        error: extractHfError(r.status, r.text, r.parsed),
      });
      return;
    }
    context.res = jsonRes(200, {
      ok: true,
      namespace,
      endpoint: normalizeEndpoint(r.parsed),
    });
    return;
  }

  // 6. LOGS
  if (action === "logs") {
    const r = await hfRequest(`${targetUrl}/logs`, hfToken, {
      accept: "text/plain, application/json",
      timeoutMs: 12000,
    });
    if (!r.ok) {
      // Newly created endpoints often return 404/400 before container logs exist
      if (r.status === 404 || r.status === 400) {
        context.res = jsonRes(200, { ok: true, lines: [] });
        return;
      }
      context.res = jsonRes(r.status >= 400 && r.status < 600 ? r.status : 400, {
        ok: false,
        error: extractHfError(r.status, r.text, r.parsed),
      });
      return;
    }

    let lines = [];
    if (Array.isArray(r.parsed)) {
      lines = r.parsed.map((item) =>
        typeof item === "string"
          ? item
          : `${item.timestamp || ""} ${item.message || item.msg || JSON.stringify(item)}`.trim()
      );
    } else if (r.parsed && Array.isArray(r.parsed.logs)) {
      lines = r.parsed.logs.map((x) => String(x));
    } else if (typeof r.text === "string" && r.text.trim()) {
      lines = r.text.split(/\r?\n/).filter((l) => l.trim().length > 0);
    }

    const safeLines = lines
      .slice(-140)
      .map((line) => String(line).replace(/hf_[A-Za-z0-9]{12,}/g, "hf_[REDACTED]").slice(0, 420));

    context.res = jsonRes(200, { ok: true, lines: safeLines });
    return;
  }

  // 7. PAUSE / RESUME / DELETE
  if (action === "pause" || action === "resume") {
    const r = await hfRequest(`${targetUrl}/${action}`, hfToken, {
      method: "POST",
      timeoutMs: 15000,
    });
    if (!r.ok) {
      context.res = jsonRes(r.status >= 400 && r.status < 600 ? r.status : 400, {
        ok: false,
        error: extractHfError(r.status, r.text, r.parsed),
      });
      return;
    }
    context.res = jsonRes(200, {
      ok: true,
      action,
      endpoint: normalizeEndpoint(r.parsed) || { name, state: action === "pause" ? "paused" : "pending" },
    });
    return;
  }

  if (action === "delete") {
    const r = await hfRequest(targetUrl, hfToken, {
      method: "DELETE",
      timeoutMs: 15000,
    });
    if (!r.ok && r.status !== 204) {
      context.res = jsonRes(r.status >= 400 && r.status < 600 ? r.status : 400, {
        ok: false,
        error: extractHfError(r.status, r.text, r.parsed),
      });
      return;
    }
    context.res = jsonRes(200, { ok: true, action: "delete", name });
    return;
  }

  context.res = jsonRes(400, { ok: false, error: `Unknown action: ${action}` });
};
