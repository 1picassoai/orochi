const https = require("https");

const REPO_OWNER = "1picassoai";
const REPO_NAME = "orochi";
const REPO_FULL = `${REPO_OWNER}/${REPO_NAME}`;
const REPO_FULL_LOWER = REPO_FULL.toLowerCase();

const MAX_BODY_BYTES = 1024;
const STAR_CACHE_TTL_MS = 60_000;
const USERNAME_RE = /^[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,37}[a-zA-Z0-9])?$/;

const COMMUNITY_PLAN = "Community Unlimited (32 concurrent users)";
const COMMUNITY_LICENSE_KEY =
  "oro_lic_eyJjaWQiOiJvcm9jaGlfZ2l0aHViX3N0YXJnYXplciIsInBsYW4iOiJjb21tdW5pdHlfc3RhciIsIm1heF9zbG90cyI6MzIsImV4cCI6MTgzMDE5MTg4MywiaWF0IjoxNzk4NjU1ODgzfQ._ILhxnuBTYBRozl7ndf0tvG9cQe8QQ4eeEAzmnEI2VVAMwdiFb-fW_Inrc_1oA6p8htCaSup8mmdONi2BqaFCw";

const MILESTONES = [
  { stars: 100, label: "Live Hosted 70B Endpoint" },
  { stars: 500, label: "Live Hosted 671B DeepSeek-R1" },
  { stars: 1000, label: "Live Hosted 1T Kimi-K2" },
];

const BASE_HEADERS = {
  "Cache-Control": "no-store",
  "X-Content-Type-Options": "nosniff",
};

const JSON_HEADERS = {
  "Content-Type": "application/json; charset=utf-8",
  ...BASE_HEADERS,
};

let starCache = {
  stars: null,
  fetchedAt: 0,
};

let customHttpGet = null;

function defaultGithubGet(url) {
  return new Promise((resolve, reject) => {
    const headers = {
      "User-Agent": "orochi-star-unlock/1.0 (+https://github.com/1picassoai/orochi)",
      Accept: "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28",
    };
    const token = (process.env.GITHUB_TOKEN || "").trim();
    if (token) {
      headers.Authorization = `Bearer ${token}`;
    }

    const req = https.get(url, { timeout: 6000, headers }, (res) => {
      const chunks = [];
      let total = 0;
      res.on("data", (chunk) => {
        total += chunk.length;
        if (total > 1024 * 1024) {
          req.destroy(new Error("GitHub response too large"));
          return;
        }
        chunks.push(chunk);
      });
      res.on("end", () => {
        const text = Buffer.concat(chunks).toString("utf8");
        let json = null;
        try {
          json = text ? JSON.parse(text) : null;
        } catch (_) {
          json = null;
        }
        resolve({ status: res.statusCode || 0, json });
      });
    });

    req.on("timeout", () => {
      req.destroy(new Error("GitHub request timed out"));
    });
    req.on("error", reject);
  });
}

function githubGet(url) {
  const fn = customHttpGet || defaultGithubGet;
  return fn(url);
}

function parseBoundedBody(req) {
  const raw = req && req.rawBody !== undefined ? req.rawBody : req ? req.body : undefined;
  if (raw === undefined || raw === null || raw === "") {
    return { tooLarge: false, body: {}, invalidJson: false };
  }
  if (typeof raw === "string") {
    if (Buffer.byteLength(raw, "utf8") > MAX_BODY_BYTES) {
      return { tooLarge: true, body: {}, invalidJson: false };
    }
    try {
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        return { tooLarge: false, body: {}, invalidJson: true };
      }
      return { tooLarge: false, body: parsed, invalidJson: false };
    } catch (_) {
      return { tooLarge: false, body: {}, invalidJson: true };
    }
  }
  if (Buffer.isBuffer(raw)) {
    if (raw.length > MAX_BODY_BYTES) {
      return { tooLarge: true, body: {}, invalidJson: false };
    }
    try {
      const parsed = JSON.parse(raw.toString("utf8"));
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        return { tooLarge: false, body: {}, invalidJson: true };
      }
      return { tooLarge: false, body: parsed, invalidJson: false };
    } catch (_) {
      return { tooLarge: false, body: {}, invalidJson: true };
    }
  }
  if (typeof raw === "object") {
    try {
      if (Buffer.byteLength(JSON.stringify(raw), "utf8") > MAX_BODY_BYTES) {
        return { tooLarge: true, body: {}, invalidJson: false };
      }
    } catch (_) {
      return { tooLarge: false, body: {}, invalidJson: true };
    }
    return { tooLarge: false, body: raw, invalidJson: false };
  }
  return { tooLarge: false, body: {}, invalidJson: true };
}

async function getLiveStarCount() {
  const now = Date.now();
  if (starCache.stars !== null && now - starCache.fetchedAt < STAR_CACHE_TTL_MS) {
    return starCache.stars;
  }
  try {
    const res = await githubGet(`https://api.github.com/repos/${REPO_FULL}`);
    if (res && res.status === 200 && res.json && typeof res.json.stargazers_count === "number") {
      starCache = { stars: res.json.stargazers_count, fetchedAt: now };
      return starCache.stars;
    }
  } catch (_) {}
  return starCache.stars !== null ? starCache.stars : 0;
}

function resolveNextMilestone(stars) {
  for (let i = 0; i < MILESTONES.length; i++) {
    if (stars < MILESTONES[i].stars) return MILESTONES[i];
  }
  return MILESTONES[MILESTONES.length - 1];
}

async function checkUserStarred(username) {
  const lower = username.toLowerCase();
  let rateLimited = false;

  // Step 1: Check user's most recently starred 100 repos (1 single API call for recent stargazers!)
  try {
    const res = await githubGet(
      `https://api.github.com/users/${encodeURIComponent(username)}/starred?per_page=100&sort=created&direction=desc`
    );
    if (res.status === 404) {
      return { starred: false, rateLimited: false };
    }
    if (res.status === 200 && Array.isArray(res.json)) {
      for (let i = 0; i < res.json.length; i++) {
        const repo = res.json[i];
        if (repo && typeof repo.full_name === "string" && repo.full_name.toLowerCase() === REPO_FULL_LOWER) {
          return { starred: true, rateLimited: false };
        }
      }
      // If user has fewer than 100 total starred repos, we already checked their entire star list!
      if (res.json.length < 100) {
        return { starred: false, rateLimited: false };
      }
    } else if (res.status === 403 || res.status === 429) {
      rateLimited = true;
    }
  } catch (_) {
    rateLimited = true;
  }

  // Step 2: Fallback — scan repo stargazers up to 5 pages (500 stargazers)
  let checkedAtLeastOnePage = false;
  for (let page = 1; page <= 5; page++) {
    try {
      const res = await githubGet(
        `https://api.github.com/repos/${REPO_FULL}/stargazers?per_page=100&page=${page}`
      );
      if (res.status === 200 && Array.isArray(res.json)) {
        checkedAtLeastOnePage = true;
        for (let i = 0; i < res.json.length; i++) {
          const u = res.json[i];
          if (u && typeof u.login === "string" && u.login.toLowerCase() === lower) {
            return { starred: true, rateLimited: false };
          }
        }
        if (res.json.length < 100) {
          return { starred: false, rateLimited: false };
        }
      } else if (res.status === 403 || res.status === 429) {
        rateLimited = true;
        break;
      } else {
        break;
      }
    } catch (_) {
      rateLimited = true;
      break;
    }
  }

  if (!checkedAtLeastOnePage && rateLimited) {
    return { starred: false, rateLimited: true };
  }
  return { starred: false, rateLimited: false };
}

async function starUnlockHandler(context, req) {
  const method = String((req && req.method) || "GET").toUpperCase();

  if (method === "OPTIONS") {
    context.res = { status: 204, headers: BASE_HEADERS };
    return;
  }

  if (method === "GET") {
    const stars = await getLiveStarCount();
    context.res = {
      status: 200,
      headers: JSON_HEADERS,
      body: JSON.stringify({
        ok: true,
        repo: REPO_FULL,
        stars,
        nextMilestone: resolveNextMilestone(stars),
        milestones: MILESTONES,
      }),
    };
    return;
  }

  if (method !== "POST") {
    context.res = {
      status: 405,
      headers: JSON_HEADERS,
      body: JSON.stringify({ ok: false, error: "Method not allowed" }),
    };
    return;
  }

  const parsed = parseBoundedBody(req);
  if (parsed.tooLarge) {
    context.res = {
      status: 413,
      headers: JSON_HEADERS,
      body: JSON.stringify({ ok: false, error: "Payload too large" }),
    };
    return;
  }
  if (parsed.invalidJson) {
    context.res = {
      status: 400,
      headers: JSON_HEADERS,
      body: JSON.stringify({ ok: false, error: "Invalid JSON body" }),
    };
    return;
  }

  const rawUsername = typeof parsed.body.username === "string" ? parsed.body.username.trim().replace(/^@/, "") : "";
  if (!rawUsername || !USERNAME_RE.test(rawUsername)) {
    context.res = {
      status: 400,
      headers: JSON_HEADERS,
      body: JSON.stringify({
        ok: false,
        error: "Please enter a valid public GitHub username (letters, numbers, and single hyphens).",
      }),
    };
    return;
  }

  const check = await checkUserStarred(rawUsername);
  if (check.rateLimited) {
    context.res = {
      status: 503,
      headers: JSON_HEADERS,
      body: JSON.stringify({
        ok: false,
        error: "GitHub verification is momentarily busy. Please wait a few seconds and click Verify again.",
      }),
    };
    return;
  }

  if (!check.starred) {
    context.res = {
      status: 200,
      headers: JSON_HEADERS,
      body: JSON.stringify({
        ok: true,
        starred: false,
        message: `No star found yet for @${rawUsername} on ${REPO_FULL}. Star the repo and click Verify again.`,
      }),
    };
    return;
  }

  const stars = await getLiveStarCount();
  context.res = {
    status: 200,
    headers: JSON_HEADERS,
    body: JSON.stringify({
      ok: true,
      starred: true,
      username: rawUsername,
      stars,
      plan: COMMUNITY_PLAN,
      licenseKey: COMMUNITY_LICENSE_KEY,
    }),
  };
}

starUnlockHandler._setHttpGetForTests = function (fn) {
  customHttpGet = typeof fn === "function" ? fn : null;
  starCache = { stars: null, fetchedAt: 0 };
};

starUnlockHandler._resetForTests = function () {
  customHttpGet = null;
  starCache = { stars: null, fetchedAt: 0 };
};

module.exports = starUnlockHandler;
