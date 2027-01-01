const https = require("https");

const REPO_FULL = "1picassoai/orochi";
const CACHE_TTL_MS = 300_000; // 5 minutes

const ALLOWED_ORIGIN = (process.env.OROCHI_ALLOWED_ORIGIN || "*").trim();

const DEFAULT_META = {
  ok: true,
  full_name: REPO_FULL,
  stars: 46,
  forks: 3,
  open_issues: 0,
  language: "C++17",
  license: "Apache-2.0",
  default_branch: "main",
  html_url: `https://github.com/${REPO_FULL}`,
  clone_url: `https://github.com/${REPO_FULL}.git`,
  latest_release: {
    tag: "v0.4.1",
    name: "v0.4.1",
    url: `https://github.com/${REPO_FULL}/releases/latest`,
    published_at: "",
  },
  latest_commit: {
    sha: "f942a5c",
    message: "Native Vulkan 1.2 + Metal 4 engine with OpenAI & Anthropic /v1/messages",
    date: "",
    url: `https://github.com/${REPO_FULL}/commits/main`,
  },
};

let cache = {
  data: null,
  fetchedAt: 0,
};

function ghGet(url) {
  return new Promise((resolve, reject) => {
    const headers = {
      "User-Agent": "orochi-repo-card/1.0 (+https://github.com/1picassoai/orochi)",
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
      res.on("data", (c) => {
        total += c.length;
        if (total > 512 * 1024) {
          req.destroy(new Error("GitHub response too large"));
          return;
        }
        chunks.push(c);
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

    req.on("timeout", () => req.destroy(new Error("GitHub timeout")));
    req.on("error", reject);
  });
}

async function fetchRepoMetadata() {
  const now = Date.now();
  if (cache.data && now - cache.fetchedAt < CACHE_TTL_MS) {
    return cache.data;
  }

  const merged = {
    ...DEFAULT_META,
    latest_release: { ...DEFAULT_META.latest_release },
    latest_commit: { ...DEFAULT_META.latest_commit },
  };

  try {
    const [repoRes, relRes, commitRes] = await Promise.all([
      ghGet(`https://api.github.com/repos/${REPO_FULL}`).catch(() => ({ status: 0, json: null })),
      ghGet(`https://api.github.com/repos/${REPO_FULL}/releases/latest`).catch(() => ({ status: 0, json: null })),
      ghGet(`https://api.github.com/repos/${REPO_FULL}/commits/main`).catch(() => ({ status: 0, json: null })),
    ]);

    if (repoRes.status === 200 && repoRes.json) {
      const r = repoRes.json;
      if (typeof r.stargazers_count === "number") merged.stars = r.stargazers_count;
      if (typeof r.forks_count === "number") merged.forks = r.forks_count;
      if (typeof r.open_issues_count === "number") merged.open_issues = r.open_issues_count;
      if (r.license && r.license.spdx_id) merged.license = r.license.spdx_id;
      if (r.default_branch) merged.default_branch = r.default_branch;
    }

    if (relRes.status === 200 && relRes.json && relRes.json.tag_name) {
      merged.latest_release = {
        tag: String(relRes.json.tag_name),
        name: String(relRes.json.name || relRes.json.tag_name),
        url: String(relRes.json.html_url || DEFAULT_META.latest_release.url),
        published_at: String(relRes.json.published_at || ""),
      };
    }

    if (commitRes.status === 200 && commitRes.json && commitRes.json.sha) {
      const rawMsg = (commitRes.json.commit && commitRes.json.commit.message) || "";
      const firstLine = String(rawMsg).split("\n")[0].trim().slice(0, 96);
      merged.latest_commit = {
        sha: String(commitRes.json.sha).slice(0, 7),
        message: firstLine || DEFAULT_META.latest_commit.message,
        date: String((commitRes.json.commit && commitRes.json.commit.committer && commitRes.json.commit.committer.date) || ""),
        url: String(commitRes.json.html_url || DEFAULT_META.latest_commit.url),
      };
    }

    cache = { data: merged, fetchedAt: now };
  } catch (_) {
    if (cache.data) return cache.data;
  }

  return cache.data || merged;
}

module.exports = async function (context, req) {
  const method = String((req && req.method) || "GET").toUpperCase();
  const baseHeaders = {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "public, max-age=120",
    "X-Content-Type-Options": "nosniff",
    "X-Powered-By": "OROCHI",
    "Access-Control-Allow-Origin": ALLOWED_ORIGIN,
    "Access-Control-Allow-Methods": "GET, OPTIONS",
  };

  if (method === "OPTIONS") {
    context.res = { status: 204, headers: baseHeaders, body: "" };
    return;
  }

  const data = await fetchRepoMetadata();
  context.res = {
    status: 200,
    headers: baseHeaders,
    body: JSON.stringify(data),
  };
};
