const crypto = require("crypto");
const { TableClient } = require("@azure/data-tables");

const TABLE_NAME = "OrochiEvents";

const JSON_HEADERS = {
  "Content-Type": "application/json; charset=utf-8",
  "Cache-Control": "no-store",
  "X-Content-Type-Options": "nosniff",
};

function checkAuth(req) {
  const expected = (process.env.OROCHI_STATS_KEY || "").trim();
  if (!expected || expected.length < 8) return false;
  const auth = String(req.headers["authorization"] || "");
  const hdr = String(req.headers["x-admin-key"] || "");
  const token = hdr ? hdr.trim() : (auth.startsWith("Bearer ") ? auth.slice(7).trim() : "");
  if (!token) return false;
  // Compare fixed-length SHA-256 digests in constant time to avoid length or timing leaks
  const a = crypto.createHash("sha256").update(token, "utf8").digest();
  const b = crypto.createHash("sha256").update(expected, "utf8").digest();
  return crypto.timingSafeEqual(a, b);
}

module.exports = async function (context, req) {
  if (req.method !== "GET") {
    context.res = {
      status: 405,
      headers: JSON_HEADERS,
      body: JSON.stringify({ error: "Method not allowed" }),
    };
    return;
  }

  if (!checkAuth(req)) {
    context.res = {
      status: 401,
      headers: JSON_HEADERS,
      body: JSON.stringify({ error: "Unauthorized" }),
    };
    return;
  }

  const conn = process.env.OROCHI_STATS_STORAGE;
  if (!conn) {
    context.res = {
      status: 503,
      headers: JSON_HEADERS,
      body: JSON.stringify({ error: "Service unavailable" }),
    };
    return;
  }

  try {
    const hours = Math.min(24 * 30, Math.max(1, parseInt(req.query.hours || "72", 10) || 72));
    const cutoffMs = Date.now() - hours * 3600_000;
    const startDay = new Date(cutoffMs).toISOString().slice(0, 10);

    const client = TableClient.fromConnectionString(conn, TABLE_NAME);
    await client.createTable().catch(() => {});

    const rows = [];
    let filteredOwner = 0;
    const iter = client.listEntities({
      queryOptions: { filter: `PartitionKey ge '${startDay}'` },
    });
    for await (const e of iter) {
      const t = Date.parse(e.ts || "");
      if (!Number.isNaN(t) && t >= cutoffMs) {
        if (e.ip_hash === "7070b3c459bb819f" || (e.country === "GB" && String(e.city || "").toLowerCase() === "ipswich")) {
          filteredOwner++;
          continue;
        }
        rows.push(e);
      }
    }

    const uniquesAll = new Set();
    const scrolledUniques = new Set();
    let pageviews = 0, clickGithub = 0, clickSponsor = 0, clickTeams = 0, clickModels = 0, clickBench = 0, clickCsv = 0;

    const byCountry = new Map();
    const byCampaign = new Map();
    const byReferrer = new Map();
    const byPage = new Map();
    const byDevice = { desktop: 0, mobile: 0 };
    const byHour = new Map();

    for (const r of rows) {
      const ev = r.event || "pageview";
      const iph = r.ip_hash || "anon";
      const cc = r.country || "XX";
      const cname = r.country_name || cc;
      const utmC = r.utm_campaign || "";
      const utmT = r.utm_content || "";
      const camp = utmC && utmT
        ? `${utmC} / ${utmT}`
        : (utmT || utmC || (r.utm_source ? `${r.utm_source} (no group)` : "organic / untagged"));
      const ref = r.ref_host || "direct";
      const pg = r.page || "/";

      if (!byCountry.has(cc)) {
        byCountry.set(cc, { code: cc, name: cname, uniques: new Set(), pageviews: 0, github: 0, sponsor: 0, teams: 0, bench: 0, csv: 0, scrolled: new Set() });
      }
      const cObj = byCountry.get(cc);

      if (!byCampaign.has(camp)) {
        byCampaign.set(camp, { campaign: camp, source: r.utm_source || "", group: utmT || "", uniques: new Set(), pageviews: 0, github: 0, sponsor: 0, teams: 0, models: 0, bench: 0, csv: 0, scrolled: new Set() });
      }
      const mObj = byCampaign.get(camp);

      uniquesAll.add(iph);
      cObj.uniques.add(iph);
      mObj.uniques.add(iph);

      if (ev === "pageview") {
        pageviews++;
        cObj.pageviews++;
        mObj.pageviews++;
        byReferrer.set(ref, (byReferrer.get(ref) || 0) + 1);
        byPage.set(pg, (byPage.get(pg) || 0) + 1);
        if (r.device === "mobile") byDevice.mobile++; else byDevice.desktop++;
        const hr = (r.ts || "").slice(0, 13) + ":00Z";
        byHour.set(hr, (byHour.get(hr) || 0) + 1);
      } else if (ev === "scroll_50" || ev === "human_active") {
        scrolledUniques.add(iph);
        cObj.scrolled.add(iph);
        mObj.scrolled.add(iph);
      } else if (ev === "click_github") {
        clickGithub++;
        cObj.github++;
        mObj.github++;
      } else if (ev === "click_sponsor") {
        clickSponsor++;
        cObj.sponsor++;
        mObj.sponsor++;
      } else if (ev === "click_teams") {
        clickTeams++;
        cObj.teams++;
        mObj.teams++;
      } else if (ev === "click_models") {
        clickModels++;
        mObj.models++;
      } else if (ev === "click_benchmarks") {
        clickBench++;
        cObj.bench++;
        mObj.bench++;
      } else if (ev === "click_csv") {
        clickCsv++;
        cObj.csv++;
        mObj.csv++;
      }
    }

    const countries = Array.from(byCountry.values())
      .map((c) => ({
        code: c.code,
        name: c.name,
        uniques: c.uniques.size,
        pageviews: c.pageviews,
        engaged: c.scrolled.size,
        github: c.github,
        sponsor: c.sponsor,
        teams: c.teams,
        bench: c.bench,
        csv: c.csv,
      }))
      .sort((a, b) => b.uniques - a.uniques || b.pageviews - a.pageviews);

    const campaigns = Array.from(byCampaign.values())
      .map((c) => ({
        campaign: c.campaign,
        source: c.source,
        group: c.group,
        uniques: c.uniques.size,
        pageviews: c.pageviews,
        engaged: c.scrolled.size,
        github: c.github,
        sponsor: c.sponsor,
        teams: c.teams,
        models: c.models,
        bench: c.bench,
        csv: c.csv,
      }))
      .sort((a, b) => b.uniques - a.uniques || b.pageviews - a.pageviews);

    const referrers = Array.from(byReferrer.entries())
      .map(([host, count]) => ({ host, count }))
      .sort((a, b) => b.count - a.count)
      .slice(0, 20);

    const pages = Array.from(byPage.entries())
      .map(([page, count]) => ({ page, count }))
      .sort((a, b) => b.count - a.count);

    const timeline = Array.from(byHour.entries())
      .map(([hour, views]) => ({ hour, views }))
      .sort((a, b) => a.hour.localeCompare(b.hour));

    const recent = rows
      .slice(-50)
      .reverse()
      .map((r) => ({
        ts: r.ts,
        country: r.country,
        city: r.city,
        page: r.page,
        event: r.event,
        campaign: r.utm_campaign && r.utm_content ? `${r.utm_campaign}/${r.utm_content}` : (r.utm_content || r.utm_campaign || r.utm_source || ""),
        ref: r.ref_host,
        device: r.device,
        visitor: r.ip_hash,
      }));

    const model_requests = [];
    try {
      const reqClient = TableClient.fromConnectionString(conn, "OrochiRequests");
      await reqClient.createTable().catch(() => {});
      for await (const e of reqClient.listEntities()) {
        model_requests.push({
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
      model_requests.sort((a, b) => (b.ts > a.ts ? 1 : -1));
    } catch (_) {}

    context.res = {
      status: 200,
      headers: JSON_HEADERS,
      body: JSON.stringify({
        hours,
        generated_at: new Date().toISOString(),
        totals: {
          uniques: uniquesAll.size,
          pageviews,
          engaged_humans: scrolledUniques.size,
          engaged_pct: uniquesAll.size ? Math.round((scrolledUniques.size / uniquesAll.size) * 100) : 0,
          click_github: clickGithub,
          click_sponsor: clickSponsor,
          click_teams: clickTeams,
          click_models: clickModels,
          click_benchmarks: clickBench,
          click_csv: clickCsv,
          model_requests_count: model_requests.length,
          filtered_owner: filteredOwner,
          devices: byDevice,
        },
        countries,
        campaigns,
        referrers,
        pages,
        timeline,
        recent,
        model_requests: model_requests.slice(0, 100),
      }),
    };
  } catch (err) {
    context.log.error("stats query failed:", err && err.message ? err.message : "unknown");
    context.res = {
      status: 500,
      headers: JSON_HEADERS,
      body: JSON.stringify({ error: "Internal server error" }),
    };
  }
};
