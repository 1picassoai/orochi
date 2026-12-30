const crypto = require("crypto");
let TableClient = null;
try {
  ({ TableClient } = require("@azure/data-tables"));
} catch (_) {
  TableClient = null;
}

const ACCOUNTS_TABLE = "OrochiAccounts";
const INVOICES_TABLE = "OrochiInvoices";

// Graceful in-memory fallback when OROCHI_STATS_STORAGE is absent during local testing
const memoryAccounts = new Map();
const memoryInvoices = new Map();

const PLANS = {
  free: {
    id: "free",
    name: "Free",
    netGbp: 0,
    standardGbp: 0,
    endpoints: 1,
    concurrency: "Up to 2 concurrent users",
    description: "Free Tier (1 endpoint, up to 2 concurrent users, unlimited tokens, no expiry)",
  },
  founding_starter: {
    id: "founding_starter",
    name: "Founding Starter",
    netGbp: 29,
    standardGbp: 49,
    endpoints: 1,
    concurrency: "Up to 16 concurrent users",
    description:
      "OROCHI-Serve Founding Starter License (1 Endpoint / Month, up to 16 concurrent users, unlimited tokens)",
  },
  founding_team: {
    id: "founding_team",
    name: "Founding Team",
    netGbp: 99,
    standardGbp: 149,
    endpoints: 5,
    concurrency: "Up to 32 concurrent users / GPU",
    description:
      "OROCHI-Serve Founding Team License (Up to 5 Endpoints / Month, up to 32 concurrent users/GPU, unlimited tokens)",
  },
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

function cleanCountry(v) {
  const c = cleanStr(v || "GB", 8).toUpperCase().replace(/[^A-Z]/g, "").slice(0, 2);
  return c.length === 2 ? c : "GB";
}

function parseClientPrincipal(req) {
  const header = req.headers["x-ms-client-principal"];
  if (!header) return null;
  try {
    const decoded = Buffer.from(String(header), "base64").toString("utf8");
    const principal = JSON.parse(decoded);
    if (!principal || !principal.userId || !principal.identityProvider) return null;
    const roles = Array.isArray(principal.userRoles) ? principal.userRoles : [];
    if (roles.length > 0 && !roles.includes("authenticated")) return null;
    return {
      identityProvider: cleanStr(principal.identityProvider, 32).toLowerCase(),
      userId: cleanStr(principal.userId, 160),
      userDetails: cleanStr(principal.userDetails || "", 160),
      userRoles: roles,
    };
  } catch (_) {
    return null;
  }
}

function accountRowKey(principal) {
  return crypto
    .createHash("sha256")
    .update(`${principal.identityProvider}:${principal.userId}`)
    .digest("hex")
    .slice(0, 32);
}

function buildDefaultAccount(principal) {
  const looksEmail = principal.userDetails.includes("@") ? principal.userDetails : "";
  const now = new Date().toISOString();
  return {
    accountId: accountRowKey(principal),
    identityProvider: principal.identityProvider,
    userId: principal.userId,
    userDetails: principal.userDetails,
    companyName: "",
    billingEmail: looksEmail,
    vatNumber: "",
    country: "GB",
    plan: "free",
    licenseKey: "trial",
    licenseStatus: "active",
    createdAt: now,
    updatedAt: now,
  };
}

function formatAccount(raw, principal) {
  const base = buildDefaultAccount(principal);
  if (!raw) return base;
  const plan = PLANS[raw.plan] ? raw.plan : "free";
  return {
    accountId: base.accountId,
    identityProvider: raw.identityProvider || base.identityProvider,
    userId: raw.userId || base.userId,
    userDetails: raw.userDetails || base.userDetails,
    companyName: cleanStr(raw.companyName || "", 160),
    billingEmail: cleanStr(raw.billingEmail || base.billingEmail, 160),
    vatNumber: cleanStr(raw.vatNumber || "", 48),
    country: cleanCountry(raw.country || "GB"),
    plan,
    licenseKey: cleanStr(raw.licenseKey || "trial", 512) || "trial",
    licenseStatus: cleanStr(raw.licenseStatus || "active", 32) || "active",
    createdAt: raw.createdAt || base.createdAt,
    updatedAt: raw.updatedAt || base.updatedAt,
  };
}

function formatInvoice(e) {
  return {
    invoiceNo: cleanStr(e.invoiceNo || e.rowKey || "", 40),
    issuedAt: e.issuedAt || "",
    dueAt: e.dueAt || "",
    companyName: cleanStr(e.companyName || "", 160),
    billingEmail: cleanStr(e.billingEmail || "", 160),
    vatNumber: cleanStr(e.vatNumber || "", 48),
    country: cleanCountry(e.country || "GB"),
    poReference: cleanStr(e.poReference || "", 64),
    plan: PLANS[e.plan] ? e.plan : "founding_starter",
    planName: cleanStr(e.planName || "", 64),
    description: cleanStr(e.description || "", 240),
    netGbp: Number(e.netGbp || 0),
    vatRate: Number(e.vatRate || 0),
    vatGbp: Number(e.vatGbp || 0),
    totalGbp: Number(e.totalGbp || 0),
    vatNote: cleanStr(e.vatNote || "", 140),
    status: cleanStr(e.status || "issued", 24),
    currency: "GBP",
  };
}

async function loadAccountAndInvoices(conn, principal) {
  const rk = accountRowKey(principal);
  if (!conn || !TableClient) {
    const acc = memoryAccounts.get(rk) || buildDefaultAccount(principal);
    if (!memoryAccounts.has(rk)) memoryAccounts.set(rk, acc);
    const invs = (memoryInvoices.get(rk) || []).slice().sort((a, b) => b.issuedAt.localeCompare(a.issuedAt));
    return { account: acc, invoices: invs, storageMode: "memory" };
  }

  const accClient = TableClient.fromConnectionString(conn, ACCOUNTS_TABLE);
  const invClient = TableClient.fromConnectionString(conn, INVOICES_TABLE);
  await Promise.all([
    accClient.createTable().catch(() => {}),
    invClient.createTable().catch(() => {}),
  ]);

  let account = null;
  try {
    const entity = await accClient.getEntity("account", rk);
    account = formatAccount(entity, principal);
  } catch (err) {
    if (err && err.statusCode === 404) {
      account = buildDefaultAccount(principal);
      await accClient
        .upsertEntity(
          {
            partitionKey: "account",
            rowKey: rk,
            ...account,
          },
          "Merge"
        )
        .catch(() => {});
    } else {
      throw err;
    }
  }

  const invoices = [];
  const escapedPk = rk.replace(/'/g, "''");
  for await (const e of invClient.listEntities({
    queryOptions: { filter: `PartitionKey eq '${escapedPk}'` },
  })) {
    invoices.push(formatInvoice(e));
  }
  invoices.sort((a, b) => String(b.issuedAt || "").localeCompare(String(a.issuedAt || "")));

  return { account, invoices, storageMode: "azure_tables" };
}

async function saveAccount(conn, account) {
  const rk = account.accountId;
  if (!conn || !TableClient) {
    memoryAccounts.set(rk, account);
    return;
  }
  const accClient = TableClient.fromConnectionString(conn, ACCOUNTS_TABLE);
  await accClient.createTable().catch(() => {});
  await accClient.upsertEntity(
    {
      partitionKey: "account",
      rowKey: rk,
      ...account,
    },
    "Merge"
  );
}

async function saveInvoice(conn, accountId, invoice) {
  if (!conn || !TableClient) {
    const list = memoryInvoices.get(accountId) || [];
    list.unshift(invoice);
    memoryInvoices.set(accountId, list);
    return;
  }
  const invClient = TableClient.fromConnectionString(conn, INVOICES_TABLE);
  await invClient.createTable().catch(() => {});
  await invClient.createEntity({
    partitionKey: accountId,
    rowKey: invoice.invoiceNo,
    ...invoice,
  });
}

function generateInvoiceNumber(existingInvoices) {
  const now = new Date();
  const ymd = now.toISOString().slice(0, 10).replace(/-/g, "");
  const prefix = `DVC-${ymd}-`;
  const existingSet = new Set(existingInvoices.map((i) => i.invoiceNo));
  let seq = 101 + existingInvoices.filter((i) => String(i.invoiceNo || "").startsWith(prefix)).length;
  let candidate = `${prefix}${String(seq).padStart(4, "0")}`;
  while (existingSet.has(candidate)) {
    seq += 1;
    candidate = `${prefix}${String(seq).padStart(4, "0")}`;
  }
  // Append 2-char random suffix only if seq exceeds 9999
  if (seq > 9999) {
    candidate = `${prefix}${crypto.randomBytes(2).toString("hex").toUpperCase()}`;
  }
  return candidate;
}

module.exports = async function (context, req) {
  if (req.method === "OPTIONS") {
    context.res = { status: 204 };
    return;
  }

  const principal = parseClientPrincipal(req);
  if (!principal) {
    context.res = jsonRes(401, { ok: false, error: "Sign in required." });
    return;
  }

  const conn = process.env.OROCHI_STATS_STORAGE || "";
  const billingPortalUrl = cleanStr(process.env.OROCHI_BILLING_PORTAL_URL || "", 260);

  let state;
  try {
    state = await loadAccountAndInvoices(conn, principal);
  } catch (err) {
    context.log.error("portal load failed:", err && err.message ? err.message : String(err));
    context.res = jsonRes(500, { ok: false, error: "Could not load account profile." });
    return;
  }

  if (req.method === "GET") {
    context.res = jsonRes(200, {
      ok: true,
      user: {
        identityProvider: principal.identityProvider,
        userId: principal.userId,
        userDetails: principal.userDetails,
      },
      account: state.account,
      invoices: state.invoices,
      plans: PLANS,
      billingPortalUrl,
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

  const action = cleanStr(body.action || "save_profile", 32).toLowerCase();

  if (action === "save_profile" || action === "switch_plan") {
    const nextPlan = body.plan && PLANS[body.plan] ? body.plan : state.account.plan;
    const nextAccount = {
      ...state.account,
      companyName:
        body.companyName !== undefined
          ? cleanStr(body.companyName, 160)
          : state.account.companyName,
      billingEmail:
        body.billingEmail !== undefined
          ? cleanStr(body.billingEmail, 160)
          : state.account.billingEmail,
      vatNumber:
        body.vatNumber !== undefined ? cleanStr(body.vatNumber, 48) : state.account.vatNumber,
      country:
        body.country !== undefined ? cleanCountry(body.country) : state.account.country,
      plan: nextPlan,
      licenseStatus:
        nextPlan === "free"
          ? "active"
          : state.account.licenseKey !== "trial"
            ? "active"
            : "pending_invoice",
      updatedAt: new Date().toISOString(),
    };

    try {
      await saveAccount(conn, nextAccount);
    } catch (err) {
      context.log.error("portal save failed:", err && err.message ? err.message : String(err));
      context.res = jsonRes(500, { ok: false, error: "Could not save billing profile." });
      return;
    }

    context.res = jsonRes(200, {
      ok: true,
      account: nextAccount,
      invoices: state.invoices,
      plans: PLANS,
      billingPortalUrl,
    });
    return;
  }

  if (action === "issue_invoice") {
    const planId =
      body.plan === "founding_team" || body.plan === "founding_starter"
        ? body.plan
        : state.account.plan === "founding_team"
          ? "founding_team"
          : "founding_starter";
    const planDef = PLANS[planId];

    const companyName = cleanStr(
      body.companyName !== undefined ? body.companyName : state.account.companyName,
      160
    );
    const billingEmail = cleanStr(
      body.billingEmail !== undefined ? body.billingEmail : state.account.billingEmail,
      160
    );
    const vatNumber = cleanStr(
      body.vatNumber !== undefined ? body.vatNumber : state.account.vatNumber,
      48
    );
    const country = cleanCountry(
      body.country !== undefined ? body.country : state.account.country
    );
    const poReference = cleanStr(body.poReference || "", 64);

    if (!companyName || !billingEmail || !billingEmail.includes("@")) {
      context.res = jsonRes(400, {
        ok: false,
        error: "Enter your company name and a valid billing email to issue an invoice.",
      });
      return;
    }

    const now = new Date();
    const due = new Date(now.getTime() + 14 * 86400_000);
    const isUk = country === "GB";
    const netGbp = Number(planDef.netGbp.toFixed(2));
    const vatRate = isUk ? 0.2 : 0.0;
    const vatGbp = Number((netGbp * vatRate).toFixed(2));
    const totalGbp = Number((netGbp + vatGbp).toFixed(2));
    const vatNote = isUk
      ? "UK Standard Rate VAT (20%)"
      : "0% VAT (Non-UK B2B Reverse Charge - Article 44)";

    const invoiceNo = generateInvoiceNumber(state.invoices);
    const invoice = {
      invoiceNo,
      issuedAt: now.toISOString(),
      dueAt: due.toISOString(),
      companyName,
      billingEmail,
      vatNumber,
      country,
      poReference,
      plan: planId,
      planName: planDef.name,
      description: planDef.description,
      netGbp,
      vatRate,
      vatGbp,
      totalGbp,
      vatNote,
      status: "issued",
      currency: "GBP",
    };

    const nextAccount = {
      ...state.account,
      companyName,
      billingEmail,
      vatNumber,
      country,
      plan: planId,
      licenseStatus: state.account.licenseKey !== "trial" ? "active" : "pending_invoice",
      updatedAt: now.toISOString(),
    };

    try {
      await saveAccount(conn, nextAccount);
      await saveInvoice(conn, nextAccount.accountId, invoice);
    } catch (err) {
      context.log.error("invoice write failed:", err && err.message ? err.message : String(err));
      context.res = jsonRes(500, { ok: false, error: "Could not issue invoice." });
      return;
    }

    const nextInvoices = [invoice, ...state.invoices];
    context.res = jsonRes(200, {
      ok: true,
      invoice,
      account: nextAccount,
      invoices: nextInvoices,
      plans: PLANS,
      billingPortalUrl,
    });
    return;
  }

  context.res = jsonRes(400, { ok: false, error: `Unknown action: ${action}` });
};
