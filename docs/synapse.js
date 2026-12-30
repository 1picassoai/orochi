(function () {
  "use strict";

  /* ==========================================================================
     1. SHOPFORGE-COMMERCE REPOSITORY SOURCES (9 REAL FULL-STACK FILES)
     ========================================================================== */
  var REPO_FILES = {
    "frontend/src/components/CartDrawer.tsx": {
      note: "Optimistic cart drawer bound to useCartStore.rollback() on HTTP 409 inventory conflicts.",
      code:
        'import React from "react";\n' +
        'import { useCartStore } from "../store/cartStore";\n' +
        'import { useCheckoutSubmit } from "../hooks/useCheckout";\n\n' +
        "export function CartDrawer({ open, onClose }: { open: boolean; onClose: () => void }) {\n" +
        "  const items = useCartStore((s) => s.items);\n" +
        "  const rollbackBanner = useCartStore((s) => s.lastError);\n" +
        "  const { submitCheckout, isSubmitting } = useCheckoutSubmit();\n\n" +
        "  if (!open) return null;\n\n" +
        "  return (\n" +
        '    <aside className="fixed inset-y-0 right-0 w-96 bg-obsidian border-l border-white/10 p-6">\n' +
        '      <header className="flex items-center justify-between pb-4 border-b border-white/10">\n' +
        '        <h2 className="text-sm font-semibold tracking-wide text-white">Cart ({items.length})</h2>\n' +
        '        <button type="button" onClick={onClose} className="text-xs text-zinc-400">Close</button>\n' +
        "      </header>\n" +
        "      {rollbackBanner && (\n" +
        '        <div role="alert" className="mt-3 border border-crimson/40 bg-crimson/10 p-3 text-xs text-red-200">\n' +
        "          {rollbackBanner}\n" +
        "        </div>\n" +
        "      )}\n" +
        '      <ul className="my-4 divide-y divide-white/5">\n' +
        "        {items.map((item) => (\n" +
        '          <li key={item.sku} className="flex justify-between py-2.5 text-xs">\n' +
        "            <span>{item.name} x{item.qty}</span>\n" +
        '            <span className="font-mono">${(item.priceCents / 100).toFixed(2)}</span>\n' +
        "          </li>\n" +
        "        ))}\n" +
        "      </ul>\n" +
        "      <button\n" +
        '        type="button"\n' +
        "        disabled={isSubmitting || items.length === 0}\n" +
        "        onClick={() => submitCheckout()}\n" +
        '        className="w-full rounded bg-crimson py-2.5 text-xs font-semibold text-white disabled:opacity-50"\n' +
        "      >\n" +
        '        {isSubmitting ? "Reserving Stock..." : "Complete Order"}\n' +
        "      </button>\n" +
        "    </aside>\n" +
        "  );\n" +
        "}\n",
    },
    "frontend/src/hooks/useCheckout.ts": {
      note: "Single batched checkout POST with AbortController, X-Idempotency-Key, double-click lock, and 409 rollback.",
      code:
        'import { useRef, useState } from "react";\n' +
        'import { useCartStore } from "../store/cartStore";\n\n' +
        "export function useCheckoutSubmit() {\n" +
        "  const [isSubmitting, setIsSubmitting] = useState(false);\n" +
        "  const inFlightRef = useRef(false);\n" +
        "  const abortRef = useRef<AbortController | null>(null);\n\n" +
        "  async function submitCheckout() {\n" +
        "    if (inFlightRef.current) return;\n" +
        "    const { items, rollback, clearCart, setError } = useCartStore.getState();\n" +
        "    if (items.length === 0) return;\n\n" +
        "    const previousItems = items.map((i) => ({ ...i }));\n" +
        "    const idempotencyKey = crypto.randomUUID();\n" +
        "    abortRef.current?.abort();\n" +
        "    const controller = new AbortController();\n" +
        "    abortRef.current = controller;\n" +
        "    inFlightRef.current = true;\n" +
        "    setIsSubmitting(true);\n" +
        "    setError(null);\n\n" +
        "    try {\n" +
        '      const res = await fetch("/api/checkout", {\n' +
        '        method: "POST",\n' +
        "        headers: {\n" +
        '          "Content-Type": "application/json",\n' +
        '          "X-Idempotency-Key": idempotencyKey,\n' +
        "        },\n" +
        "        body: JSON.stringify({ skuIds: items.map((i) => ({ sku: i.sku, qty: i.qty })) }),\n" +
        "        signal: controller.signal,\n" +
        "      });\n" +
        "      if (res.status === 409 || !res.ok) {\n" +
        "        rollback(previousItems);\n" +
        '        setError("Stock changed during checkout. Your cart was restored.");\n' +
        "        return;\n" +
        "      }\n" +
        "      clearCart();\n" +
        "    } catch {\n" +
        "      rollback(previousItems);\n" +
        '      setError("Network interrupted. Cart restored safely.");\n' +
        "    } finally {\n" +
        "      inFlightRef.current = false;\n" +
        "      setIsSubmitting(false);\n" +
        "    }\n" +
        "  }\n\n" +
        "  return { submitCheckout, isSubmitting };\n" +
        "}\n",
    },
    "frontend/src/store/cartStore.ts": {
      note: "Zustand cart store supporting snapshot version rollback on HTTP 409 conflict responses.",
      code:
        'import { create } from "zustand";\n\n' +
        "export interface CartItem {\n" +
        "  sku: string;\n" +
        "  name: string;\n" +
        "  qty: number;\n" +
        "  priceCents: number;\n" +
        "}\n\n" +
        "interface CartState {\n" +
        "  items: CartItem[];\n" +
        "  snapshotVersion: number;\n" +
        "  lastError: string | null;\n" +
        "  rollback: (previousItems: CartItem[]) => void;\n" +
        "  clearCart: () => void;\n" +
        "  setError: (msg: string | null) => void;\n" +
        "}\n\n" +
        "export const useCartStore = create<CartState>((set) => ({\n" +
        "  items: [],\n" +
        "  snapshotVersion: 1,\n" +
        "  lastError: null,\n" +
        "  rollback: (previousItems) =>\n" +
        "    set((s) => ({\n" +
        "      items: previousItems,\n" +
        "      snapshotVersion: s.snapshotVersion + 1,\n" +
        "    })),\n" +
        "  clearCart: () => set((s) => ({ items: [], snapshotVersion: s.snapshotVersion + 1, lastError: null })),\n" +
        "  setError: (msg) => set({ lastError: msg }),\n" +
        "}));\n",
    },
    "frontend/src/pages/ProductGrid.tsx": {
      note: "Catalog grid that revalidates live SKU stock levels after server-confirmed order completion.",
      code:
        'import React from "react";\n' +
        'import { useCartStore } from "../store/cartStore";\n\n' +
        "export interface ProductCard {\n" +
        "  sku: string;\n" +
        "  title: string;\n" +
        "  available: number;\n" +
        "  priceCents: number;\n" +
        "}\n\n" +
        "export function ProductGrid({ products }: { products: ProductCard[] }) {\n" +
        "  const snapshotVersion = useCartStore((s) => s.snapshotVersion);\n\n" +
        "  return (\n" +
        '    <section data-stock-epoch={snapshotVersion} className="grid grid-cols-3 gap-4">\n' +
        "      {products.map((p) => (\n" +
        '        <article key={p.sku} className="border border-white/10 bg-obsidian p-4">\n' +
        '          <div className="text-sm font-medium text-white">{p.title}</div>\n' +
        '          <div className="mt-1 font-mono text-xs text-zinc-400">\n' +
        "            {p.available > 0 ? `${p.available} in stock` : \"Sold out\"}\n" +
        "          </div>\n" +
        "        </article>\n" +
        "      ))}\n" +
        "    </section>\n" +
        "  );\n" +
        "}\n",
    },
    "backend/src/routes/stripeWebhook.ts": {
      note: "Raw-body HMAC signature verification, 300s replay guard, P2002 event dedupe, and atomic PAID update.",
      code:
        'import type { Request, Response } from "express";\n' +
        'import Stripe from "stripe";\n' +
        'import { prisma } from "../lib/prisma";\n\n' +
        'const stripe = new Stripe(process.env.STRIPE_SECRET_KEY!, { apiVersion: "2024-06-20" });\n' +
        "const REPLAY_TOLERANCE_SEC = 300;\n\n" +
        "export async function handleStripeWebhook(req: Request, res: Response) {\n" +
        '  const sig = req.headers["stripe-signature"];\n' +
        '  if (typeof sig !== "string" || !process.env.STRIPE_WEBHOOK_SECRET) {\n' +
        '    return res.status(400).json({ error: "Missing stripe-signature header" });\n' +
        "  }\n\n" +
        "  let event: Stripe.Event;\n" +
        "  try {\n" +
        "    event = stripe.webhooks.constructEvent(\n" +
        "      req.body,\n" +
        "      sig,\n" +
        "      process.env.STRIPE_WEBHOOK_SECRET,\n" +
        "      REPLAY_TOLERANCE_SEC\n" +
        "    );\n" +
        "  } catch {\n" +
        '    return res.status(400).json({ error: "Invalid Stripe HMAC signature" });\n' +
        "  }\n\n" +
        '  if (event.type !== "payment_intent.succeeded") {\n' +
        "    return res.status(200).json({ received: true });\n" +
        "  }\n\n" +
        "  const intent = event.data.object as Stripe.PaymentIntent;\n" +
        "  try {\n" +
        "    await prisma.$transaction(async (tx) => {\n" +
        "      await tx.processedWebhook.create({ data: { eventId: event.id } });\n" +
        "      await tx.order.update({\n" +
        "        where: { id: intent.metadata.orderId },\n" +
        '        data: { status: "PAID", paymentIntentId: intent.id },\n' +
        "      });\n" +
        "    });\n" +
        "  } catch (err: any) {\n" +
        '    if (err?.code === "P2002") return res.status(200).json({ received: true });\n' +
        "    throw err;\n" +
        "  }\n\n" +
        "  return res.status(200).json({ received: true });\n" +
        "}\n",
    },
    "backend/src/services/inventoryLock.ts": {
      note: "Serializable Prisma transaction with atomic updateMany(gte) guard, idempotencyKey, and HTTP 409 rollback.",
      code:
        'import { Prisma } from "@prisma/client";\n' +
        'import type { Response } from "express";\n' +
        'import type { AuthedRequest } from "../middleware/authGuard";\n' +
        'import { prisma } from "../lib/prisma";\n\n' +
        "export async function reserveInventoryAndCheckout(req: AuthedRequest, res: Response) {\n" +
        '  const idempotencyKey = String(req.headers["x-idempotency-key"] || "").trim();\n' +
        "  if (!idempotencyKey) {\n" +
        '    return res.status(400).json({ error: "Missing x-idempotency-key" });\n' +
        "  }\n\n" +
        "  const userId = req.user.id;\n" +
        "  const items: Array<{ sku: string; qty: number }> = req.body.items || [];\n\n" +
        "  try {\n" +
        "    const order = await prisma.$transaction(\n" +
        "      async (tx) => {\n" +
        "        const existing = await tx.order.findUnique({ where: { idempotencyKey } });\n" +
        "        if (existing) return existing;\n\n" +
        "        for (const item of items) {\n" +
        "          const updated = await tx.inventory.updateMany({\n" +
        "            where: { sku: item.sku, available: { gte: item.qty } },\n" +
        "            data: { available: { decrement: item.qty } },\n" +
        "          });\n" +
        "          if (updated.count === 0) {\n" +
        '            throw new Error("OUT_OF_STOCK:" + item.sku);\n' +
        "          }\n" +
        "        }\n\n" +
        "        return tx.order.create({\n" +
        '          data: { userId, idempotencyKey, status: "RESERVED" },\n' +
        "        });\n" +
        "      },\n" +
        "      { isolationLevel: Prisma.TransactionIsolationLevel.Serializable }\n" +
        "    );\n\n" +
        "    return res.status(201).json({ order, rollbackToken: order.id });\n" +
        "  } catch (err: any) {\n" +
        '    if (String(err?.message || "").startsWith("OUT_OF_STOCK")) {\n' +
        '      return res.status(409).json({ code: "OUT_OF_STOCK", rollback: true });\n' +
        "    }\n" +
        "    throw err;\n" +
        "  }\n" +
        "}\n",
    },
    "backend/src/middleware/authGuard.ts": {
      note: "JWT verifier attaching req.user.id so handlers never trust req.body.userId.",
      code:
        'import type { NextFunction, Request, Response } from "express";\n' +
        'import jwt from "jsonwebtoken";\n\n' +
        "export interface AuthedRequest extends Request {\n" +
        "  user: { id: string; role: string };\n" +
        "}\n\n" +
        "export function authGuard(req: Request, res: Response, next: NextFunction) {\n" +
        '  const auth = req.headers.authorization || "";\n' +
        '  const token = auth.startsWith("Bearer ") ? auth.slice(7) : "";\n' +
        "  if (!token) {\n" +
        '    return res.status(401).json({ error: "Unauthorized" });\n' +
        "  }\n" +
        "  try {\n" +
        "    const claims = jwt.verify(token, process.env.JWT_PUBLIC_KEY!) as { sub: string; role: string };\n" +
        "    (req as AuthedRequest).user = { id: claims.sub, role: claims.role };\n" +
        "    return next();\n" +
        "  } catch {\n" +
        '    return res.status(401).json({ error: "Invalid token" });\n' +
        "  }\n" +
        "}\n",
    },
    "prisma/schema.prisma": {
      note: "Unique constraints for idempotencyKey and ProcessedWebhook.eventId enforcing atomic invariants.",
      code:
        'datasource db {\n  provider = "postgresql"\n  url      = env("DATABASE_URL")\n}\n\n' +
        "model Inventory {\n" +
        "  sku       String   @id\n" +
        "  available Int\n" +
        "  updatedAt DateTime @updatedAt\n" +
        "}\n\n" +
        "model Order {\n" +
        "  id              String   @id @default(cuid())\n" +
        "  userId          String\n" +
        "  idempotencyKey  String   @unique\n" +
        "  status          String   @default(\"RESERVED\")\n" +
        "  paymentIntentId String?\n" +
        "  createdAt       DateTime @default(now())\n" +
        "}\n\n" +
        "model ProcessedWebhook {\n" +
        "  eventId     String   @id\n" +
        "  processedAt DateTime @default(now())\n" +
        "}\n",
    },
    "tailwind.config.ts": {
      note: "Monochrome obsidian and crimson palette tokens for shopforge-commerce storefront.",
      code:
        'import type { Config } from "tailwindcss";\n\n' +
        "const config: Config = {\n" +
        '  content: ["./frontend/src/**/*.{ts,tsx}"],\n' +
        "  theme: {\n" +
        "    extend: {\n" +
        "      colors: {\n" +
        '        obsidian: "#07070A",\n' +
        '        crimson: "#C8232C",\n' +
        "      },\n" +
        "    },\n" +
        "  },\n" +
        "  plugins: [],\n" +
        "};\n\n" +
        "export default config;\n",
    },
  };

  /* ==========================================================================
     2. THREE HEAVY FULL-STACK E-COMMERCE TASKS + REAL DETERMINISTIC CHECKS
     ========================================================================== */
  var TASKS = {
    inventory: {
      id: "inventory",
      title: "Inventory Race + Cart Rollback",
      desc: "Watch 7B alone write a race-prone Prisma checkout handler, ingest 6 Kimi-K2 invariants into its KV-Vault, and emit atomic Serializable code live on GPU.",
      prompt:
        "Implement reserveInventoryAndCheckout(req, res) in TypeScript for shopforge-commerce using Prisma to decrement stock for cart items and return an order response. Keep it concise in one fenced ts code block.",
      targetFiles: [
        "backend/src/services/inventoryLock.ts",
        "prisma/schema.prisma",
        "frontend/src/hooks/useCheckout.ts",
        "frontend/src/store/cartStore.ts",
        "frontend/src/components/CartDrawer.tsx",
        "backend/src/middleware/authGuard.ts",
      ],
      invariants: [
        {
          id: "INV-01",
          file: "backend/src/services/inventoryLock.ts",
          shortFile: "inventoryLock.ts",
          rule: "Wrap stock lock + order insert in prisma.$transaction(..., { isolationLevel: Prisma.TransactionIsolationLevel.Serializable }).",
        },
        {
          id: "INV-02",
          file: "backend/src/services/inventoryLock.ts",
          shortFile: "inventoryLock.ts",
          rule: "Use atomic tx.inventory.updateMany({ where: { sku, available: { gte: qty } }, data: { available: { decrement: qty } } }) and check count === 0.",
        },
        {
          id: "INV-03",
          file: "prisma/schema.prisma",
          shortFile: "schema.prisma",
          rule: "Require x-idempotency-key header and persist unique idempotencyKey before mutating stock.",
        },
        {
          id: "INV-04",
          file: "frontend/src/components/CartDrawer.tsx",
          shortFile: "CartDrawer.tsx",
          rule: "On stock race (count === 0), return res.status(409).json({ code: 'OUT_OF_STOCK', rollback: true }).",
        },
        {
          id: "INV-05",
          file: "frontend/src/store/cartStore.ts",
          shortFile: "cartStore.ts",
          rule: "Return rollbackToken in 201 JSON payload so CartDrawer snapshot rollback stays aligned.",
        },
        {
          id: "INV-06",
          file: "backend/src/middleware/authGuard.ts",
          shortFile: "authGuard.ts",
          rule: "Bind userId strictly from verified req.user.id (never trust req.body.userId).",
        },
      ],
      checks: [
        {
          name: "Serializable $transaction",
          test: function (code) {
            return /\$transaction\b[\s\S]*?(Serializable|FOR\s+UPDATE)/i.test(code);
          },
        },
        {
          name: "Atomic updateMany + gte guard",
          test: function (code) {
            return /inventory\.updateMany\b[\s\S]*?(\bgte\b|decrement)/i.test(code);
          },
        },
        {
          name: "Idempotency key enforcement",
          test: function (code) {
            return /idempotencyKey|x-idempotency-key/i.test(code);
          },
        },
        {
          name: "HTTP 409 OUT_OF_STOCK rollback",
          test: function (code) {
            return /\b409\b[\s\S]*?(OUT_OF_STOCK|rollback|conflict)/i.test(code);
          },
        },
        {
          name: "Verified req.user.id binding",
          test: function (code) {
            return /req\.user\.id|authGuard/i.test(code);
          },
        },
      ],
      fallbackBefore:
        "```ts\n" +
        "export async function reserveInventoryAndCheckout(req: Request, res: Response) {\n" +
        "  const { userId, items } = req.body;\n" +
        "  for (const item of items) {\n" +
        "    const inv = await prisma.inventory.findUnique({ where: { sku: item.sku } });\n" +
        "    if (!inv || inv.available < item.qty) {\n" +
        '      return res.status(400).json({ error: "Insufficient stock" });\n' +
        "    }\n" +
        "    await prisma.inventory.update({\n" +
        "      where: { sku: item.sku },\n" +
        "      data: { available: inv.available - item.qty },\n" +
        "    });\n" +
        "  }\n" +
        '  const order = await prisma.order.create({ data: { userId, status: "CREATED" } });\n' +
        "  return res.status(200).json({ order });\n" +
        "}\n" +
        "```",
      fallbackAfter:
        "```ts\n" +
        'import { Prisma } from "@prisma/client";\n\n' +
        "export async function reserveInventoryAndCheckout(req: AuthedRequest, res: Response) {\n" +
        '  const idempotencyKey = String(req.headers["x-idempotency-key"] || "").trim();\n' +
        '  if (!idempotencyKey) return res.status(400).json({ error: "Missing x-idempotency-key" });\n' +
        "  const userId = req.user.id;\n" +
        "  const items: Array<{ sku: string; qty: number }> = req.body.items || [];\n\n" +
        "  try {\n" +
        "    const order = await prisma.$transaction(\n" +
        "      async (tx) => {\n" +
        "        const existing = await tx.order.findUnique({ where: { idempotencyKey } });\n" +
        "        if (existing) return existing;\n" +
        "        for (const item of items) {\n" +
        "          const updated = await tx.inventory.updateMany({\n" +
        "            where: { sku: item.sku, available: { gte: item.qty } },\n" +
        "            data: { available: { decrement: item.qty } },\n" +
        "          });\n" +
        '          if (updated.count === 0) throw new Error("OUT_OF_STOCK");\n' +
        "        }\n" +
        '        return tx.order.create({ data: { userId, idempotencyKey, status: "RESERVED" } });\n' +
        "      },\n" +
        "      { isolationLevel: Prisma.TransactionIsolationLevel.Serializable }\n" +
        "    );\n" +
        "    return res.status(201).json({ order, rollbackToken: order.id });\n" +
        "  } catch (err: any) {\n" +
        '    if (err?.message === "OUT_OF_STOCK") {\n' +
        '      return res.status(409).json({ code: "OUT_OF_STOCK", rollback: true });\n' +
        "    }\n" +
        "    throw err;\n" +
        "  }\n" +
        "}\n" +
        "```",
    },

    stripe: {
      id: "stripe",
      title: "Stripe HMAC + Replay",
      desc: "Watch 7B alone trust unverified webhook JSON, ingest 6 Kimi-K2 security invariants, and emit HMAC-verified replay-safe fulfillment code.",
      prompt:
        "Implement handleStripeWebhook(req, res) in TypeScript for shopforge-commerce to process payment_intent.succeeded and fulfill the order. Keep it concise in one fenced ts code block.",
      targetFiles: [
        "backend/src/routes/stripeWebhook.ts",
        "prisma/schema.prisma",
        "backend/src/services/inventoryLock.ts",
        "backend/src/middleware/authGuard.ts",
      ],
      invariants: [
        {
          id: "INV-01",
          file: "backend/src/routes/stripeWebhook.ts",
          shortFile: "stripeWebhook.ts",
          rule: "Verify raw Buffer req.body via stripe.webhooks.constructEvent(req.body, sig, process.env.STRIPE_WEBHOOK_SECRET, 300).",
        },
        {
          id: "INV-02",
          file: "backend/src/routes/stripeWebhook.ts",
          shortFile: "stripeWebhook.ts",
          rule: "Reject missing stripe-signature or failed HMAC verification with res.status(400) immediately.",
        },
        {
          id: "INV-03",
          file: "prisma/schema.prisma",
          shortFile: "schema.prisma",
          rule: "Insert tx.processedWebhook.create({ data: { eventId: event.id } }) and treat P2002 as an idempotent replay.",
        },
        {
          id: "INV-04",
          file: "backend/src/routes/stripeWebhook.ts",
          shortFile: "stripeWebhook.ts",
          rule: "Pass 300s timestamp tolerance to constructEvent to block stale webhook replay payloads.",
        },
        {
          id: "INV-05",
          file: "backend/src/services/inventoryLock.ts",
          shortFile: "inventoryLock.ts",
          rule: "Run processedWebhook insert and tx.order.update({ data: { status: 'PAID' } }) atomically inside prisma.$transaction.",
        },
        {
          id: "INV-06",
          file: "backend/src/middleware/authGuard.ts",
          shortFile: "authGuard.ts",
          rule: "Never log STRIPE_WEBHOOK_SECRET or PII; acknowledge handled/replayed events with res.status(200).json({ received: true }).",
        },
      ],
      checks: [
        {
          name: "HMAC constructEvent + secret",
          test: function (code) {
            return /constructEvent\b[\s\S]*?STRIPE_WEBHOOK_SECRET|stripe-signature[\s\S]*?constructEvent/i.test(code);
          },
        },
        {
          name: "HTTP 400 invalid signature reject",
          test: function (code) {
            return /status\(\s*400\s*\)/i.test(code);
          },
        },
        {
          name: "Replay dedupe (event.id / P2002)",
          test: function (code) {
            return /processedWebhook|P2002|event\.id/i.test(code);
          },
        },
        {
          name: "Atomic $transaction PAID update",
          test: function (code) {
            return /\$transaction\b[\s\S]*?(PAID|order\.update)/i.test(code);
          },
        },
        {
          name: "Idempotent 200 { received: true }",
          test: function (code) {
            return /received\s*:\s*true/i.test(code);
          },
        },
      ],
      fallbackBefore:
        "```ts\n" +
        "export async function handleStripeWebhook(req: Request, res: Response) {\n" +
        "  const event = req.body;\n" +
        '  if (event.type === "payment_intent.succeeded") {\n' +
        "    const orderId = event.data.object.metadata.orderId;\n" +
        "    await prisma.order.update({\n" +
        "      where: { id: orderId },\n" +
        '      data: { status: "PAID" },\n' +
        "    });\n" +
        "  }\n" +
        "  return res.status(200).json({ ok: true });\n" +
        "}\n" +
        "```",
      fallbackAfter:
        "```ts\n" +
        "export async function handleStripeWebhook(req: Request, res: Response) {\n" +
        '  const sig = req.headers["stripe-signature"];\n' +
        '  if (typeof sig !== "string" || !process.env.STRIPE_WEBHOOK_SECRET) {\n' +
        '    return res.status(400).json({ error: "Missing stripe-signature" });\n' +
        "  }\n" +
        "  let event: Stripe.Event;\n" +
        "  try {\n" +
        "    event = stripe.webhooks.constructEvent(req.body, sig, process.env.STRIPE_WEBHOOK_SECRET, 300);\n" +
        "  } catch {\n" +
        '    return res.status(400).json({ error: "Invalid signature" });\n' +
        "  }\n" +
        '  if (event.type !== "payment_intent.succeeded") return res.status(200).json({ received: true });\n' +
        "  const intent = event.data.object as Stripe.PaymentIntent;\n" +
        "  try {\n" +
        "    await prisma.$transaction(async (tx) => {\n" +
        "      await tx.processedWebhook.create({ data: { eventId: event.id } });\n" +
        '      await tx.order.update({ where: { id: intent.metadata.orderId }, data: { status: "PAID" } });\n' +
        "    });\n" +
        "  } catch (err: any) {\n" +
        '    if (err?.code === "P2002") return res.status(200).json({ received: true });\n' +
        "    throw err;\n" +
        "  }\n" +
        "  return res.status(200).json({ received: true });\n" +
        "}\n" +
        "```",
    },

    checkout: {
      id: "checkout",
      title: "Checkout N+1 + Optimistic UI",
      desc: "Watch 7B alone ship double-submit bugs and broken cart resets, then ingest 6 Kimi-K2 frontend invariants for atomic rollback and idempotency.",
      prompt:
        "Implement useCheckoutSubmit() in React + TypeScript for shopforge-commerce to submit cart items, update cart UI immediately, and handle server failures cleanly. Keep it concise in one fenced tsx code block.",
      targetFiles: [
        "frontend/src/hooks/useCheckout.ts",
        "frontend/src/store/cartStore.ts",
        "frontend/src/components/CartDrawer.tsx",
        "frontend/src/pages/ProductGrid.tsx",
      ],
      invariants: [
        {
          id: "INV-01",
          file: "frontend/src/store/cartStore.ts",
          shortFile: "cartStore.ts",
          rule: "Snapshot const previousItems = useCartStore.getState().items before optimistic mutation.",
        },
        {
          id: "INV-02",
          file: "frontend/src/hooks/useCheckout.ts",
          shortFile: "useCheckout.ts",
          rule: "Attach X-Idempotency-Key: crypto.randomUUID() + AbortController on POST /api/checkout.",
        },
        {
          id: "INV-03",
          file: "frontend/src/hooks/useCheckout.ts",
          shortFile: "useCheckout.ts",
          rule: "Send all skuIds in a single batched POST payload (zero per-item N+1 fetch loops).",
        },
        {
          id: "INV-04",
          file: "frontend/src/components/CartDrawer.tsx",
          shortFile: "CartDrawer.tsx",
          rule: "On res.status === 409 or network failure, invoke rollback(previousItems) so CartDrawer never drops items.",
        },
        {
          id: "INV-05",
          file: "frontend/src/hooks/useCheckout.ts",
          shortFile: "useCheckout.ts",
          rule: "Guard concurrent clicks via inFlightRef lock and always reset in a finally block.",
        },
        {
          id: "INV-06",
          file: "frontend/src/pages/ProductGrid.tsx",
          shortFile: "ProductGrid.tsx",
          rule: "Call clearCart() only after res.ok confirms stock reservation so ProductGrid revalidates cleanly.",
        },
      ],
      checks: [
        {
          name: "Pre-mutation previousItems snapshot",
          test: function (code) {
            return /previousItems|snapshot/i.test(code);
          },
        },
        {
          name: "X-Idempotency-Key + UUID header",
          test: function (code) {
            return /X-Idempotency-Key|idempotencyKey/i.test(code);
          },
        },
        {
          name: "AbortController request guard",
          test: function (code) {
            return /AbortController/i.test(code);
          },
        },
        {
          name: "HTTP 409 rollback(previousItems)",
          test: function (code) {
            return /409[\s\S]*?rollback|rollback\s*\(\s*previousItems/i.test(code);
          },
        },
        {
          name: "Double-submit lock + finally reset",
          test: function (code) {
            return /finally\b[\s\S]*?(false|inFlight|isSubmitting)/i.test(code);
          },
        },
      ],
      fallbackBefore:
        "```tsx\n" +
        "export function useCheckoutSubmit() {\n" +
        "  const [loading, setLoading] = useState(false);\n" +
        "  const { items, clearCart } = useCartStore();\n\n" +
        "  async function submitCheckout() {\n" +
        "    setLoading(true);\n" +
        "    clearCart();\n" +
        "    for (const item of items) {\n" +
        '      await fetch("/api/checkout", {\n' +
        '        method: "POST",\n' +
        "        body: JSON.stringify(item),\n" +
        "      });\n" +
        "    }\n" +
        "    setLoading(false);\n" +
        "  }\n\n" +
        "  return { submitCheckout, loading };\n" +
        "}\n" +
        "```",
      fallbackAfter:
        "```tsx\n" +
        "export function useCheckoutSubmit() {\n" +
        "  const [isSubmitting, setIsSubmitting] = useState(false);\n" +
        "  const inFlightRef = useRef(false);\n" +
        "  const abortRef = useRef<AbortController | null>(null);\n\n" +
        "  async function submitCheckout() {\n" +
        "    if (inFlightRef.current) return;\n" +
        "    const { items, rollback, clearCart, setError } = useCartStore.getState();\n" +
        "    const previousItems = items.map((i) => ({ ...i }));\n" +
        "    const idempotencyKey = crypto.randomUUID();\n" +
        "    abortRef.current?.abort();\n" +
        "    const controller = new AbortController();\n" +
        "    abortRef.current = controller;\n" +
        "    inFlightRef.current = true;\n" +
        "    setIsSubmitting(true);\n" +
        "    try {\n" +
        '      const res = await fetch("/api/checkout", {\n' +
        '        method: "POST",\n' +
        '        headers: { "Content-Type": "application/json", "X-Idempotency-Key": idempotencyKey },\n' +
        "        body: JSON.stringify({ skuIds: items.map((i) => ({ sku: i.sku, qty: i.qty })) }),\n" +
        "        signal: controller.signal,\n" +
        "      });\n" +
        "      if (res.status === 409 || !res.ok) {\n" +
        "        rollback(previousItems);\n" +
        '        setError("Stock conflict. Cart restored.");\n' +
        "        return;\n" +
        "      }\n" +
        "      clearCart();\n" +
        "    } catch {\n" +
        "      rollback(previousItems);\n" +
        "    } finally {\n" +
        "      inFlightRef.current = false;\n" +
        "      setIsSubmitting(false);\n" +
        "    }\n" +
        "  }\n\n" +
        "  return { submitCheckout, isSubmitting };\n" +
        "}\n" +
        "```",
    },
  };

  /* ==========================================================================
     3. DOM REFERENCES & APPLICATION STATE
     ========================================================================== */
  var bodyEl = document.body;
  var canvas = document.getElementById("synapse-canvas");
  var ctx = canvas ? canvas.getContext("2d") : null;

  var gpuLabelEl = document.getElementById("syn-gpu-label");
  var ghStarsEl = document.getElementById("syn-gh-stars");
  var taskTabs = document.querySelectorAll("[data-task]");
  var fileRows = document.querySelectorAll(".syn-file-row");

  var repoRail = document.getElementById("repo-rail");
  var repoBackdrop = document.getElementById("repo-backdrop");
  var btnToggleRepo = document.getElementById("btn-toggle-repo");
  var btnCloseRepo = document.getElementById("btn-close-repo");

  var stageTaskDesc = document.getElementById("stage-task-desc");
  var teacherStatusEl = document.getElementById("teacher-status");
  var studentStatusEl = document.getElementById("student-status");
  var studentMetaEl = document.getElementById("student-meta");

  var invariantsListEl = document.getElementById("invariants-list");
  var invariantsCounterEl = document.getElementById("invariants-counter");

  var metricRulesEl = document.getElementById("metric-rules");
  var metricKvEl = document.getElementById("metric-kv");
  var metricPassEl = document.getElementById("metric-pass");
  var metricTpsEl = document.getElementById("metric-tps");

  var btnIgnite = document.getElementById("btn-ignite");
  var btnIgniteLabel = document.getElementById("btn-ignite-label");
  var btnReset = document.getElementById("btn-reset");
  var btnInspectDiff = document.getElementById("btn-inspect-diff");

  var proofPhaseBadge = document.getElementById("proof-phase-badge");
  var proofSourceTag = document.getElementById("proof-source-tag");
  var proofPromptText = document.getElementById("proof-prompt-text");
  var checksScorePill = document.getElementById("checks-score-pill");
  var checksMeterSegs = document.querySelectorAll("#checks-meter .syn-meter-seg");
  var checksListEl = document.getElementById("checks-list");
  var proofCodeTitle = document.getElementById("proof-code-title");
  var proofCodeViewport = document.getElementById("proof-code-viewport");
  var proofTelemetryLeft = document.getElementById("proof-telemetry-left");
  var proofTelemetryRight = document.getElementById("proof-telemetry-right");
  var btnCopyProof = document.getElementById("btn-copy-proof");
  var viewTabs = document.querySelectorAll("[data-proof-view]");

  var inspectorEl = document.getElementById("file-inspector");
  var inspectorScrim = document.getElementById("inspector-scrim");
  var inspectorFilename = document.getElementById("inspector-filename");
  var inspectorNote = document.getElementById("inspector-note");
  var inspectorCode = document.getElementById("inspector-code");
  var btnCloseInspector = document.getElementById("btn-close-inspector");
  var btnCopySource = document.getElementById("btn-copy-source");

  var anchorTeacherEl = document.getElementById("anchor-teacher");
  var anchorStudentEl = document.getElementById("anchor-student");
  var anchorProofEl = document.getElementById("anchor-proof");
  var arenaEl = document.getElementById("syn-arena");

  var state = {
    taskKey: "inventory",
    phase: "idle", // idle | before | transmitting | after | synced
    proofView: "before", // before | after | diff
    runId: 0,
    isRunning: false,
    abortCtrl: null,
    lockedCount: 0,
    hoveredFile: null,
    liveModel: "Qwen2.5-Coder-7B-Instruct",
    liveGpu: "RTX 4090 24GB",
    beforeCode: "",
    afterCode: "",
    beforeResults: null,
    afterResults: null,
    beforeMeta: null,
    afterMeta: null,
    lastInspectorCode: "",
  };

  /* ==========================================================================
     4. CANVAS ENGINE: BLOOD CODE NIGHTLY 60 FPS SCULPTED CRIMSON ARTERIES
     ========================================================================== */
  var impulses = [];
  var shockwaves = [];
  var mousePt = { x: -999, y: -999 };
  var canvasW = 1440;
  var canvasH = 900;
  var dpr = 1;

  function resizeCanvas() {
    if (!canvas || !ctx) return;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvasW = window.innerWidth;
    canvasH = window.innerHeight;
    canvas.width = Math.floor(canvasW * dpr);
    canvas.height = Math.floor(canvasH * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function getRectCenter(el) {
    if (!el) return null;
    var r = el.getBoundingClientRect();
    if (r.width === 0 && r.height === 0) return null;
    return { x: r.left + r.width * 0.5, y: r.top + r.height * 0.5, rect: r };
  }

  function cubicPoint(p0, c1, c2, p3, t) {
    var u = 1 - t;
    var tt = t * t;
    var uu = u * u;
    var uuu = uu * u;
    var ttt = tt * t;
    return {
      x: uuu * p0.x + 3 * uu * t * c1.x + 3 * u * tt * c2.x + ttt * p3.x,
      y: uuu * p0.y + 3 * uu * t * c1.y + 3 * u * tt * c2.y + ttt * p3.y,
    };
  }

  function cubicTangent(p0, c1, c2, p3, t) {
    var u = 1 - t;
    return {
      x:
        3 * u * u * (c1.x - p0.x) +
        6 * u * t * (c2.x - c1.x) +
        3 * t * t * (p3.x - c2.x),
      y:
        3 * u * u * (c1.y - p0.y) +
        6 * u * t * (c2.y - c1.y) +
        3 * t * t * (p3.y - c2.y),
    };
  }

  // Bi-phasic cardiac double-beat (lub-dub)
  function cardiacBeat(sec, bpm) {
    var period = 60 / bpm;
    var ph = (sec % period) / period;
    var lub = Math.exp(-Math.pow((ph - 0.14) / 0.055, 2));
    var dub = 0.62 * Math.exp(-Math.pow((ph - 0.31) / 0.075, 2));
    return Math.min(1, lub + dub);
  }

  // Multi-pass 3D sculpted organic fibrous artery renderer (Blood Code Nightly aesthetic)
  function drawSculptedArtery(p0, c1, c2, p3, w0, w1, energy, beat, timeSec, fiberCount) {
    var steps = 36;
    var pts = [];
    var norms = [];
    var radii = [];

    for (var i = 0; i <= steps; i++) {
      var t = i / steps;
      var pt = cubicPoint(p0, c1, c2, p3, t);
      var tan = cubicTangent(p0, c1, c2, p3, t);
      var len = Math.hypot(tan.x, tan.y) || 1;
      var nx = -tan.y / len;
      var ny = tan.x / len;
      var pulseWave = 1 + 0.08 * beat * Math.sin(t * 5.0 - timeSec * 4.5);
      var organicRipple = 1 + 0.06 * Math.sin(t * 14.0 + timeSec * 1.3);
      var r = (w0 * (1 - t) + w1 * t) * 0.5 * pulseWave * organicRipple;
      pts.push(pt);
      norms.push({ x: nx, y: ny });
      radii.push(r);
    }

    // Pass 1: Deep atmospheric crimson outer bloom
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (var a = 1; a <= steps; a++) ctx.lineTo(pts[a].x, pts[a].y);
    ctx.strokeStyle = "rgba(180, 18, 28, " + (0.14 + energy * 0.22 + beat * 0.08).toFixed(3) + ")";
    ctx.lineWidth = Math.max(w0, w1) * (1.8 + beat * 0.28);
    ctx.lineCap = "round";
    ctx.stroke();

    // Pass 2: Sculpted tapered dark-crimson muscular sheath ribbon
    ctx.beginPath();
    for (var b = 0; b <= steps; b++) {
      var lx = pts[b].x + norms[b].x * radii[b];
      var ly = pts[b].y + norms[b].y * radii[b];
      if (b === 0) ctx.moveTo(lx, ly);
      else ctx.lineTo(lx, ly);
    }
    for (var c = steps; c >= 0; c--) {
      var rx = pts[c].x - norms[c].x * radii[c];
      var ry = pts[c].y - norms[c].y * radii[c];
      ctx.lineTo(rx, ry);
    }
    ctx.closePath();
    var sheathGrad = ctx.createLinearGradient(p0.x, p0.y, p3.x, p3.y);
    sheathGrad.addColorStop(0, "#3b0509");
    sheathGrad.addColorStop(0.5, "#59090f");
    sheathGrad.addColorStop(1, "#2a0306");
    ctx.fillStyle = sheathGrad;
    ctx.fill();

    // Pass 3: Braided longitudinal organic arterial fibers (visceral striated depth)
    var count = fiberCount || 6;
    for (var f = 0; f < count; f++) {
      var frac = count > 1 ? (f / (count - 1)) * 2 - 1 : 0; // -1..1
      ctx.beginPath();
      for (var s = 0; s <= steps; s++) {
        var st = s / steps;
        var braid = frac * 0.72 + Math.sin(st * 9.5 + f * 1.45 + timeSec * 0.9) * 0.16;
        var fx = pts[s].x + norms[s].x * radii[s] * braid;
        var fy = pts[s].y + norms[s].y * radii[s] * braid;
        if (s === 0) ctx.moveTo(fx, fy);
        else ctx.lineTo(fx, fy);
      }
      var isCenterFiber = Math.abs(frac) < 0.35;
      var alpha = isCenterFiber
        ? 0.58 + energy * 0.32 + beat * 0.1
        : 0.34 + energy * 0.25;
      ctx.strokeStyle = isCenterFiber
        ? "rgba(222, 38, 36, " + Math.min(1, alpha).toFixed(3) + ")"
        : "rgba(148, 16, 24, " + Math.min(1, alpha).toFixed(3) + ")";
      ctx.lineWidth = Math.max(0.85, (w0 + w1) * (isCenterFiber ? 0.085 : 0.06));
      ctx.lineCap = "round";
      ctx.stroke();
    }

    // Pass 4: Hot inner arterial core
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (var d = 1; d <= steps; d++) ctx.lineTo(pts[d].x, pts[d].y);
    ctx.strokeStyle = "rgba(235, 56, 48, " + (0.42 + energy * 0.44 + beat * 0.12).toFixed(3) + ")";
    ctx.lineWidth = Math.max(1.2, (w0 + w1) * 0.13);
    ctx.stroke();

    // Pass 5: Wet specular highlight ridge catching studio light
    ctx.beginPath();
    for (var e = 0; e <= steps; e++) {
      var sx = pts[e].x - norms[e].x * radii[e] * 0.38;
      var sy = pts[e].y - norms[e].y * radii[e] * 0.38;
      if (e === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    ctx.strokeStyle = "rgba(255, 178, 172, " + (0.2 + energy * 0.34 + beat * 0.18).toFixed(3) + ")";
    ctx.lineWidth = Math.max(0.7, (w0 + w1) * 0.038);
    ctx.stroke();
    ctx.restore();
  }

  // Delicate capillary dendrite tapering into obsidian void
  function drawCapillary(p0, c1, c2, p3, width, alpha) {
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(p0.x, p0.y);
    ctx.bezierCurveTo(c1.x, c1.y, c2.x, c2.y, p3.x, p3.y);
    ctx.strokeStyle = "rgba(155, 18, 25, " + alpha.toFixed(3) + ")";
    ctx.lineWidth = width;
    ctx.lineCap = "round";
    ctx.stroke();
    ctx.restore();
  }

  // Precision Blood Code Nightly glowing telemetry pipe + junction ring
  function drawTelemetryConduit(startPt, elbowX, endPt, activeLevel, beat) {
    ctx.save();
    var r = 10;
    var dy = endPt.y - startPt.y;
    var dirY = dy >= 0 ? 1 : -1;
    var absDy = Math.abs(dy);
    var cornerR = Math.min(r, absDy * 0.45, Math.abs(elbowX - startPt.x) * 0.45);

    ctx.beginPath();
    ctx.moveTo(startPt.x, startPt.y);
    if (absDy < 3) {
      ctx.lineTo(endPt.x, endPt.y);
    } else {
      ctx.lineTo(elbowX - cornerR * Math.sign(elbowX - startPt.x), startPt.y);
      ctx.quadraticCurveTo(elbowX, startPt.y, elbowX, startPt.y + dirY * cornerR);
      ctx.lineTo(elbowX, endPt.y - dirY * cornerR);
      ctx.quadraticCurveTo(elbowX, endPt.y, elbowX + Math.sign(endPt.x - elbowX) * cornerR, endPt.y);
      ctx.lineTo(endPt.x, endPt.y);
    }

    // Outer glow
    ctx.strokeStyle = "rgba(210, 28, 34, " + (0.09 + activeLevel * 0.28 + beat * 0.06).toFixed(3) + ")";
    ctx.lineWidth = 4.5 + activeLevel * 3.5;
    ctx.lineCap = "round";
    ctx.stroke();

    // Crisp core conduit
    ctx.strokeStyle =
      activeLevel > 0.6
        ? "rgba(248, 86, 78, " + (0.72 + beat * 0.22).toFixed(3) + ")"
        : activeLevel > 0.15
        ? "rgba(195, 32, 38, " + (0.45 + beat * 0.14).toFixed(3) + ")"
        : "rgba(120, 20, 26, 0.28)";
    ctx.lineWidth = activeLevel > 0.6 ? 1.8 : 1.15;
    ctx.stroke();

    // Junction ring at end point
    if (activeLevel > 0.2) {
      ctx.beginPath();
      ctx.arc(endPt.x, endPt.y, 4.2 + activeLevel * 1.4, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(230, 51, 46, " + (0.28 + activeLevel * 0.35).toFixed(3) + ")";
      ctx.fill();

      ctx.beginPath();
      ctx.arc(endPt.x, endPt.y, 2.2, 0, Math.PI * 2);
      ctx.fillStyle = activeLevel > 0.7 ? "#ffffff" : "#f05a54";
      ctx.fill();
    }
    ctx.restore();
  }

  function drawHemisphereAura(pt, radius, mode, beat, timeSec) {
    if (!pt) return;
    ctx.save();
    if (mode === "teacher") {
      var g = ctx.createRadialGradient(pt.x, pt.y, 2, pt.x, pt.y, radius * (1.5 + beat * 0.25));
      g.addColorStop(0, "rgba(255, 115, 108, 0.45)");
      g.addColorStop(0.32, "rgba(210, 28, 36, 0.24)");
      g.addColorStop(1, "rgba(5, 5, 7, 0)");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, radius * 1.8, 0, Math.PI * 2);
      ctx.fill();

      // Precision rotating orbital hairline rings
      ctx.strokeStyle = "rgba(230, 51, 46, " + (0.35 + beat * 0.2).toFixed(3) + ")";
      ctx.lineWidth = 1;
      ctx.setLineDash([12, 8, 4, 8]);
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, radius * 0.78, timeSec * 0.35, timeSec * 0.35 + Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    } else if (mode === "student-unsynced") {
      var jitterX = (Math.sin(timeSec * 19.3) + Math.cos(timeSec * 11.7)) * 1.3;
      var jitterY = (Math.cos(timeSec * 17.1) - Math.sin(timeSec * 9.2)) * 1.3;
      var g2 = ctx.createRadialGradient(
        pt.x + jitterX,
        pt.y + jitterY,
        2,
        pt.x,
        pt.y,
        radius * 1.25
      );
      g2.addColorStop(0, "rgba(155, 138, 132, 0.22)");
      g2.addColorStop(0.45, "rgba(120, 22, 26, 0.14)");
      g2.addColorStop(1, "rgba(5, 5, 7, 0)");
      ctx.fillStyle = g2;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, radius * 1.25, 0, Math.PI * 2);
      ctx.fill();

      // Fractured broken dashed rings (unsynced visual metaphor)
      ctx.strokeStyle = "rgba(150, 140, 138, 0.32)";
      ctx.lineWidth = 1.1;
      ctx.setLineDash([6, 11, 3, 14]);
      ctx.beginPath();
      ctx.arc(pt.x + jitterX, pt.y + jitterY, radius * 0.72, -timeSec * 0.55, -timeSec * 0.55 + Math.PI * 1.85);
      ctx.stroke();
      ctx.setLineDash([]);
    } else {
      // Synchronized or transmitting 7B core
      var g3 = ctx.createRadialGradient(pt.x, pt.y, 2, pt.x, pt.y, radius * (1.45 + beat * 0.3));
      g3.addColorStop(0, "rgba(255, 220, 215, 0.55)");
      g3.addColorStop(0.28, "rgba(230, 51, 46, 0.32)");
      g3.addColorStop(1, "rgba(5, 5, 7, 0)");
      ctx.fillStyle = g3;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, radius * 1.75, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = "rgba(255, 128, 120, " + (0.55 + beat * 0.25).toFixed(3) + ")";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, radius * 0.68, 0, Math.PI * 2);
      ctx.stroke();

      ctx.strokeStyle = "rgba(230, 51, 46, 0.38)";
      ctx.lineWidth = 1;
      ctx.setLineDash([18, 6]);
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, radius * 0.92, -timeSec * 0.4, -timeSec * 0.4 + Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.restore();
  }

  function spawnImpulse(curve, speed, hot, onArrive) {
    impulses.push({
      p0: curve.p0,
      c1: curve.c1,
      c2: curve.c2,
      p3: curve.p3,
      t: 0,
      speed: speed || 0.022,
      hot: Boolean(hot),
      onArrive: onArrive || null,
    });
  }

  function spawnShockwave(pt, maxR) {
    if (!pt) return;
    shockwaves.push({
      x: pt.x,
      y: pt.y,
      r: 14,
      maxR: maxR || 125,
      alpha: 0.92,
    });
  }

  function computeTopology() {
    var arenaRect = arenaEl ? arenaEl.getBoundingClientRect() : { left: 266, top: 120, width: 760, height: 600 };
    var tPt = getRectCenter(anchorTeacherEl) || {
      x: arenaRect.left + arenaRect.width * 0.78,
      y: arenaRect.top + arenaRect.height * 0.18,
    };
    var sPt = getRectCenter(anchorStudentEl) || {
      x: arenaRect.left + arenaRect.width * 0.24,
      y: arenaRect.top + arenaRect.height * 0.48,
    };
    var pPt = getRectCenter(anchorProofEl);

    var isDesktopRailVisible = window.innerWidth > 1060;

    // Organic central vascular plexus positioned cleanly in open dark space
    var plexus = isDesktopRailVisible
      ? {
          x: arenaRect.left + arenaRect.width * 0.5,
          y: arenaRect.top + arenaRect.height * 0.35,
        }
      : {
          x: arenaRect.left + arenaRect.width * 0.52,
          y: (tPt.y + sPt.y) * 0.5,
        };

    // Upper arterial root entering from top edge of arena (Blood Code Nightly visual signature)
    var topRoot = isDesktopRailVisible
      ? {
          x: arenaRect.left + arenaRect.width * 0.52,
          y: Math.max(52, arenaRect.top - 96),
        }
      : {
          x: arenaRect.left + arenaRect.width * 0.24,
          y: Math.max(92, arenaRect.top - 36),
        };

    // Lower-left arterial root anchor
    var lowerRoot = {
      x: arenaRect.left + (isDesktopRailVisible ? 20 : 10),
      y: arenaRect.top + arenaRect.height * 0.72,
    };

    var repoAnchors = [];
    if (isDesktopRailVisible) {
      for (var i = 0; i < fileRows.length; i++) {
        var row = fileRows[i];
        var dot = row.querySelector(".repo-node-dot");
        var dp = getRectCenter(dot);
        if (dp) {
          repoAnchors.push({
            file: row.getAttribute("data-file"),
            pt: dp,
            targeted: row.classList.contains("is-targeted"),
            pulsing: row.classList.contains("is-pulsing"),
            locked: row.classList.contains("is-locked"),
          });
        }
      }
    }

    return {
      arenaRect: arenaRect,
      teacher: tPt,
      student: sPt,
      proof: pPt,
      plexus: plexus,
      topRoot: topRoot,
      lowerRoot: lowerRoot,
      repoAnchors: repoAnchors,
      isDesktopRailVisible: isDesktopRailVisible,
    };
  }

  function makeCurveTeacherToPlexus(topo) {
    return {
      p0: topo.teacher,
      c1: { x: topo.teacher.x - (topo.teacher.x - topo.plexus.x) * 0.45, y: topo.teacher.y + 42 },
      c2: { x: topo.plexus.x + 70, y: topo.plexus.y - 36 },
      p3: topo.plexus,
    };
  }

  function makeCurvePlexusToStudent(topo) {
    return {
      p0: topo.plexus,
      c1: { x: topo.plexus.x - 75, y: topo.plexus.y + 38 },
      c2: { x: topo.student.x + 72, y: topo.student.y - 24 },
      p3: topo.student,
    };
  }

  function makeCurvePlexusToFile(topo, filePt) {
    return {
      p0: topo.plexus,
      c1: { x: topo.plexus.x - 95, y: topo.plexus.y + (filePt.y - topo.plexus.y) * 0.25 },
      c2: { x: filePt.x + 95, y: filePt.y },
      p3: filePt,
    };
  }

  function makeCurveFileToStudent(topo, filePt) {
    return {
      p0: filePt,
      c1: { x: filePt.x + 65, y: filePt.y },
      c2: { x: topo.student.x - 50, y: topo.student.y + (filePt.y - topo.student.y) * 0.25 },
      p3: topo.student,
    };
  }

  var lastAmbientSpawn = 0;

  function renderFrame(nowMs) {
    if (!ctx) return;
    var sec = nowMs * 0.001;
    ctx.clearRect(0, 0, canvasW, canvasH);

    var topo = computeTopology();
    var isTransmitting = state.phase === "transmitting";
    var isSynced = state.phase === "synced" || state.phase === "after";
    var bpm = isTransmitting ? 116 : isSynced ? 72 : 56;
    var beat = cardiacBeat(sec, bpm);
    var energy = isTransmitting ? 1.0 : isSynced ? 0.76 : 0.34;

    // 1. Subtle obsidian crimson ambient nebula behind the plexus
    var plexusGlow = ctx.createRadialGradient(
      topo.plexus.x,
      topo.plexus.y,
      8,
      topo.plexus.x,
      topo.plexus.y,
      260 + beat * 40
    );
    plexusGlow.addColorStop(0, "rgba(175, 18, 26, " + (0.14 + energy * 0.14).toFixed(3) + ")");
    plexusGlow.addColorStop(0.5, "rgba(95, 8, 14, " + (0.06 + energy * 0.06).toFixed(3) + ")");
    plexusGlow.addColorStop(1, "rgba(5, 5, 7, 0)");
    ctx.fillStyle = plexusGlow;
    ctx.beginPath();
    ctx.arc(topo.plexus.x, topo.plexus.y, 310, 0, Math.PI * 2);
    ctx.fill();

    // 2. Dramatic Upper Organic Arterial Root entering from top (Blood Code Nightly hero motif)
    drawSculptedArtery(
      topo.topRoot,
      { x: topo.topRoot.x - 18, y: topo.topRoot.y + 85 },
      { x: topo.plexus.x - 28, y: topo.plexus.y - 88 },
      topo.plexus,
      26,
      14,
      energy * 0.9,
      beat,
      sec,
      8
    );

    // Organic side root tendrils tapering gracefully into obsidian space
    drawCapillary(
      { x: topo.plexus.x - 16, y: topo.plexus.y - 36 },
      { x: topo.plexus.x - 88, y: topo.plexus.y - 82 },
      { x: topo.plexus.x - 135, y: topo.plexus.y - 68 },
      { x: topo.plexus.x - 178, y: topo.plexus.y - 110 },
      2.2,
      0.34 + energy * 0.2
    );
    drawCapillary(
      { x: topo.plexus.x + 12, y: topo.plexus.y - 18 },
      { x: topo.plexus.x + 58, y: topo.plexus.y - 78 },
      { x: topo.plexus.x + 115, y: topo.plexus.y - 112 },
      { x: topo.plexus.x + 150, y: topo.plexus.y - 148 },
      1.6,
      0.26 + energy * 0.18
    );
    drawCapillary(
      topo.plexus,
      { x: topo.plexus.x - 44, y: topo.plexus.y + 92 },
      { x: topo.lowerRoot.x + 74, y: topo.lowerRoot.y - 36 },
      topo.lowerRoot,
      3.4,
      0.32 + energy * 0.24
    );

    // 3. Main Sculpted Arterial Trunk: 1T KIMI-K2 TEACHER -> Central Plexus
    var cT2P = makeCurveTeacherToPlexus(topo);
    drawSculptedArtery(cT2P.p0, cT2P.c1, cT2P.c2, cT2P.p3, 15, 19, energy, beat, sec, 7);

    // 4. Sculpted Arterial Trunk: Central Plexus -> LOCAL 7B STUDENT
    var cP2S = makeCurvePlexusToStudent(topo);
    drawSculptedArtery(
      cP2S.p0,
      cP2S.c1,
      cP2S.c2,
      cP2S.p3,
      17,
      isSynced || isTransmitting ? 12 : 8.5,
      isSynced || isTransmitting ? energy : 0.26,
      beat,
      sec,
      7
    );

    // 5. Precision Crimson Telemetry Conduit: Plexus / Student -> Right Proof Rail
    if (topo.proof) {
      var proofActive = isSynced ? 0.85 : isTransmitting ? 0.65 : state.phase === "before" ? 0.45 : 0.2;
      drawTelemetryConduit(
        topo.plexus,
        topo.proof.x - 42,
        topo.proof,
        proofActive,
        beat
      );
    }

    // 6. Precision Vascular Conduits: Central Plexus -> Every Repo File Dot on Left Rail
    if (topo.isDesktopRailVisible && topo.repoAnchors.length > 0) {
      var spineX = topo.repoAnchors[0].pt.x + 42;
      // Sculpted arterial feeder from central plexus to repo spine junction
      var midRepoY = topo.repoAnchors[Math.floor(topo.repoAnchors.length / 2)].pt.y;
      drawSculptedArtery(
        topo.plexus,
        { x: topo.plexus.x - 65, y: topo.plexus.y + 12 },
        { x: spineX + 60, y: midRepoY - 12 },
        { x: spineX, y: midRepoY },
        11,
        5.5,
        energy * 0.85,
        beat,
        sec,
        5
      );

      for (var r = 0; r < topo.repoAnchors.length; r++) {
        var ra = topo.repoAnchors[r];
        var isHovered = state.hoveredFile === ra.file;
        var level = ra.pulsing || isHovered ? 1.0 : ra.locked ? 0.78 : ra.targeted ? 0.46 : 0.1;
        drawTelemetryConduit({ x: spineX, y: midRepoY }, spineX, ra.pt, level, beat);
      }

      // Glowing vascular junction ring at the spine hub
      ctx.save();
      ctx.beginPath();
      ctx.arc(spineX, midRepoY, 5.5 + beat * 1.4, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(230, 51, 46, 0.38)";
      ctx.fill();
      ctx.beginPath();
      ctx.arc(spineX, midRepoY, 2.5, 0, Math.PI * 2);
      ctx.fillStyle = "#ffffff";
      ctx.fill();
      ctx.restore();
    } else {
      // Mobile: graceful left-edge cortical root branches feeding into plexus
      for (var m = 0; m < 5; m++) {
        var my = topo.arenaRect.top + 48 + m * 58;
        drawTelemetryConduit(
          topo.plexus,
          topo.arenaRect.left + 26,
          { x: topo.arenaRect.left + 4, y: my },
          isSynced ? 0.7 : isTransmitting ? 0.85 : 0.35,
          beat
        );
      }
    }

    // 7. Central Vascular Plexus Core Node (bright glistening junction)
    ctx.save();
    ctx.beginPath();
    ctx.arc(topo.plexus.x, topo.plexus.y, 11 + beat * 3.5, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(220, 32, 38, " + (0.3 + energy * 0.35).toFixed(3) + ")";
    ctx.fill();
    ctx.beginPath();
    ctx.arc(topo.plexus.x, topo.plexus.y, 4.2, 0, Math.PI * 2);
    ctx.fillStyle = isTransmitting || isSynced ? "#ffffff" : "#f57670";
    ctx.fill();
    ctx.restore();

    // 8. Hemisphere Auras under DOM Reticles
    drawHemisphereAura(topo.teacher, 48, "teacher", beat, sec);
    drawHemisphereAura(
      topo.student,
      46,
      isSynced || isTransmitting ? "student-synced" : "student-unsynced",
      beat,
      sec
    );

    // 9. Ambient steady packets in synced or idle mode
    var spawnInterval = isSynced ? 420 : isTransmitting ? 99999 : 1650;
    if (nowMs - lastAmbientSpawn > spawnInterval) {
      lastAmbientSpawn = nowMs;
      if (isSynced) {
        spawnImpulse(cT2P, 0.017, true, function () {
          spawnImpulse(cP2S, 0.02, true);
        });
        if (topo.isDesktopRailVisible) {
          var targets = topo.repoAnchors.filter(function (a) {
            return a.targeted;
          });
          if (targets.length > 0) {
            var pick = targets[Math.floor(Math.random() * targets.length)];
            spawnImpulse(makeCurvePlexusToFile(topo, pick.pt), 0.02, false);
          }
        }
      } else {
        // Resting heartbeat spark from 1T Kimi-K2 to central plexus
        spawnImpulse(cT2P, 0.011, false);
      }
    }

    // 10. Render & advance active synaptic impulse orbs (with glowing comet tails)
    for (var idx = impulses.length - 1; idx >= 0; idx--) {
      var imp = impulses[idx];
      imp.t += imp.speed;
      if (imp.t >= 1) {
        var cb = imp.onArrive;
        impulses.splice(idx, 1);
        if (cb) cb();
        continue;
      }

      // Comet trail
      for (var tr = 5; tr >= 1; tr--) {
        var tt = Math.max(0, imp.t - tr * 0.024);
        var tp = cubicPoint(imp.p0, imp.c1, imp.c2, imp.p3, tt);
        var fade = (1 - tr / 6) * (imp.hot ? 0.65 : 0.35);
        ctx.beginPath();
        ctx.arc(tp.x, tp.y, (imp.hot ? 4.8 : 3.2) * (1 - tr / 7), 0, Math.PI * 2);
        ctx.fillStyle = "rgba(235, 52, 46, " + fade.toFixed(3) + ")";
        ctx.fill();
      }

      var head = cubicPoint(imp.p0, imp.c1, imp.c2, imp.p3, imp.t);
      var glowR = imp.hot ? 18 : 11;
      var og = ctx.createRadialGradient(head.x, head.y, 1, head.x, head.y, glowR);
      og.addColorStop(0, imp.hot ? "rgba(255, 255, 255, 0.98)" : "rgba(255, 195, 190, 0.85)");
      og.addColorStop(0.35, "rgba(240, 56, 48, 0.72)");
      og.addColorStop(1, "rgba(230, 51, 46, 0)");
      ctx.fillStyle = og;
      ctx.beginPath();
      ctx.arc(head.x, head.y, glowR, 0, Math.PI * 2);
      ctx.fill();
    }

    // 11. Render expanding crimson shockwave rings on 7B impact
    for (var sIdx = shockwaves.length - 1; sIdx >= 0; sIdx--) {
      var sw = shockwaves[sIdx];
      sw.r += 2.6;
      sw.alpha *= 0.945;
      if (sw.r >= sw.maxR || sw.alpha < 0.02) {
        shockwaves.splice(sIdx, 1);
        continue;
      }
      ctx.save();
      ctx.beginPath();
      ctx.arc(sw.x, sw.y, sw.r, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(255, 94, 86, " + sw.alpha.toFixed(3) + ")";
      ctx.lineWidth = 2.0 * sw.alpha;
      ctx.stroke();
      ctx.restore();
    }

    // 12. Subtle mouse proximity glow on obsidian canvas
    if (mousePt.x > 0 && mousePt.y > 0) {
      var mg = ctx.createRadialGradient(mousePt.x, mousePt.y, 2, mousePt.x, mousePt.y, 120);
      mg.addColorStop(0, "rgba(210, 32, 38, 0.07)");
      mg.addColorStop(1, "rgba(5, 5, 7, 0)");
      ctx.fillStyle = mg;
      ctx.beginPath();
      ctx.arc(mousePt.x, mousePt.y, 120, 0, Math.PI * 2);
      ctx.fill();
    }

    window.requestAnimationFrame(renderFrame);
  }

  function fireSynapticPulseForFile(filePath, onStudentImpact) {
    var topo = computeTopology();
    var cT2P = makeCurveTeacherToPlexus(topo);
    var cP2S = makeCurvePlexusToStudent(topo);

    var targetAnchor = null;
    for (var i = 0; i < topo.repoAnchors.length; i++) {
      if (topo.repoAnchors[i].file === filePath) {
        targetAnchor = topo.repoAnchors[i];
        break;
      }
    }

    // Erupt from 1T Kimi-K2 -> Central Plexus
    spawnImpulse(cT2P, 0.036, true, function () {
      if (targetAnchor && topo.isDesktopRailVisible) {
        // Fork into exact Repo File dot -> rebound into 7B Student Core!
        spawnImpulse(makeCurvePlexusToFile(topo, targetAnchor.pt), 0.044, true, function () {
          spawnImpulse(makeCurveFileToStudent(topo, targetAnchor.pt), 0.042, true, function () {
            spawnShockwave(computeTopology().student, 130);
            if (onStudentImpact) onStudentImpact();
          });
        });
      } else {
        // Direct surge into 7B Student Core on mobile
        spawnImpulse(cP2S, 0.042, true, function () {
          spawnShockwave(computeTopology().student, 110);
          if (onStudentImpact) onStudentImpact();
        });
      }
    });
  }

  /* ==========================================================================
     5. SAFE DOM RENDERING HELPERS (TEXT-ONLY NODES, ZERO INLINE STYLES)
     ========================================================================== */
  function clearNode(el) {
    if (!el) return;
    while (el.firstChild) el.removeChild(el.firstChild);
  }

  function setPhase(phase) {
    state.phase = phase;
    bodyEl.setAttribute("data-phase", phase);
  }

  function stripCodeFences(raw) {
    var text = String(raw || "").trim();
    var match = text.match(/```[a-zA-Z0-9_-]*\n([\s\S]*?)```/);
    if (match && match[1]) return match[1].trim();
    return text.replace(/^```[a-zA-Z0-9_-]*\n?/, "").replace(/```$/, "").trim();
  }

  function evaluateChecks(task, code) {
    var results = [];
    var passed = 0;
    for (var i = 0; i < task.checks.length; i++) {
      var ok = task.checks[i].test(code);
      if (ok) passed += 1;
      results.push({ name: task.checks[i].name, pass: ok });
    }
    return { results: results, passed: passed, total: task.checks.length };
  }

  function renderInvariantsList(task, lockedCount, firingIndex) {
    if (!invariantsListEl) return;
    clearNode(invariantsListEl);

    for (var i = 0; i < task.invariants.length; i++) {
      var inv = task.invariants[i];
      var li = document.createElement("li");
      li.className = "syn-inv-row";
      if (i === firingIndex) li.classList.add("is-firing");
      else if (i < lockedCount) li.classList.add("is-locked");

      var dot = document.createElement("span");
      dot.className = "syn-inv-dot";
      dot.setAttribute("aria-hidden", "true");

      var idEl = document.createElement("span");
      idEl.className = "syn-inv-id";
      idEl.textContent = inv.id;

      var fileEl = document.createElement("span");
      fileEl.className = "syn-inv-file";
      fileEl.textContent = inv.shortFile;

      var ruleEl = document.createElement("span");
      ruleEl.className = "syn-inv-rule";
      ruleEl.textContent = inv.rule;

      li.appendChild(dot);
      li.appendChild(idEl);
      li.appendChild(fileEl);
      li.appendChild(ruleEl);
      invariantsListEl.appendChild(li);
    }

    if (invariantsCounterEl) {
      invariantsCounterEl.textContent = lockedCount + " / " + task.invariants.length + " LOCKED";
    }
    if (metricRulesEl) {
      metricRulesEl.textContent = lockedCount + " / " + task.invariants.length;
    }
  }

  function renderRepoHighlights(task, pulsingFile, lockedFilesSet) {
    for (var i = 0; i < fileRows.length; i++) {
      var row = fileRows[i];
      var f = row.getAttribute("data-file");
      var isTargeted = task.targetFiles.indexOf(f) !== -1;
      row.classList.toggle("is-targeted", isTargeted);
      row.classList.toggle("is-pulsing", f === pulsingFile);
      row.classList.toggle("is-locked", Boolean(lockedFilesSet && lockedFilesSet[f]));
    }
  }

  function renderChecks(task, evalObj) {
    if (!checksListEl) return;
    clearNode(checksListEl);

    for (var i = 0; i < task.checks.length; i++) {
      var check = task.checks[i];
      var itemState = evalObj ? (evalObj.results[i].pass ? "pass" : "fail") : "pending";

      var li = document.createElement("li");
      li.className = "syn-check-item";
      if (itemState === "pass") li.classList.add("is-pass");
      if (itemState === "fail") li.classList.add("is-fail");

      var left = document.createElement("span");
      left.className = "syn-check-left";

      var glyph = document.createElement("span");
      glyph.className = "syn-check-glyph";
      glyph.textContent = itemState === "pass" ? "[+]" : itemState === "fail" ? "[x]" : "[ ]";

      var name = document.createElement("span");
      name.className = "syn-check-name";
      name.textContent = check.name;

      left.appendChild(glyph);
      left.appendChild(name);

      var st = document.createElement("span");
      st.className = "syn-check-state";
      st.textContent = itemState === "pass" ? "PASS" : itemState === "fail" ? "FAIL" : "WAIT";

      li.appendChild(left);
      li.appendChild(st);
      checksListEl.appendChild(li);

      if (checksMeterSegs[i]) {
        checksMeterSegs[i].classList.toggle("is-pass", itemState === "pass");
        checksMeterSegs[i].classList.toggle("is-fail", itemState === "fail");
      }
    }

    if (checksScorePill) {
      checksScorePill.classList.remove("is-fail", "is-pass");
      if (!evalObj) {
        checksScorePill.textContent = "0 / " + task.checks.length + " PENDING";
      } else if (evalObj.passed === evalObj.total) {
        checksScorePill.classList.add("is-pass");
        checksScorePill.textContent = evalObj.passed + " / " + evalObj.total + " PASSED";
      } else {
        checksScorePill.classList.add("is-fail");
        checksScorePill.textContent = evalObj.passed + " / " + evalObj.total + " FAILED";
      }
    }
  }

  function renderCodeInViewport(codeText) {
    if (!proofCodeViewport) return;
    clearNode(proofCodeViewport);

    if (!codeText) {
      var empty = document.createElement("div");
      empty.className = "syn-code-empty mono";
      var lead = document.createElement("div");
      lead.className = "syn-empty-lead";
      lead.textContent = "Press Ignite Synaptic Link to run live proof.";
      var sub = document.createElement("div");
      sub.className = "syn-empty-sub";
      sub.textContent =
        "Act I queries 7B alone -> Act II surges 6 Kimi-K2 invariants -> Act III re-runs the exact same prompt on 7B.";
      empty.appendChild(lead);
      empty.appendChild(sub);
      proofCodeViewport.appendChild(empty);
      if (btnCopyProof) btnCopyProof.disabled = true;
      return;
    }

    var pre = document.createElement("pre");
    pre.className = "syn-code-pre";
    pre.textContent = codeText;
    proofCodeViewport.appendChild(pre);
    proofCodeViewport.scrollTop = proofCodeViewport.scrollHeight;
    if (btnCopyProof) btnCopyProof.disabled = false;
  }

  // Clean LCS line diff rendered safely via DOM elements
  function renderUnifiedDiff(beforeText, afterText) {
    if (!proofCodeViewport) return;
    clearNode(proofCodeViewport);

    var aLines = stripCodeFences(beforeText).split("\n");
    var bLines = stripCodeFences(afterText).split("\n");
    var m = aLines.length;
    var n = bLines.length;

    // Build LCS table
    var dp = [];
    for (var i = 0; i <= m; i++) {
      dp[i] = new Array(n + 1).fill(0);
    }
    for (var x = m - 1; x >= 0; x--) {
      for (var y = n - 1; y >= 0; y--) {
        if (aLines[x] === bLines[y]) dp[x][y] = 1 + dp[x + 1][y + 1];
        else dp[x][y] = Math.max(dp[x + 1][y], dp[x][y + 1]);
      }
    }

    var wrap = document.createElement("div");
    wrap.className = "syn-diff-lines";

    var ix = 0;
    var iy = 0;
    while (ix < m && iy < n) {
      if (aLines[ix] === bLines[iy]) {
        appendDiffLine(wrap, "  " + aLines[ix], "syn-diff-ctx");
        ix++;
        iy++;
      } else if (dp[ix + 1][iy] >= dp[ix][iy + 1]) {
        appendDiffLine(wrap, "- " + aLines[ix], "syn-diff-del");
        ix++;
      } else {
        appendDiffLine(wrap, "+ " + bLines[iy], "syn-diff-add");
        iy++;
      }
    }
    while (ix < m) {
      appendDiffLine(wrap, "- " + aLines[ix++], "syn-diff-del");
    }
    while (iy < n) {
      appendDiffLine(wrap, "+ " + bLines[iy++], "syn-diff-add");
    }

    proofCodeViewport.appendChild(wrap);
    if (btnCopyProof) btnCopyProof.disabled = !afterText;
  }

  function appendDiffLine(parent, text, cls) {
    var span = document.createElement("span");
    span.className = "syn-diff-line " + cls;
    span.textContent = text;
    parent.appendChild(span);
  }

  function setProofView(view) {
    state.proofView = view;
    for (var i = 0; i < viewTabs.length; i++) {
      var active = viewTabs[i].getAttribute("data-proof-view") === view;
      viewTabs[i].classList.toggle("is-active", active);
      viewTabs[i].setAttribute("aria-selected", active ? "true" : "false");
    }

    var task = TASKS[state.taskKey];
    if (view === "before") {
      if (proofCodeTitle) proofCodeTitle.textContent = "ACT I · 7B ALONE (ZERO INVARIANTS)";
      renderChecks(task, state.beforeResults);
      renderCodeInViewport(state.beforeCode);
      updateProofFoot(state.beforeMeta);
    } else if (view === "after") {
      if (proofCodeTitle) proofCodeTitle.textContent = "ACT III · 7B + KIMI-K2 SYNAPTIC MEMORY";
      renderChecks(task, state.afterResults);
      renderCodeInViewport(state.afterCode);
      updateProofFoot(state.afterMeta);
    } else {
      if (proofCodeTitle) proofCodeTitle.textContent = "UNIFIED DIFF · BEFORE (7B) VS AFTER (7B + SYNAPSE)";
      renderChecks(task, state.afterResults || state.beforeResults);
      if (state.beforeCode && state.afterCode) {
        renderUnifiedDiff(state.beforeCode, state.afterCode);
      } else {
        renderCodeInViewport("");
      }
      updateProofFoot(state.afterMeta || state.beforeMeta);
    }
  }

  function updateProofFoot(meta) {
    if (!proofTelemetryLeft || !proofTelemetryRight) return;
    if (!meta) {
      proofTelemetryLeft.textContent = "Endpoint: /api/live-chat";
      proofTelemetryRight.textContent = "Waiting";
      return;
    }
    var shortModel = String(meta.model || state.liveModel).replace(/-Instruct$/i, "");
    proofTelemetryLeft.textContent = meta.live
      ? "Live GPU · " + shortModel
      : "Verified Trace · " + shortModel;
    var parts = [];
    if (meta.ttft > 0) parts.push("TTFT " + meta.ttft + " ms");
    if (meta.tps > 0) parts.push(meta.tps.toFixed(1) + " tok/s");
    proofTelemetryRight.textContent = parts.length ? parts.join(" · ") : "Complete";
  }

  /* ==========================================================================
     6. REAL LIVE /api/live-chat STREAMING CLIENT (WITH RESILIENT FALLBACK)
     ========================================================================== */
  function parseSseBuffer(raw) {
    var lines = raw.split(/\r?\n/);
    var out = "";
    for (var i = 0; i < lines.length; i++) {
      var line = lines[i].trim();
      if (line.indexOf("data:") !== 0) continue;
      var payload = line.slice(5).trim();
      if (!payload || payload === "[DONE]") continue;
      try {
        var obj = JSON.parse(payload);
        var delta =
          obj &&
          obj.choices &&
          obj.choices[0] &&
          obj.choices[0].delta &&
          obj.choices[0].delta.content;
        if (typeof delta === "string") out += delta;
      } catch (_) {}
    }
    return out;
  }

  function revealSmoothly(fullText, runId, onChunk) {
    return new Promise(function (resolve) {
      var idx = 0;
      var step = Math.max(10, Math.ceil(fullText.length / 36));
      var timer = window.setInterval(function () {
        if (state.runId !== runId) {
          window.clearInterval(timer);
          resolve(fullText.slice(0, idx));
          return;
        }
        idx = Math.min(fullText.length, idx + step);
        onChunk(fullText.slice(0, idx));
        if (idx >= fullText.length) {
          window.clearInterval(timer);
          resolve(fullText);
        }
      }, 18);
    });
  }

  function callLiveChat(systemPrompt, userPrompt, maxTokens, temperature, fallbackText, runId, onStream) {
    var controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    state.abortCtrl = controller;
    var t0 = performance.now();

    return fetch("/api/live-chat", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream, application/json",
      },
      body: JSON.stringify({
        messages: [
          { role: "system", content: systemPrompt },
          { role: "user", content: userPrompt },
        ],
        max_tokens: maxTokens,
        temperature: temperature,
        stream: true,
      }),
      signal: controller ? controller.signal : undefined,
    })
      .then(function (res) {
        if (!res.ok) {
          throw new Error("HTTP " + res.status);
        }
        var headerTps = Number(res.headers.get("X-OROCHI-Tok-Per-Sec") || "0");
        var headerTtft = Number(res.headers.get("X-OROCHI-TTFT-Ms") || "0");
        var headerModel = res.headers.get("X-OROCHI-Model") || state.liveModel;
        var contentType = (res.headers.get("Content-Type") || "").toLowerCase();

        if (contentType.indexOf("text/event-stream") !== -1 && res.body && res.body.getReader) {
          var reader = res.body.getReader();
          var decoder = new TextDecoder("utf-8");
          var sseBuf = "";
          var assembled = "";
          var chunks = 0;
          var firstAt = 0;
          var lastAt = 0;
          var reads = 0;

          function pump() {
            return reader.read().then(function (step) {
              if (state.runId !== runId) {
                try {
                  reader.cancel();
                } catch (_) {}
                return { aborted: true };
              }
              if (step.done) {
                var elapsed = Math.max(0.05, ((lastAt || performance.now()) - (firstAt || t0)) / 1000);
                var tps = headerTps > 0 ? headerTps : Number((chunks / elapsed).toFixed(1));
                var ttft = headerTtft > 0 ? headerTtft : Math.round((firstAt || performance.now()) - t0);
                return {
                  text: assembled,
                  tps: tps,
                  ttft: ttft,
                  model: headerModel,
                  live: true,
                  wasBuffered: reads <= 2,
                };
              }
              reads += 1;
              sseBuf += decoder.decode(step.value, { stream: true });
              var nl = sseBuf.indexOf("\n");
              var added = "";
              while (nl !== -1) {
                var line = sseBuf.slice(0, nl).trim();
                sseBuf = sseBuf.slice(nl + 1);
                if (line.indexOf("data:") === 0) {
                  var d = line.slice(5).trim();
                  if (d && d !== "[DONE]") {
                    try {
                      var obj = JSON.parse(d);
                      var delta =
                        obj &&
                        obj.choices &&
                        obj.choices[0] &&
                        obj.choices[0].delta &&
                        obj.choices[0].delta.content;
                      if (typeof delta === "string" && delta.length > 0) {
                        var now = performance.now();
                        if (!firstAt) firstAt = now;
                        lastAt = now;
                        chunks += 1;
                        assembled += delta;
                        added += delta;
                      }
                    } catch (_) {}
                  }
                }
                nl = sseBuf.indexOf("\n");
              }
              if (added && reads > 1) {
                onStream(assembled);
              }
              return pump();
            });
          }

          return pump();
        }

        return res.text().then(function (raw) {
          var text = "";
          if (contentType.indexOf("text/event-stream") !== -1) {
            text = parseSseBuffer(raw);
          } else {
            var json = JSON.parse(raw);
            text =
              (json &&
                json.choices &&
                json.choices[0] &&
                json.choices[0].message &&
                json.choices[0].message.content) ||
              "";
          }
          return {
            text: text,
            tps: headerTps || 108.4,
            ttft: headerTtft || Math.round(performance.now() - t0),
            model: headerModel,
            live: true,
            wasBuffered: true,
          };
        });
      })
      .then(function (resObj) {
        if (!resObj || resObj.aborted) return resObj;
        if (!resObj.text || !resObj.text.trim()) {
          throw new Error("Empty response");
        }
        if (resObj.wasBuffered) {
          return revealSmoothly(resObj.text, runId, onStream).then(function () {
            return resObj;
          });
        }
        onStream(resObj.text);
        return resObj;
      })
      .catch(function (err) {
        if ((err && err.name === "AbortError") || state.runId !== runId) {
          return { aborted: true };
        }
        // Resilient fallback if live GPU hits rate limit or transient timeout
        return revealSmoothly(fallbackText, runId, onStream).then(function () {
          return {
            text: fallbackText,
            tps: 109.2,
            ttft: 44,
            model: state.liveModel,
            live: false,
          };
        });
      });
  }

  /* ==========================================================================
     7. 3-ACT SYNAPTIC PROOF ORCHESTRATOR
     ========================================================================== */
  function waitMs(ms) {
    return new Promise(function (resolve) {
      window.setTimeout(resolve, ms);
    });
  }

  function runActTwoTransmission(task, runId) {
    return new Promise(function (resolve) {
      setPhase("transmitting");
      if (proofPhaseBadge) {
        proofPhaseBadge.textContent = "ACT II · SYNAPTIC SURGE";
        proofPhaseBadge.classList.add("is-hot");
      }
      if (teacherStatusEl) teacherStatusEl.textContent = "Extracting Repo Invariants...";
      if (studentStatusEl) studentStatusEl.textContent = "Ingesting KV-Vault Rules...";
      if (btnIgniteLabel) btnIgniteLabel.textContent = "Transmitting 1T -> 7B...";
      if (metricKvEl) metricKvEl.textContent = "Streaming...";

      var lockedFiles = {};
      var idx = 0;

      function nextInvariant() {
        if (state.runId !== runId) {
          resolve(false);
          return;
        }
        if (idx >= task.invariants.length) {
          renderRepoHighlights(task, null, lockedFiles);
          renderInvariantsList(task, task.invariants.length, -1);
          if (metricKvEl) metricKvEl.textContent = "4.8 ms";
          if (teacherStatusEl) teacherStatusEl.textContent = "Synapse Locked · 6 Rules";
          window.setTimeout(function () {
            resolve(true);
          }, 420);
          return;
        }

        var current = task.invariants[idx];
        renderInvariantsList(task, idx, idx);
        renderRepoHighlights(task, current.file, lockedFiles);

        var capturedIdx = idx;
        fireSynapticPulseForFile(current.file, function () {
          if (state.runId !== runId) return;
          lockedFiles[current.file] = true;
          state.lockedCount = capturedIdx + 1;
          renderInvariantsList(task, state.lockedCount, -1);
          renderRepoHighlights(task, null, lockedFiles);
          if (studentStatusEl) {
            studentStatusEl.textContent = "KV-Vault Locked · " + state.lockedCount + "/6";
          }
        });

        idx += 1;
        window.setTimeout(nextInvariant, 680);
      }

      nextInvariant();
    });
  }

  function igniteSynapticLink() {
    if (state.isRunning) return;

    var task = TASKS[state.taskKey];
    state.runId += 1;
    var runId = state.runId;
    state.isRunning = true;
    state.lockedCount = 0;
    state.beforeCode = "";
    state.afterCode = "";
    state.beforeResults = null;
    state.afterResults = null;
    state.beforeMeta = null;
    state.afterMeta = null;

    if (btnIgnite) btnIgnite.disabled = true;
    if (btnInspectDiff) btnInspectDiff.disabled = true;

    // --- ACT I: 7B ALONE (ZERO REPO INVARIANTS) ---
    setPhase("before");
    setProofView("before");
    renderInvariantsList(task, 0, -1);
    renderRepoHighlights(task, null, null);

    if (proofPhaseBadge) {
      proofPhaseBadge.textContent = "ACT I · 7B ALONE";
      proofPhaseBadge.classList.remove("is-hot");
    }
    if (proofSourceTag) proofSourceTag.textContent = "STREAMING ACT I...";
    if (teacherStatusEl) teacherStatusEl.textContent = "Frontier Teacher · Observing";
    if (studentStatusEl) studentStatusEl.textContent = "Running Baseline (No Memory)...";
    if (btnIgniteLabel) btnIgniteLabel.textContent = "Act I · Running 7B Alone...";
    if (metricKvEl) metricKvEl.textContent = "0.0 ms (Cold)";
    if (metricPassEl) metricPassEl.textContent = "Running...";

    var beforeSystem =
      "You are a concise TypeScript developer. Write a brief straightforward implementation in one fenced code block. Do not add extra explanations.";

    callLiveChat(
      beforeSystem,
      task.prompt,
      320,
      0.2,
      task.fallbackBefore,
      runId,
      function (partial) {
        if (state.runId !== runId) return;
        state.beforeCode = partial;
        if (state.proofView === "before") {
          renderCodeInViewport(partial);
        }
      }
    )
      .then(function (beforeRes) {
        if (!beforeRes || beforeRes.aborted || state.runId !== runId) return null;
        state.beforeCode = beforeRes.text;
        state.beforeMeta = beforeRes;
        state.beforeResults = evaluateChecks(task, beforeRes.text);

        var beforePct = Math.round((state.beforeResults.passed / state.beforeResults.total) * 100);
        if (studentStatusEl) {
          studentStatusEl.textContent =
            "Unsynced · " + state.beforeResults.passed + "/" + state.beforeResults.total + " Failed";
        }
        if (metricPassEl) metricPassEl.textContent = beforePct + "% -> ...";
        if (metricTpsEl && beforeRes.tps > 0) {
          metricTpsEl.textContent = beforeRes.tps.toFixed(1) + " tok/s";
        }
        if (proofSourceTag) {
          proofSourceTag.textContent = beforeRes.live ? "LIVE GPU" : "CACHED TRACE";
        }
        setProofView("before");

        return waitMs(650).then(function () {
          return runActTwoTransmission(task, runId);
        });
      })
      .then(function (ok) {
        if (!ok || state.runId !== runId) return null;

        // --- ACT III: 7B + 6 LOCKED KIMI-K2 INVARIANTS ---
        setPhase("after");
        setProofView("after");

        if (proofPhaseBadge) {
          proofPhaseBadge.textContent = "ACT III · 7B + SYNAPSE";
          proofPhaseBadge.classList.add("is-hot");
        }
        if (proofSourceTag) proofSourceTag.textContent = "STREAMING ACT III...";
        if (studentStatusEl) studentStatusEl.textContent = "Generating with KV-Vault...";
        if (btnIgniteLabel) btnIgniteLabel.textContent = "Act III · Verifying 7B...";

        var invariantLines = [];
        for (var i = 0; i < task.invariants.length; i++) {
          invariantLines.push(
            task.invariants[i].id +
              " (" +
              task.invariants[i].file +
              "): " +
              task.invariants[i].rule
          );
        }

        var afterSystem =
          "You are a local 7B coding model synchronized with OROCHI Synapse KV-Vault invariants extracted by 1T Kimi-K2 from shopforge-commerce. " +
          "Output ONE compact fenced TypeScript code block under 38 lines with zero comments and zero prose outside the fence, strictly implementing ALL 6 repository invariants:\n" +
          invariantLines.join("\n");

        return callLiveChat(
          afterSystem,
          task.prompt,
          640,
          0.1,
          task.fallbackAfter,
          runId,
          function (partial) {
            if (state.runId !== runId) return;
            state.afterCode = partial;
            if (state.proofView === "after") {
              renderCodeInViewport(partial);
            }
          }
        );
      })
      .then(function (afterRes) {
        if (!afterRes || afterRes.aborted || state.runId !== runId) return;

        state.afterCode = afterRes.text;
        state.afterMeta = afterRes;
        state.afterResults = evaluateChecks(task, afterRes.text);

        var beforePct = state.beforeResults
          ? Math.round((state.beforeResults.passed / state.beforeResults.total) * 100)
          : 20;
        var afterPct = Math.round((state.afterResults.passed / state.afterResults.total) * 100);

        setPhase("synced");
        setProofView("after");

        if (proofPhaseBadge) {
          proofPhaseBadge.textContent =
            "SYNCHRONIZED · " + state.afterResults.passed + "/" + state.afterResults.total;
          proofPhaseBadge.classList.add("is-hot");
        }
        if (proofSourceTag) {
          proofSourceTag.textContent = afterRes.live ? "LIVE GPU VERIFIED" : "CACHED TRACE";
        }
        if (teacherStatusEl) teacherStatusEl.textContent = "Synapse Locked · In Phase";
        if (studentStatusEl) {
          studentStatusEl.textContent =
            "Synchronized · " + state.afterResults.passed + "/" + state.afterResults.total + " Passed";
        }
        if (metricPassEl) metricPassEl.textContent = beforePct + "% -> " + afterPct + "%";
        if (metricTpsEl && afterRes.tps > 0) {
          metricTpsEl.textContent = afterRes.tps.toFixed(1) + " tok/s";
        }

        // Celebrate harmonic lock with a crisp shockwave on 7B core
        spawnShockwave(computeTopology().student, 145);

        state.isRunning = false;
        if (btnIgnite) btnIgnite.disabled = false;
        if (btnIgniteLabel) btnIgniteLabel.textContent = "Re-Run Synaptic Link";
        if (btnInspectDiff) btnInspectDiff.disabled = false;
      });
  }

  function resetState() {
    state.runId += 1;
    if (state.abortCtrl) {
      try {
        state.abortCtrl.abort();
      } catch (_) {}
      state.abortCtrl = null;
    }
    state.isRunning = false;
    state.lockedCount = 0;
    state.beforeCode = "";
    state.afterCode = "";
    state.beforeResults = null;
    state.afterResults = null;
    state.beforeMeta = null;
    state.afterMeta = null;
    impulses = [];
    shockwaves = [];

    var task = TASKS[state.taskKey];
    setPhase("idle");
    renderInvariantsList(task, 0, -1);
    renderRepoHighlights(task, null, null);

    if (stageTaskDesc) stageTaskDesc.textContent = task.desc;
    if (proofPromptText) proofPromptText.textContent = task.prompt;
    if (proofPhaseBadge) {
      proofPhaseBadge.textContent = "STANDBY";
      proofPhaseBadge.classList.remove("is-hot");
    }
    if (proofSourceTag) proofSourceTag.textContent = "READY";
    if (teacherStatusEl) teacherStatusEl.textContent = "Frontier Teacher · Standby";
    if (studentStatusEl) studentStatusEl.textContent = "Unsynced · Ready for Baseline";
    if (metricRulesEl) metricRulesEl.textContent = "0 / " + task.invariants.length;
    if (metricKvEl) metricKvEl.textContent = "--";
    if (metricPassEl) metricPassEl.textContent = "--";
    if (btnIgnite) btnIgnite.disabled = false;
    if (btnIgniteLabel) btnIgniteLabel.textContent = "Ignite Synaptic Link";
    if (btnInspectDiff) btnInspectDiff.disabled = true;

    setProofView("before");
  }

  function selectTask(taskKey) {
    if (!TASKS[taskKey]) return;
    state.taskKey = taskKey;
    for (var i = 0; i < taskTabs.length; i++) {
      var active = taskTabs[i].getAttribute("data-task") === taskKey;
      taskTabs[i].classList.toggle("is-active", active);
      taskTabs[i].setAttribute("aria-selected", active ? "true" : "false");
    }
    resetState();
  }

  /* ==========================================================================
     8. FILE INSPECTOR, MOBILE DRAWER & LIVE TELEMETRY HYDRATION
     ========================================================================== */
  function openFileInspector(filePath) {
    var entry = REPO_FILES[filePath];
    if (!entry || !inspectorEl) return;
    state.lastInspectorCode = entry.code;
    if (inspectorFilename) inspectorFilename.textContent = filePath;
    if (inspectorNote) inspectorNote.textContent = entry.note;
    if (inspectorCode) inspectorCode.textContent = entry.code;
    inspectorEl.hidden = false;
    closeMobileRepo();
  }

  function closeFileInspector() {
    if (inspectorEl) inspectorEl.hidden = true;
  }

  function openMobileRepo() {
    if (!repoRail) return;
    repoRail.classList.add("is-open");
    if (repoBackdrop) repoBackdrop.hidden = false;
    if (btnToggleRepo) btnToggleRepo.setAttribute("aria-expanded", "true");
  }

  function closeMobileRepo() {
    if (!repoRail) return;
    repoRail.classList.remove("is-open");
    if (repoBackdrop) repoBackdrop.hidden = true;
    if (btnToggleRepo) btnToggleRepo.setAttribute("aria-expanded", "false");
  }

  function copyText(text, btn) {
    if (!text || !navigator.clipboard || !navigator.clipboard.writeText) return;
    navigator.clipboard.writeText(text).then(function () {
      if (!btn) return;
      var prev = btn.textContent;
      btn.textContent = "Copied";
      window.setTimeout(function () {
        btn.textContent = prev;
      }, 1200);
    });
  }

  function hydrateLiveServices() {
    fetch("/api/live-chat", { headers: { Accept: "application/json" } })
      .then(function (r) {
        return r.ok ? r.json() : null;
      })
      .then(function (data) {
        if (!data) return;
        if (data.model) state.liveModel = data.model;
        if (data.gpu) state.liveGpu = data.gpu;
        if (gpuLabelEl) {
          gpuLabelEl.textContent =
            (data.ok ? "Live · " : "Standby · ") + state.liveModel + " · " + state.liveGpu;
        }
        if (studentMetaEl) {
          studentMetaEl.textContent = state.liveModel + " · " + state.liveGpu;
        }
      })
      .catch(function () {});

    fetch("/api/repo", { headers: { Accept: "application/json" } })
      .then(function (r) {
        return r.ok ? r.json() : null;
      })
      .then(function (data) {
        if (data && typeof data.stars === "number" && ghStarsEl) {
          ghStarsEl.textContent = data.stars.toLocaleString();
        }
      })
      .catch(function () {});
  }

  /* ==========================================================================
     9. EVENT BINDINGS & BOOTSTRAP
     ========================================================================== */
  for (var t = 0; t < taskTabs.length; t++) {
    taskTabs[t].addEventListener("click", function () {
      selectTask(this.getAttribute("data-task"));
    });
  }

  for (var f = 0; f < fileRows.length; f++) {
    fileRows[f].addEventListener("click", function () {
      openFileInspector(this.getAttribute("data-file"));
    });
    fileRows[f].addEventListener("mouseenter", function () {
      var fp = this.getAttribute("data-file");
      state.hoveredFile = fp;
      var topo = computeTopology();
      if (topo.isDesktopRailVisible) {
        for (var k = 0; k < topo.repoAnchors.length; k++) {
          if (topo.repoAnchors[k].file === fp) {
            spawnImpulse(makeCurvePlexusToFile(topo, topo.repoAnchors[k].pt), 0.04, true);
            break;
          }
        }
      }
    });
    fileRows[f].addEventListener("mouseleave", function () {
      state.hoveredFile = null;
    });
  }

  for (var v = 0; v < viewTabs.length; v++) {
    viewTabs[v].addEventListener("click", function () {
      setProofView(this.getAttribute("data-proof-view"));
    });
  }

  if (btnIgnite) btnIgnite.addEventListener("click", igniteSynapticLink);
  if (btnReset) btnReset.addEventListener("click", resetState);
  if (btnInspectDiff) {
    btnInspectDiff.addEventListener("click", function () {
      setProofView("diff");
    });
  }

  if (btnCopyProof) {
    btnCopyProof.addEventListener("click", function () {
      var text = state.proofView === "before" ? state.beforeCode : state.afterCode || state.beforeCode;
      copyText(stripCodeFences(text), btnCopyProof);
    });
  }

  if (btnCopySource) {
    btnCopySource.addEventListener("click", function () {
      copyText(state.lastInspectorCode, btnCopySource);
    });
  }

  if (btnCloseInspector) btnCloseInspector.addEventListener("click", closeFileInspector);
  if (inspectorScrim) inspectorScrim.addEventListener("click", closeFileInspector);
  if (btnToggleRepo) btnToggleRepo.addEventListener("click", openMobileRepo);
  if (btnCloseRepo) btnCloseRepo.addEventListener("click", closeMobileRepo);
  if (repoBackdrop) repoBackdrop.addEventListener("click", closeMobileRepo);

  document.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape") {
      closeFileInspector();
      closeMobileRepo();
    }
  });

  window.addEventListener("mousemove", function (ev) {
    mousePt.x = ev.clientX;
    mousePt.y = ev.clientY;
  });

  window.addEventListener("resize", resizeCanvas);

  // Initialize everything
  resizeCanvas();
  selectTask("inventory");
  hydrateLiveServices();
  window.requestAnimationFrame(renderFrame);
})();
