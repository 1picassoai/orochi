/* OROCHI Studio — Zero-Dependency Cross-Platform Application Logic
 * Editorial Obsidian UI + Air-Gapped Telemetry & 6-Connector Dual-Brain Triage.
 */
(function () {
  'use strict';

  const STORAGE_KEY = 'orochi_studio_state_v1';

  const MODEL_PRESETS = [
    {
      tier: '8 GB Consumer GPUs',
      hw: 'RTX 3070 / 4060 / RX 7600 · Pure Vulkan 1.2',
      rows: [
        {
          name: 'Muse-Glimmer-1.5 30B Dense',
          sub: '4-bit S4 · 7.4 GiB active VRAM',
          speed: '27–29 tok/s',
          ctx: '32K ctx · 156/164 HE',
          cmd: 'orochi run ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --port 8080'
        },
        {
          name: 'Qwen3-8B / DeepSeek-R1-8B',
          sub: '4-bit S4 · 5.2 GiB active VRAM',
          speed: '68–84 tok/s',
          ctx: '128K ctx',
          cmd: 'orochi run ./Qwen3-8B-Q4_K.gguf --port 8080'
        }
      ]
    },
    {
      tier: '16 GB Consumer GPUs',
      hw: 'RTX 4080 / 5080 / RX 7800 XT · Pure Vulkan 1.2',
      rows: [
        {
          name: 'Qwen3.8-Flash-Next 180B MoE',
          sub: 'JIT 4-bit S4 · 14.53 GiB flat VRAM · Split S4 KV',
          speed: '30–34 tok/s (32K) · 19 tok/s (1M)',
          ctx: '1M ctx · 152/164 HE',
          cmd: 'orochi serve ./qwen38_flash_next --ctx 1048576 --kv-vault session.orokv --threads 16 --port 8080'
        },
        {
          name: 'Muse-Glimmer-1.5 30B Dense',
          sub: '4-bit S4 · 14.1 GiB active VRAM',
          speed: '60.9 tok/s',
          ctx: '128K ctx · 156/164 HE',
          cmd: 'orochi run ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --port 8080'
        }
      ]
    },
    {
      tier: 'Base 16 GB Apple Silicon',
      hw: 'M1 – M5 · Native Metal 4.0',
      rows: [
        {
          name: 'Muse-Glimmer-1.5 30B Dense',
          sub: 'Strict Q3+/Q4 · 11.17 GiB unified memory',
          speed: '22–32 tok/s (44–61 multi-turn)',
          ctx: '262K ctx · 156/164 HE',
          cmd: 'orochi serve ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --draft ./Muse-Glimmer-1.5-30B-assistant --hot 0 --warm 3 --cascade 100 --port 8085'
        }
      ]
    }
  ];

  const CONNECTORS_META = [
    { id: 'grafana', apiKey: 'grafana', name: 'Grafana', modalTitle: 'Grafana Stack', sub: 'Loki · Prometheus · Tempo' },
    { id: 'otlp', apiKey: 'otlp', name: 'OpenTelemetry', modalTitle: 'OpenTelemetry (OTLP)', sub: 'Logs · Traces · Metrics' },
    { id: 'prometheus', apiKey: 'prometheus', name: 'Prometheus', modalTitle: 'Prometheus / Alertmanager', sub: 'Metrics · Alertmanager' },
    { id: 'elasticsearch', apiKey: 'elasticsearch', name: 'Elasticsearch', modalTitle: 'Elasticsearch / OpenSearch', sub: 'OpenSearch · Log Indices' },
    { id: 'containers', apiKey: 'containers', name: 'Containers', modalTitle: 'Containers / Systemd', sub: 'Docker · K8s · journald' },
    { id: 'raw', apiKey: 'raw_logs', name: 'Log Files', modalTitle: 'Raw Logs & Massive Files', sub: 'Upload · Staged Server Logs' }
  ];

  /* ---------------- State ---------------- */
  const state = {
    view: 'chat',
    userChoseView: false,
    conversations: [],
    activeId: null,
    thinkOn: false,
    verifyOn: false,
    streaming: false,
    abortCtrl: null,
    status: {
      online: false,
      engine: '',
      telemetryEnabled: false,
      dualBrain: false,
      leftModel: '',
      rightModel: '',
      leftVramGib: 0,
      rightVramGib: 0,
      model: 'OROCHI Local',
      version: '0.3.7',
      backend: 'Vulkan 1.2',
      gpu: '',
      vramGib: 0,
      totalVramGib: 0,
      kvCacheGib: 0,
      maxCtx: 1048576,
      cachedTokens: 0,
      vaultSavedTokens: 0,
      s4Kv: true,
      kvMode: 's4_kv',
      activeExperts: 0,
      hotExpertSlots: 0,
      cudaPct: 0,
      prefillB: 0,
      vaultPath: '',
      engram: false
    },
    apiModels: [],
    telemetry: {
      available: true,
      tab: 'triage',
      expTab: 'clusters',
      sevFilter: '',
      clusterQuery: '',
      summary: {
        sources: 0,
        total_lines: 0,
        total_errors: 0,
        total_warnings: 0,
        total_bytes: 0,
        clusters: 0,
        traces: 0,
        failing_traces: 0,
        metrics: 0,
        anomalous_metrics: 0,
        alerts: 0,
        firing_alerts: 0,
        mask_pii_enabled: true,
        corpus_sha256: '',
        services: [],
        connectors: null
      },
      sources: [],
      datasets: [],
      connectorLive: {
        grafana: { connected: false, count: 0 },
        otlp: { connected: false, count: 0 },
        prometheus: { connected: false, count: 0 },
        elasticsearch: { connected: false, count: 0 },
        containers: { connected: false, count: 0 },
        raw: { connected: false, count: 0 }
      },
      clusters: [],
      traces: [],
      selectedTraceId: '',
      selectedTraceDetail: null,
      metrics: [],
      alerts: [],
      detected: {
        clusters: [],
        traces: [],
        alerts: [],
        loaded: false
      },
      triage: {
        running: false,
        done: false,
        query: '',
        phase: '',
        activeHemisphere: '',
        leftReasoning: '',
        rightAnswer: '',
        leftTps: 0,
        rightTps: 0,
        evidenceSha: '',
        receiptSha: '',
        citationsTotal: 0,
        citationsVerified: 0,
        verifiedMap: {},
        wallMs: 0,
        error: ''
      },
      triagePollTimer: null,
      activeConnectorModal: null,
      evidenceRawText: ''
    }
  };

  /* ---------------- DOM References ---------------- */
  const $ = (id) => document.getElementById(id);
  const dom = {
    shell: $('app-shell'),
    backdrop: $('drawer-backdrop'),
    sidebarVersion: $('sidebar-version'),
    btnNewChat: $('btn-new-chat'),
    btnOpenDrawer: $('btn-open-drawer'),
    btnCloseDrawer: $('btn-close-drawer'),
    navItems: Array.from(document.querySelectorAll('.nav-item')),
    navVaultPct: $('nav-vault-pct'),
    navTelBadge: $('nav-tel-badge'),
    historyList: $('history-list'),
    liveDot: $('live-dot'),
    footerModelName: $('footer-model-name'),
    footerHwLine: $('footer-hw-line'),

    topbarTitle: $('topbar-title'),
    headerTelTabs: $('header-tel-tabs'),
    topbarCtxPill: $('topbar-ctx-pill'),
    topbarCtxText: $('topbar-ctx-text'),
    topbarChatActions: $('topbar-chat-actions'),
    topbarTelemetryActions: $('topbar-telemetry-actions'),
    btnQuickSave: $('btn-quick-save'),
    btnClearChat: $('btn-clear-chat'),

    btnOpenConnectors: $('btn-open-connectors'),
    sourcesPillDot: $('sources-pill-dot'),
    sourcesPillLabel: $('sources-pill-label'),
    btnCloseConnectors: $('btn-close-connectors'),
    telOverflowWrap: $('tel-overflow-wrap'),
    btnTelOverflow: $('btn-tel-overflow'),
    telOverflowMenu: $('tel-overflow-menu'),
    popoverCorpusSummary: $('popover-corpus-summary'),
    menuSwitchTriage: $('menu-switch-triage'),
    menuSwitchExplorer: $('menu-switch-explorer'),
    checkMenuTriage: $('check-menu-triage'),
    checkMenuExplorer: $('check-menu-explorer'),
    btnTelPii: $('btn-tel-pii'),
    telPiiSwitch: $('tel-pii-switch'),
    btnTelRefresh: $('btn-tel-refresh'),
    btnTelClear: $('btn-tel-clear'),

    viewTelemetry: $('view-telemetry'),
    viewChat: $('view-chat'),
    viewVault: $('view-vault'),
    viewModels: $('view-models'),
    viewEngine: $('view-engine'),

    /* Telemetry DOM */
    telInactiveBanner: $('tel-inactive-banner'),
    telBody: $('tel-body'),
    telRailBackdrop: $('tel-rail-backdrop'),
    telRailMetrics: $('tel-rail-metrics'),
    telConnectorsList: $('tel-connectors-list'),
    telSourcesCount: $('tel-sources-count'),
    telSourcesList: $('tel-sources-list'),
    telTabBtns: Array.from(document.querySelectorAll('[data-tel-tab]')),
    telPanelTriage: $('tel-panel-triage'),
    telPanelExplorer: $('tel-panel-explorer'),
    telTriageScroll: $('tel-triage-scroll'),
    telWelcomeSub: $('tel-welcome-sub'),
    telDetectedLabel: $('tel-detected-label'),
    telStarterGrid: $('tel-starter-grid'),
    btnBrowseExplorer: $('btn-browse-explorer'),
    browseExplorerText: $('browse-explorer-text'),
    telTriageEmpty: $('tel-triage-empty'),
    telTriageRun: $('tel-triage-run'),
    telRunQueryWrap: $('tel-run-query-wrap'),
    telRunQuery: $('tel-run-query'),
    telRunError: $('tel-run-error'),
    telReasoningDisclosure: $('tel-reasoning-disclosure'),
    telReasoningDot: $('tel-reasoning-dot'),
    telReasoningSummaryText: $('tel-reasoning-summary-text'),
    telReasoningSummaryMeta: $('tel-reasoning-summary-meta'),
    telReasoningStats: $('tel-reasoning-stats'),
    telLeftBody: $('tel-left-body'),
    telReceiptRow: $('tel-receipt-row'),
    telReceiptHash: $('tel-receipt-hash'),
    btnCopyReceipt: $('btn-copy-receipt'),
    telRightBody: $('tel-right-body'),
    telAnswerActions: $('tel-answer-actions'),
    btnCopyRca: $('btn-copy-rca'),
    btnTriageNew: $('btn-triage-new'),
    telAnswerWhisper: $('tel-answer-whisper'),
    telFollowups: $('tel-followups'),
    telFollowupsList: $('tel-followups-list'),
    telComposerInput: $('tel-composer-input'),
    btnTelSend: $('btn-tel-send'),

    /* Explorer DOM */
    telSubtabBtns: Array.from(document.querySelectorAll('[data-exp-tab]')),
    expCntClusters: $('exp-cnt-clusters'),
    expCntTraces: $('exp-cnt-traces'),
    expCntMetrics: $('exp-cnt-metrics'),
    expCntAlerts: $('exp-cnt-alerts'),
    telExpClusters: $('tel-exp-clusters'),
    telExpTraces: $('tel-exp-traces'),
    telExpMetrics: $('tel-exp-metrics'),
    telExpAlerts: $('tel-exp-alerts'),
    telSevFilters: $('tel-sev-filters'),
    telClusterSearch: $('tel-cluster-search'),
    telClustersList: $('tel-clusters-list'),
    telTracesList: $('tel-traces-list'),
    telTraceWaterfall: $('tel-trace-waterfall'),
    telMetricsTbody: $('tel-metrics-tbody'),
    telAlertsList: $('tel-alerts-list'),

    /* Drawers */
    connectorBackdrop: $('connector-backdrop'),
    connectorModal: $('connector-modal'),
    connectorModalKicker: $('connector-modal-kicker'),
    connectorModalTitle: $('connector-modal-title'),
    connectorModalBody: $('connector-modal-body'),
    btnCloseConnectorModal: $('btn-close-connector-modal'),

    evidenceBackdrop: $('evidence-backdrop'),
    evidenceDrawer: $('evidence-drawer'),
    evidenceDrawerKicker: $('evidence-drawer-kicker'),
    evidenceDrawerTitle: $('evidence-drawer-title'),
    evidenceDrawerBody: $('evidence-drawer-body'),
    btnCopyEvidence: $('btn-copy-evidence'),
    btnCloseEvidence: $('btn-close-evidence'),

    /* Chat / Vault / Models / Engine DOM */
    chatScroll: $('chat-scroll'),
    emptyState: $('empty-state'),
    emptySubtitle: $('empty-subtitle'),
    messageThread: $('message-thread'),
    composerInput: $('composer-input'),
    toggleThink: $('toggle-think'),
    toggleVerify: $('toggle-verify'),
    btnSend: $('btn-send'),

    vaultCachedNum: $('vault-cached-num'),
    vaultMaxNum: $('vault-max-num'),
    vaultPctLabel: $('vault-pct-label'),
    vaultMeterTrack: $('vault-meter-track'),
    vaultMeterFill: $('vault-meter-fill'),
    vaultSavedMarker: $('vault-saved-marker'),
    vaultKvFormat: $('vault-kv-format'),
    vaultKvGib: $('vault-kv-gib'),
    vaultSavedTok: $('vault-saved-tok'),
    vaultPathInput: $('vault-path-input'),
    btnVaultSave: $('btn-vault-save'),
    btnVaultLoad: $('btn-vault-load'),
    btnVaultReset: $('btn-vault-reset'),
    vaultReceipt: $('vault-receipt'),
    vaultReceiptDot: $('vault-receipt-dot'),
    vaultReceiptText: $('vault-receipt-text'),
    vaultSpecQuant: $('vault-spec-quant'),

    modelsLiveDot: $('models-live-dot'),
    modelsActiveName: $('models-active-name'),
    modelsActiveSub: $('models-active-sub'),
    modelsDiscoveredWrap: $('models-discovered-wrap'),
    modelsDiscoveredList: $('models-discovered-list'),
    modelsTierList: $('models-tier-list'),

    engModel: $('eng-model'),
    engVersion: $('eng-version'),
    engBackend: $('eng-backend'),
    engCuda: $('eng-cuda'),
    engVram: $('eng-vram'),
    engKv: $('eng-kv'),
    engCtx: $('eng-ctx'),
    engPrefill: $('eng-prefill'),
    engExperts: $('eng-experts'),
    engBaseUrl: $('eng-base-url'),
    btnCopyBaseUrl: $('btn-copy-baseurl'),
    integrationSnippets: $('integration-snippets'),

    toast: $('toast')
  };

  /* ---------------- Utilities ---------------- */
  let toastTimer = null;
  function showToast(msg, ms) {
    dom.toast.textContent = msg;
    dom.toast.hidden = false;
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { dom.toast.hidden = true; }, ms || 2400);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function formatInt(n) {
    return Number(n || 0).toLocaleString('en-US');
  }

  function formatCompactNum(n) {
    const v = Number(n || 0);
    if (v >= 1000000) return (v / 1000000).toFixed(1) + 'M';
    if (v >= 1000) return (v / 1000).toFixed(1) + 'K';
    return String(v);
  }

  function formatCompactCtx(n, trimWholeM) {
    const v = Number(n || 0);
    if (v >= 1000000) {
      const m = v / 1048576;
      if (trimWholeM && Math.abs(m - Math.round(m)) < 0.05) return Math.round(m) + 'M';
      return m.toFixed(1) + 'M';
    }
    if (v >= 1000) return (v / 1000).toFixed(v >= 100000 ? 0 : 1) + 'K';
    return String(v);
  }

  function formatBytes(bytes) {
    const b = Number(bytes || 0);
    if (b >= 1073741824) return (b / 1073741824).toFixed(2) + ' GiB';
    if (b >= 1048576) return (b / 1048576).toFixed(1) + ' MB';
    if (b >= 1024) return (b / 1024).toFixed(1) + ' KB';
    return b + ' B';
  }

  function formatMs(ms) {
    const v = Number(ms || 0);
    if (v >= 1000) return (v / 1000).toFixed(1) + 's';
    if (v >= 100) return v.toFixed(0) + ' ms';
    return v.toFixed(1) + ' ms';
  }

  function shortHash(h) {
    const s = String(h || '');
    if (s.length <= 16) return s || '—';
    return s.slice(0, 8) + '…' + s.slice(-6);
  }

  function shortModelName(full) {
    if (!full) return 'OROCHI Local';
    const cleaned = String(full).replace(/\s*\(Raw BF16\)/i, '').replace(/\s*Raw BF16/i, '').trim();
    const ds = cleaned.match(/^(DeepSeek-R\d)/i);
    if (ds) return ds[1];
    const qc = cleaned.match(/^(Qwen[\d.]+-Coder)/i);
    if (qc) return qc[1];
    const m = cleaned.match(/^(Qwen[\d.]+).*?(\d+B)/i);
    if (m) return m[1] + '-' + m[2];
    const m2 = cleaned.match(/^([A-Za-z0-9._-]+(?:\s+[A-Za-z0-9._-]+)?)/);
    return (m2 ? m2[1] : cleaned).slice(0, 24);
  }

  async function copyToClipboard(text, btn, doneLabel) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const ta = document.createElement('textarea');
        ta.value = text;
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        document.execCommand('copy');
        document.body.removeChild(ta);
      }
      if (btn) {
        const span = btn.querySelector('span');
        const target = span || btn;
        const prev = target.textContent;
        if (!btn.dataset.keepInner) target.textContent = doneLabel || 'Copied';
        btn.classList.add('is-done');
        setTimeout(() => {
          if (!btn.dataset.keepInner) target.textContent = prev;
          btn.classList.remove('is-done');
        }, 1400);
      }
      showToast(doneLabel || 'Copied to clipboard');
    } catch (_) {
      showToast('Copy failed');
    }
  }

  function downloadCodeFile(filename, content) {
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  /* ---------------- Local Persistence ---------------- */
  function loadPersisted() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed.conversations)) {
        state.conversations = parsed.conversations.filter((c) => c && c.id && Array.isArray(c.messages));
      }
      if (parsed.activeId && state.conversations.some((c) => c.id === parsed.activeId)) {
        state.activeId = parsed.activeId;
      }
      state.thinkOn = Boolean(parsed.thinkOn);
      state.verifyOn = Boolean(parsed.verifyOn);
    } catch (_) { /* ignore */ }
  }

  function savePersisted() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify({
        conversations: state.conversations.slice(0, 40),
        activeId: state.activeId,
        thinkOn: state.thinkOn,
        verifyOn: state.verifyOn
      }));
    } catch (_) { /* ignore */ }
  }

  function createConversation() {
    const conv = {
      id: 'c_' + Date.now().toString(36) + '_' + Math.random().toString(36).slice(2, 6),
      title: 'New chat',
      createdAt: Date.now(),
      messages: []
    };
    state.conversations.unshift(conv);
    state.activeId = conv.id;
    savePersisted();
    return conv;
  }

  function getActiveConversation() {
    let conv = state.conversations.find((c) => c.id === state.activeId);
    if (!conv) {
      conv = state.conversations[0] || createConversation();
      state.activeId = conv.id;
    }
    return conv;
  }

  /* ---------------- Syntax Highlighter (Generic, Zero Whitelists) ---------------- */
  const KW_SET = new Set([
    'async', 'await', 'auto', 'break', 'case', 'catch', 'class', 'const', 'constexpr',
    'continue', 'crate', 'def', 'default', 'defer', 'do', 'dyn', 'elif', 'else', 'enum',
    'export', 'extern', 'false', 'finally', 'fn', 'for', 'from', 'func', 'function',
    'go', 'goto', 'if', 'impl', 'import', 'in', 'inline', 'interface', 'let', 'loop',
    'match', 'mod', 'move', 'mut', 'namespace', 'new', 'nil', 'noexcept', 'none',
    'nullptr', 'override', 'package', 'private', 'protected', 'pub', 'public', 'raise',
    'ref', 'return', 'self', 'Self', 'static', 'struct', 'super', 'switch', 'template',
    'this', 'throw', 'trait', 'true', 'try', 'type', 'typedef', 'typename', 'union',
    'unsafe', 'use', 'using', 'val', 'var', 'virtual', 'void', 'volatile', 'where',
    'while', 'with', 'yield', 'and', 'or', 'not', 'as', 'is', 'select', 'join', 'lock'
  ]);

  const TYPE_RE = /^(?:[A-Z][A-Za-z0-9_]*|[ui](?:8|16|32|64|128|size)|f(?:16|32|64)|bool|char|str|int|float|double|long|short|size_t|uint(?:8|16|32|64)_t|int(?:8|16|32|64)_t|vec[234]|mat[234]|uvec[234])$/;

  function highlightCode(src) {
    const out = [];
    let i = 0;
    const n = src.length;
    while (i < n) {
      const ch = src[i];
      const next = src[i + 1];

      if (ch === '/' && next === '/') {
        const end = src.indexOf('\n', i);
        const slice = end === -1 ? src.slice(i) : src.slice(i, end);
        out.push('<span class="tok-cm">' + escapeHtml(slice) + '</span>');
        i += slice.length;
        continue;
      }
      if (ch === '#') {
        const end = src.indexOf('\n', i);
        const slice = end === -1 ? src.slice(i) : src.slice(i, end);
        const cls = /^#\s*(?:include|define|pragma|ifdef|ifndef|endif|if|else|version|extension)\b/.test(slice) ? 'tok-pp' : 'tok-cm';
        out.push('<span class="' + cls + '">' + escapeHtml(slice) + '</span>');
        i += slice.length;
        continue;
      }
      if (ch === '/' && next === '*') {
        const end = src.indexOf('*/', i + 2);
        const slice = end === -1 ? src.slice(i) : src.slice(i, end + 2);
        out.push('<span class="tok-cm">' + escapeHtml(slice) + '</span>');
        i += slice.length;
        continue;
      }
      if (ch === '"' || ch === "'" || ch === '`') {
        const quote = ch;
        let j = i + 1;
        while (j < n) {
          if (src[j] === '\\') { j += 2; continue; }
          if (src[j] === quote) { j += 1; break; }
          if (src[j] === '\n' && quote !== '`') break;
          j += 1;
        }
        out.push('<span class="tok-str">' + escapeHtml(src.slice(i, j)) + '</span>');
        i = j;
        continue;
      }
      if (/[0-9]/.test(ch) && (i === 0 || !/[A-Za-z0-9_]/.test(src[i - 1]))) {
        let j = i + 1;
        while (j < n && /[0-9a-fA-FxXbBoO._eE+-]/.test(src[j])) {
          if ((src[j] === '+' || src[j] === '-') && !/[eE]/.test(src[j - 1])) break;
          j += 1;
        }
        out.push('<span class="tok-num">' + escapeHtml(src.slice(i, j)) + '</span>');
        i = j;
        continue;
      }
      if (/[A-Za-z_]/.test(ch)) {
        let j = i + 1;
        while (j < n && /[A-Za-z0-9_]/.test(src[j])) j += 1;
        const word = src.slice(i, j);
        const after = src[j];
        if (KW_SET.has(word)) {
          out.push('<span class="tok-kw">' + escapeHtml(word) + '</span>');
        } else if (TYPE_RE.test(word)) {
          out.push('<span class="tok-ty">' + escapeHtml(word) + '</span>');
        } else if (after === '(' || after === '!') {
          out.push('<span class="tok-fn">' + escapeHtml(word) + '</span>');
        } else {
          out.push(escapeHtml(word));
        }
        i = j;
        continue;
      }
      out.push(escapeHtml(ch));
      i += 1;
    }
    return out.join('');
  }

  /* ---------------- Markdown + Delicate Inline Citation Renderer ---------------- */
  function parseCodeFenceMeta(infoStr, prevHeadingOrLine) {
    const raw = (infoStr || '').trim();
    let lang = '';
    let filename = '';

    const colonMatch = raw.match(/^([A-Za-z0-9_+#.-]+)[:\s]+([A-Za-z0-9_./-]+\.[A-Za-z0-9_+-]+)$/);
    if (colonMatch) {
      lang = colonMatch[1];
      filename = colonMatch[2].split('/').pop();
    } else if (/^[A-Za-z0-9_./-]+\.[A-Za-z0-9_+-]+$/.test(raw)) {
      filename = raw.split('/').pop();
      lang = filename.split('.').pop();
    } else {
      lang = raw.split(/\s+/)[0] || '';
    }

    if (!filename && prevHeadingOrLine) {
      const m = prevHeadingOrLine.match(/([A-Za-z0-9_-]+\.[A-Za-z0-9]{1,8})\b/);
      if (m) filename = m[1];
    }
    if (!filename) {
      const safeExt = (lang || 'txt').toLowerCase().replace(/[^a-z0-9]+/g, '') || 'txt';
      filename = 'snippet.' + safeExt;
    }
    return { lang: lang || 'text', filename };
  }

  function makeCitationLinkHtml(rawTag) {
    const traceMatch = rawTag.match(/^\[trace:([A-Za-z0-9_\s-]{4,64})\]$/i);
    if (traceMatch) {
      const tid = traceMatch[1].replace(/\s+/g, '');
      const label = tid.length > 10 ? tid.slice(0, 10) + '…' : tid;
      return '<button type="button" class="citation-link" data-cite-trace="' +
        escapeHtml(tid) + '" title="Inspect trace ' + escapeHtml(tid) + '">trace:' +
        escapeHtml(label) + '</button>';
    }
    const lineMatch = rawTag.match(/^\[([A-Za-z0-9_./-]+):(\d{1,9})\]$/);
    if (lineMatch) {
      const src = lineMatch[1];
      const line = lineMatch[2];
      return '<button type="button" class="citation-link" data-cite-source="' +
        escapeHtml(src) + '" data-cite-line="' + escapeHtml(line) + '" title="Inspect verbatim evidence ' +
        escapeHtml(src + ':' + line) + '">' + escapeHtml(src + ':' + line) + '</button>';
    }
    return escapeHtml(rawTag);
  }

  function renderInline(text, opts) {
    const enableCitations = Boolean(opts && opts.citations);
    const tokens = [];
    let s = String(text);

    if (enableCitations) {
      s = s.replace(/`(\[(?:trace:[A-Za-z0-9_\s-]{4,64}|(?!https?:)[A-Za-z0-9_./-]+:\d{1,9})\])`/g, (_, tag) => {
        const idx = tokens.length;
        tokens.push(makeCitationLinkHtml(tag));
        return '\u0000TOK' + idx + '\u0000';
      });
    }

    s = s.replace(/`([^`\n]+)`/g, (_, inner) => {
      const idx = tokens.length;
      tokens.push('<code>' + escapeHtml(inner) + '</code>');
      return '\u0000TOK' + idx + '\u0000';
    });

    if (enableCitations) {
      s = s.replace(/\[(trace:[A-Za-z0-9_\s-]{4,64}|(?!https?:)[A-Za-z0-9_./-]+:\d{1,9})\](?!\()/g, (full) => {
        const idx = tokens.length;
        tokens.push(makeCitationLinkHtml(full));
        return '\u0000TOK' + idx + '\u0000';
      });
    }

    s = escapeHtml(s);
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    s = s.replace(/\*\*\*([^*]+)\*\*\*/g, '<strong><em>$1</em></strong>');
    s = s.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/(^|[^\*])\*([^*\n]+)\*(?!\*)/g, '$1<em>$2</em>');
    s = s.replace(/~~([^~\n]+)~~/g, '<del>$1</del>');
    s = s.replace(/\u0000TOK(\d+)\u0000/g, (_, idx) => tokens[Number(idx)] || '');
    return s;
  }

  function renderMarkdown(md, opts) {
    const lines = String(md || '').replace(/\r\n/g, '\n').split('\n');
    const html = [];
    let i = 0;
    let lastNonEmptyLine = '';

    while (i < lines.length) {
      const line = lines[i];

      const fenceMatch = line.match(/^```(.*)$/);
      if (fenceMatch) {
        const meta = parseCodeFenceMeta(fenceMatch[1], lastNonEmptyLine);
        const codeLines = [];
        i += 1;
        while (i < lines.length && !/^```\s*$/.test(lines[i])) {
          codeLines.push(lines[i]);
          i += 1;
        }
        if (i < lines.length) i += 1;
        const rawCode = codeLines.join('\n');
        const highlighted = highlightCode(rawCode);
        const encodedCode = encodeURIComponent(rawCode);
        const encodedFile = encodeURIComponent(meta.filename);
        html.push(
          '<div class="code-block">' +
            '<div class="code-header">' +
              '<div class="code-lang-group">' +
                '<span class="code-lang">' + escapeHtml(meta.lang) + '</span>' +
                (meta.filename ? '<span class="code-filename">' + escapeHtml(meta.filename) + '</span>' : '') +
              '</div>' +
              '<div class="code-actions">' +
                '<button class="code-action-btn" type="button" data-code-copy="' + encodedCode + '">Copy</button>' +
                '<button class="code-action-btn" type="button" data-code-dl="' + encodedCode + '" data-code-file="' + encodedFile + '">Download</button>' +
              '</div>' +
            '</div>' +
            '<pre><code>' + highlighted + '</code></pre>' +
          '</div>'
        );
        lastNonEmptyLine = '';
        continue;
      }

      if (/^\s*$/.test(line)) { i += 1; continue; }

      if (/^\s*(?:---|\*\*\*|___)\s*$/.test(line)) {
        html.push('<hr>');
        i += 1;
        continue;
      }

      const hMatch = line.match(/^(#{1,4})\s+(.+)$/);
      if (hMatch) {
        const level = hMatch[1].length;
        html.push('<h' + level + '>' + renderInline(hMatch[2], opts) + '</h' + level + '>');
        lastNonEmptyLine = hMatch[2];
        i += 1;
        continue;
      }

      if (/^>\s?/.test(line)) {
        const qLines = [];
        while (i < lines.length && /^>\s?/.test(lines[i])) {
          qLines.push(lines[i].replace(/^>\s?/, ''));
          i += 1;
        }
        html.push('<blockquote><p>' + renderInline(qLines.join(' '), opts) + '</p></blockquote>');
        continue;
      }

      if (line.includes('|') && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
        const splitRow = (r) => r.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());
        const headers = splitRow(line);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].includes('|') && !/^\s*$/.test(lines[i])) {
          rows.push(splitRow(lines[i]));
          i += 1;
        }
        let tbl = '<div class="table-wrap"><table><thead><tr>';
        for (const h of headers) tbl += '<th>' + renderInline(h, opts) + '</th>';
        tbl += '</tr></thead><tbody>';
        for (const r of rows) {
          tbl += '<tr>';
          for (let c = 0; c < headers.length; c++) tbl += '<td>' + renderInline(r[c] || '', opts) + '</td>';
          tbl += '</tr>';
        }
        tbl += '</tbody></table></div>';
        html.push(tbl);
        continue;
      }

      if (/^\s*[-*+]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
          items.push('<li>' + renderInline(lines[i].replace(/^\s*[-*+]\s+/, ''), opts) + '</li>');
          i += 1;
        }
        html.push('<ul>' + items.join('') + '</ul>');
        continue;
      }

      if (/^\s*\d+\.\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          items.push('<li>' + renderInline(lines[i].replace(/^\s*\d+\.\s+/, ''), opts) + '</li>');
          i += 1;
        }
        html.push('<ol>' + items.join('') + '</ol>');
        continue;
      }

      const pLines = [];
      while (
        i < lines.length &&
        !/^\s*$/.test(lines[i]) &&
        !/^```/.test(lines[i]) &&
        !/^#{1,4}\s/.test(lines[i]) &&
        !/^>\s?/.test(lines[i]) &&
        !/^\s*[-*+]\s+/.test(lines[i]) &&
        !/^\s*\d+\.\s+/.test(lines[i]) &&
        !/^\s*(?:---|\*\*\*|___)\s*$/.test(lines[i])
      ) {
        pLines.push(lines[i]);
        lastNonEmptyLine = lines[i];
        i += 1;
      }
      if (pLines.length) {
        html.push('<p>' + renderInline(pLines.join('\n'), opts).replace(/\n/g, '<br>') + '</p>');
      }
    }

    return html.join('');
  }

  /* ---------------- Think Tag Stream Splitter ---------------- */
  function splitThinkFromContent(rawText, separateReasoning) {
    let reasoning = separateReasoning || '';
    let content = rawText || '';
    let thinkingOpen = false;

    const openIdx = content.indexOf('<think>');
    if (openIdx !== -1) {
      const closeIdx = content.indexOf('</think>', openIdx + 7);
      if (closeIdx !== -1) {
        const inside = content.slice(openIdx + 7, closeIdx).trim();
        if (inside) reasoning = reasoning ? (reasoning + '\n' + inside) : inside;
        content = (content.slice(0, openIdx) + content.slice(closeIdx + 8)).replace(/^\s+/, '');
      } else {
        const inside = content.slice(openIdx + 7);
        reasoning = reasoning ? (reasoning + '\n' + inside) : inside;
        content = content.slice(0, openIdx);
        thinkingOpen = true;
      }
    }
    return { reasoning: reasoning.trim(), content, thinkingOpen };
  }

  /* ---------------- Core Status Rendering ---------------- */
  function renderStatusUI() {
    const st = state.status;
    const shortName = shortModelName(st.model);

    dom.sidebarVersion.textContent = 'v' + (st.version || '0.3.7');
    dom.liveDot.classList.toggle('is-offline', !st.online);
    dom.modelsLiveDot.classList.toggle('is-offline', !st.online);

    if (st.dualBrain && st.online) {
      const leftShort = shortModelName(st.leftModel || 'DeepSeek-R1');
      const rightShort = shortModelName(st.rightModel || 'Qwen2.5-Coder');
      dom.footerModelName.textContent = `${leftShort} + ${rightShort}`;
      const vramTxt = st.totalVramGib > 0
        ? st.vramGib.toFixed(1) + ' / ' + st.totalVramGib.toFixed(1) + ' GB'
        : (st.vramGib > 0 ? st.vramGib.toFixed(1) + ' GB' : 'Local');
      dom.footerHwLine.textContent = `${vramTxt} · ${st.cudaPct}% CUDA`;
    } else {
      dom.footerModelName.textContent = st.online ? shortName : 'Engine offline';
      const vramPart = st.vramGib > 0
        ? (st.totalVramGib > 0 ? st.vramGib.toFixed(1) + ' / ' + st.totalVramGib.toFixed(1) + ' GiB' : st.vramGib.toFixed(1) + ' GiB')
        : 'Local';
      const ctxPart = formatCompactCtx(st.maxCtx, true) + ' ctx';
      dom.footerHwLine.textContent = st.online ? `${vramPart} · ${ctxPart}` : 'Waiting for engine';
    }

    // Single 48px Header
    if (state.view === 'telemetry') {
      dom.topbarTitle.textContent = state.telemetry.tab === 'explorer' && window.innerWidth < 900
        ? 'Explorer'
        : 'Telemetry';
    } else if (state.view === 'chat') {
      dom.topbarTitle.textContent = st.online ? shortName : 'Chat';
    } else if (state.view === 'vault') {
      dom.topbarTitle.textContent = '1M Vault';
    } else if (state.view === 'models') {
      dom.topbarTitle.textContent = 'Models';
    } else {
      dom.topbarTitle.textContent = 'Engine';
    }

    dom.headerTelTabs.hidden = state.view !== 'telemetry';
    dom.topbarChatActions.hidden = state.view !== 'chat';
    dom.topbarTelemetryActions.hidden = state.view !== 'telemetry';
    dom.topbarCtxPill.hidden = state.view === 'telemetry';

    const ctxUsedTxt = formatCompactCtx(st.cachedTokens);
    const ctxMaxTxt = formatCompactCtx(st.maxCtx);
    dom.topbarCtxText.textContent = `${ctxUsedTxt} / ${ctxMaxTxt}`;

    const pct = st.maxCtx > 0 ? Math.min(100, (st.cachedTokens / st.maxCtx) * 100) : 0;
    dom.navVaultPct.textContent = st.cachedTokens > 0 ? pct.toFixed(pct >= 10 ? 0 : 1) + '%' : '';

    // Chat Empty State
    const subParts = [st.model, st.backend];
    if (st.vramGib > 0) subParts.push(st.vramGib.toFixed(1) + ' GiB');
    dom.emptySubtitle.textContent = st.online
      ? subParts.join(' · ')
      : 'Waiting for local engine on ' + window.location.origin;

    // Vault View
    dom.vaultCachedNum.textContent = formatInt(st.cachedTokens);
    dom.vaultMaxNum.textContent = '/ ' + formatInt(st.maxCtx) + ' tokens';
    dom.vaultPctLabel.textContent = pct.toFixed(1) + '%';
    dom.vaultMeterTrack.setAttribute('aria-valuenow', pct.toFixed(1));
    dom.vaultMeterFill.style.width = Math.max(pct, st.cachedTokens > 0 ? 0.6 : 0) + '%';
    if (st.vaultSavedTokens > 0 && st.maxCtx > 0) {
      dom.vaultSavedMarker.style.left = Math.min(100, (st.vaultSavedTokens / st.maxCtx) * 100) + '%';
      dom.vaultSavedMarker.hidden = false;
    } else {
      dom.vaultSavedMarker.hidden = true;
    }

    const kvLabel = st.s4Kv || st.kvMode === 's4_kv' ? 'Split 4.5-bit S4 KV' : (st.kvMode || '4-bit KV Cache');
    dom.vaultKvFormat.textContent = kvLabel;
    dom.vaultSpecQuant.textContent = st.s4Kv ? 'Split 4.5-bit Group-64 S4 KV' : kvLabel;
    dom.vaultKvGib.textContent = st.kvCacheGib > 0 ? st.kvCacheGib.toFixed(2) + ' GiB' : 'Dynamic';
    dom.vaultSavedTok.textContent = formatInt(st.vaultSavedTokens) + ' tokens';

    if (st.vaultPath && !dom.vaultPathInput.dataset.userEdited) {
      dom.vaultPathInput.value = st.vaultPath;
    } else if (!dom.vaultPathInput.value) {
      dom.vaultPathInput.value = './session.orokv';
    }

    // Models View
    const vramPart = st.vramGib > 0
      ? (st.totalVramGib > 0 ? st.vramGib.toFixed(1) + ' / ' + st.totalVramGib.toFixed(1) + ' GiB' : st.vramGib.toFixed(1) + ' GiB')
      : 'Local';
    dom.modelsActiveName.textContent = st.online ? st.model : 'No engine connected';
    dom.modelsActiveSub.textContent = st.online
      ? `${st.backend} · ${vramPart} · ${formatInt(st.maxCtx)} max ctx`
      : 'Launch OROCHI locally to manage active weights';
    if (state.apiModels.length > 0) {
      dom.modelsDiscoveredWrap.hidden = false;
      dom.modelsDiscoveredList.textContent = state.apiModels.join(', ');
    } else {
      dom.modelsDiscoveredWrap.hidden = true;
    }

    // Engine View
    dom.engModel.textContent = st.model || '—';
    dom.engVersion.textContent = 'v' + (st.version || '0.3.7');
    dom.engBackend.textContent = st.gpu ? `${st.backend} (${st.gpu})` : st.backend;
    dom.engCuda.textContent = `${st.cudaPct}% CUDA`;
    dom.engVram.textContent = st.vramGib > 0
      ? (st.totalVramGib > 0 ? `${st.vramGib.toFixed(2)} / ${st.totalVramGib.toFixed(2)} GiB` : `${st.vramGib.toFixed(2)} GiB`)
      : '—';
    dom.engKv.textContent = st.kvCacheGib > 0 ? `${kvLabel} · ${st.kvCacheGib.toFixed(2)} GiB` : kvLabel;
    dom.engCtx.textContent = formatInt(st.maxCtx) + ' tokens';
    dom.engPrefill.textContent = st.prefillB > 0 ? `B = ${st.prefillB}` : 'Auto';
    dom.engExperts.textContent = st.hotExpertSlots > 0
      ? `${st.hotExpertSlots} hot slots` + (st.activeExperts > 0 ? ` · ${st.activeExperts} active/tok` : '')
      : (st.activeExperts > 0 ? `${st.activeExperts} active/tok` : 'Dense');

    const baseOrigin = window.location.origin;
    dom.engBaseUrl.textContent = baseOrigin + '/v1';
    renderIntegrationSnippets(baseOrigin, st.model || 'orochi-local');
  }

  function renderModelsPresets() {
    dom.modelsTierList.innerHTML = MODEL_PRESETS.map((tier) => {
      const rowsHtml = tier.rows.map((r) => (
        '<tr>' +
          '<td><span class="model-cell-name">' + escapeHtml(r.name) + '</span><span class="model-cell-sub">' + escapeHtml(r.sub) + '</span></td>' +
          '<td class="model-cell-speed">' + escapeHtml(r.speed) + '</td>' +
          '<td class="model-cell-mono">' + escapeHtml(r.ctx) + '</td>' +
          '<td><button class="inline-ghost-btn" type="button" data-copy-text="' + encodeURIComponent(r.cmd) + '">Copy</button></td>' +
        '</tr>'
      )).join('');

      return (
        '<div class="tier-block">' +
          '<div class="tier-head">' +
            '<span class="tier-title">' + escapeHtml(tier.tier) + '</span>' +
            '<span class="tier-hw">' + escapeHtml(tier.hw) + '</span>' +
          '</div>' +
          '<div class="exp-table-wrap">' +
            '<table class="clean-table">' +
              '<thead><tr><th>Model</th><th>Speed</th><th>Context</th><th></th></tr></thead>' +
              '<tbody>' + rowsHtml + '</tbody>' +
            '</table>' +
          '</div>' +
        '</div>'
      );
    }).join('');
  }

  function renderIntegrationSnippets(origin, modelId) {
    const snippets = [
      {
        title: 'Claude Code',
        sub: 'Anthropic /v1/messages',
        code:
          `export ANTHROPIC_BASE_URL="${origin}"\n` +
          `export ANTHROPIC_API_KEY="orochi-local"\n` +
          `claude --model "${modelId}"`
      },
      {
        title: 'OpenCode',
        sub: 'OpenAI /v1',
        code:
          `export OPENAI_API_BASE="${origin}/v1"\n` +
          `export OPENAI_API_KEY="orochi-local"\n` +
          `opencode --model "${modelId}"`
      },
      {
        title: 'Cursor',
        sub: 'OpenAI Override',
        code:
          `Override OpenAI Base URL : ${origin}/v1\n` +
          `OpenAI API Key           : orochi-local\n` +
          `Custom Model Name        : ${modelId}`
      },
      {
        title: 'curl',
        sub: 'Streaming SSE',
        code:
          `curl -N ${origin}/v1/chat/completions \\\n` +
          `  -H "Content-Type: application/json" \\\n` +
          `  -d '{"model":"${modelId}","stream":true,"temperature":0.2,"messages":[{"role":"user","content":"Hello"}]}'`
      }
    ];

    dom.integrationSnippets.innerHTML = snippets.map((s) => (
      '<div class="snippet-card">' +
        '<div class="snippet-head">' +
          '<div><span class="snippet-title">' + escapeHtml(s.title) + '</span><span class="snippet-sub">' + escapeHtml(s.sub) + '</span></div>' +
          '<button class="inline-ghost-btn" type="button" data-copy-text="' + encodeURIComponent(s.code) + '">Copy</button>' +
        '</div>' +
        '<pre class="snippet-pre">' + escapeHtml(s.code) + '</pre>' +
      '</div>'
    )).join('');
  }

  function renderHistory() {
    const items = state.conversations.filter((c) => c.messages.length > 0);
    if (!items.length) {
      dom.historyList.innerHTML = '<div class="history-empty">No recent chats</div>';
      return;
    }
    dom.historyList.innerHTML = items.map((c) => {
      const active = c.id === state.activeId ? ' is-active' : '';
      return (
        '<div class="history-item' + active + '" role="listitem" data-conv-id="' + escapeHtml(c.id) + '">' +
          '<span class="history-title">' + escapeHtml(c.title || 'New chat') + '</span>' +
          '<button class="history-del" type="button" data-del-conv="' + escapeHtml(c.id) + '" aria-label="Delete chat">' +
            '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M18 6 6 18"/><path d="m6 6 12 12"/></svg>' +
          '</button>' +
        '</div>'
      );
    }).join('');
  }

  /* ---------------- Chat Thread Rendering ---------------- */
  function buildAssistantDom(msg, isLive) {
    const row = document.createElement('div');
    row.className = 'msg-row is-assistant';
    row.dataset.msgId = msg.id;
    updateAssistantRow(row, msg, isLive);
    return row;
  }

  function updateAssistantRow(row, msg, isLive) {
    const split = splitThinkFromContent(msg.content || '', msg.reasoning || '');
    const parts = [];

    if (split.reasoning) {
      const openAttr = (isLive && split.thinkingOpen) || msg._thinkExpanded ? ' open' : '';
      const dotHtml = (isLive && split.thinkingOpen) ? '<span class="reasoning-dot" aria-hidden="true"></span>' : '';
      const label = (isLive && split.thinkingOpen) ? 'Reasoning…' : 'Thought process';
      parts.push(
        '<details class="reasoning-disclosure"' + openAttr + '>' +
          '<summary class="reasoning-summary">' +
            dotHtml +
            '<span>' + label + '</span>' +
            '<svg class="reasoning-chevron" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"/></svg>' +
          '</summary>' +
          '<div class="reasoning-drawer"><div class="reasoning-prose">' + renderMarkdown(split.reasoning) + '</div></div>' +
        '</details>'
      );
    }

    const bodyHtml = renderMarkdown(split.content);
    const cursorHtml = isLive && !split.thinkingOpen ? '<span class="stream-cursor" aria-hidden="true"></span>' : '';
    parts.push('<div class="msg-prose">' + (bodyHtml || (isLive ? '' : '<p></p>')) + cursorHtml + '</div>');

    if (!isLive && (msg.stats || msg.error)) {
      const statBits = [];
      if (msg.stats) {
        if (msg.stats.tps > 0) statBits.push(msg.stats.tps.toFixed(1) + ' tok/s');
        if (msg.stats.tokens > 0) statBits.push(formatInt(msg.stats.tokens) + ' tok');
        if (msg.stats.verified) {
          statBits.push('<span class="meta-verified">' + (msg.stats.repaired ? 'Verified (repaired)' : 'Verified') + '</span>');
        }
      }
      if (msg.error) {
        statBits.push('<span class="meta-err">' + escapeHtml(msg.error) + '</span>');
      }
      parts.push(
        '<div class="msg-meta">' +
          '<button class="action-ghost-btn" type="button" data-copy-text="' + encodeURIComponent(split.content) + '">Copy</button>' +
          '<span class="msg-meta-stats">' + statBits.join(' &middot; ') + '</span>' +
        '</div>'
      );
    }

    row.innerHTML = parts.join('');
    const detailsEl = row.querySelector('details.reasoning-disclosure');
    if (detailsEl) {
      detailsEl.addEventListener('toggle', () => { msg._thinkExpanded = detailsEl.open; });
    }
  }

  function renderThread() {
    const conv = getActiveConversation();
    if (!conv.messages.length) {
      dom.emptyState.hidden = false;
      dom.messageThread.hidden = true;
      dom.messageThread.innerHTML = '';
      return;
    }

    dom.emptyState.hidden = true;
    dom.messageThread.hidden = false;
    dom.messageThread.innerHTML = '';

    for (const msg of conv.messages) {
      if (msg.role === 'user') {
        const row = document.createElement('div');
        row.className = 'msg-row is-user';
        row.innerHTML = '<div class="msg-user-bubble">' + escapeHtml(msg.content) + '</div>';
        dom.messageThread.appendChild(row);
      } else {
        dom.messageThread.appendChild(buildAssistantDom(msg, false));
      }
    }
    scrollToBottom(false);
  }

  function scrollToBottom(onlyIfNear) {
    const el = dom.chatScroll;
    if (onlyIfNear && (el.scrollHeight - el.scrollTop - el.clientHeight > 140)) return;
    el.scrollTop = el.scrollHeight;
  }

  function updateComposerState() {
    const hasText = dom.composerInput.value.trim().length > 0;
    dom.btnSend.classList.toggle('is-streaming', state.streaming);
    dom.btnSend.disabled = !state.streaming && !hasText;
    dom.btnSend.setAttribute('aria-label', state.streaming ? 'Stop generation' : 'Send message');
    dom.btnSend.querySelector('.icon-send').hidden = state.streaming;
    dom.btnSend.querySelector('.icon-stop').hidden = !state.streaming;

    dom.toggleThink.classList.toggle('is-on', state.thinkOn);
    dom.toggleThink.setAttribute('aria-pressed', String(state.thinkOn));
    dom.toggleVerify.classList.toggle('is-on', state.verifyOn);
    dom.toggleVerify.setAttribute('aria-pressed', String(state.verifyOn));
  }

  function autoResizeTextarea(ta) {
    ta.style.height = 'auto';
    ta.style.height = Math.min(160, Math.max(34, ta.scrollHeight)) + 'px';
  }

  function setView(viewName, isUserAction) {
    if (isUserAction) state.userChoseView = true;
    state.view = viewName;
    dom.navItems.forEach((b) => b.classList.toggle('is-active', b.dataset.view === viewName));
    dom.viewTelemetry.hidden = viewName !== 'telemetry';
    dom.viewChat.hidden = viewName !== 'chat';
    dom.viewVault.hidden = viewName !== 'vault';
    dom.viewModels.hidden = viewName !== 'models';
    dom.viewEngine.hidden = viewName !== 'engine';
    closeDrawer();
    closeOverflowMenu();
    closeConnectorsDrawer();
    renderStatusUI();
    if (viewName === 'telemetry') {
      refreshTelemetryAll();
    } else if (viewName === 'vault' || viewName === 'engine' || viewName === 'models') {
      pollStatus();
    }
  }

  function openDrawer() { dom.shell.classList.add('drawer-open'); }
  function closeDrawer() { dom.shell.classList.remove('drawer-open'); }

  function toggleSourcesPanel() {
    if (window.innerWidth < 1040) {
      dom.telBody.classList.toggle('connectors-open');
    } else {
      dom.telBody.classList.toggle('sources-collapsed');
    }
  }

  function closeConnectorsDrawer() {
    dom.telBody.classList.remove('connectors-open');
  }

  function toggleOverflowMenu() {
    const nextHidden = !dom.telOverflowMenu.hidden;
    dom.telOverflowMenu.hidden = nextHidden;
    dom.btnTelOverflow.setAttribute('aria-expanded', String(!nextHidden));
  }

  function closeOverflowMenu() {
    dom.telOverflowMenu.hidden = true;
    dom.btnTelOverflow.setAttribute('aria-expanded', 'false');
  }

  /* ============================================================================
   * Telemetry Sources, Live Auto-Detected Issues, Follow-Ups & Live Explorer
   * ============================================================================ */
  function cleanIssueSummary(rawTemplate, rawPreview) {
    let text = String(rawTemplate || '').trim();
    const preview = String(rawPreview || '').trim();

    // If the clustered template is mostly <*> placeholders, prefer the concrete preview
    const wildcardCount = (text.match(/<\*>/g) || []).length;
    if ((!text || wildcardCount >= 4) && preview) {
      text = preview;
    }

    // Strip trailing structured telemetry baggage after a pipe (trace_id=..., host=..., etc.)
    text = text.replace(/\s*\|\s*(?:trace_id|span_id|host|service|error\.type|messaging\.system|order\.id)=.*$/i, '');

    // Strip leading log filename + embedded timestamp (e.g. nova-api.log.2017-05-14_21:27:04)
    text = text.replace(/^[A-Za-z0-9_.-]+\.log(?:\.\d{4}-\d{2}-\d{2}[_T][\d:.-]+)?\s+/i, '');

    // Strip leading ISO / Apache / Syslog timestamps
    text = text.replace(/^\[(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+[^\]]+\]\s*/i, '');
    text = text.replace(/^\[?(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+(?:<\*>\s*)+/i, '');
    text = text.replace(/^\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\s*/, '');
    text = text.replace(/^(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(?:\d{1,2}|<\*>)\s+(?:\d{2}:\d{2}:\d{2}\s+)?(?:[A-Za-z0-9_.-]+\s+)?(?:<\*>\s+)?/, '');

    // Strip leading PID / wildcard / severity / logger path / bracketed tags ([error], [client ...], [req-...])
    for (let pass = 0; pass < 4; pass++) {
      const prev = text;
      text = text
        .replace(/^(?:<\*>|\d{2,7})\s+/, '')
        .replace(/^\[(?:error|warn|warning|fatal|crit|critical|info|notice|debug)\]\s*/i, '')
        .replace(/^\[client\s+[^\]]*\]?\s*/i, '')
        .replace(/^(?:FATAL|ERROR|WARN|WARNING|INFO|DEBUG|TRACE)\s+(?:[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)+\s+)?/i, '')
        .replace(/^\[req-[^\]]*\]\s*/i, '')
        .replace(/^(?:<\*>\s*)+(?:-\s*)+\]\s*/, '')
        .replace(/^[-–—:\]]+\s*/, '')
        .trim();
      if (text === prev) break;
    }

    // Humanize structured ERR_CODE + reason='...' patterns cleanly
    const errCodeMatch = text.match(/^(ERR_[A-Z0-9_]+)\b(.*)$/);
    if (errCodeMatch) {
      const rawCode = errCodeMatch[1];
      const rest = errCodeMatch[2] || '';
      const humanCode = rawCode
        .replace(/^ERR_/, '')
        .toLowerCase()
        .replace(/_/g, ' ')
        .replace(/\b(?:tls|sql|http|tcp|udp|dns|rpc|ssl|ocsp|jwt|oom|api|db|io)\b/g, (m) => m.toUpperCase());
      const niceCode = humanCode.charAt(0).toUpperCase() + humanCode.slice(1);
      const reasonMatch = rest.match(/reason=['"]([^'"]+)['"]/i);
      const hostMatch = rest.match(/host=([^\s,;]+)/i);
      if (reasonMatch) {
        const cleanReason = reasonMatch[1]
          .replace(/<\*>/g, '')
          .replace(/\s*;\s*/g, ' — ')
          .replace(/\s+/g, ' ')
          .trim();
        text = niceCode + ' — ' + cleanReason;
      } else if (hostMatch) {
        text = niceCode + ' on ' + hostMatch[1];
      } else {
        text = niceCode + (rest.trim() ? ' — ' + rest.trim() : '');
      }
    }

    // Simplify verbose .NET / Java exception namespaces
    text = text.replace(/^System\.([A-Z][A-Za-z0-9_]*(?:Exception|Error)):\s*/, '');
    text = text.replace(/^(?:[a-z_][a-z0-9_]*\.){2,}([A-Z][A-Za-z0-9_]*(?:Exception|Error)):\s*/, '$1: ');

    // Strip noisy placeholder KV pairs & stray wildcard tokens
    text = text
      .replace(/\b(?:waiters|wait_ms|elapsed_ms|order_id|trace_id|span_id|lag|req_id|request_id)=<\*>,?\s*/gi, '')
      .replace(/\b(?:top holder|holder)=/gi, 'held by ')
      .replace(/<\*>/g, '')
      .replace(/\(\s*[,;]*\s*\)/g, '')
      .replace(/,\s*\)/g, ')')
      .replace(/\(\s*,/g, '(')
      .replace(/\(([A-Za-z0-9_./:-]+=[A-Za-z0-9_./:-]+)\s+(?=[a-z])/g, '($1) ')
      .replace(/\s{2,}/g, ' ')
      .replace(/[\s,;:-]+$/, '')
      .trim();

    // Balance any trailing unmatched '(' left behind by template wildcard stripping
    const openP = (text.match(/\(/g) || []).length;
    const closeP = (text.match(/\)/g) || []).length;
    if (openP > closeP) {
      text = text.replace(/\(([^()]+)$/, '$1');
    }

    if (text.length > 118) {
      text = text.slice(0, 115).replace(/\s+\S*$/, '') + '…';
    }
    return text || 'Recurring service error detected in logs';
  }

  function buildDetectedIssuesData() {
    const det = state.telemetry.detected;
    const sum = state.telemetry.summary;

    const sevRank = (s) => {
      const u = String(s || '').toUpperCase();
      if (u === 'FATAL' || u === 'CRITICAL') return 3;
      if (u === 'ERROR') return 2;
      if (u === 'WARN' || u === 'WARNING') return 1;
      return 0;
    };

    // 1. Firing alerts
    const alertItems = [];
    for (const a of (det.alerts || [])) {
      const firing = String(a.status || '').toLowerCase() === 'firing';
      if (!firing) continue;
      const svc = a.service || a.alertname || 'alert';
      const summary = cleanIssueSummary(a.summary || a.description || a.alertname);
      alertItems.push({
        kind: 'alert',
        severity: 'ERROR',
        service: svc,
        summary,
        meta: 'Firing alert',
        prompt: `Investigate firing alert "${a.alertname || svc}" on ${svc}: ${summary}. Identify root cause with exact citations and remediation.`
      });
    }

    // 2. Group error/fatal clusters by service (keeping highest-severity representative)
    const rawClusters = (det.clusters || []).slice().sort((a, b) => {
      const dr = sevRank(b.severity) - sevRank(a.severity);
      if (dr !== 0) return dr;
      return Number(b.count || 0) - Number(a.count || 0);
    });

    const clusterBySvc = new Map();
    for (const cl of rawClusters) {
      const svc = String(cl.service || 'unknown').trim() || 'unknown';
      const preview = cl.sample_citations && cl.sample_citations[0] ? cl.sample_citations[0].preview : '';
      const summary = cleanIssueSummary(cl.template, preview);
      const sev = String(cl.severity || 'ERROR').toUpperCase();
      const cnt = Number(cl.count || 0);
      if (!clusterBySvc.has(svc)) {
        clusterBySvc.set(svc, {
          kind: 'cluster',
          severity: sev,
          rank: sevRank(sev),
          service: svc,
          summary,
          count: cnt,
          sampleCite: cl.sample_citations && cl.sample_citations[0] ? cl.sample_citations[0] : null,
          sampleTrace: cl.sample_trace_ids && cl.sample_trace_ids[0] ? cl.sample_trace_ids[0] : '',
          prompt: `Investigate the ${sev} issue in ${svc} (${summary}). Trace the root cause across logs and traces with exact citations and provide the fix.`
        });
      } else {
        const entry = clusterBySvc.get(svc);
        entry.count += cnt;
      }
    }

    const clusterItems = Array.from(clusterBySvc.values()).map((c) => {
      const unit = c.rank <= 1 ? (c.count === 1 ? 'warning' : 'warnings') : (c.count === 1 ? 'error' : 'errors');
      return Object.assign(c, {
        meta: formatCompactNum(c.count) + ' ' + unit
      });
    });

    // 3. Group failing traces by root_service + root_span
    const traceGroups = new Map();
    const rawTraces = (det.traces || []).filter((t) => t && (t.has_error || t.error_span_count > 0 || true));
    for (const tr of rawTraces) {
      const svc = String(tr.root_service || 'service').trim();
      const span = String(tr.root_span || 'request').trim();
      const key = svc + '||' + span;
      if (!traceGroups.has(key)) {
        traceGroups.set(key, {
          service: svc,
          span,
          traceId: tr.trace_id || '',
          maxDur: Number(tr.duration_ms || 0),
          errSpans: Number(tr.error_span_count || tr.span_count || 0),
          count: 1
        });
      } else {
        const g = traceGroups.get(key);
        g.count += 1;
        if (Number(tr.duration_ms || 0) > g.maxDur) {
          g.maxDur = Number(tr.duration_ms || 0);
          g.traceId = tr.trace_id || g.traceId;
        }
      }
    }

    const traceItems = Array.from(traceGroups.values()).map((g) => {
      const totalFailing = traceGroups.size === 1 && Number(sum.failing_traces || 0) > g.count
        ? Number(sum.failing_traces)
        : g.count;
      const traceLabel = formatCompactNum(totalFailing) + (totalFailing === 1 ? ' trace' : ' traces');
      const durPart = g.maxDur > 0 ? ' · ' + formatMs(g.maxDur) : '';
      const spanSuffix = g.errSpans > 1 ? ` failing across ${g.errSpans} spans` : ' failing';
      return {
        kind: 'trace',
        severity: 'ERROR',
        rank: 2,
        service: g.service,
        summary: `${g.span}${spanSuffix}`,
        meta: traceLabel + durPart,
        traceId: g.traceId,
        prompt: `Trace the root cause of failing ${g.service} requests (${g.span}, ${formatMs(g.maxDur)}, e.g. [trace:${g.traceId}]). Walk through the failing span chain with exact citations and provide the fix.`
      };
    });

    // Combine into max 4 crisp rows: firing alerts -> top FATAL cluster -> top failing trace -> remaining distinct error services
    const picked = [];
    const seenServices = new Set();
    const pushUnique = (item) => {
      if (picked.length >= 4 || !item) return false;
      const key = item.service.toLowerCase();
      if (seenServices.has(key)) return false;
      seenServices.add(key);
      picked.push(item);
      return true;
    };

    for (const a of alertItems) pushUnique(a);
    // Lead with any FATAL cluster first
    for (const c of clusterItems) {
      if (c.rank >= 3) pushUnique(c);
    }
    // Include top failing trace group if distinct service
    for (const t of traceItems) {
      pushUnique(t);
      if (picked.length >= 2) break;
    }
    // Fill remaining slots with distinct error cluster services
    for (const c of clusterItems) pushUnique(c);
    for (const t of traceItems) pushUnique(t);

    // If fewer than 4 distinct services exist, allow distinct error summaries from additional clusters
    if (picked.length < 4) {
      const seenSummaries = new Set(picked.map((p) => p.summary.toLowerCase()));
      for (const cl of rawClusters) {
        if (picked.length >= 4) break;
        const preview = cl.sample_citations && cl.sample_citations[0] ? cl.sample_citations[0].preview : '';
        const summary = cleanIssueSummary(cl.template, preview);
        if (seenSummaries.has(summary.toLowerCase())) continue;
        seenSummaries.add(summary.toLowerCase());
        const svc = String(cl.service || 'unknown').trim() || 'unknown';
        const sev = String(cl.severity || 'ERROR').toUpperCase();
        const cnt = Number(cl.count || 0);
        const unit = sevRank(sev) <= 1 ? (cnt === 1 ? 'warning' : 'warnings') : (cnt === 1 ? 'error' : 'errors');
        picked.push({
          kind: 'cluster',
          severity: sev,
          service: svc,
          summary,
          meta: formatCompactNum(cnt) + ' ' + unit,
          prompt: `Investigate the ${sev} issue in ${svc} (${summary}). Provide exact citations and remediation.`
        });
      }
    }

    // All distinct error services (for contextual 4th follow-up)
    const allErrorServices = [];
    const seenErrSvc = new Set();
    for (const item of [...alertItems, ...clusterItems, ...traceItems]) {
      const k = item.service.toLowerCase();
      if (!seenErrSvc.has(k)) {
        seenErrSvc.add(k);
        allErrorServices.push(item);
      }
    }

    return { items: picked.slice(0, 4), allErrorServices };
  }

  function renderDetectedIssues() {
    const sum = state.telemetry.summary;
    const det = state.telemetry.detected;
    const hasTelemetry = Number(sum.total_lines || 0) > 0 || Number(sum.traces || 0) > 0 || Number(sum.alerts || 0) > 0;

    if (!hasTelemetry) {
      dom.telDetectedLabel.hidden = true;
      dom.btnBrowseExplorer.hidden = true;
      dom.telStarterGrid.innerHTML =
        '<button class="welcome-prompt-row" type="button" data-open-sources="1">' +
          '<span>Connect Grafana, OTLP, or drop a log file</span>' +
          '<span class="prompt-arrow" aria-hidden="true">&rarr;</span>' +
        '</button>';
      return;
    }

    const { items } = buildDetectedIssuesData();

    if (items.length > 0) {
      dom.telDetectedLabel.textContent = 'Active issues in your logs';
      dom.telDetectedLabel.hidden = false;
      dom.telStarterGrid.innerHTML = items.map((it) => {
        const dotCls = (it.severity === 'WARN' || it.severity === 'WARNING') ? 'issue-dot is-warn' : 'issue-dot';
        return (
          '<button class="detected-issue-row" type="button" data-sre-prompt="' + encodeURIComponent(it.prompt) + '">' +
            '<div class="issue-row-head">' +
              '<span class="issue-row-left">' +
                '<span class="' + dotCls + '" aria-hidden="true"></span>' +
                '<span class="issue-service">' + escapeHtml(it.service) + '</span>' +
              '</span>' +
              '<span class="issue-row-right">' +
                '<span class="issue-meta">' + escapeHtml(it.meta) + '</span>' +
                '<span class="prompt-arrow" aria-hidden="true">&rarr;</span>' +
              '</span>' +
            '</div>' +
            '<div class="issue-summary">' + escapeHtml(it.summary) + '</div>' +
          '</button>'
        );
      }).join('');
    } else if (!det.loaded) {
      dom.telDetectedLabel.textContent = 'Active issues in your logs';
      dom.telDetectedLabel.hidden = false;
      dom.telStarterGrid.innerHTML = '<div class="tel-empty-inline">Scanning ingested logs for active issues…</div>';
    } else {
      dom.telDetectedLabel.textContent = 'Detected in your logs';
      dom.telDetectedLabel.hidden = false;
      const fallbackPrompt = 'Summarize the main activity, warnings, and any subtle anomalies in the ingested logs with exact citations.';
      dom.telStarterGrid.innerHTML =
        '<button class="detected-issue-row" type="button" data-sre-prompt="' + encodeURIComponent(fallbackPrompt) + '">' +
          '<div class="issue-row-head">' +
            '<span class="issue-row-left">' +
              '<span class="issue-dot is-live" aria-hidden="true"></span>' +
              '<span class="issue-service">No active errors detected</span>' +
            '</span>' +
            '<span class="issue-row-right">' +
              '<span class="issue-meta">' + formatCompactNum(sum.total_lines) + ' lines</span>' +
              '<span class="prompt-arrow" aria-hidden="true">&rarr;</span>' +
            '</span>' +
          '</div>' +
          '<div class="issue-summary">Summarize current log activity and surface any subtle anomalies</div>' +
        '</button>';
    }

    // Subtle 1-line Browse Explorer link
    const browseParts = [];
    const traceCount = Number(sum.failing_traces || sum.traces || 0);
    const clusterCount = Number(sum.clusters || 0);
    if (traceCount > 0) browseParts.push(`${formatInt(traceCount)} ${traceCount === 1 ? 'trace' : 'traces'}`);
    if (clusterCount > 0) browseParts.push(`${formatInt(clusterCount)} ${clusterCount === 1 ? 'cluster' : 'clusters'}`);
    if (browseParts.length) {
      dom.browseExplorerText.textContent = 'Browse all ' + browseParts.join(' & ');
      dom.btnBrowseExplorer.hidden = false;
    } else {
      dom.btnBrowseExplorer.hidden = true;
    }
  }

  async function refreshDetectedIssues() {
    if (!state.telemetry.available) return;
    const sum = state.telemetry.summary;
    const hasTelemetry = Number(sum.total_lines || 0) > 0 || Number(sum.traces || 0) > 0 || Number(sum.alerts || 0) > 0;
    if (!hasTelemetry) {
      state.telemetry.detected = { clusters: [], traces: [], alerts: [], loaded: true };
      renderDetectedIssues();
      renderTriageFollowups();
      return;
    }

    const safeJson = async (url) => {
      try {
        const r = await fetch(url, { cache: 'no-store' });
        if (!r.ok) return null;
        return await r.json();
      } catch (_) {
        return null;
      }
    };

    const [clRes, trRes, alRes] = await Promise.all([
      safeJson('/api/telemetry/clusters?limit=6&severity=ERROR'),
      safeJson('/api/telemetry/traces?limit=4&errors_only=1'),
      safeJson('/api/telemetry/alerts')
    ]);

    let clusters = clRes && Array.isArray(clRes.clusters) ? clRes.clusters : [];
    if (!clusters.length && Number(sum.clusters || 0) > 0) {
      const fallbackCl = await safeJson('/api/telemetry/clusters?limit=6');
      if (fallbackCl && Array.isArray(fallbackCl.clusters)) clusters = fallbackCl.clusters;
    }

    state.telemetry.detected = {
      clusters,
      traces: trRes && Array.isArray(trRes.traces) ? trRes.traces : [],
      alerts: alRes && Array.isArray(alRes.alerts) ? alRes.alerts : [],
      loaded: true
    };

    renderDetectedIssues();
    renderTriageFollowups();
  }

  function buildContextualFollowups() {
    const tr = state.telemetry.triage;
    const sum = state.telemetry.summary;
    const det = state.telemetry.detected;
    const qLower = String(tr.query || '').toLowerCase();
    const ansText = String(tr.rightAnswer || '') + '\n' + String(tr.leftReasoning || '');
    const ansLower = ansText.toLowerCase();
    const { allErrorServices } = buildDetectedIssuesData();

    // Helper: check if a service name is already discussed in text (exact or tokenized match)
    const serviceMentionedIn = (svc, haystack) => {
      const s = String(svc || '').toLowerCase();
      if (!s || !haystack) return false;
      if (haystack.includes(s)) return true;
      const compact = s.replace(/[^a-z0-9]+/g, '');
      const compactHay = haystack.replace(/[^a-z0-9]+/g, '');
      if (compact.length >= 6 && compactHay.includes(compact)) return true;
      const toks = s.split(/[^a-z0-9]+/).filter((t) => t.length >= 3 && !/^(?:log|svc|app|api|service|server|client|plugin)$/.test(t));
      if (toks.length >= 2) {
        const hits = toks.filter((t) => haystack.includes(t)).length;
        if (hits >= 2) return true;
      }
      return false;
    };

    // Identify the primary service discussed in the current answer/query
    const ansHead = ansLower.slice(0, 1200);
    let currentService = '';
    for (const item of allErrorServices) {
      if (serviceMentionedIn(item.service, qLower) || serviceMentionedIn(item.service, ansHead)) {
        currentService = item.service;
        break;
      }
    }
    const topicHint = currentService ? ` in ${currentService}` : '';

    // Check whether a specific trace was cited or failing traces exist
    const citedTraceMatch = ansText.match(/\[trace:([A-Za-z0-9_-]{6,64})\]/i);
    const topTrace = (det.traces && det.traces[0]) || null;
    const traceId = (citedTraceMatch && citedTraceMatch[1]) || (topTrace && topTrace.trace_id) || '';
    const hasTraces = Boolean(traceId || Number(sum.failing_traces || 0) > 0);

    const askedFix = /\b(code|config|patch|fix)\b/.test(qLower) && /\b(write|provide|exact|show)\b/.test(qLower);
    const askedTrace = /\b(walk through|step-by-step|span chain)\b/.test(qLower);
    const askedCiso = /\b(ciso|postmortem|5-bullet)\b/.test(qLower);

    const followups = [];

    // 1. Concrete code / config fix (or verification test if user already asked for fix)
    if (!askedFix) {
      followups.push({
        label: 'Write the exact code or config fix for this issue',
        prompt: `Write the exact production code or configuration fix for the root cause${topicHint} identified above. Include before/after changes and cite the exact failing log or trace lines.`
      });
    } else {
      followups.push({
        label: 'Write a regression test and safe rollback checklist',
        prompt: `Write a targeted regression test and safe rollback checklist for the fix${topicHint}, citing the failure conditions from the logs.`
      });
    }

    // 2. Failing trace walkthrough OR exact verbatim log lines
    if (hasTraces && !askedTrace) {
      const traceRef = traceId ? ` starting with [trace:${traceId}]` : '';
      followups.push({
        label: 'Walk through the full failing trace step-by-step',
        prompt: `Walk through the full failing distributed trace step-by-step${traceRef}, explaining latency, failing spans, and correlated log lines with exact citations.`
      });
    } else {
      followups.push({
        label: 'Show the exact verbatim log lines for this failure',
        prompt: `List the exact verbatim log lines and timestamps that prove the root cause${topicHint}, ordered chronologically with clickable [source:line] citations.`
      });
    }

    // 3. 5-bullet CISO postmortem with audit receipt
    if (!askedCiso) {
      followups.push({
        label: 'Summarize as a 5-bullet CISO postmortem with audit receipt',
        prompt: `Summarize this incident${topicHint} as a crisp 5-bullet CISO executive postmortem covering root cause, blast radius, containment, permanent fix, and citation-locked audit receipt.`
      });
    } else {
      followups.push({
        label: 'Draft Prometheus alerts to detect this failure early',
        prompt: `Draft concise Prometheus / Alertmanager rules to catch this failure mode${topicHint} before saturation, referencing the observed metrics and thresholds.`
      });
    }

    // 4. Next distinct error service in the live logs (if any)
    const nextSvc = allErrorServices.find((item) => {
      if (!item.service) return false;
      if (currentService && item.service.toLowerCase() === currentService.toLowerCase()) return false;
      return !serviceMentionedIn(item.service, qLower) && !serviceMentionedIn(item.service, ansHead);
    }) || allErrorServices.find((item) => {
      return item.service && (!currentService || item.service.toLowerCase() !== currentService.toLowerCase());
    });

    if (nextSvc) {
      followups.push({
        label: `Investigate ${nextSvc.service} errors next`,
        prompt: nextSvc.prompt
      });
    }

    return followups;
  }

  function renderTriageFollowups() {
    const tr = state.telemetry.triage;
    const show = Boolean(tr.rightAnswer && !tr.running);
    dom.telFollowups.hidden = !show;
    if (!show) {
      dom.telFollowupsList.innerHTML = '';
      return;
    }
    const items = buildContextualFollowups();
    dom.telFollowupsList.innerHTML = items.map((f) => (
      '<button class="followup-row" type="button" data-sre-prompt="' + encodeURIComponent(f.prompt) + '">' +
        '<span class="followup-text">' + escapeHtml(f.label) + '</span>' +
        '<span class="prompt-arrow" aria-hidden="true">&rarr;</span>' +
      '</button>'
    )).join('');
  }

  function inferConnectorStatsFromStore() {
    const tel = state.telemetry;
    const sum = tel.summary;
    const cl = tel.connectorLive;

    // Prefer authoritative backend connectors map when present
    if (sum.connectors && typeof sum.connectors === 'object') {
      for (const meta of CONNECTORS_META) {
        const remote = sum.connectors[meta.apiKey] || sum.connectors[meta.id];
        if (remote) {
          const count = Number(remote.lines || remote.traces || remote.metrics || remote.events || 0);
          cl[meta.id] = {
            connected: Boolean(remote.connected),
            count
          };
        }
      }
      return;
    }

    const counts = { grafana: 0, otlp: 0, prometheus: 0, elasticsearch: 0, containers: 0, raw: 0 };
    const seen = { grafana: false, otlp: false, prometheus: false, elasticsearch: false, containers: false, raw: false };

    for (const s of tel.sources) {
      const k = String(s.kind || '').toLowerCase();
      const l = String(s.label || '').toLowerCase();
      const n = Number(s.lines || 0);
      if (k.includes('loki') || k.includes('grafana') || k.includes('tempo') || l.includes('grafana') || l.includes('loki')) {
        counts.grafana += n; seen.grafana = true;
      } else if (k.includes('otlp') || k.includes('trace') || l.includes('otlp')) {
        counts.otlp += n; seen.otlp = true;
      } else if (k.includes('prom') || l.includes('prom')) {
        counts.prometheus += n; seen.prometheus = true;
      } else if (k.includes('elastic') || k.includes('opensearch') || l.includes('elastic')) {
        counts.elasticsearch += n; seen.elasticsearch = true;
      } else if (k.includes('docker') || k.includes('k8s') || k.includes('container') || k.includes('journald')) {
        counts.containers += n; seen.containers = true;
      } else {
        counts.raw += n; seen.raw = true;
      }
    }

    if (Number(sum.traces || 0) > 0) {
      seen.otlp = true;
      if (counts.otlp === 0) counts.otlp = Number(sum.traces);
    }
    if (Number(sum.alerts || 0) > 0) {
      seen.grafana = true;
      if (counts.grafana === 0) counts.grafana = Number(sum.alerts);
    }
    if (Number(sum.metrics || 0) > 0) {
      seen.prometheus = true;
      if (counts.prometheus === 0) counts.prometheus = Number(sum.metrics);
    }

    for (const id of Object.keys(counts)) {
      cl[id].connected = seen[id] || (cl[id].connected && sum.total_lines > 0);
      cl[id].count = counts[id];
    }
  }

  function renderTelemetryStripAndRail() {
    const tel = state.telemetry;
    const sum = tel.summary;

    dom.telInactiveBanner.hidden = tel.available;

    // 6 Connectors list (clean, borderless rows)
    inferConnectorStatsFromStore();
    let liveCount = 0;
    dom.telConnectorsList.innerHTML = CONNECTORS_META.map((c) => {
      const info = tel.connectorLive[c.id] || { connected: false, count: 0 };
      if (info.connected) liveCount += 1;
      const dotCls = info.connected ? 'conn-dot is-connected' : 'conn-dot';
      const rightCls = info.connected ? 'conn-right is-connected' : 'conn-right';
      const rightLabel = info.connected
        ? (info.count > 0 ? formatCompactNum(info.count) : 'Live')
        : 'Connect';
      return (
        '<button type="button" class="conn-row" data-conn-open="' + c.id + '">' +
          '<span class="conn-row-left">' +
            '<span class="' + dotCls + '" aria-hidden="true"></span>' +
            '<span class="conn-name">' + escapeHtml(c.name) + '</span>' +
          '</span>' +
          '<span class="' + rightCls + '">' + escapeHtml(rightLabel) + '</span>' +
        '</button>'
      );
    }).join('');

    // Single quiet header pill: Sources · N
    const sourceNum = Number(sum.sources || tel.sources.length || liveCount);
    dom.sourcesPillDot.classList.toggle('is-live', sourceNum > 0);
    dom.sourcesPillLabel.textContent = sourceNum > 0 ? `Sources · ${sourceNum}` : 'Sources';

    // Quiet corpus summary inside Sources sidebar, overflow popover, and welcome subtitle
    const summaryBits = [];
    if (sum.total_lines > 0) summaryBits.push(formatCompactNum(sum.total_lines) + ' lines');
    if (sum.clusters > 0) summaryBits.push(formatInt(sum.clusters) + ' clusters');
    if (sum.failing_traces > 0) summaryBits.push(formatInt(sum.failing_traces) + ' traces');
    if (sum.firing_alerts > 0) summaryBits.push(formatInt(sum.firing_alerts) + ' alerts');
    const summaryLine = summaryBits.length ? summaryBits.join(' · ') : 'No telemetry ingested yet';

    dom.telRailMetrics.textContent = summaryLine;
    dom.popoverCorpusSummary.textContent = summaryLine;
    dom.telWelcomeSub.textContent = summaryBits.length
      ? `${summaryLine} · Local air-gapped triage`
      : 'Connect a live telemetry source or upload logs to begin.';

    // Sidebar nav badge
    const badgeCount = Number(sum.firing_alerts || 0) + Number(sum.failing_traces || 0);
    dom.navTelBadge.textContent = badgeCount > 0 ? String(badgeCount) : (sum.total_lines > 0 ? formatCompactNum(sum.total_lines) : '');

    // PII switch inside overflow popover
    const piiOn = Boolean(sum.mask_pii_enabled !== undefined ? sum.mask_pii_enabled : sum.pii_mask_enabled);
    dom.btnTelPii.setAttribute('aria-checked', String(piiOn));
    dom.telPiiSwitch.classList.toggle('is-on', piiOn);

    // Explorer tab counts
    dom.expCntClusters.textContent = formatInt(sum.clusters || tel.clusters.length);
    dom.expCntTraces.textContent = formatInt(sum.failing_traces || tel.traces.length);
    dom.expCntMetrics.textContent = formatInt(sum.metrics || tel.metrics.length);
    dom.expCntAlerts.textContent = formatInt(sum.alerts || tel.alerts.length);

    // Indexed sources list
    dom.telSourcesCount.textContent = formatInt(tel.sources.length || sum.sources);
    if (!tel.sources.length) {
      dom.telSourcesList.innerHTML = '<div class="tel-sources-empty">No files or streams yet</div>';
    } else {
      dom.telSourcesList.innerHTML = tel.sources.map((s) => (
        '<div class="tel-source-item" title="' + escapeHtml((s.kind || '') + ' · ' + formatBytes(s.bytes)) + '">' +
          '<span class="tel-source-label">' + escapeHtml(s.label) + '</span>' +
          '<span class="tel-source-lines">' + formatCompactNum(s.lines) + '</span>' +
        '</div>'
      )).join('');
    }
  }

  function updateTriageComposerState() {
    const tr = state.telemetry.triage;
    const hasText = dom.telComposerInput.value.trim().length > 0;
    dom.btnTelSend.classList.toggle('is-streaming', tr.running);
    dom.btnTelSend.disabled = !tr.running && !hasText;
    dom.btnTelSend.setAttribute('aria-label', tr.running ? 'Stop triage' : 'Start triage');
    dom.btnTelSend.querySelector('.icon-send').hidden = tr.running;
    dom.btnTelSend.querySelector('.icon-stop').hidden = !tr.running;
  }

  function buildVerifiedCitationMap(vcRaw) {
    const map = {};
    if (!vcRaw) return map;
    if (Array.isArray(vcRaw)) {
      for (const item of vcRaw) {
        if (typeof item === 'string') map[item] = true;
        else if (item && item.raw_tag && item.verified !== false) map[item.raw_tag] = true;
      }
      return map;
    }
    if (typeof vcRaw === 'object') {
      if (Array.isArray(vcRaw.resolved_snippets)) {
        for (const item of vcRaw.resolved_snippets) {
          if (item && item.raw_tag && item.verified) map[item.raw_tag] = true;
        }
      }
      if (Array.isArray(vcRaw.verified)) {
        for (const tag of vcRaw.verified) map[tag] = true;
      }
      for (const k of Object.keys(vcRaw)) {
        if (k.startsWith('[') && vcRaw[k]) map[k] = true;
      }
    }
    return map;
  }

  function renderTriageView() {
    const tr = state.telemetry.triage;
    const sum = state.telemetry.summary;
    const hasRun = Boolean(tr.query || tr.running || tr.leftReasoning || tr.rightAnswer || tr.error);

    dom.telTriageEmpty.hidden = hasRun;
    dom.telTriageRun.hidden = !hasRun;
    updateTriageComposerState();

    if (!hasRun) return;

    // Show user's question pill only if we actually have a question string
    if (tr.query) {
      dom.telRunQueryWrap.hidden = false;
      dom.telRunQuery.textContent = tr.query;
    } else {
      dom.telRunQueryWrap.hidden = true;
    }

    if (tr.error) {
      dom.telRunError.hidden = false;
      dom.telRunError.textContent = tr.error;
    } else {
      dom.telRunError.hidden = true;
    }

    const leftShort = shortModelName(state.status.leftModel || 'DeepSeek-R1');
    const rightShort = shortModelName(state.status.rightModel || 'Qwen2.5-Coder');
    const linesStr = sum.total_lines > 0 ? formatCompactNum(sum.total_lines) + ' logs' : 'telemetry';
    const verified = Number(tr.citationsVerified || 0);
    const total = Number(tr.citationsTotal || 0);

    // Single-line Claude-style progressive disclosure
    dom.telReasoningDot.hidden = !tr.running;
    if (tr.running) {
      if (tr.phase === 'Indexing') {
        dom.telReasoningSummaryText.textContent = `Indexing ${linesStr}…`;
        dom.telReasoningSummaryMeta.textContent = '';
      } else if (tr.phase === 'LeftReasoning') {
        dom.telReasoningSummaryText.textContent = `${leftShort} reasoning across ${linesStr}…`;
        dom.telReasoningSummaryMeta.textContent = tr.leftTps > 0 ? `${tr.leftTps.toFixed(1)} tok/s` : '';
      } else if (tr.phase === 'Verifying') {
        dom.telReasoningSummaryText.textContent = 'Verifying citations…';
        dom.telReasoningSummaryMeta.textContent = '';
      } else {
        dom.telReasoningSummaryText.textContent = `${rightShort} writing fix…`;
        dom.telReasoningSummaryMeta.textContent = tr.rightTps > 0 ? `${tr.rightTps.toFixed(1)} tok/s` : '';
      }
    } else {
      const citePart = total > 0
        ? ` · ${verified}/${total} verified citations`
        : (tr.receiptSha || tr.evidenceSha ? ' · Verified' : '');
      dom.telReasoningSummaryText.textContent = `Reasoned with ${leftShort}${citePart}`;
      dom.telReasoningSummaryMeta.textContent = '';
    }

    // Indented disclosure contents (shown only when user clicks the 1 quiet line)
    const statParts = [];
    if (tr.leftTps > 0) statParts.push(`${leftShort} ${tr.leftTps.toFixed(1)} tok/s`);
    if (tr.rightTps > 0) statParts.push(`${rightShort} ${tr.rightTps.toFixed(1)} tok/s`);
    if (tr.wallMs > 0) statParts.push(formatMs(tr.wallMs));
    dom.telReasoningStats.textContent = statParts.join(' · ');
    dom.telReasoningStats.hidden = statParts.length === 0;

    if (tr.leftReasoning) {
      dom.telLeftBody.innerHTML = renderMarkdown(tr.leftReasoning, {
        citations: true,
        verifiedMap: tr.verifiedMap
      });
    } else {
      dom.telLeftBody.textContent = tr.running ? 'Collecting citation-anchored evidence…' : '';
    }

    const receipt = tr.receiptSha || tr.evidenceSha || '';
    if (receipt) {
      dom.telReceiptRow.hidden = false;
      dom.telReceiptHash.textContent = shortHash(receipt);
      dom.btnCopyReceipt.dataset.fullHash = receipt;
    } else {
      dom.telReceiptRow.hidden = true;
    }

    // Borderless Editorial Prose Answer
    if (tr.rightAnswer) {
      const rendered = renderMarkdown(tr.rightAnswer, {
        citations: true,
        verifiedMap: tr.verifiedMap
      });
      const caret = (tr.running && tr.phase === 'RightSynthesis') ? '<span class="stream-cursor" aria-hidden="true"></span>' : '';
      dom.telRightBody.innerHTML = rendered + caret;
    } else if (tr.running && tr.phase === 'RightSynthesis') {
      dom.telRightBody.innerHTML = '<span class="stream-cursor" aria-hidden="true"></span>';
    } else {
      dom.telRightBody.innerHTML = '';
    }

    // Quiet bottom-left actions (Claude-style)
    const showActions = Boolean(tr.rightAnswer && !tr.running);
    dom.telAnswerActions.hidden = !showActions;
    if (showActions) {
      const whisper = [];
      whisper.push(rightShort);
      if (tr.rightTps > 0) whisper.push(tr.rightTps.toFixed(1) + ' tok/s');
      dom.telAnswerWhisper.textContent = whisper.join(' · ');
    }
    renderTriageFollowups();
  }

  function applyTriageSnapshot(data) {
    if (!data) return;
    const tr = state.telemetry.triage;
    const wasRunning = tr.running;
    if (typeof data.running === 'boolean') tr.running = data.running;
    if (typeof data.done === 'boolean') tr.done = data.done;
    if (data.phase) tr.phase = String(data.phase);
    if (data.active_hemisphere !== undefined) tr.activeHemisphere = String(data.active_hemisphere || '');
    if (data.left_reasoning !== undefined) tr.leftReasoning = String(data.left_reasoning || '');
    if (data.right_answer !== undefined) tr.rightAnswer = String(data.right_answer || '');
    if (data.left_tps !== undefined) tr.leftTps = Number(data.left_tps || 0);
    if (data.right_tps !== undefined) tr.rightTps = Number(data.right_tps || 0);
    if (data.evidence_sha256) tr.evidenceSha = String(data.evidence_sha256);
    if (data.audit_receipt_sha256) tr.receiptSha = String(data.audit_receipt_sha256);
    if (data.citations_total !== undefined) tr.citationsTotal = Number(data.citations_total || 0);
    if (data.citations_verified !== undefined) tr.citationsVerified = Number(data.citations_verified || 0);
    if (data.verified_citations) tr.verifiedMap = buildVerifiedCitationMap(data.verified_citations);
    if (data.wall_ms !== undefined) tr.wallMs = Number(data.wall_ms || 0);
    if (data.error || data.error_message) tr.error = String(data.error || data.error_message);
    if (data.query && !tr.query) tr.query = String(data.query);

    if (tr.done || tr.phase === 'Complete' || tr.phase === 'Cancelled' || tr.phase === 'Error') {
      tr.running = false;
      stopTriagePolling();
      if (wasRunning && tr.rightAnswer) {
        dom.telReasoningDisclosure.open = false;
      }
    }
    renderTriageView();
  }

  function stopTriagePolling() {
    if (state.telemetry.triagePollTimer) {
      clearInterval(state.telemetry.triagePollTimer);
      state.telemetry.triagePollTimer = null;
    }
  }

  async function pollTriageOnce() {
    try {
      const r = await fetch('/api/telemetry/triage/poll', { cache: 'no-store' });
      if (!r.ok) return;
      const j = await r.json();
      applyTriageSnapshot(j);
    } catch (_) { /* transient hiccup */ }
  }

  function startTriagePolling() {
    stopTriagePolling();
    pollTriageOnce();
    state.telemetry.triagePollTimer = setInterval(pollTriageOnce, 250);
  }

  async function startTelemetryTriage(overrideQuery) {
    const tr = state.telemetry.triage;
    if (tr.running) {
      await stopTelemetryTriage();
      return;
    }
    const query = (overrideQuery !== undefined ? overrideQuery : dom.telComposerInput.value).trim();
    if (!query) return;

    setTelemetryTab('triage');
    dom.telComposerInput.value = '';
    autoResizeTextarea(dom.telComposerInput);

    tr.query = query;
    tr.running = true;
    tr.done = false;
    tr.phase = 'Indexing';
    tr.activeHemisphere = 'indexer';
    tr.leftReasoning = '';
    tr.rightAnswer = '';
    tr.leftTps = 0;
    tr.rightTps = 0;
    tr.evidenceSha = '';
    tr.receiptSha = '';
    tr.citationsTotal = 0;
    tr.citationsVerified = 0;
    tr.verifiedMap = {};
    tr.wallMs = 0;
    tr.error = '';
    dom.telReasoningDisclosure.open = false;
    dom.telTriageScroll.scrollTop = 0;
    renderTriageView();

    try {
      const r = await fetch('/api/telemetry/triage/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query,
          prompt: query,
          mask_pii: Boolean(state.telemetry.summary.mask_pii_enabled)
        })
      });
      const j = await r.json().catch(() => ({}));
      if (!r.ok || j.ok === false) {
        tr.running = false;
        tr.phase = 'Error';
        tr.error = j.error || ('Triage start failed (HTTP ' + r.status + ')');
        renderTriageView();
        return;
      }
      startTriagePolling();
    } catch (e) {
      tr.running = false;
      tr.phase = 'Error';
      tr.error = 'Triage endpoint unreachable: ' + (e.message || 'network error');
      renderTriageView();
    }
  }

  async function stopTelemetryTriage() {
    stopTriagePolling();
    try { await fetch('/api/telemetry/triage/stop', { method: 'POST' }); } catch (_) { /* ignore */ }
    state.telemetry.triage.running = false;
    state.telemetry.triage.phase = 'Cancelled';
    renderTriageView();
    showToast('Triage stopped');
  }

  function resetTriageDisplay() {
    const tr = state.telemetry.triage;
    if (tr.running) stopTelemetryTriage();
    tr.query = '';
    tr.leftReasoning = '';
    tr.rightAnswer = '';
    tr.receiptSha = '';
    tr.evidenceSha = '';
    tr.citationsTotal = 0;
    tr.citationsVerified = 0;
    tr.error = '';
    tr.done = false;
    dom.telReasoningDisclosure.open = false;
    renderTriageView();
    dom.telComposerInput.focus();
  }

  /* ---------------- Live Explorer Rendering ---------------- */
  function setTelemetryTab(tab) {
    state.telemetry.tab = tab;
    dom.telTabBtns.forEach((b) => {
      const active = b.dataset.telTab === tab;
      b.classList.toggle('is-active', active);
      b.setAttribute('aria-selected', String(active));
    });
    dom.checkMenuTriage.hidden = tab !== 'triage';
    dom.checkMenuExplorer.hidden = tab !== 'explorer';
    dom.telPanelTriage.hidden = tab !== 'triage';
    dom.telPanelExplorer.hidden = tab !== 'explorer';
    closeOverflowMenu();
    renderStatusUI();
    if (tab === 'explorer') {
      loadExplorerTab(state.telemetry.expTab);
    }
  }

  function setExplorerSubtab(sub) {
    state.telemetry.expTab = sub;
    dom.telSubtabBtns.forEach((b) => {
      const active = b.dataset.expTab === sub;
      b.classList.toggle('is-active', active);
      b.setAttribute('aria-selected', String(active));
    });
    dom.telExpClusters.hidden = sub !== 'clusters';
    dom.telExpTraces.hidden = sub !== 'traces';
    dom.telExpMetrics.hidden = sub !== 'metrics';
    dom.telExpAlerts.hidden = sub !== 'alerts';
    loadExplorerTab(sub);
  }

  function renderClustersList() {
    const list = state.telemetry.clusters;
    if (!list.length) {
      dom.telClustersList.innerHTML = '<div class="tel-empty-inline">No log clusters match the current filter.</div>';
      return;
    }
    dom.telClustersList.innerHTML = list.map((cl) => {
      const sev = String(cl.severity || 'INFO').toUpperCase();
      const sevCls = sev === 'FATAL' ? 'is-fatal' : (sev === 'ERROR' ? 'is-error' : (sev === 'WARN' ? 'is-warn' : ''));
      const citeLinks = (cl.sample_citations || []).slice(0, 3).map((c) => (
        '<button type="button" class="citation-link" data-cite-source="' +
        escapeHtml(c.source) + '" data-cite-line="' + escapeHtml(c.line) + '">' +
        escapeHtml(c.source + ':' + c.line) + '</button>'
      )).join('');
      const traceLinks = (cl.sample_trace_ids || []).slice(0, 2).map((tid) => (
        '<button type="button" class="citation-link" data-cite-trace="' + escapeHtml(tid) + '">trace:' +
        escapeHtml(tid.length > 10 ? tid.slice(0, 10) + '…' : tid) + '</button>'
      )).join('');
      const triagePrompt = `Investigate ${sev} cluster in ${cl.service || 'service'} (${cl.count} occurrences): ${String(cl.template || '').slice(0, 140)}`;
      return (
        '<div class="cluster-row">' +
          '<div class="cluster-head">' +
            '<div class="cluster-meta-left">' +
              '<span class="sev-dot ' + sevCls + '" aria-hidden="true"></span>' +
              '<span class="cluster-service">' + escapeHtml(cl.service || 'unknown') + '</span>' +
              '<span class="cluster-sev-text">' + escapeHtml(sev) + '</span>' +
              '<span class="cluster-count">' + formatInt(cl.count) + '</span>' +
            '</div>' +
            '<button class="inline-ghost-btn" type="button" data-sre-prompt="' + encodeURIComponent(triagePrompt) + '">Triage &rarr;</button>' +
          '</div>' +
          '<div class="cluster-template">' + escapeHtml(cl.template || '') + '</div>' +
          ((citeLinks || traceLinks) ? '<div class="cluster-cites">' + citeLinks + traceLinks + '</div>' : '') +
        '</div>'
      );
    }).join('');
  }

  function buildWaterfallHtml(detail, includeTriageBtn) {
    if (!detail || detail.error) {
      return '<div class="tel-empty-inline">Trace details unavailable.</div>';
    }
    const spans = Array.isArray(detail.spans) ? detail.spans : [];
    const totalDur = Math.max(0.1, Number(detail.duration_ms || 0), ...spans.map((s) => Number(s.duration_ms || 0)));

    const byId = new Map();
    const children = new Map();
    for (const sp of spans) {
      byId.set(sp.span_id, sp);
      const pid = sp.parent_span_id || '';
      if (!children.has(pid)) children.set(pid, []);
      children.get(pid).push(sp);
    }

    const ordered = [];
    const visited = new Set();
    function walk(sp, depth, parentStart) {
      if (!sp || visited.has(sp.span_id)) return;
      visited.add(sp.span_id);
      const startMs = typeof sp.start_offset_ms === 'number' ? sp.start_offset_ms : parentStart;
      ordered.push({ sp, depth, startMs });
      const kids = children.get(sp.span_id) || [];
      let cursor = startMs;
      for (const k of kids) {
        const kDur = Number(k.duration_ms || 0);
        const childStart = typeof k.start_offset_ms === 'number'
          ? k.start_offset_ms
          : Math.min(Math.max(0, totalDur - kDur), cursor);
        walk(k, depth + 1, childStart);
        cursor = Math.min(totalDur, childStart + kDur * 0.35);
      }
    }

    const roots = spans.filter((s) => !s.parent_span_id || !byId.has(s.parent_span_id));
    let rootCursor = 0;
    for (const r of roots) {
      walk(r, 0, rootCursor);
      rootCursor += Number(r.duration_ms || 0) * 0.1;
    }
    for (const sp of spans) {
      if (!visited.has(sp.span_id)) walk(sp, 0, 0);
    }

    const rowsHtml = ordered.map(({ sp, depth, startMs }) => {
      const isErr = sp.status_code === 2 || String(sp.status_code).toUpperCase() === 'ERROR';
      const dur = Number(sp.duration_ms || 0);
      const leftPct = Math.max(0, Math.min(96, (startMs / totalDur) * 100));
      const widthPct = Math.max(1.5, Math.min(100 - leftPct, (dur / totalDur) * 100));
      const barCls = isErr ? 'wf-bar-fill is-err' : (depth === 0 ? 'wf-bar-fill is-root-ok' : 'wf-bar-fill');
      const padLeft = Math.min(depth * 14, 64);

      const excs = [];
      if (sp.status_message) {
        excs.push('<div class="wf-exc-box"><span class="wf-exc-type">Error</span>' + escapeHtml(sp.status_message) + '</div>');
      }
      for (const ev of (sp.events || [])) {
        if (ev.is_exception || ev.exception_message || ev.exception_type) {
          excs.push(
            '<div class="wf-exc-box">' +
              '<span class="wf-exc-type">' + escapeHtml(ev.exception_type || ev.name || 'Exception') + '</span>' +
              escapeHtml(ev.exception_message || '') +
            '</div>'
          );
        }
      }

      return (
        '<div class="wf-row">' +
          '<div class="wf-row-main">' +
            '<div class="wf-span-name" style="padding-left:' + padLeft + 'px">' +
              '<span class="trace-err-dot' + (isErr ? '' : ' is-ok') + '"></span>' +
              '<span class="wf-svc-tag">' + escapeHtml(sp.service || 'svc') + '</span>' +
              '<span class="wf-op-name" title="' + escapeHtml(sp.name || '') + '">' + escapeHtml(sp.name || '') + '</span>' +
            '</div>' +
            '<div class="wf-bar-track">' +
              '<div class="' + barCls + '" style="left:' + leftPct.toFixed(1) + '%;width:' + widthPct.toFixed(1) + '%"></div>' +
            '</div>' +
            '<div class="wf-dur' + (isErr ? ' is-err' : '') + '">' + formatMs(dur) + '</div>' +
          '</div>' +
          excs.join('') +
        '</div>'
      );
    }).join('');

    const logs = Array.isArray(detail.correlated_logs) ? detail.correlated_logs : [];
    const logsHtml = logs.length
      ? (
        '<div class="wf-logs-section">' +
          '<div class="section-micro-label inline-label">Correlated Logs (' + logs.length + ')</div>' +
          logs.map((lg) => (
            '<div class="wf-log-row">' +
              '<span>' + escapeHtml((lg.timestamp ? lg.timestamp + ' ' : '') + '[' + (lg.service || 'svc') + '] ' + (lg.message || '')) + '</span>' +
              '<button type="button" class="citation-link" data-cite-source="' +
                escapeHtml(lg.source || '') + '" data-cite-line="' + escapeHtml(lg.line || 1) + '">' +
                escapeHtml((lg.source || 'log') + ':' + (lg.line || 1)) +
              '</button>' +
            '</div>'
          )).join('') +
        '</div>'
      )
      : '';

    const triagePrompt = `Trace root cause for failing trace [trace:${detail.trace_id}] starting at ${detail.root_service} (${detail.root_span}, ${formatMs(detail.duration_ms)}). Cite exact failing spans and logs.`;

    return (
      '<div class="wf-head">' +
        '<div>' +
          '<div class="wf-title">' + escapeHtml(detail.root_service || 'service') + ' &middot; ' + escapeHtml(detail.root_span || 'root') + '</div>' +
          '<div class="wf-sub">trace:' + escapeHtml(detail.trace_id || '') + ' &middot; ' + formatMs(detail.duration_ms) + ' &middot; ' + spans.length + ' spans</div>' +
        '</div>' +
        (includeTriageBtn
          ? '<button class="inline-ghost-btn" type="button" data-sre-prompt="' + encodeURIComponent(triagePrompt) + '">Triage &rarr;</button>'
          : '') +
      '</div>' +
      '<div class="wf-list">' + (rowsHtml || '<div class="tel-empty-inline">No spans in trace</div>') + '</div>' +
      logsHtml
    );
  }

  function renderTracesList() {
    const list = state.telemetry.traces;
    if (!list.length) {
      dom.telTracesList.innerHTML = '<div class="tel-empty-inline">No traces ingested yet.</div>';
      dom.telTraceWaterfall.innerHTML = '<div class="tel-empty-inline">Connect Grafana Tempo or OTLP to inspect distributed traces.</div>';
      return;
    }
    dom.telTracesList.innerHTML = list.map((tr) => {
      const sel = tr.trace_id === state.telemetry.selectedTraceId ? ' is-selected' : '';
      return (
        '<button type="button" class="trace-list-item' + sel + '" data-select-trace="' + escapeHtml(tr.trace_id) + '">' +
          '<div class="trace-item-top">' +
            '<span class="trace-item-svc">' +
              '<span class="trace-err-dot' + (tr.has_error ? '' : ' is-ok') + '"></span>' +
              escapeHtml(tr.root_service || 'service') +
            '</span>' +
            '<span class="trace-item-dur">' + formatMs(tr.duration_ms) + '</span>' +
          '</div>' +
          '<div class="trace-item-span">' + escapeHtml(tr.root_span || '') + '</div>' +
          '<div class="trace-item-meta">' +
            '<span>' + escapeHtml(String(tr.trace_id || '').slice(0, 12)) + '</span>' +
            '<span>' + formatInt(tr.span_count) + ' spans' + (tr.error_span_count > 0 ? ' · ' + tr.error_span_count + ' err' : '') + '</span>' +
          '</div>' +
        '</button>'
      );
    }).join('');
  }

  async function selectTrace(traceId) {
    state.telemetry.selectedTraceId = traceId;
    renderTracesList();
    dom.telTraceWaterfall.innerHTML = '<div class="tel-empty-inline">Loading span waterfall…</div>';
    try {
      const r = await fetch('/api/telemetry/trace?id=' + encodeURIComponent(traceId), { cache: 'no-store' });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const detail = await r.json();
      state.telemetry.selectedTraceDetail = detail;
      dom.telTraceWaterfall.innerHTML = buildWaterfallHtml(detail, true);
    } catch (_) {
      dom.telTraceWaterfall.innerHTML = '<div class="tel-empty-inline">Could not load trace ' + escapeHtml(traceId) + '.</div>';
    }
  }

  function renderMetricsTable() {
    const list = state.telemetry.metrics;
    if (!list.length) {
      dom.telMetricsTbody.innerHTML = '<tr><td colspan="6" class="tel-empty-inline">No metric series ingested yet.</td></tr>';
      return;
    }
    dom.telMetricsTbody.innerHTML = list.map((m) => {
      const unit = m.unit ? ' ' + m.unit : '';
      const statusHtml = m.anomalous
        ? '<span class="metric-state-anom">' + escapeHtml(m.anomaly_reason || 'anomalous') + '</span>'
        : '<span class="metric-state-ok">normal</span>';
      return (
        '<tr>' +
          '<td><span class="model-cell-name mono">' + escapeHtml(m.name || '') + '</span></td>' +
          '<td><span class="model-cell-mono">' + escapeHtml(m.service || '') + '</span>' +
            (m.labels ? '<span class="model-cell-sub mono">' + escapeHtml(m.labels) + '</span>' : '') + '</td>' +
          '<td class="num">' + Number(m.last || 0).toFixed(2) + escapeHtml(unit) + '</td>' +
          '<td class="num">' + Number(m.mean || 0).toFixed(2) + '</td>' +
          '<td class="num">' + Number(m.min || 0).toFixed(1) + ' – ' + Number(m.max || 0).toFixed(1) + '</td>' +
          '<td>' + statusHtml + '</td>' +
        '</tr>'
      );
    }).join('');
  }

  function renderAlertsList() {
    const list = state.telemetry.alerts;
    if (!list.length) {
      dom.telAlertsList.innerHTML = '<div class="tel-empty-inline">No alerts received yet.</div>';
      return;
    }
    dom.telAlertsList.innerHTML = list.map((a) => {
      const firing = String(a.status || '').toLowerCase() === 'firing';
      const prompt = `Investigate ${a.status || 'firing'} alert '${a.alertname}' on service '${a.service}': ${a.summary || a.description || ''}. Provide root cause, citations, and read-only fix.`;
      return (
        '<div class="cluster-row">' +
          '<div class="cluster-head">' +
            '<div class="cluster-meta-left">' +
              '<span class="trace-err-dot' + (firing ? '' : ' is-ok') + '"></span>' +
              '<span class="cluster-service">' + escapeHtml(a.alertname || 'Alert') + '</span>' +
              '<span class="cluster-sev-text">' + escapeHtml(String(a.status || 'firing')) + '</span>' +
            '</div>' +
            '<button class="inline-ghost-btn" type="button" data-sre-prompt="' + encodeURIComponent(prompt) + '">Triage &rarr;</button>' +
          '</div>' +
          '<div class="cluster-template">' + escapeHtml(a.summary || a.description || '') + '</div>' +
          '<div class="meta-k">' + escapeHtml((a.service || 'service') + (a.namespace ? ' · ' + a.namespace : '') + (a.starts_at ? ' · ' + a.starts_at : '')) + '</div>' +
        '</div>'
      );
    }).join('');
  }

  async function loadExplorerTab(sub) {
    if (!state.telemetry.available) return;
    try {
      if (sub === 'clusters') {
        const params = new URLSearchParams({ limit: '50' });
        if (state.telemetry.sevFilter) params.set('severity', state.telemetry.sevFilter);
        if (state.telemetry.clusterQuery) params.set('q', state.telemetry.clusterQuery);
        const r = await fetch('/api/telemetry/clusters?' + params.toString(), { cache: 'no-store' });
        if (r.ok) {
          const j = await r.json();
          state.telemetry.clusters = Array.isArray(j.clusters) ? j.clusters : [];
          renderClustersList();
        }
      } else if (sub === 'traces') {
        const r = await fetch('/api/telemetry/traces?limit=50', { cache: 'no-store' });
        if (r.ok) {
          const j = await r.json();
          state.telemetry.traces = Array.isArray(j.traces) ? j.traces : [];
          renderTracesList();
          if (state.telemetry.traces.length && !state.telemetry.selectedTraceId) {
            selectTrace(state.telemetry.traces[0].trace_id);
          } else if (state.telemetry.selectedTraceId) {
            const exists = state.telemetry.traces.some((t) => t.trace_id === state.telemetry.selectedTraceId);
            if (exists && !state.telemetry.selectedTraceDetail) selectTrace(state.telemetry.selectedTraceId);
          }
        }
      } else if (sub === 'metrics') {
        const r = await fetch('/api/telemetry/metrics?limit=100', { cache: 'no-store' });
        if (r.ok) {
          const j = await r.json();
          state.telemetry.metrics = Array.isArray(j.metrics) ? j.metrics : [];
          renderMetricsTable();
        }
      } else if (sub === 'alerts') {
        const r = await fetch('/api/telemetry/alerts?limit=50', { cache: 'no-store' });
        if (r.ok) {
          const j = await r.json();
          state.telemetry.alerts = Array.isArray(j.alerts) ? j.alerts : [];
          renderAlertsList();
        }
      }
    } catch (_) { /* ignore */ }
  }

  async function refreshTelemetrySummary() {
    try {
      const r = await fetch('/api/telemetry/summary', { cache: 'no-store' });
      if (r.status === 404) {
        state.telemetry.available = false;
        renderTelemetryStripAndRail();
        return;
      }
      if (r.ok) {
        state.telemetry.available = true;
        const j = await r.json();
        state.telemetry.summary = Object.assign(state.telemetry.summary, j);
      }
    } catch (_) { /* ignore */ }

    try {
      const sr = await fetch('/api/telemetry/sources', { cache: 'no-store' });
      if (sr.ok) {
        const sj = await sr.json();
        state.telemetry.sources = Array.isArray(sj.sources) ? sj.sources : [];
      }
    } catch (_) { /* ignore */ }

    try {
      const dr = await fetch('/api/telemetry/datasets', { cache: 'no-store' });
      if (dr.ok) {
        const dj = await dr.json();
        state.telemetry.datasets = Array.isArray(dj) ? dj : (Array.isArray(dj.datasets) ? dj.datasets : []);
      }
    } catch (_) { /* ignore */ }

    renderTelemetryStripAndRail();
    renderDetectedIssues();
    if (state.telemetry.available) {
      await refreshDetectedIssues();
    }
  }

  async function refreshTelemetryAll() {
    await refreshTelemetrySummary();
    if (state.telemetry.available) {
      if (state.telemetry.tab === 'explorer') {
        await loadExplorerTab(state.telemetry.expTab);
      }
      if (!state.telemetry.triage.running && !state.telemetry.triage.rightAnswer) {
        await pollTriageOnce();
      }
    }
  }

  /* ---------------- 6-Connector Slide-Over Sheet ---------------- */
  function openConnectorModal(connId) {
    closeConnectorsDrawer();
    const meta = CONNECTORS_META.find((c) => c.id === connId);
    if (!meta) return;
    state.telemetry.activeConnectorModal = connId;
    dom.connectorModalKicker.textContent = meta.sub;
    dom.connectorModalTitle.textContent = meta.modalTitle || meta.name;
    dom.connectorModalBody.innerHTML = buildConnectorModalHtml(connId);
    dom.connectorBackdrop.hidden = false;
    dom.connectorModal.hidden = false;
    wireConnectorModalHandlers(connId);
  }

  function closeConnectorModal() {
    state.telemetry.activeConnectorModal = null;
    dom.connectorBackdrop.hidden = true;
    dom.connectorModal.hidden = true;
  }

  function splitDatasets() {
    const all = state.telemetry.datasets || [];
    const otlp = [];
    const rawFiles = [];
    for (const d of all) {
      const kind = String(d.kind || d.type || d.category || '').toLowerCase();
      const name = String(d.name || d.label || d.path || '').toLowerCase();
      if (kind.includes('otlp') || kind.includes('bundle') || kind.includes('trace') || name.includes('otlp') || name.includes('incident') || name.endsWith('.json')) {
        otlp.push(d);
      } else {
        rawFiles.push(d);
      }
    }
    return { otlp, rawFiles, all };
  }

  function renderDatasetRows(list, emptyMsg) {
    if (!list.length) {
      return '<div class="tel-sources-empty">' + escapeHtml(emptyMsg) + '</div>';
    }
    return '<div class="dataset-list">' + list.map((d) => {
      const label = d.name || d.label || d.id || (d.path ? d.path.split('/').pop() : 'dataset');
      const metaParts = [];
      if (d.size_bytes) metaParts.push(formatBytes(d.size_bytes));
      else if (d.size_mb) metaParts.push(Number(d.size_mb).toFixed(1) + ' MB');
      if (d.lines) metaParts.push(formatCompactNum(d.lines) + ' lines');
      if (d.description) metaParts.push(d.description);
      const payload = encodeURIComponent(JSON.stringify({
        id: d.id || label,
        path: d.path || d.file || '',
        source: d.source || d.label || label,
        label: label
      }));
      return (
        '<div class="dataset-row">' +
          '<div class="dataset-info">' +
            '<span class="dataset-name">' + escapeHtml(label) + '</span>' +
            '<span class="dataset-meta">' + escapeHtml(metaParts.join(' · ') || 'Staged local dataset') + '</span>' +
          '</div>' +
          '<button class="btn-secondary" type="button" data-ingest-dataset="' + payload + '">Load</button>' +
        '</div>'
      );
    }).join('') + '</div>';
  }

  function buildConnectorModalHtml(connId) {
    const origin = window.location.origin;
    const ds = splitDatasets();

    if (connId === 'grafana') {
      const webhookUrl = origin + '/api/telemetry/webhook/grafana';
      return (
        '<form class="conn-form" id="form-conn-grafana">' +
          '<div class="form-field">' +
            '<label class="field-label" for="gf-url">Grafana Base URL</label>' +
            '<input id="gf-url" class="mono-input" type="text" value="http://127.0.0.1:3000" required>' +
          '</div>' +
          '<div class="form-row-2">' +
            '<div class="form-field">' +
              '<label class="field-label" for="gf-auth-mode">Authentication</label>' +
              '<select id="gf-auth-mode" class="form-select">' +
                '<option value="basic" selected>Basic Auth (user:pass)</option>' +
                '<option value="bearer">Service Account Bearer</option>' +
              '</select>' +
            '</div>' +
            '<div class="form-field">' +
              '<label class="field-label" for="gf-lookback">Lookback (min)</label>' +
              '<input id="gf-lookback" class="mono-input" type="number" min="1" max="1440" value="30">' +
            '</div>' +
          '</div>' +
          '<div class="form-field" id="gf-basic-wrap">' +
            '<label class="field-label" for="gf-basic">Basic Auth Credentials</label>' +
            '<input id="gf-basic" class="mono-input" type="text" value="admin:orochi123">' +
          '</div>' +
          '<div class="form-field" id="gf-bearer-wrap" hidden>' +
            '<label class="field-label" for="gf-token">Service Account Bearer Token</label>' +
            '<input id="gf-token" class="mono-input" type="password" placeholder="glsa_...">' +
          '</div>' +
          '<div class="form-field">' +
            '<label class="field-label" for="gf-logql">Loki LogQL Query</label>' +
            '<input id="gf-logql" class="mono-input" type="text" value=\'{env="prod"}\'>' +
          '</div>' +
          '<div class="form-field">' +
            '<label class="field-label" for="gf-promql">Prometheus PromQL Query</label>' +
            '<input id="gf-promql" class="mono-input" type="text" value="db_pool_wait_ms">' +
          '</div>' +
          '<div class="button-row">' +
            '<button class="btn-primary" type="submit" id="btn-conn-submit">Connect &amp; Pull</button>' +
          '</div>' +
          '<div class="receipt-bar" id="conn-receipt" hidden><span class="receipt-dot" id="conn-receipt-dot"></span><span class="receipt-text" id="conn-receipt-text"></span></div>' +
        '</form>' +
        '<div class="conn-section-divider">' +
          '<span class="field-label">Grafana Alerting Webhook</span>' +
          '<div class="endpoint-copy-row">' +
            '<code class="endpoint-copy-code">POST ' + escapeHtml(webhookUrl) + '</code>' +
            '<button class="inline-ghost-btn" type="button" data-copy-text="' + encodeURIComponent(webhookUrl) + '">Copy</button>' +
          '</div>' +
        '</div>'
      );
    }

    if (connId === 'otlp') {
      const otelYaml =
        'exporters:\n' +
        '  otlphttp/orochi:\n' +
        `    endpoint: "${origin}"\n` +
        '    tls:\n' +
        '      insecure: true\n' +
        'service:\n' +
        '  pipelines:\n' +
        '    traces:  { exporters: [otlphttp/orochi] }\n' +
        '    logs:    { exporters: [otlphttp/orochi] }\n' +
        '    metrics: { exporters: [otlphttp/orochi] }';

      return (
        '<div class="conn-form">' +
          '<span class="field-label">OTLP HTTP Receiver Endpoints</span>' +
          '<div class="endpoint-copy-row"><code class="endpoint-copy-code">POST ' + escapeHtml(origin + '/v1/traces') + '</code><button class="inline-ghost-btn" type="button" data-copy-text="' + encodeURIComponent(origin + '/v1/traces') + '">Copy</button></div>' +
          '<div class="endpoint-copy-row"><code class="endpoint-copy-code">POST ' + escapeHtml(origin + '/v1/logs') + '</code><button class="inline-ghost-btn" type="button" data-copy-text="' + encodeURIComponent(origin + '/v1/logs') + '">Copy</button></div>' +
          '<div class="endpoint-copy-row"><code class="endpoint-copy-code">POST ' + escapeHtml(origin + '/v1/metrics') + '</code><button class="inline-ghost-btn" type="button" data-copy-text="' + encodeURIComponent(origin + '/v1/metrics') + '">Copy</button></div>' +
          '<div class="conn-section-divider">' +
            '<div class="snippet-card">' +
              '<div class="snippet-head">' +
                '<div><span class="snippet-title">OTel Collector</span><span class="snippet-sub">YAML</span></div>' +
                '<button class="inline-ghost-btn" type="button" data-copy-text="' + encodeURIComponent(otelYaml) + '">Copy</button>' +
              '</div>' +
              '<pre class="snippet-pre">' + escapeHtml(otelYaml) + '</pre>' +
            '</div>' +
          '</div>' +
          '<div class="conn-section-divider">' +
            '<span class="field-label">Staged OTLP Incident Bundles</span>' +
            renderDatasetRows(ds.otlp, 'No staged OTLP incident bundles available.') +
          '</div>' +
          '<div class="receipt-bar" id="conn-receipt" hidden><span class="receipt-dot" id="conn-receipt-dot"></span><span class="receipt-text" id="conn-receipt-text"></span></div>' +
        '</div>'
      );
    }

    if (connId === 'prometheus') {
      return (
        '<form class="conn-form" id="form-conn-prometheus">' +
          '<div class="form-field">' +
            '<label class="field-label" for="pr-url">Prometheus / Alertmanager URL</label>' +
            '<input id="pr-url" class="mono-input" type="text" value="http://127.0.0.1:9090" required>' +
          '</div>' +
          '<div class="form-field">' +
            '<label class="field-label" for="pr-query">PromQL Query (Optional)</label>' +
            '<input id="pr-query" class="mono-input" type="text" placeholder="db_pool_wait_ms">' +
          '</div>' +
          '<div class="form-row-2">' +
            '<div class="form-field">' +
              '<label class="field-label" for="pr-lookback">Lookback (min)</label>' +
              '<input id="pr-lookback" class="mono-input" type="number" min="1" max="1440" value="30">' +
            '</div>' +
            '<div class="form-field">' +
              '<label class="field-label" for="pr-token">Bearer Token</label>' +
              '<input id="pr-token" class="mono-input" type="password" placeholder="Optional">' +
            '</div>' +
          '</div>' +
          '<div class="button-row"><button class="btn-primary" type="submit" id="btn-conn-submit">Connect &amp; Pull</button></div>' +
          '<div class="receipt-bar" id="conn-receipt" hidden><span class="receipt-dot" id="conn-receipt-dot"></span><span class="receipt-text" id="conn-receipt-text"></span></div>' +
        '</form>'
      );
    }

    if (connId === 'elasticsearch') {
      return (
        '<form class="conn-form" id="form-conn-elasticsearch">' +
          '<div class="form-field">' +
            '<label class="field-label" for="es-url">Elasticsearch / OpenSearch URL</label>' +
            '<input id="es-url" class="mono-input" type="text" value="http://127.0.0.1:9200" required>' +
          '</div>' +
          '<div class="form-field">' +
            '<label class="field-label" for="es-index">Index Pattern</label>' +
            '<input id="es-index" class="mono-input" type="text" value="logs-*" required>' +
          '</div>' +
          '<div class="form-field">' +
            '<label class="field-label" for="es-token">Bearer / API Token (Optional)</label>' +
            '<input id="es-token" class="mono-input" type="password" placeholder="Optional">' +
          '</div>' +
          '<div class="button-row"><button class="btn-primary" type="submit" id="btn-conn-submit">Connect &amp; Pull</button></div>' +
          '<div class="receipt-bar" id="conn-receipt" hidden><span class="receipt-dot" id="conn-receipt-dot"></span><span class="receipt-text" id="conn-receipt-text"></span></div>' +
        '</form>'
      );
    }

    if (connId === 'containers') {
      return (
        '<form class="conn-form" id="form-conn-containers">' +
          '<div class="form-row-2">' +
            '<div class="form-field">' +
              '<label class="field-label" for="ct-runtime">Runtime</label>' +
              '<select id="ct-runtime" class="form-select">' +
                '<option value="docker">Docker</option>' +
                '<option value="kubernetes">Kubernetes (kubectl)</option>' +
                '<option value="journald">systemd / journald</option>' +
              '</select>' +
            '</div>' +
            '<div class="form-field">' +
              '<label class="field-label" for="ct-tail">Tail Lines</label>' +
              '<input id="ct-tail" class="mono-input" type="number" min="50" max="50000" value="2000">' +
            '</div>' +
          '</div>' +
          '<div class="form-field">' +
            '<label class="field-label" for="ct-target">Container / Pod / Unit</label>' +
            '<input id="ct-target" class="mono-input" type="text" placeholder="auth-service or nginx.service" required>' +
          '</div>' +
          '<div class="form-field">' +
            '<label class="field-label" for="ct-ns">Namespace (Optional)</label>' +
            '<input id="ct-ns" class="mono-input" type="text" placeholder="prod">' +
          '</div>' +
          '<div class="button-row"><button class="btn-primary" type="submit" id="btn-conn-submit">Pull Logs</button></div>' +
          '<div class="receipt-bar" id="conn-receipt" hidden><span class="receipt-dot" id="conn-receipt-dot"></span><span class="receipt-text" id="conn-receipt-text"></span></div>' +
        '</form>'
      );
    }

    return (
      '<div class="conn-form">' +
        '<div class="drop-zone" id="raw-drop-zone" role="button" tabindex="0">' +
          '<div class="drop-zone-title">Drop log, JSON, or JSONL files</div>' +
          '<div class="drop-zone-sub">or click to browse local files — streamed directly to local memory</div>' +
          '<input type="file" id="raw-file-input" hidden multiple>' +
        '</div>' +
        '<div class="conn-section-divider">' +
          '<span class="field-label">Staged Server Log Files</span>' +
          renderDatasetRows(ds.rawFiles.length ? ds.rawFiles : ds.all, 'No staged server log files available.') +
        '</div>' +
        '<div class="receipt-bar" id="conn-receipt" hidden><span class="receipt-dot" id="conn-receipt-dot"></span><span class="receipt-text" id="conn-receipt-text"></span></div>' +
      '</div>'
    );
  }

  function showConnReceipt(ok, msg) {
    const bar = $('conn-receipt');
    const dot = $('conn-receipt-dot');
    const txt = $('conn-receipt-text');
    if (!bar || !dot || !txt) return;
    bar.hidden = false;
    dot.classList.toggle('is-err', !ok);
    txt.textContent = msg;
  }

  async function postConnectorJson(connId, endpoint, payload, btn) {
    if (btn) btn.disabled = true;
    try {
      const r = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const j = await r.json().catch(() => ({ ok: false, error: 'HTTP ' + r.status }));
      if (r.ok && j.ok !== false) {
        state.telemetry.connectorLive[connId].connected = true;
        const bits = [];
        if (j.lines) bits.push(formatInt(j.lines) + ' lines');
        if (j.traces) bits.push(formatInt(j.traces) + ' traces');
        if (j.metrics) bits.push(formatInt(j.metrics) + ' metrics');
        if (j.alerts) bits.push(formatInt(j.alerts) + ' alerts');
        const msg = 'Ingested ' + (bits.length ? bits.join(' · ') : 'telemetry') + (j.source_label ? ' (' + j.source_label + ')' : '');
        showConnReceipt(true, msg);
        showToast(msg);
        await refreshTelemetryAll();
      } else {
        const err = j.error || ('Request failed (HTTP ' + r.status + ')');
        showConnReceipt(false, err);
        showToast(err);
      }
    } catch (e) {
      const err = 'Connection failed: ' + (e.message || 'unreachable');
      showConnReceipt(false, err);
      showToast(err);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function uploadRawFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    let totalLines = 0;
    for (const f of files) {
      try {
        const text = await f.text();
        const r = await fetch('/api/telemetry/ingest/raw?source=' + encodeURIComponent(f.name), {
          method: 'POST',
          headers: { 'Content-Type': f.name.endsWith('.json') ? 'application/json' : 'text/plain; charset=utf-8' },
          body: text
        });
        const j = await r.json().catch(() => ({ ok: r.ok }));
        if (!r.ok || j.ok === false) {
          showConnReceipt(false, `Failed ${f.name}: ${j.error || ('HTTP ' + r.status)}`);
          return;
        }
        totalLines += Number(j.lines || 0);
      } catch (e) {
        showConnReceipt(false, `Upload error on ${f.name}: ${e.message || 'failed'}`);
        return;
      }
    }
    state.telemetry.connectorLive.raw.connected = true;
    const msg = `Uploaded ${files.length} file(s) · ${formatInt(totalLines)} lines`;
    showConnReceipt(true, msg);
    showToast(msg);
    await refreshTelemetryAll();
  }

  function wireConnectorModalHandlers(connId) {
    if (connId === 'grafana') {
      const modeSel = $('gf-auth-mode');
      const basicWrap = $('gf-basic-wrap');
      const bearerWrap = $('gf-bearer-wrap');
      if (modeSel) {
        modeSel.addEventListener('change', () => {
          const isBearer = modeSel.value === 'bearer';
          basicWrap.hidden = isBearer;
          bearerWrap.hidden = !isBearer;
        });
      }
      const form = $('form-conn-grafana');
      if (form) {
        form.addEventListener('submit', (e) => {
          e.preventDefault();
          const url = $('gf-url').value.trim();
          const isBearer = modeSel.value === 'bearer';
          const basic = $('gf-basic').value.trim();
          const [username, ...rest] = basic.split(':');
          const password = rest.join(':');
          const token = $('gf-token').value.trim();
          postConnectorJson('grafana', '/api/telemetry/connect/grafana', {
            url, base_url: url, auth_mode: modeSel.value,
            basic_auth: isBearer ? '' : basic,
            username: isBearer ? '' : (username || ''),
            password: isBearer ? '' : (password || ''),
            api_token: isBearer ? token : '',
            bearer_token: isBearer ? token : '',
            logql: $('gf-logql').value.trim(),
            promql: $('gf-promql').value.trim(),
            lookback_minutes: Number($('gf-lookback').value || 30)
          }, $('btn-conn-submit'));
        });
      }
    } else if (connId === 'prometheus') {
      const form = $('form-conn-prometheus');
      if (form) {
        form.addEventListener('submit', (e) => {
          e.preventDefault();
          const url = $('pr-url').value.trim();
          postConnectorJson('prometheus', '/api/telemetry/connect/prometheus', {
            url, base_url: url,
            promql: $('pr-query').value.trim(),
            query: $('pr-query').value.trim(),
            lookback_minutes: Number($('pr-lookback').value || 30),
            bearer_token: $('pr-token').value.trim(),
            api_token: $('pr-token').value.trim()
          }, $('btn-conn-submit'));
        });
      }
    } else if (connId === 'elasticsearch') {
      const form = $('form-conn-elasticsearch');
      if (form) {
        form.addEventListener('submit', (e) => {
          e.preventDefault();
          const url = $('es-url').value.trim();
          postConnectorJson('elasticsearch', '/api/telemetry/connect/elasticsearch', {
            url, base_url: url,
            index: $('es-index').value.trim(),
            index_pattern: $('es-index').value.trim(),
            bearer_token: $('es-token').value.trim(),
            api_token: $('es-token').value.trim()
          }, $('btn-conn-submit'));
        });
      }
    } else if (connId === 'containers') {
      const form = $('form-conn-containers');
      if (form) {
        form.addEventListener('submit', (e) => {
          e.preventDefault();
          postConnectorJson('containers', '/api/telemetry/connect/containers', {
            runtime: $('ct-runtime').value,
            target: $('ct-target').value.trim(),
            container: $('ct-target').value.trim(),
            namespace: $('ct-ns').value.trim(),
            tail: Number($('ct-tail').value || 2000)
          }, $('btn-conn-submit'));
        });
      }
    } else if (connId === 'raw') {
      const zone = $('raw-drop-zone');
      const input = $('raw-file-input');
      if (zone && input) {
        zone.addEventListener('click', () => input.click());
        zone.addEventListener('keydown', (e) => {
          if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); }
        });
        input.addEventListener('change', () => uploadRawFiles(input.files));
        zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('is-dragover'); });
        zone.addEventListener('dragleave', () => zone.classList.remove('is-dragover'));
        zone.addEventListener('drop', (e) => {
          e.preventDefault();
          zone.classList.remove('is-dragover');
          if (e.dataTransfer && e.dataTransfer.files) uploadRawFiles(e.dataTransfer.files);
        });
      }
    }

    dom.connectorModalBody.querySelectorAll('[data-ingest-dataset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        try {
          const payload = JSON.parse(decodeURIComponent(btn.dataset.ingestDataset));
          postConnectorJson(connId, '/api/telemetry/ingest/file', payload, btn);
        } catch (_) { /* ignore */ }
      });
    });
  }

  /* ---------------- Verbatim Evidence Slide-Over Sheet ---------------- */
  function closeEvidenceDrawer() {
    dom.evidenceBackdrop.hidden = true;
    dom.evidenceDrawer.hidden = true;
  }

  async function openLineEvidence(source, targetLine) {
    const lineNum = Math.max(1, Number(targetLine || 1));
    const startLine = Math.max(1, lineNum - 7);
    dom.evidenceDrawerKicker.textContent = 'Verbatim Log Evidence';
    dom.evidenceDrawerTitle.textContent = `${source}:${lineNum}`;
    dom.evidenceDrawerBody.innerHTML = '<div class="tel-empty-inline">Loading verbatim context…</div>';
    state.telemetry.evidenceRawText = '';
    dom.evidenceBackdrop.hidden = false;
    dom.evidenceDrawer.hidden = false;

    try {
      const url = `/api/telemetry/lines?source=${encodeURIComponent(source)}&start=${startLine}&count=15`;
      const r = await fetch(url, { cache: 'no-store' });
      const j = await r.json();
      if (!r.ok || j.error) {
        dom.evidenceDrawerBody.innerHTML = '<div class="tel-empty-inline">Could not resolve ' + escapeHtml(source + ':' + lineNum) + '</div>';
        return;
      }
      const lines = Array.isArray(j.lines) ? j.lines : [];
      state.telemetry.evidenceRawText = lines.map((l) => `${l.line}: ${l.text}`).join('\n');
      dom.evidenceDrawerBody.innerHTML =
        '<div class="ev-lines-wrap">' +
          lines.map((l) => {
            const isTarget = Number(l.line) === lineNum;
            return (
              '<div class="ev-line-row' + (isTarget ? ' is-target' : '') + '">' +
                '<span class="ev-line-num">' + escapeHtml(l.line) + '</span>' +
                '<span class="ev-line-text">' + escapeHtml(l.text || '') + '</span>' +
              '</div>'
            );
          }).join('') +
        '</div>';
    } catch (e) {
      dom.evidenceDrawerBody.innerHTML = '<div class="tel-empty-inline">Error loading lines: ' + escapeHtml(e.message || 'unreachable') + '</div>';
    }
  }

  async function openTraceEvidence(traceId) {
    dom.evidenceDrawerKicker.textContent = 'Distributed Trace Evidence';
    dom.evidenceDrawerTitle.textContent = 'trace:' + traceId;
    dom.evidenceDrawerBody.innerHTML = '<div class="tel-empty-inline">Loading span waterfall…</div>';
    state.telemetry.evidenceRawText = 'trace:' + traceId;
    dom.evidenceBackdrop.hidden = false;
    dom.evidenceDrawer.hidden = false;

    try {
      const r = await fetch('/api/telemetry/trace?id=' + encodeURIComponent(traceId), { cache: 'no-store' });
      const detail = await r.json();
      if (!r.ok || detail.error) {
        dom.evidenceDrawerBody.innerHTML = '<div class="tel-empty-inline">Trace not found: ' + escapeHtml(traceId) + '</div>';
        return;
      }
      state.telemetry.evidenceRawText = JSON.stringify(detail, null, 2);
      dom.evidenceDrawerBody.innerHTML = buildWaterfallHtml(detail, false);
    } catch (e) {
      dom.evidenceDrawerBody.innerHTML = '<div class="tel-empty-inline">Error loading trace: ' + escapeHtml(e.message || 'unreachable') + '</div>';
    }
  }

  /* ---------------- Backend Integration (/health & /v1/status) ---------------- */
  async function pollStatus() {
    let data = null;
    try {
      const r = await fetch('/health', { cache: 'no-store' });
      if (r.ok) data = await r.json();
    } catch (_) {
      data = null;
    }

    if (!data || String(data.engine || '').toLowerCase() !== 'oni-drift') {
      try {
        const sr = await fetch('/v1/status', { cache: 'no-store' });
        if (sr.ok) {
          const sd = await sr.json();
          data = data ? Object.assign({}, data, sd) : sd;
        }
      } catch (_) { /* ignore */ }
    }

    if (data) {
      const st = state.status;
      st.online = true;
      st.engine = String(data.engine || st.engine || '');
      const isDrift = st.engine.toLowerCase() === 'oni-drift' || Boolean(data.left_model && data.right_model);
      st.dualBrain = isDrift;
      st.telemetryEnabled = Boolean(data.telemetry_enabled) || isDrift;

      if (data.left_model) st.leftModel = String(data.left_model);
      if (data.right_model) st.rightModel = String(data.right_model);
      if (data.left_vram_gib !== undefined) st.leftVramGib = Number(data.left_vram_gib || 0);
      if (data.right_vram_gib !== undefined) st.rightVramGib = Number(data.right_vram_gib || 0);

      if (data.model) {
        st.model = String(data.model);
      } else if (isDrift) {
        st.model = `${shortModelName(st.leftModel)} + ${shortModelName(st.rightModel)}`;
      }
      if (data.version) st.version = String(data.version);
      if (st.engine.toLowerCase().includes('metal')) {
        st.backend = 'Apple Metal 4.0';
      } else if (data.backend) {
        st.backend = String(data.backend).replace(/\s*\(.*?\)\s*$/, '').trim();
      } else {
        st.backend = 'Vulkan 1.2';
      }
      if (data.gpu || data.gpu_name) st.gpu = String(data.gpu || data.gpu_name);

      if (isDrift && data.total_vram_gib !== undefined && data.hw_vram_gib !== undefined) {
        st.vramGib = Number(data.total_vram_gib || 0);
        st.totalVramGib = Number(data.hw_vram_gib || 0);
      } else {
        st.vramGib = Number(data.vram_gib ?? data.gpu_gib ?? st.vramGib ?? 0);
        st.totalVramGib = Number(data.total_vram_gib ?? data.hw_vram_gib ?? st.totalVramGib ?? 0);
      }

      st.kvCacheGib = Number(data.kv_cache_gib ?? st.kvCacheGib ?? 0);
      st.maxCtx = Number(data.max_ctx ?? data.ctx_limit ?? st.maxCtx ?? 1048576);
      st.cachedTokens = Number(data.cached_tokens ?? data.ctx_used ?? data.brain_tokens ?? 0);
      st.vaultSavedTokens = Number(data.vault_saved_tokens ?? st.vaultSavedTokens ?? 0);
      st.s4Kv = data.s4_kv !== undefined ? Boolean(data.s4_kv) : (data.kv_mode === 's4_kv');
      st.kvMode = data.kv_mode || (st.s4Kv ? 's4_kv' : '4bit_kv');
      st.activeExperts = Number(data.active_experts ?? 0);
      st.hotExpertSlots = Number(data.hot_expert_slots ?? data.k_hot ?? 0);
      st.cudaPct = Number(data.cuda_pct ?? 0);
      st.prefillB = Number(data.prefill_b ?? data.max_b ?? 0);
      if (typeof data.vault_path === 'string' && data.vault_path) st.vaultPath = data.vault_path;
      st.engram = Boolean(data.engram);

      if (!state.userChoseView && st.telemetryEnabled && state.view !== 'telemetry') {
        setView('telemetry', false);
      }
    } else {
      state.status.online = false;
    }

    try {
      const mr = await fetch('/v1/models', { cache: 'no-store' });
      if (mr.ok) {
        const mj = await mr.json();
        if (mj && Array.isArray(mj.data)) {
          state.apiModels = mj.data.map((m) => m.id).filter(Boolean);
        }
      }
    } catch (_) { /* ignore */ }

    renderStatusUI();
  }

  function showVaultReceipt(ok, text) {
    dom.vaultReceipt.hidden = false;
    dom.vaultReceiptDot.classList.toggle('is-err', !ok);
    dom.vaultReceiptText.textContent = text;
  }

  async function saveVault(customPath) {
    const path = (customPath || dom.vaultPathInput.value || state.status.vaultPath || './session.orokv').trim();
    dom.btnVaultSave.disabled = true;
    try {
      const r = await fetch('/v1/orochi/vault/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path })
      });
      const j = await r.json().catch(() => ({ ok: false, error: 'HTTP ' + r.status }));
      if (r.ok && j.ok) {
        const msg = `Saved ${formatInt(j.tokens)} tok · ${formatBytes(j.bytes)} in ${Number(j.sec || 0).toFixed(2)}s`;
        showVaultReceipt(true, msg);
        showToast(msg);
        await pollStatus();
      } else {
        const err = j.error || ('Save failed (HTTP ' + r.status + ')');
        showVaultReceipt(false, err);
        showToast(err);
      }
    } catch (e) {
      const err = 'Vault save error: ' + (e.message || 'unreachable');
      showVaultReceipt(false, err);
      showToast(err);
    } finally {
      dom.btnVaultSave.disabled = false;
    }
  }

  async function loadVault() {
    const path = (dom.vaultPathInput.value || state.status.vaultPath || './session.orokv').trim();
    dom.btnVaultLoad.disabled = true;
    try {
      const r = await fetch('/v1/orochi/vault/load', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path })
      });
      const j = await r.json().catch(() => ({ ok: false, error: 'HTTP ' + r.status }));
      if (r.ok && j.ok) {
        const msg = `Restored ${formatInt(j.tokens)} tok · ${formatBytes(j.bytes)} in ${Number(j.sec || 0).toFixed(2)}s`;
        showVaultReceipt(true, msg);
        showToast(msg);
        await pollStatus();
      } else {
        const err = j.error || ('Restore failed (HTTP ' + r.status + ')');
        showVaultReceipt(false, err);
        showToast(err);
      }
    } catch (e) {
      const err = 'Vault restore error: ' + (e.message || 'unreachable');
      showVaultReceipt(false, err);
      showToast(err);
    } finally {
      dom.btnVaultLoad.disabled = false;
    }
  }

  async function resetEngineSession(clearChat) {
    try {
      let r = await fetch('/api/brain/reset', { method: 'POST' });
      if (r.status === 404) r = await fetch('/api/reset', { method: 'POST' });
      if (r.ok) {
        showVaultReceipt(true, 'KV cache cleared — session reset');
        showToast('Session reset');
      }
    } catch (_) {
      showToast('Session reset locally');
    }
    if (clearChat) {
      const conv = getActiveConversation();
      conv.messages = [];
      conv.title = 'New chat';
      savePersisted();
      renderHistory();
      renderThread();
    }
    await pollStatus();
  }

  /* ---------------- Streaming Chat Completion ---------------- */
  async function sendMessage(overrideText) {
    if (state.streaming) {
      stopStreaming();
      return;
    }

    const prompt = (overrideText !== undefined ? overrideText : dom.composerInput.value).trim();
    if (!prompt) return;

    if (state.view !== 'chat') setView('chat', true);

    const conv = getActiveConversation();
    if (conv.messages.length === 0) {
      conv.title = prompt.replace(/\s+/g, ' ').slice(0, 48);
    }

    conv.messages.push({ id: 'u_' + Date.now(), role: 'user', content: prompt });
    const assistantMsg = {
      id: 'a_' + Date.now(),
      role: 'assistant',
      content: '',
      reasoning: '',
      stats: null,
      error: ''
    };
    conv.messages.push(assistantMsg);

    dom.composerInput.value = '';
    autoResizeTextarea(dom.composerInput);
    savePersisted();
    renderHistory();

    dom.emptyState.hidden = true;
    dom.messageThread.hidden = false;

    const uRow = document.createElement('div');
    uRow.className = 'msg-row is-user';
    uRow.innerHTML = '<div class="msg-user-bubble">' + escapeHtml(prompt) + '</div>';
    dom.messageThread.appendChild(uRow);

    const aRow = buildAssistantDom(assistantMsg, true);
    dom.messageThread.appendChild(aRow);
    scrollToBottom(false);

    state.streaming = true;
    state.abortCtrl = new AbortController();
    updateComposerState();

    const apiMessages = conv.messages.slice(0, -1).map((m) => ({ role: m.role, content: m.content }));
    const payload = {
      model: state.status.model || 'orochi-local',
      stream: true,
      temperature: 0.2,
      max_tokens: 4096,
      enable_thinking: state.thinkOn,
      verify: state.verifyOn,
      messages: apiMessages
    };

    const tStart = performance.now();
    let tFirst = null;
    let chunkCount = 0;
    let reportedTokens = 0;
    let reportedTps = 0;
    let molochInfo = null;
    let rafPending = false;

    const scheduleRender = () => {
      if (rafPending) return;
      rafPending = true;
      requestAnimationFrame(() => {
        rafPending = false;
        updateAssistantRow(aRow, assistantMsg, state.streaming);
        scrollToBottom(true);
      });
    };

    try {
      const resp = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: state.abortCtrl.signal
      });

      if (!resp.ok) {
        const errText = await resp.text().catch(() => '');
        throw new Error(`Engine returned HTTP ${resp.status}${errText ? ': ' + errText.slice(0, 140) : ''}`);
      }

      const contentType = (resp.headers.get('content-type') || '').toLowerCase();

      if (contentType.includes('application/json')) {
        const j = await resp.json();
        tFirst = performance.now();
        const choice = j.choices && j.choices[0];
        const m = choice && choice.message;
        if (m) {
          if (m.reasoning_content) assistantMsg.reasoning = String(m.reasoning_content);
          if (m.content) assistantMsg.content = String(m.content);
        }
        if (j.usage && j.usage.completion_tokens) reportedTokens = Number(j.usage.completion_tokens);
        if (j.timings && j.timings.predicted_per_second) reportedTps = Number(j.timings.predicted_per_second);
        if (j.moloch) molochInfo = j.moloch;
      } else {
        const reader = resp.body.getReader();
        const decoder = new TextDecoder('utf-8');
        let buf = '';

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });

          let nlIdx;
          while ((nlIdx = buf.indexOf('\n')) !== -1) {
            const rawLine = buf.slice(0, nlIdx).trim();
            buf = buf.slice(nlIdx + 1);
            if (!rawLine || rawLine.startsWith(':') || !rawLine.startsWith('data:')) continue;
            const dataStr = rawLine.slice(5).trim();
            if (dataStr === '[DONE]') break;

            let ev;
            try { ev = JSON.parse(dataStr); } catch (_) { continue; }

            const choice = ev.choices && ev.choices[0];
            const delta = choice && choice.delta;
            if (delta) {
              if (typeof delta.reasoning_content === 'string' && delta.reasoning_content.length) {
                if (tFirst === null) tFirst = performance.now();
                assistantMsg.reasoning += delta.reasoning_content;
                chunkCount += 1;
                scheduleRender();
              }
              if (typeof delta.content === 'string' && delta.content.length) {
                if (tFirst === null) tFirst = performance.now();
                assistantMsg.content += delta.content;
                chunkCount += 1;
                scheduleRender();
              }
            }
            if (ev.usage && ev.usage.completion_tokens) reportedTokens = Number(ev.usage.completion_tokens);
            if (ev.timings && ev.timings.predicted_per_second) reportedTps = Number(ev.timings.predicted_per_second);
            if (ev.moloch) molochInfo = ev.moloch;
          }
        }
      }
    } catch (err) {
      if (err && err.name === 'AbortError') {
        if (!assistantMsg.content && !assistantMsg.reasoning) assistantMsg.error = 'Stopped';
      } else {
        assistantMsg.error = (err && err.message) ? err.message : 'Request failed';
      }
    } finally {
      const tEnd = performance.now();
      const ttftSec = tFirst !== null ? Math.max(0.05, (tFirst - tStart) / 1000) : null;
      const genSec = tFirst !== null ? Math.max(0.05, (tEnd - tFirst) / 1000) : Math.max(0.05, (tEnd - tStart) / 1000);
      const estTokens = reportedTokens || chunkCount || Math.max(1, Math.round((assistantMsg.content.length + assistantMsg.reasoning.length) / 4));
      const tps = reportedTps || (estTokens > 0 ? estTokens / genSec : 0);

      if (assistantMsg.content || assistantMsg.reasoning) {
        assistantMsg.stats = {
          tps: Number(tps.toFixed(1)),
          tokens: estTokens,
          ttftSec: ttftSec !== null ? Number(ttftSec.toFixed(2)) : 0,
          verified: Boolean(molochInfo && molochInfo.verified),
          repaired: Boolean(molochInfo && molochInfo.repaired)
        };
      }

      state.streaming = false;
      state.abortCtrl = null;
      updateAssistantRow(aRow, assistantMsg, false);
      updateComposerState();
      savePersisted();
      scrollToBottom(true);
      pollStatus();
    }
  }

  function stopStreaming() {
    if (state.abortCtrl) {
      state.abortCtrl.abort();
      fetch('/api/stop', { method: 'POST' }).catch(() => {});
    }
  }

  /* ---------------- Event Binding ---------------- */
  function bindEvents() {
    dom.btnOpenDrawer.addEventListener('click', openDrawer);
    dom.btnCloseDrawer.addEventListener('click', closeDrawer);
    dom.backdrop.addEventListener('click', closeDrawer);

    dom.btnOpenConnectors.addEventListener('click', () => {
      closeOverflowMenu();
      toggleSourcesPanel();
    });
    dom.btnCloseConnectors.addEventListener('click', closeConnectorsDrawer);
    dom.telRailBackdrop.addEventListener('click', closeConnectorsDrawer);

    // Overflow Popover Menu
    dom.btnTelOverflow.addEventListener('click', (e) => {
      e.stopPropagation();
      toggleOverflowMenu();
    });
    document.addEventListener('click', (e) => {
      if (!dom.telOverflowMenu.hidden && !dom.telOverflowWrap.contains(e.target)) {
        closeOverflowMenu();
      }
    });

    dom.menuSwitchTriage.addEventListener('click', () => setTelemetryTab('triage'));
    dom.menuSwitchExplorer.addEventListener('click', () => setTelemetryTab('explorer'));

    dom.btnTelRefresh.addEventListener('click', () => {
      closeOverflowMenu();
      refreshTelemetryAll();
      showToast('Sources refreshed');
    });

    dom.navItems.forEach((btn) => {
      btn.addEventListener('click', () => setView(btn.dataset.view, true));
    });

    dom.topbarCtxPill.addEventListener('click', () => setView('vault', true));

    dom.btnNewChat.addEventListener('click', () => {
      if (state.streaming) stopStreaming();
      const cur = getActiveConversation();
      if (cur.messages.length > 0) createConversation();
      setView('chat', true);
      renderHistory();
      renderThread();
      dom.composerInput.focus();
    });

    dom.btnQuickSave.addEventListener('click', () => saveVault());
    dom.btnClearChat.addEventListener('click', () => {
      if (state.streaming) stopStreaming();
      resetEngineSession(true);
    });

    // PII Masking toggle inside ··· menu
    dom.btnTelPii.addEventListener('click', async () => {
      const cur = Boolean(state.telemetry.summary.mask_pii_enabled !== undefined
        ? state.telemetry.summary.mask_pii_enabled
        : state.telemetry.summary.pii_mask_enabled);
      const next = !cur;
      state.telemetry.summary.mask_pii_enabled = next;
      state.telemetry.summary.pii_mask_enabled = next;
      renderTelemetryStripAndRail();
      try {
        await fetch('/api/telemetry/settings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ mask_pii: next, mask_pii_enabled: next })
        });
        showToast(next ? 'PII Masking enabled' : 'PII Masking disabled');
        if (state.telemetry.tab === 'explorer') loadExplorerTab(state.telemetry.expTab);
      } catch (_) {
        showToast('Could not update PII Masking');
      }
    });

    // Clear Telemetry inside ··· menu
    dom.btnTelClear.addEventListener('click', async () => {
      closeOverflowMenu();
      if (state.telemetry.triage.running) await stopTelemetryTriage();
      try {
        await fetch('/api/telemetry/clear', { method: 'POST' });
        state.telemetry.selectedTraceId = '';
        state.telemetry.selectedTraceDetail = null;
        state.telemetry.clusters = [];
        state.telemetry.traces = [];
        state.telemetry.metrics = [];
        state.telemetry.alerts = [];
        state.telemetry.detected = { clusters: [], traces: [], alerts: [], loaded: true };
        state.telemetry.summary.connectors = null;
        resetTriageDisplay();
        renderDetectedIssues();
        renderClustersList();
        renderTracesList();
        renderMetricsTable();
        renderAlertsList();
        await refreshTelemetrySummary();
        showToast('Telemetry cleared');
      } catch (_) {
        showToast('Failed to clear telemetry');
      }
    });

    // Telemetry Tabs & Explorer Subtabs
    dom.telTabBtns.forEach((btn) => {
      btn.addEventListener('click', () => setTelemetryTab(btn.dataset.telTab));
    });
    dom.telSubtabBtns.forEach((btn) => {
      btn.addEventListener('click', () => setExplorerSubtab(btn.dataset.expTab));
    });

    // Explorer severity & search filters
    dom.telSevFilters.addEventListener('click', (e) => {
      const chip = e.target.closest('[data-sev]');
      if (!chip) return;
      state.telemetry.sevFilter = chip.dataset.sev;
      dom.telSevFilters.querySelectorAll('.sev-chip').forEach((p) => p.classList.toggle('is-active', p === chip));
      loadExplorerTab('clusters');
    });

    let searchDebounce = null;
    dom.telClusterSearch.addEventListener('input', () => {
      state.telemetry.clusterQuery = dom.telClusterSearch.value.trim();
      if (searchDebounce) clearTimeout(searchDebounce);
      searchDebounce = setTimeout(() => loadExplorerTab('clusters'), 200);
    });

    // Telemetry Pill Composer
    dom.telComposerInput.addEventListener('input', () => {
      autoResizeTextarea(dom.telComposerInput);
      updateTriageComposerState();
    });
    dom.telComposerInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        if (!state.telemetry.triage.running && dom.telComposerInput.value.trim()) startTelemetryTriage();
      }
    });
    dom.btnTelSend.addEventListener('click', () => {
      if (state.telemetry.triage.running) stopTelemetryTriage();
      else startTelemetryTriage();
    });

    // Copy SHA-256 Receipt, Copy RCA, New Question
    dom.btnCopyReceipt.addEventListener('click', () => {
      const full = dom.btnCopyReceipt.dataset.fullHash || state.telemetry.triage.receiptSha || state.telemetry.triage.evidenceSha;
      if (full) copyToClipboard(full, dom.btnCopyReceipt, 'Copied');
    });
    dom.btnCopyRca.addEventListener('click', () => {
      if (state.telemetry.triage.rightAnswer) {
        copyToClipboard(state.telemetry.triage.rightAnswer, dom.btnCopyRca, 'Copied');
      }
    });
    dom.btnTriageNew.addEventListener('click', resetTriageDisplay);
    dom.btnBrowseExplorer.addEventListener('click', () => {
      const sum = state.telemetry.summary;
      if (Number(sum.clusters || 0) === 0 && Number(sum.failing_traces || sum.traces || 0) > 0) {
        state.telemetry.expTab = 'traces';
      }
      setTelemetryTab('explorer');
    });

    // Drawers close
    dom.btnCloseConnectorModal.addEventListener('click', closeConnectorModal);
    dom.connectorBackdrop.addEventListener('click', closeConnectorModal);
    dom.btnCloseEvidence.addEventListener('click', closeEvidenceDrawer);
    dom.evidenceBackdrop.addEventListener('click', closeEvidenceDrawer);
    dom.btnCopyEvidence.addEventListener('click', () => {
      if (state.telemetry.evidenceRawText) {
        copyToClipboard(state.telemetry.evidenceRawText, dom.btnCopyEvidence, 'Copied');
      }
    });

    // History clicks & deletes
    dom.historyList.addEventListener('click', (e) => {
      const delBtn = e.target.closest('[data-del-conv]');
      if (delBtn) {
        e.stopPropagation();
        const id = delBtn.dataset.delConv;
        state.conversations = state.conversations.filter((c) => c.id !== id);
        if (state.activeId === id) {
          state.activeId = state.conversations[0] ? state.conversations[0].id : null;
          if (!state.activeId) createConversation();
        }
        savePersisted();
        renderHistory();
        renderThread();
        return;
      }
      const item = e.target.closest('[data-conv-id]');
      if (item) {
        if (state.streaming) stopStreaming();
        state.activeId = item.dataset.convId;
        savePersisted();
        setView('chat', true);
        renderHistory();
        renderThread();
      }
    });

    // Chat Starters & Composer
    dom.emptyState.addEventListener('click', (e) => {
      const btn = e.target.closest('.starter-btn');
      if (btn && btn.dataset.prompt) sendMessage(btn.dataset.prompt);
    });

    dom.composerInput.addEventListener('input', () => {
      autoResizeTextarea(dom.composerInput);
      updateComposerState();
    });
    dom.composerInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        if (!state.streaming && dom.composerInput.value.trim()) sendMessage();
      }
    });
    dom.toggleThink.addEventListener('click', () => {
      state.thinkOn = !state.thinkOn;
      savePersisted();
      updateComposerState();
    });
    dom.toggleVerify.addEventListener('click', () => {
      state.verifyOn = !state.verifyOn;
      savePersisted();
      updateComposerState();
    });
    dom.btnSend.addEventListener('click', () => {
      if (state.streaming) stopStreaming();
      else sendMessage();
    });

    // Vault & Engine actions
    dom.vaultPathInput.addEventListener('input', () => {
      dom.vaultPathInput.dataset.userEdited = '1';
    });
    dom.btnVaultSave.addEventListener('click', () => saveVault());
    dom.btnVaultLoad.addEventListener('click', () => loadVault());
    dom.btnVaultReset.addEventListener('click', () => resetEngineSession(false));
    dom.btnCopyBaseUrl.addEventListener('click', () => {
      copyToClipboard(dom.engBaseUrl.textContent, dom.btnCopyBaseUrl, 'Copied');
    });

    // Delegated Clicks (Citations, Connectors, SRE Starters, Trace Selection, Copy/Download)
    document.addEventListener('click', (e) => {
      const citeLine = e.target.closest('[data-cite-source]');
      if (citeLine) {
        openLineEvidence(citeLine.dataset.citeSource, citeLine.dataset.citeLine);
        return;
      }
      const citeTrace = e.target.closest('[data-cite-trace]');
      if (citeTrace) {
        openTraceEvidence(citeTrace.dataset.citeTrace);
        return;
      }
      const selectTr = e.target.closest('[data-select-trace]');
      if (selectTr) {
        selectTrace(selectTr.dataset.selectTrace);
        return;
      }
      const srePrompt = e.target.closest('[data-sre-prompt]');
      if (srePrompt) {
        startTelemetryTriage(decodeURIComponent(srePrompt.dataset.srePrompt));
        return;
      }
      const openSources = e.target.closest('[data-open-sources]');
      if (openSources) {
        closeOverflowMenu();
        if (window.innerWidth < 1040) {
          dom.telBody.classList.add('connectors-open');
        } else if (dom.telBody.classList.contains('sources-collapsed')) {
          dom.telBody.classList.remove('sources-collapsed');
        } else {
          openConnectorModal('raw');
        }
        return;
      }
      const connOpen = e.target.closest('[data-conn-open]');
      if (connOpen) {
        openConnectorModal(connOpen.dataset.connOpen);
        return;
      }
      const copyCodeBtn = e.target.closest('[data-code-copy]');
      if (copyCodeBtn) {
        copyToClipboard(decodeURIComponent(copyCodeBtn.dataset.codeCopy), copyCodeBtn, 'Copied');
        return;
      }
      const dlBtn = e.target.closest('[data-code-dl]');
      if (dlBtn) {
        const code = decodeURIComponent(dlBtn.dataset.codeDl);
        const fname = decodeURIComponent(dlBtn.dataset.codeFile || 'snippet.txt');
        downloadCodeFile(fname, code);
        showToast('Downloaded ' + fname);
        return;
      }
      const copyTextBtn = e.target.closest('[data-copy-text]');
      if (copyTextBtn) {
        copyToClipboard(decodeURIComponent(copyTextBtn.dataset.copyText), copyTextBtn, 'Copied');
      }
    });

    window.addEventListener('resize', () => {
      if (state.view === 'telemetry') renderStatusUI();
    });

    // Global Keyboard Shortcuts
    document.addEventListener('keydown', (e) => {
      const mod = e.metaKey || e.ctrlKey;
      if (mod && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        dom.btnNewChat.click();
      } else if (mod && e.key === '1') {
        e.preventDefault();
        setView('telemetry', true);
      } else if (mod && e.key === '2') {
        e.preventDefault();
        setView('chat', true);
      } else if (mod && e.key === '3') {
        e.preventDefault();
        setView('vault', true);
      } else if (mod && e.key === '4') {
        e.preventDefault();
        setView('models', true);
      } else if (mod && e.key === '5') {
        e.preventDefault();
        setView('engine', true);
      } else if (e.key === 'Escape') {
        closeDrawer();
        closeOverflowMenu();
        closeConnectorsDrawer();
        closeConnectorModal();
        closeEvidenceDrawer();
      }
    });
  }

  /* ---------------- Boot ---------------- */
  function boot() {
    loadPersisted();
    getActiveConversation();
    renderModelsPresets();
    renderDetectedIssues();
    renderHistory();
    renderThread();
    renderTelemetryStripAndRail();
    renderTriageView();
    updateComposerState();
    updateTriageComposerState();
    renderStatusUI();
    bindEvents();
    pollStatus();
    setInterval(() => {
      if (!state.streaming && !document.hidden) {
        pollStatus();
        if (state.view === 'telemetry' && !state.telemetry.triage.running) {
          refreshTelemetrySummary();
        }
      }
    }, 15000);
  }

  boot();
})();
