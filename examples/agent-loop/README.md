# OROCHI Autonomous Agent Loop & Vibe-Coding Suite

Zero-dependency local coding agent, model-evaluation loop, and ad-demo replay generator built for **OROCHI** (and any OpenAI-compatible server).

## Why This Exists

Single-turn benchmarks don't show how a local model performs in a real engineering loop. `orochi_loop.py` measures what actually matters:

1. **Multi-turn autonomous problem solving** (`list_files`, `read_file`, `edit_file`, `write_file`, `run_tests`, `finish`) until real unit tests go 100% green.
2. **Real Prefix KV Cache Reuse** across growing 1K–6K+ token agent histories (showing why turns 2–N stay snappy instead of re-prefilling from scratch).
3. **Sustained Decode Speed & Active VRAM** across every turn.
4. **Automatic Demo Replay Export** (`loop_report.json` + interactive dark-mode `demo_replay.html`).

---

## Quick Start (2 Commands)

### 1. Start OROCHI on any model
```bash
orochi run google/gemma-4-31B-it --ctx 8192 --port 8080
# or on an 8 GB GPU:
orochi run Qwen/Qwen3.8-27B --ctx 8192 --port 8080
```

### 2. Run an autonomous loop scenario
```bash
# Scenario A: Fix 6 real bugs across 3 files until all 18/18 tests pass
python3 orochi_loop.py --scenario fix-repo --url http://127.0.0.1:8080

# Scenario B: Greenfield vibe-coding — build ttl_cache.py from SPEC.md until 14/14 tests pass
python3 orochi_loop.py --scenario vibe-build --url http://127.0.0.1:8080

# Scenario C: Point at your own repo for local vibe coding
python3 orochi_loop.py --workspace /path/to/repo --goal "Fix all failing tests" --test-cmd "pytest -v"
```

After every run, inspect:
- `out/loop_report.json` — full raw per-turn telemetry & transcript
- `out/demo_replay.html` — interactive dark-mode HUD replay (ready to screen-record for demos)
