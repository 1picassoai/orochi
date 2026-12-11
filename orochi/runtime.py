#!/usr/bin/env python3
"""OROCHI Open-Shell Runtime Loader — thin ctypes wrapper around the precompiled native OROCHI binary."""
import ctypes
import json
import os
import time
from tokenizers import Tokenizer

CACHE_DIR = os.environ.get("OROCHI_CACHE_DIR", "./orochi_cache")
LIB_PATH  = os.environ.get("OROCHI_LIB_PATH", "./liborochi.so")

SLOT_FULL = {
    "self_attn.q_proj": 0, "self_attn.k_proj": 1, "self_attn.v_proj": 2, "self_attn.o_proj": 3,
    "mlp.gate_proj": 4, "mlp.up_proj": 5, "mlp.down_proj": 6,
}
SLOT_DELTA = {
    "linear_attn.in_proj_qkv": 0, "linear_attn.in_proj_z": 1, "linear_attn.out_proj": 2,
    "mlp.gate_proj": 3, "mlp.up_proj": 4, "mlp.down_proj": 5,
}
MISC_MAP = {
    "input_layernorm.weight": 0,
    "post_attention_layernorm.weight": 1,
    "self_attn.q_norm.weight": 2,
    "self_attn.k_norm.weight": 3,
    "linear_attn.conv1d.weight": 4,
    "linear_attn.A_log": 5,
    "linear_attn.dt_bias": 6,
    "linear_attn.in_proj_a.weight": 7,
    "linear_attn.in_proj_b.weight": 8,
    "linear_attn.norm.weight": 9,
}


def find_tokenizer_json():
    # Check local cache first, then HuggingFace hub cache (zero transformers import!)
    local = os.path.join(CACHE_DIR, "tokenizer.json")
    if os.path.exists(local):
        return local
    hf_root = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots")
    if os.path.isdir(hf_root):
        for snap in os.listdir(hf_root):
            p = os.path.join(hf_root, snap, "tokenizer.json")
            if os.path.exists(p):
                return p
    raise FileNotFoundError("tokenizer.json not found in cache!")


class JitEngine:
    def __init__(self, max_ctx: int = 4096):
        t0 = time.perf_counter()
        self.lib = ctypes.CDLL(LIB_PATH)
        self._setup_abi()

        slab_path = os.path.join(CACHE_DIR, "qwen38_27b.slab")
        host_path = os.path.join(CACHE_DIR, "qwen38_27b.host_slab")
        misc_path = os.path.join(CACHE_DIR, "qwen38_27b.misc.bin")
        emb_path  = os.path.join(CACHE_DIR, "qwen38_27b.embed.bin")
        meta = json.load(open(os.path.join(CACHE_DIR, "qwen38_27b.meta.json")))
        misc_idx = json.load(open(os.path.join(CACHE_DIR, "qwen38_27b.misc.json")))

        host_groups = meta.get("host_groups") or []
        max_grp = max((g["size"] for g in host_groups), default=0)
        h_arg = host_path.encode() if (host_groups and os.path.exists(host_path)) else b""

        rc = self.lib.jit_engine_create(
            slab_path.encode(), h_arg, misc_path.encode(), emb_path.encode(),
            int(max_ctx), int(max_grp),
        )
        assert rc == 0, f"jit_engine_create failed: rc={rc}"

        # Bind all VRAM matrices
        for m in meta["matrices"]:
            path = m["path"]
            if path == "lm_head":
                li, slot = -1, 0
            else:
                parts = path.split(".")
                li = int(parts[2])
                sub = ".".join(parts[3:])
                slot = SLOT_FULL[sub] if (li % 4 == 3) else SLOT_DELTA[sub]
            rc = self.lib.jit_engine_bind_vram_matrix(
                li, slot, m["M"], m["K"], m["bits"],
                m["off_codes"], m.get("off_hi", 0), m["off_scales"],
                m["off_optr"], m["off_oent"], m.get("off_lut", 0),
                m["bytes"], m["raw_bytes"], m["outliers"],
            )
            assert rc == 0, f"bind_vram failed for {path}"

        # Bind host-tier weight groups
        for g in host_groups:
            li = int(g["owner"].split(".")[2])
            gi = self.lib.jit_engine_add_host_group(li, g["offset"], g["size"])
            for m in g["matrices"]:
                sub = ".".join(m["path"].split(".")[3:])
                slot = SLOT_FULL[sub] if (li % 4 == 3) else SLOT_DELTA[sub]
                rc = self.lib.jit_engine_bind_host_matrix(
                    gi, li, slot, m["M"], m["K"], m["bits"],
                    m["off_codes"], m["off_scales"], m["off_optr"], m["off_oent"],
                    m["bytes"], m["raw_bytes"], m["outliers"],
                )
                assert rc == 0, f"bind_host failed for {m['path']}"

        # Bind optional host-compute weight groups
        cpu_mats = meta.get("cpu_matrices") or []
        cpu_path = os.path.join(CACHE_DIR, "qwen38_27b.cpu_q4.bin")
        if cpu_mats and os.path.exists(cpu_path):
            assert self.lib.jit_engine_load_cpu_slab(cpu_path.encode()) == 0, "load_cpu_slab failed!"
            for m in cpu_mats:
                li = int(m["path"].split(".")[2])
                assert self.lib.jit_engine_bind_cpu_matrix(li, m["M"], m["K"], m["offset"]) == 0, f"bind_cpu failed for {m['path']}"

        # Bind layer metadata tensors
        for k, info in misc_idx.items():
            if k == "model.norm.weight":
                assert self.lib.jit_engine_bind_misc(-1, 0, info["offset"]) == 0
            else:
                parts = k.split(".")
                li = int(parts[2])
                sub = ".".join(parts[3:])
                assert self.lib.jit_engine_bind_misc(li, MISC_MAP[sub], info["offset"]) == 0

        assert self.lib.jit_engine_finalize() == 0, "jit_engine_finalize failed!"

        self.tok = Tokenizer.from_file(find_tokenizer_json())
        self.eos_ids = {self.tok.token_to_id("<|im_end|>"), self.tok.token_to_id("<|endoftext|>")}
        self.eos_ids.discard(None)
        self.max_ctx = max_ctx
        self.meta = meta

        used_b, tot_b = self.vram_info()
        print(
            f"[PURE-CUDA ENGINE READY] ZERO PyTorch! Boot={time.perf_counter()-t0:.2f}s | "
            f"MAX_CTX={max_ctx} | VRAM={used_b/(1024**3):.3f}/{tot_b/(1024**3):.3f} GiB "
            f"(FREE={(tot_b-used_b)/(1024**2):.1f} MiB)",
            flush=True,
        )

    def _setup_abi(self):
        L = self.lib
        L.jit_engine_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_size_t]
        L.jit_engine_create.restype = ctypes.c_int
        L.jit_engine_bind_vram_matrix.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ]
        L.jit_engine_bind_vram_matrix.restype = ctypes.c_int
        L.jit_engine_add_host_group.argtypes = [ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t]
        L.jit_engine_add_host_group.restype = ctypes.c_int
        L.jit_engine_bind_host_matrix.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ]
        L.jit_engine_bind_host_matrix.restype = ctypes.c_int
        L.jit_engine_load_cpu_slab.argtypes = [ctypes.c_char_p]
        L.jit_engine_load_cpu_slab.restype = ctypes.c_int
        L.jit_engine_bind_cpu_matrix.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_size_t]
        L.jit_engine_bind_cpu_matrix.restype = ctypes.c_int
        L.jit_engine_bind_misc.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_size_t]
        L.jit_engine_bind_misc.restype = ctypes.c_int
        L.jit_engine_finalize.argtypes = []; L.jit_engine_finalize.restype = ctypes.c_int
        L.jit_engine_reset.argtypes = []
        L.jit_engine_set_sink_keep.argtypes = [ctypes.c_int]
        L.jit_engine_step.argtypes = [ctypes.c_int32, ctypes.c_int]; L.jit_engine_step.restype = ctypes.c_int
        L.jit_engine_prefill_chunk.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int]
        L.jit_engine_prefill_chunk.restype = ctypes.c_int
        L.jit_engine_logits_nll.argtypes = [ctypes.c_int32]; L.jit_engine_logits_nll.restype = ctypes.c_float
        L.jit_engine_vram_info.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]

    def vram_info(self):
        u, t = ctypes.c_size_t(0), ctypes.c_size_t(0)
        self.lib.jit_engine_vram_info(ctypes.byref(u), ctypes.byref(t))
        return u.value, t.value

    def format_chat(self, user_prompt: str, system_prompt: str = "You are an expert systems programmer.", thinking: bool = False) -> str:
        # Exact Qwen3.5/3.8 ChatML template (zero transformers dependency!)
        s = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
        if not thinking:
            s += "<think>\n\n</think>\n\n"
        else:
            s += "<think>\n"
        return s

    def encode(self, text: str):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        s = self.tok.decode(ids, skip_special_tokens=False)
        for sp in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
            s = s.replace(sp, "")
        return s

    def reset(self):
        self.lib.jit_engine_reset()

    def set_sink_keep(self, n_sink: int):
        self.lib.jit_engine_set_sink_keep(int(n_sink))

    def step(self, tok_id: int, compute_logits: bool = True) -> int:
        return self.lib.jit_engine_step(int(tok_id), 1 if compute_logits else 0)

    def decode_step(self, tok_id: int) -> int:
        return self.lib.jit_engine_step(int(tok_id), 2)

    def prefill_chunk(self, ids, sample_last: bool = False) -> int:
        arr = (ctypes.c_int32 * len(ids))(*ids)
        return self.lib.jit_engine_prefill_chunk(arr, len(ids), 2 if sample_last else 0)

    def logits_nll(self, target_id: int) -> float:
        return float(self.lib.jit_engine_logits_nll(int(target_id)))
