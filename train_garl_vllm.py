#!/usr/bin/env python3
"""Optimized single-GPU GARL trainer using vLLM rollouts + batched learner.

Implements Commitment Tuning / GARL (Lin & Ie, arXiv:2604.25907v4) for
Qwen/Qwen3-0.6B on FinQA cold-start (Q/A pairs only, no task prompt).

Optimizations vs initial vLLM prototype (benchmarked at 952.8s/step on L4):
  1. Flat packed completion-only lm_head + fp32 CE (no per-row Python loop).
  2. Batched fp32 grad accumulation flush every `--flush-every` micro-batches
     with unscaled micro-batch losses (eliminates ~80k kernel launches/step and
     prevents bf16 accumulation underflow; divides by bs*M in fp32 on CPU).
  3. Optional `--no-grad-ckpt` (default off when `--mb-max-tokens <= 4096`) to
     skip recomputing the full transformer forward inside backward.
  4. Optional `--score-backend vllm` using prefix-cached `prompt_logprobs=0`
     on the short canonical suffix (or `torch` for exact learner parity).
  5. `--q-list 0,0.5,0.75,1.0` runs multiple q values sequentially in one VM
     session, restoring the initial fp32 snapshot & resetting AdamW between runs
     to save ~5.5 min of pip install + vLLM compile per extra q.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

FINQA_BASE_URL = "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset"
MAX_CHARS_FINQA = 8000
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", flags=re.DOTALL)


# ---------------------------------------------------------------------------
# Dependency & hardware checks
# ---------------------------------------------------------------------------

def ensure_packages() -> None:
    need = []
    try:
        import transformers
        maj, mn = [int(x) for x in transformers.__version__.split(".")[:2]]
        if (maj, mn) < (4, 51):
            need.append("transformers>=4.51.0")
    except Exception:
        need.append("transformers>=4.51.0")

    try:
        import vllm  # noqa: F401
    except Exception:
        need.append("vllm")

    if not need:
        return

    print(f"[setup] Installing missing packages: {need}", flush=True)
    t0 = time.perf_counter()
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *need])
    print(f"[setup] Install finished in {time.perf_counter() - t0:.1f}s", flush=True)


def check_gpu(require_gpu: str | None, allow_t4: bool = False) -> tuple[str, float]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required but torch.cuda.is_available() is False.")
    name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    print(
        f"[gpu] device={name} | vram={vram_gb:.2f} GB | "
        f"cc={props.major}.{props.minor} | bf16={torch.cuda.is_bf16_supported()} | "
        f"torch={torch.__version__} | cuda={torch.version.cuda}",
        flush=True,
    )
    if require_gpu and require_gpu.lower() not in name.lower():
        raise RuntimeError(f"Aborting: expected GPU matching '{require_gpu}', got '{name}'.")
    if "t4" in name.lower() and not allow_t4:
        raise RuntimeError(f"Aborting: unexpected T4 ({vram_gb:.1f} GB) on training run.")
    return name, vram_gb


# ---------------------------------------------------------------------------
# GARL math (Algorithm 1 + Section E.4, strictly in float64 log-space)
# ---------------------------------------------------------------------------

def garl_coefficients_logspace(
    log_w: Any,
    q: float,
    log_w_floor: float = -1e4,
) -> dict[str, Any]:
    import torch

    if not (0.0 <= q <= 1.0):
        raise ValueError(f"q must be in [0, 1], got {q}")
    lw = log_w.detach().to(torch.float64)
    if lw.ndim != 1 or lw.shape[0] < 2:
        raise ValueError(f"log_w must be 1D with M >= 2, got {tuple(lw.shape)}")
    if torch.isnan(lw).any():
        raise FloatingPointError(f"NaN in log_w: {lw}")

    M = lw.shape[0]
    num_neg_inf = int(torch.isinf(lw).sum().item())
    lw_safe = torch.where(torch.isneginf(lw), torch.full_like(lw, log_w_floor), lw)
    lw_safe = lw_safe.clamp(min=log_w_floor, max=0.0)

    log_M = math.log(M)
    log_M_minus_1 = math.log(M - 1)
    log_scale = q * log_M

    log_w_bar = torch.logsumexp(lw_safe, dim=0) - log_M
    eye = torch.eye(M, dtype=torch.bool, device=lw_safe.device)
    lw_mat = lw_safe.unsqueeze(0).expand(M, M).masked_fill(eye, float("-inf"))
    log_w_not_m = torch.logsumexp(lw_mat, dim=1) - log_M_minus_1

    log_ratio_scaled = (lw_safe - q * log_w_bar - log_scale).clamp(max=0.0)
    log_loo_scaled = ((1.0 - q) * log_w_not_m - log_scale).clamp(max=0.0)

    coeff_pathwise = torch.exp(log_ratio_scaled)
    coeff_score = coeff_pathwise - torch.exp(log_loo_scaled)
    if not torch.isfinite(coeff_pathwise).all() or not torch.isfinite(coeff_score).all():
        raise FloatingPointError("Non-finite GARL coefficients.")

    return {
        "coeff_score": coeff_score,
        "coeff_pathwise": coeff_pathwise,
        "log_w_bar": float(log_w_bar.item()),
        "log_w_min": float(lw_safe.min().item()),
        "log_w_max": float(lw_safe.max().item()),
        "num_neg_inf": num_neg_inf,
    }


def run_garl_numerical_checks() -> None:
    import torch

    w = torch.tensor([0.02, 0.15, 0.08, 0.40], dtype=torch.float64)
    lw = torch.log(w)
    M = len(w)
    for q in (0.0, 0.25, 0.5, 0.75, 1.0):
        res = garl_coefficients_logspace(lw, q)
        w_bar = w.mean()
        w_not_m = torch.tensor([(w.sum() - w[i]) / (M - 1) for i in range(M)], dtype=torch.float64)
        ref_path = (w / (w_bar ** q)) / (M ** q)
        ref_score = (w / (w_bar ** q) - w_not_m ** (1.0 - q)) / (M ** q)
        assert float((res["coeff_pathwise"] - ref_path).abs().max()) < 1e-12
        assert float((res["coeff_score"] - ref_score).abs().max()) < 1e-12
    for case in (
        torch.tensor([-500.0, -501.0, -502.0, -500.5], dtype=torch.float64),
        torch.tensor([-10.0, -200.0, -200.0, -200.0], dtype=torch.float64),
        torch.tensor([float("-inf")] * 4, dtype=torch.float64),
    ):
        for q in (0.0, 0.5, 0.75, 1.0):
            res = garl_coefficients_logspace(case, q)
            assert torch.isfinite(res["coeff_pathwise"]).all() and torch.isfinite(res["coeff_score"]).all()
            assert float(res["coeff_pathwise"].min()) >= 0.0 and float(res["coeff_pathwise"].max()) <= 1.0 + 1e-12
            assert float(res["coeff_score"].min()) >= -1.0 - 1e-12 and float(res["coeff_score"].max()) <= 1.0 + 1e-12
    print("[check] GARL float64 log-space unit checks PASSED.", flush=True)


# ---------------------------------------------------------------------------
# FinQA loading, chat template, answer extraction
# ---------------------------------------------------------------------------

def linearize_finqa(ex: dict[str, Any]) -> str:
    pre = "pre_text:\n" + "\n".join(f"row {i+1}: {s}" for i, s in enumerate(ex["pre_text"]))
    tbl = "table:\n" + "\n".join(f"row {i+1}: " + " | ".join(r) for i, r in enumerate(ex["table"]))
    post = "post_text:\n" + repr(ex["post_text"])
    q = "question:\n" + ex["qa"]["question"]
    return f"{pre}\n\n{tbl}\n\n{post}\n\n{q}"


def load_finqa_split(split: str, cache_dir: Path) -> list[dict[str, str]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    local = cache_dir / f"{split}.json"
    if not local.exists():
        url = f"{FINQA_BASE_URL}/{split}.json"
        print(f"[data] Downloading {url} ...", flush=True)
        local.write_bytes(urllib.request.urlopen(url, timeout=30).read())
    raw = json.loads(local.read_text(encoding="utf-8"))
    items = []
    for ex in raw:
        text = linearize_finqa(ex)
        if len(text) < MAX_CHARS_FINQA:
            items.append(
                {
                    "id": str(ex.get("id", "")),
                    "example": text,
                    "answer": str(ex["qa"]["answer"]),
                }
            )
    return items


def apply_answer_noise(
    train_items: list[dict[str, str]],
    noise_frac: float,
    seed: int,
) -> tuple[list[dict[str, str]], int]:
    if noise_frac <= 0.0:
        return train_items, 0
    rng = random.Random(seed + 10007)
    n = len(train_items)
    k = int(round(noise_frac * n))
    idxs = rng.sample(range(n), k)
    out = [dict(x) for x in train_items]
    for i in idxs:
        j = rng.randrange(n - 1)
        if j >= i:
            j += 1
        out[i]["answer"] = train_items[j]["answer"]
    return out, k


def build_prompt_text(tokenizer: Any, example_text: str) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": example_text},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )


def extract_answer_after_think(text: str) -> str | None:
    idx = text.rfind("</think>")
    if idx == -1:
        return None
    matches = ANSWER_RE.findall(text[idx + len("</think>"):])
    return matches[-1] if matches else None


# ---------------------------------------------------------------------------
# vLLM in-process weight sync
# ---------------------------------------------------------------------------

def get_vllm_model(llm: Any) -> Any:
    eng = llm.llm_engine
    if hasattr(eng, "model_executor") and hasattr(eng.model_executor, "driver_worker"):
        return eng.model_executor.driver_worker.model_runner.model
    if hasattr(eng, "engine_core"):
        ec = eng.engine_core
        core = getattr(ec, "engine_core", ec)
        ex = getattr(core, "model_executor", None)
        if ex is not None and hasattr(ex, "driver_worker"):
            return ex.driver_worker.model_runner.model
    raise RuntimeError(f"Could not locate in-process vLLM model. engine attrs={dir(eng)}")


def sync_weights_to_vllm(llm: Any, hf_model: Any, verify: bool = False) -> float:
    import torch

    t0 = time.perf_counter()
    vllm_model = get_vllm_model(llm)
    vllm_model.load_weights(weights=[(name, p.detach()) for name, p in hf_model.named_parameters()])
    if hasattr(llm, "reset_prefix_cache"):
        llm.reset_prefix_cache()
    elif hasattr(llm.llm_engine, "reset_prefix_cache"):
        llm.llm_engine.reset_prefix_cache()

    if verify:
        inner = getattr(vllm_model, "model", vllm_model)
        de = float((hf_model.model.embed_tokens.weight.detach().float() - inner.embed_tokens.weight.detach().float()).abs().max().item())
        dd = float((hf_model.model.layers[0].mlp.down_proj.weight.detach().float() - inner.layers[0].mlp.down_proj.weight.detach().float()).abs().max().item())
        assert de == 0.0 and dd == 0.0, f"vLLM sync mismatch: embed={de}, l0.down_proj={dd}"
        print(f"[sync] Verified exact vLLM sync (embed diff={de}, l0.down_proj diff={dd})", flush=True)

    torch.cuda.synchronize()
    return time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Fast suffix-only scoring & packed completion-only backward
# ---------------------------------------------------------------------------

def score_suffix_torch(
    model: Any,
    records: list[dict[str, Any]],
    pad_id: int,
    device: str,
    max_tokens: int,
    max_bs: int,
) -> list[float]:
    """Exact PyTorch no_grad log p(y* | x, z), projecting lm_head ONLY on suffix tokens (~10/row)."""
    import torch
    import torch.nn.functional as F

    out_lw = [0.0] * len(records)
    mbs = dynamic_microbatches(list(enumerate(records)), max_tokens, max_bs)
    model.eval()
    with torch.no_grad():
        for mb in mbs:
            B = len(mb)
            max_len = max(len(r["full"]) for _, r in mb)
            inp = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((B, max_len), dtype=torch.long, device=device)
            for b, (_, r) in enumerate(mb):
                L = len(r["full"])
                inp[b, :L] = torch.tensor(r["full"], dtype=torch.long, device=device)
                am[b, :L] = 1
            hidden = model.model(input_ids=inp, attention_mask=am).last_hidden_state
            h_parts = []
            t_parts = []
            counts = []
            for b, (_, r) in enumerate(mb):
                st = r["p_len"] + r["z_len"]
                sl = r["s_len"]
                h_parts.append(hidden[b, st - 1 : st + sl - 1, :])
                t_parts.append(inp[b, st : st + sl])
                counts.append(sl)
            H = torch.cat(h_parts, dim=0)
            T = torch.cat(t_parts, dim=0)
            logits = model.lm_head(H).float()
            lps = -F.cross_entropy(logits, T, reduction="none")
            offset = 0
            for (orig_idx, _), sl in zip(mb, counts):
                out_lw[orig_idx] = float(lps[offset : offset + sl].sum().item())
                offset += sl
    return out_lw


def score_suffix_vllm(
    llm: Any,
    SamplingParams: Any,
    TokensPrompt: Any,
    records: list[dict[str, Any]],
) -> list[float]:
    """Prefix-cached vLLM prompt_logprobs=0 scoring for the short canonical suffix."""
    prompts = [TokensPrompt(prompt_token_ids=r["full"]) for r in records]
    sp = SamplingParams(
        max_tokens=1,
        temperature=0.0,
        prompt_logprobs=0,
        skip_special_tokens=False,
    )
    outputs = llm.generate(prompts, sp, use_tqdm=False)
    out_lw = []
    for r, req in zip(records, outputs):
        plps = req.prompt_logprobs
        st = r["p_len"] + r["z_len"]
        end = st + r["s_len"]
        full = r["full"]
        total = 0.0
        for pos in range(st, end):
            entry = plps[pos]
            if entry is None:
                total = float("-inf")
                break
            tid = full[pos]
            lp_obj = entry.get(tid)
            if lp_obj is None:
                # Fallback if dict wraps logprob under different key
                total = float("-inf")
                break
            total += float(lp_obj.logprob if hasattr(lp_obj, "logprob") else lp_obj)
        out_lw.append(total)
    return out_lw


def packed_backward_mb(
    model: Any,
    records: list[dict[str, Any]],
    coeffs: list[tuple[float, float]],
    pad_id: int,
    device: str,
    lm_chunk_size: int = 1024,
) -> float:
    """Single forward + packed chunked lm_head + CE backward (unscaled sum of GARL losses).

    Unscaled micro-batch losses keep bf16 gradients away from underflow; caller
    divides the accumulated fp32 gradients by (batch_size * rollouts) on CPU.
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as _ckpt

    B = len(records)
    max_len = max(len(r["full"]) for r in records)
    inp = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
    am = torch.zeros((B, max_len), dtype=torch.long, device=device)
    for b, r in enumerate(records):
        L = len(r["full"])
        inp[b, :L] = torch.tensor(r["full"], dtype=torch.long, device=device)
        am[b, :L] = 1

    hidden = model.model(input_ids=inp, attention_mask=am).last_hidden_state

    # Pack all completion + suffix hidden states & targets into flat tensors.
    h_parts = []
    t_parts = []
    w_parts = []
    for b, r in enumerate(records):
        p_len = r["p_len"]
        z_len = r["z_len"]
        s_len = r["s_len"]
        cs, cp = coeffs[b]
        if z_len > 0:
            h_parts.append(hidden[b, p_len - 1 : p_len + z_len - 1, :])
            t_parts.append(inp[b, p_len : p_len + z_len])
            w_parts.append(torch.full((z_len,), cs, dtype=torch.float32, device=device))
        h_parts.append(hidden[b, p_len + z_len - 1 : p_len + z_len + s_len - 1, :])
        t_parts.append(inp[b, p_len + z_len : p_len + z_len + s_len])
        w_parts.append(torch.full((s_len,), cp, dtype=torch.float32, device=device))

    H = torch.cat(h_parts, dim=0)
    T = torch.cat(t_parts, dim=0)
    W = torch.cat(w_parts, dim=0)

    def _weighted_chunk_loss(hc: Any, tc: Any, wc: Any) -> Any:
        nll = F.cross_entropy(model.lm_head(hc).float(), tc, reduction="none")
        return (nll * wc).sum()

    total_loss = None
    n_tok = H.shape[0]
    for st in range(0, n_tok, lm_chunk_size):
        hc = H[st : st + lm_chunk_size]
        tc = T[st : st + lm_chunk_size]
        wc = W[st : st + lm_chunk_size]
        chunk_l = _ckpt(_weighted_chunk_loss, hc, tc, wc, use_reentrant=False)
        total_loss = chunk_l if total_loss is None else total_loss + chunk_l

    if total_loss is None:
        return 0.0
    if not torch.isfinite(total_loss):
        raise FloatingPointError(f"Non-finite micro-batch loss: {total_loss}")
    total_loss.backward()
    return float(total_loss.detach().item())


def dynamic_microbatches(
    indexed_records: list[tuple[int, dict[str, Any]]],
    max_tokens_per_mb: int,
    max_bs: int,
) -> list[list[tuple[int, dict[str, Any]]]]:
    sorted_recs = sorted(indexed_records, key=lambda x: len(x[1]["full"]), reverse=True)
    mbs = []
    cur = []
    cur_max_len = 0
    for item in sorted_recs:
        L = len(item[1]["full"])
        new_max = max(cur_max_len, L)
        if cur and (new_max * (len(cur) + 1) > max_tokens_per_mb or len(cur) >= max_bs):
            mbs.append(cur)
            cur = [item]
            cur_max_len = L
        else:
            cur.append(item)
            cur_max_len = new_max
    if cur:
        mbs.append(cur)
    return mbs


# ---------------------------------------------------------------------------
# vLLM rollout & two-phase eval
# ---------------------------------------------------------------------------

def vllm_generate_rollouts(
    llm: Any,
    SamplingParams: Any,
    prompt_texts: list[str],
    num_samples: int,
    max_think_tokens: int,
    stop_token_ids: list[int],
) -> tuple[list[list[int]], list[list[list[int]]], dict[str, int], int, float]:
    sp = SamplingParams(
        n=num_samples,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=max_think_tokens,
        stop_token_ids=stop_token_ids,
        skip_special_tokens=False,
    )
    stop_set = set(stop_token_ids)
    t0 = time.perf_counter()
    outputs = llm.generate(prompt_texts, sp, use_tqdm=False)
    elapsed = time.perf_counter() - t0

    all_p_ids = []
    all_z_ids = []
    reason_counts: dict[str, int] = collections.Counter()
    total_gen_tokens = 0
    for req in outputs:
        all_p_ids.append(list(req.prompt_token_ids))
        z_group = []
        for comp in req.outputs:
            tids = list(comp.token_ids)
            total_gen_tokens += len(tids)
            if tids and tids[-1] in stop_set:
                reason = f"stop_{tids[-1]}"
                end = len(tids)
                while end > 0 and tids[end - 1] in stop_set:
                    end -= 1
                tids = tids[:end]
            elif comp.finish_reason == "stop":
                reason = "stop_other"
            else:
                reason = "cap"
            reason_counts[reason] += 1
            z_group.append(tids)
        all_z_ids.append(z_group)
    return all_p_ids, all_z_ids, dict(reason_counts), total_gen_tokens, elapsed


def vllm_evaluate(
    llm: Any,
    SamplingParams: Any,
    TokensPrompt: Any,
    tokenizer: Any,
    eval_items: list[dict[str, str]],
    n_samples: int,
    max_think_tokens: int,
    max_answer_tokens: int,
    think_end_id: int,
    eos_only_ids: list[int],
) -> dict[str, Any]:
    prompt_texts = [build_prompt_text(tokenizer, it["example"]) for it in eval_items]
    stop_think = sorted(set(eos_only_ids + [think_end_id]))
    all_p_ids, all_z_ids, think_reasons, toks_1, dt_1 = vllm_generate_rollouts(
        llm, SamplingParams, prompt_texts, n_samples, max_think_tokens, stop_think
    )

    p2_prompts = []
    for i in range(len(eval_items)):
        p_ids = all_p_ids[i]
        for z_ids in all_z_ids[i]:
            p2_prompts.append(TokensPrompt(prompt_token_ids=p_ids + z_ids + [think_end_id]))

    sp2 = SamplingParams(
        n=1,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=max_answer_tokens,
        stop_token_ids=eos_only_ids,
        skip_special_tokens=False,
    )
    t0 = time.perf_counter()
    out2 = llm.generate(p2_prompts, sp2, use_tqdm=False)
    dt_2 = time.perf_counter() - t0
    toks_2 = sum(len(r.outputs[0].token_ids) for r in out2)

    p1_hits = 0
    pk_hits = 0
    mk_hits = 0
    p1_strip_hits = 0
    parsed = 0
    total_samples = len(eval_items) * n_samples
    for i, item in enumerate(eval_items):
        gold = item["answer"]
        preds = []
        any_exact = False
        for k in range(n_samples):
            txt = "</think>" + out2[i * n_samples + k].outputs[0].text
            ext = extract_answer_after_think(txt)
            if ext is not None:
                parsed += 1
                preds.append(ext)
                if ext == gold:
                    p1_hits += 1
                    any_exact = True
                if ext.strip() == gold.strip():
                    p1_strip_hits += 1
        if any_exact:
            pk_hits += 1
        if preds:
            top_pred, _ = collections.Counter(preds).most_common(1)[0]
            if top_pred == gold:
                mk_hits += 1

    return {
        "eval_prompts": len(eval_items),
        "eval_n": n_samples,
        "p@1": round(100.0 * p1_hits / total_samples, 2),
        f"p@{n_samples}": round(100.0 * pk_hits / len(eval_items), 2),
        f"m@{n_samples}": round(100.0 * mk_hits / len(eval_items), 2),
        "p@1_stripped": round(100.0 * p1_strip_hits / total_samples, 2),
        "answer_parse_rate": round(parsed / total_samples, 4),
        "eval_stop_reasons": think_reasons,
        "eval_gen_tokens": toks_1 + toks_2,
        "eval_sec": round(dt_1 + dt_2, 2),
        "eval_gen_tok_per_sec": round((toks_1 + toks_2) / max(dt_1 + dt_2, 1e-6), 1),
    }


# ---------------------------------------------------------------------------
# Main training loop (supports single --q or multi --q-list in one VM)
# ---------------------------------------------------------------------------

def parse_q_schedule(spec: str, total_steps: int) -> list[float]:
    """Parse 1-indexed inclusive step ranges like '1-20:1.0,21-40:0.75,41-50:0.0'."""
    schedule: list[float | None] = [None] * total_steps
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Invalid q-schedule entry '{tok}' (expected start-end:q or step:q).")
        rng_s, q_s = tok.split(":", 1)
        q_val = float(q_s.strip())
        if not (0.0 <= q_val <= 1.0):
            raise ValueError(f"q-schedule value must be in [0, 1], got {q_val} in '{tok}'.")
        if "-" in rng_s:
            a_s, b_s = rng_s.split("-", 1)
            start, end = int(a_s.strip()), int(b_s.strip())
        else:
            start = end = int(rng_s.strip())
        if start < 1 or end < start or end > total_steps:
            raise ValueError(f"Invalid step range {start}-{end} for total_steps={total_steps}.")
        for s in range(start, end + 1):
            if schedule[s - 1] is not None:
                raise ValueError(f"Overlapping q-schedule at step {s}.")
            schedule[s - 1] = q_val
    missing = [i + 1 for i, v in enumerate(schedule) if v is None]
    if missing:
        raise ValueError(f"q-schedule missing steps (first few): {missing[:10]}")
    return [float(v) for v in schedule]  # type: ignore[arg-type]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--q", type=float, default=0.75)
    parser.add_argument("--q-list", default="", help="Comma-separated q values to run sequentially in one VM")
    parser.add_argument(
        "--q-schedule",
        default="",
        help="Optional 1-indexed per-step schedule, e.g. '1-20:1.0,21-40:0.75,41-50:0.0' (mutually exclusive with --q-list)",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--rollouts", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0, help="0 = full epochs")
    parser.add_argument("--lr", type=float, default=5e-7)
    parser.add_argument("--max-think-tokens", type=int, default=1024)
    parser.add_argument("--max-answer-tokens", type=int, default=128)
    parser.add_argument("--vllm-gpu-mem", type=float, default=0.45)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--mb-max-tokens", type=int, default=4096)
    parser.add_argument("--mb-max-bs", type=int, default=4)
    parser.add_argument("--score-mb-max-tokens", type=int, default=12288)
    parser.add_argument("--score-mb-max-bs", type=int, default=12)
    parser.add_argument("--score-backend", choices=["torch", "vllm", "compare"], default="torch")
    parser.add_argument("--lm-chunk-size", type=int, default=1024)
    parser.add_argument("--flush-every", type=int, default=16)
    parser.add_argument("--grad-ckpt", action="store_true", help="Enable activation checkpointing")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-prompts", type=int, default=128, help="0 = full 872 dev")
    parser.add_argument("--eval-n", type=int, default=16)
    parser.add_argument("--noise-frac", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-gpu", default=None)
    parser.add_argument("--allow-t4", action="store_true")
    parser.add_argument("--output", default="metrics.jsonl")
    parser.add_argument("--data-dir", default="/tmp/finqa_cache")
    args = parser.parse_args()

    if args.q_schedule and args.q_list:
        raise ValueError("--q-schedule and --q-list are mutually exclusive.")
    q_values = [float(x) for x in args.q_list.split(",") if x.strip()] if args.q_list else [args.q]

    t_start = time.perf_counter()
    random.seed(args.seed)

    ensure_packages()
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import vllm
    from vllm import LLM, SamplingParams
    try:
        from vllm.inputs import TokensPrompt
    except Exception:
        def TokensPrompt(prompt_token_ids):  # type: ignore
            return {"prompt_token_ids": prompt_token_ids}

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    gpu_name, vram_gb = check_gpu(args.require_gpu, allow_t4=args.allow_t4)
    print(f"[versions] transformers={transformers.__version__} | vllm={vllm.__version__}", flush=True)
    run_garl_numerical_checks()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    think_end_id = tokenizer.convert_tokens_to_ids("</think>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    endoftext_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    assert think_end_id is not None and think_end_id != tokenizer.unk_token_id
    eos_only_ids = sorted({t for t in (tokenizer.eos_token_id, im_end_id, endoftext_id) if t is not None and t >= 0})
    rollout_stop_ids = sorted(set(eos_only_ids + [think_end_id]))
    print(f"[tok] eos={eos_only_ids} | </think>={think_end_id} | pad={tokenizer.pad_token_id}", flush=True)

    train_all = load_finqa_split("train", Path(args.data_dir))
    dev_all = load_finqa_split("dev", Path(args.data_dir))
    assert len(train_all) == 6145 and len(dev_all) == 872
    train_all, num_noisy = apply_answer_noise(train_all, args.noise_frac, args.seed)
    eval_rng = random.Random(args.seed)
    eval_items = dev_all if (args.eval_prompts <= 0 or args.eval_prompts >= len(dev_all)) else eval_rng.sample(dev_all, args.eval_prompts)
    print(f"[data] train={len(train_all)} (noisy={num_noisy}) | dev_eval={len(eval_items)}/{len(dev_all)}", flush=True)

    vllm_max_len = max(args.max_model_len, args.max_think_tokens + args.max_answer_tokens + 2560)
    print(f"[vllm] Starting LLM gpu_mem_util={args.vllm_gpu_mem} max_model_len={vllm_max_len} ...", flush=True)
    t_vllm = time.perf_counter()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=args.vllm_gpu_mem,
        max_model_len=vllm_max_len,
        enable_prefix_caching=True,
        seed=args.seed,
    )
    print(f"[vllm] Ready in {time.perf_counter() - t_vllm:.1f}s", flush=True)

    tf_major = int(transformers.__version__.split(".")[0])
    dtype_kw = {"dtype": torch.bfloat16} if tf_major >= 5 else {"torch_dtype": torch.bfloat16}
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        attn_implementation="sdpa",
        **dtype_kw,
    ).to("cuda")
    model.config.use_cache = False
    if args.grad_ckpt:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        print("[model] gradient_checkpointing=True", flush=True)
    else:
        print("[model] gradient_checkpointing=False", flush=True)

    # Initial fp32 snapshot in CPU RAM so multi-q runs restart from identical weights.
    init_cpu_snapshot = []
    cpu_params = []
    gpu_params = []
    gpu_grad_acc = []
    for _, p in model.named_parameters():
        if p.requires_grad:
            snap = p.detach().to(device="cpu", dtype=torch.float32).clone()
            init_cpu_snapshot.append(snap)
            cp = snap.clone().requires_grad_(True)
            cpu_params.append(cp)
            gpu_params.append(p)
            gpu_grad_acc.append(torch.zeros(p.shape, dtype=torch.float32, device="cuda"))

    print(
        f"[model] Learner ready: {sum(p.numel() for p in gpu_params)/1e6:.1f}M params | "
        f"q_values={q_values} | score_backend={args.score_backend} | flush_every={args.flush_every}",
        flush=True,
    )

    out_path = Path(args.output)
    out_path.write_text("", encoding="utf-8")

    def log_row(row: dict[str, Any]) -> None:
        line = json.dumps(row)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(f"[metric] {line}", flush=True)

    # Build deterministic epoch schedule shared across all q values.
    schedule: list[list[dict[str, str]]] = []
    for ep in range(args.epochs):
        ep_items = list(train_all)
        random.Random(args.seed + ep).shuffle(ep_items)
        for st in range(0, len(ep_items) - args.batch_size + 1, args.batch_size):
            schedule.append(ep_items[st : st + args.batch_size])
    total_steps = len(schedule) if args.max_steps <= 0 else min(args.max_steps, len(schedule))
    step_q_override = parse_q_schedule(args.q_schedule, total_steps) if args.q_schedule else None

    for q_idx, q in enumerate(q_values):
        q_label: float | str = args.q_schedule if step_q_override is not None else q
        t_q_start = time.perf_counter()
        # Reset weights & AdamW to exact initial state before each q.
        with torch.no_grad():
            for snap, cp, gp in zip(init_cpu_snapshot, cpu_params, gpu_params):
                cp.copy_(snap)
                cp.grad = None
                gp.copy_(snap.to(dtype=torch.bfloat16))
        optimizer = torch.optim.AdamW(cpu_params, lr=args.lr)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()

        sync_sec0 = sync_weights_to_vllm(llm, model, verify=(q_idx == 0))
        print(f"\n[run] Starting q={q_label} ({q_idx+1}/{len(q_values)}) | {total_steps} steps | reset+sync={sync_sec0:.2f}s", flush=True)

        log_row(
            {
                "type": "config",
                "gpu": gpu_name,
                "vram_total_gb": round(vram_gb, 2),
                "model": args.model,
                "q": q_label,
                "q_schedule": args.q_schedule or None,
                "batch_size": args.batch_size,
                "rollouts": args.rollouts,
                "epochs": args.epochs,
                "steps": total_steps,
                "lr": args.lr,
                "max_think_tokens": args.max_think_tokens,
                "noise_frac": args.noise_frac,
                "eval_every": args.eval_every,
                "eval_prompts": len(eval_items),
                "eval_n": args.eval_n,
                "seed": args.seed,
                "vllm_gpu_mem": args.vllm_gpu_mem,
                "mb_max_tokens": args.mb_max_tokens,
                "mb_max_bs": args.mb_max_bs,
                "grad_ckpt": args.grad_ckpt,
                "score_backend": args.score_backend,
                "flush_every": args.flush_every,
                "lm_chunk_size": args.lm_chunk_size,
            }
        )

        best_m_at_k = -1.0
        best_step = 0
        step_times = []

        for step_idx in range(total_steps):
            step = step_idx + 1
            step_q = step_q_override[step_idx] if step_q_override is not None else q
            t_step = time.perf_counter()
            batch = schedule[step_idx]
            prompt_texts = [build_prompt_text(tokenizer, it["example"]) for it in batch]

            # 1) vLLM rollout generation
            all_p_ids, all_z_ids, reason_counts, gen_toks, gen_sec = vllm_generate_rollouts(
                llm, SamplingParams, prompt_texts, args.rollouts, args.max_think_tokens, rollout_stop_ids
            )
            print(
                f"[step {step}] rollout done: {gen_toks} tok in {gen_sec:.1f}s "
                f"({gen_toks/max(gen_sec,1e-6):.1f} tok/s) reasons={reason_counts}",
                flush=True,
            )

            records: list[dict[str, Any]] = []
            resp_lens = []
            total_seq_toks = 0
            for i, item in enumerate(batch):
                suffix_ids = tokenizer.encode(f"</think>\n<answer>{item['answer']}</answer>", add_special_tokens=False)
                p_ids = all_p_ids[i]
                for m in range(args.rollouts):
                    z_ids = all_z_ids[i][m]
                    resp_lens.append(len(z_ids))
                    full = p_ids + z_ids + suffix_ids
                    total_seq_toks += len(full)
                    records.append(
                        {
                            "prompt_idx": i,
                            "m": m,
                            "full": full,
                            "p_len": len(p_ids),
                            "z_len": len(z_ids),
                            "s_len": len(suffix_ids),
                        }
                    )

            # 2) Suffix scoring pass
            t_score = time.perf_counter()
            score_diag: dict[str, Any] = {}
            if args.score_backend == "torch":
                lw_flat = score_suffix_torch(
                    model, records, tokenizer.pad_token_id, "cuda",
                    args.score_mb_max_tokens, args.score_mb_max_bs,
                )
            elif args.score_backend == "vllm":
                lw_flat = score_suffix_vllm(llm, SamplingParams, TokensPrompt, records)
            else:
                t_s1 = time.perf_counter()
                lw_torch = score_suffix_torch(
                    model, records, tokenizer.pad_token_id, "cuda",
                    args.score_mb_max_tokens, args.score_mb_max_bs,
                )
                dt_st = time.perf_counter() - t_s1
                t_s2 = time.perf_counter()
                lw_vllm = score_suffix_vllm(llm, SamplingParams, TokensPrompt, records)
                dt_sv = time.perf_counter() - t_s2
                diffs = [abs(a - b) for a, b in zip(lw_torch, lw_vllm) if math.isfinite(a) and math.isfinite(b)]
                score_diag = {
                    "score_torch_sec": round(dt_st, 2),
                    "score_vllm_sec": round(dt_sv, 2),
                    "score_vllm_vs_torch_mae": round(sum(diffs) / max(len(diffs), 1), 4),
                    "score_vllm_vs_torch_max": round(max(diffs) if diffs else 0.0, 4),
                }
                print(f"[step {step}] score compare: {score_diag}", flush=True)
                lw_flat = lw_torch
            score_sec = time.perf_counter() - t_score
            print(
                f"[step {step}] score ({args.score_backend}) done: {score_sec:.1f}s",
                flush=True,
            )
            torch.cuda.empty_cache()

            log_w_by_prompt = [[0.0] * args.rollouts for _ in range(len(batch))]
            for r, lw in zip(records, lw_flat):
                log_w_by_prompt[r["prompt_idx"]][r["m"]] = lw

            # 3) Exact float64 GARL coefficients
            coeffs_per_rec: list[tuple[float, float]] = [(0.0, 0.0)] * len(records)
            inv_norm = 1.0 / (len(batch) * args.rollouts)
            lw_bars = []
            lw_mins = []
            lw_maxs = []
            neg_inf_cnt = 0
            for i in range(len(batch)):
                c = garl_coefficients_logspace(torch.tensor(log_w_by_prompt[i], dtype=torch.float64), step_q)
                lw_bars.append(c["log_w_bar"])
                lw_mins.append(c["log_w_min"])
                lw_maxs.append(c["log_w_max"])
                neg_inf_cnt += c["num_neg_inf"]
                for m in range(args.rollouts):
                    coeffs_per_rec[i * args.rollouts + m] = (
                        float(c["coeff_score"][m].item()),
                        float(c["coeff_pathwise"][m].item()),
                    )

            # 4) Packed completion-only backward, flushing bf16 -> fp32 every `--flush-every` mbs
            model.train()
            model.zero_grad(set_to_none=True)
            for ga in gpu_grad_acc:
                ga.zero_()
            t_bwd = time.perf_counter()
            bwd_mbs = dynamic_microbatches(list(enumerate(records)), args.mb_max_tokens, args.mb_max_bs)
            raw_loss_sum = 0.0
            for mb_i, mb in enumerate(bwd_mbs):
                recs = [r for _, r in mb]
                c_mb = [coeffs_per_rec[idx] for idx, _ in mb]
                raw_loss_sum += packed_backward_mb(
                    model, recs, c_mb, tokenizer.pad_token_id, "cuda", args.lm_chunk_size
                )
                if (mb_i + 1) % args.flush_every == 0 or (mb_i + 1) == len(bwd_mbs):
                    for ga, gp in zip(gpu_grad_acc, gpu_params):
                        if gp.grad is not None:
                            ga.add_(gp.grad.detach().float())
                    model.zero_grad(set_to_none=True)
            step_loss = raw_loss_sum * inv_norm
            bwd_sec = time.perf_counter() - t_bwd

            # 5) Divide accumulated fp32 grads by (bs*M), clip, CPU AdamW step, sync to GPU + vLLM
            t_opt = time.perf_counter()
            for cp, ga in zip(cpu_params, gpu_grad_acc):
                cp.grad = ga.to(device="cpu", dtype=torch.float32).mul_(inv_norm)
            grad_norm_pre = float(torch.nn.utils.clip_grad_norm_(cpu_params, args.grad_clip).item())
            assert math.isfinite(grad_norm_pre), f"Non-finite grad_norm at q={step_q} step={step}: {grad_norm_pre}"
            assert math.isfinite(step_loss), f"Non-finite loss at q={step_q} step={step}: {step_loss}"
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                for cp, gp in zip(cpu_params, gpu_params):
                    gp.copy_(cp.to(dtype=torch.bfloat16))
            opt_sec = time.perf_counter() - t_opt

            sync_sec = sync_weights_to_vllm(llm, model, verify=(q_idx == 0 and step == 1))
            free_b, total_b = torch.cuda.mem_get_info()
            vram_used_gb = (total_b - free_b) / (1024 ** 3)
            step_sec = time.perf_counter() - t_step
            step_times.append(step_sec)

            mean_lw_bar = sum(lw_bars) / len(lw_bars)
            row = {
                "type": "train_step",
                "q": step_q,
                "step": step,
                "loss": round(step_loss, 6),
                "grad_norm_pre_clip": round(grad_norm_pre, 6),
                "log_w_bar_mean": round(mean_lw_bar, 3),
                "log_w_min": round(min(lw_mins), 3),
                "log_w_max": round(max(lw_maxs), 3),
                "num_neg_inf": neg_inf_cnt,
                "mean_resp_tokens": round(sum(resp_lens) / len(resp_lens), 1),
                "stop_reasons": reason_counts,
                "gen_tokens": gen_toks,
                "gen_sec": round(gen_sec, 2),
                "gen_tok_per_sec": round(gen_toks / max(gen_sec, 1e-6), 1),
                "seq_tokens": total_seq_toks,
                "score_sec": round(score_sec, 2),
                "score_tok_per_sec": round(total_seq_toks / max(score_sec, 1e-6), 1),
                "num_bwd_mbs": len(bwd_mbs),
                "bwd_sec": round(bwd_sec, 2),
                "bwd_tok_per_sec": round(total_seq_toks / max(bwd_sec, 1e-6), 1),
                "opt_sec": round(opt_sec, 2),
                "sync_sec": round(sync_sec, 2),
                "step_sec": round(step_sec, 2),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
                "vram_used_gb": round(vram_used_gb, 2),
            }
            if score_diag:
                row.update(score_diag)
            log_row(row)

            should_eval = args.eval_every > 0 and (step % args.eval_every == 0 or step == total_steps)
            if should_eval:
                ev = vllm_evaluate(
                    llm, SamplingParams, TokensPrompt, tokenizer,
                    eval_items, args.eval_n, args.max_think_tokens, args.max_answer_tokens,
                    think_end_id, eos_only_ids,
                )
                log_row({"type": "eval", "q": q_label, "step": step, **ev})
                mk = ev[f"m@{args.eval_n}"]
                if mk >= best_m_at_k:
                    best_m_at_k = mk
                    best_step = step

        log_row(
            {
                "type": "summary",
                "gpu": gpu_name,
                "q": q_label,
                "noise_frac": args.noise_frac,
                "steps": total_steps,
                "best_step": best_step,
                f"best_m@{args.eval_n}": best_m_at_k,
                "avg_step_sec": round(sum(step_times) / max(len(step_times), 1), 2),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
                "q_wall_sec": round(time.perf_counter() - t_q_start, 2),
            }
        )

    log_row({"type": "all_done", "q_values": [args.q_schedule] if args.q_schedule else q_values, "total_wall_sec": round(time.perf_counter() - t_start, 2)})
    print("===METRICS_JSONL_BEGIN===")
    print(out_path.read_text(encoding="utf-8").strip())
    print("===METRICS_JSONL_END===")
    print("[done] train_garl_vllm.py completed cleanly.", flush=True)


if __name__ == "__main__":
    main()
