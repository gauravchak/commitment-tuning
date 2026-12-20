#!/usr/bin/env python3
"""Minimal self-contained GARL smoke test for Qwen/Qwen3-0.6B on FinQA.

Replicates the core cold-start setup from:
  "How Fast Should a Model Commit to Supervision?" (Lin & Ie, arXiv:2604.25907v4)

Design choices:
  - Full-parameter fp32 master weights + bf16 autocast (fp16 fallback on GPUs
    without bf16, e.g. T4). Qwen3-0.6B needs ~9.6 GB static VRAM in fp32 AdamW
    (2.4 GB params + 2.4 GB grads + 4.8 GB m/v), fitting comfortably on A100, L4,
    and T4 (with gradient checkpointing). Using fp32 master weights prevents
    lr=5e-7 updates from rounding to zero under pure bf16 arithmetic.
  - Direct FinQA JSON loading from czyssrs/FinQA (dreamerdeo/finqa relies on a
    legacy finqa.py dataset script unsupported in datasets>=4.0).
  - Exact log-space (float64) GARL Algorithm 1 coefficients with 1/M^q scaling
    (Section E.4).
  - Single-file, zero external repo dependencies; emits metrics.jsonl to disk
    and stdout between sentinel markers so `colab run` auto-releases the VM.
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

FINQA_BASE_URL = "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset"
MAX_CHARS_FINQA = 8000
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", flags=re.DOTALL)


# ---------------------------------------------------------------------------
# Environment / Dependency checks
# ---------------------------------------------------------------------------

def ensure_transformers() -> None:
    try:
        import transformers
        parts = transformers.__version__.split(".")
        major, minor = int(parts[0]), int(parts[1])
        if (major, minor) >= (4, 51):
            return
        print(f"[setup] transformers {transformers.__version__} < 4.51; upgrading...")
    except Exception:
        print("[setup] transformers missing or unreadable; installing >=4.51.0...")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51.0", "accelerate>=1.0.0"]
    )


def check_gpu(require_gpu: str | None) -> tuple[str, float, bool]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required but torch.cuda.is_available() is False.")
    name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    bf16_ok = bool(torch.cuda.is_bf16_supported())
    print(
        f"[gpu] device={name} | vram={vram_gb:.2f} GB | "
        f"cc={props.major}.{props.minor} | bf16={bf16_ok} | "
        f"torch={torch.__version__} | cuda={torch.version.cuda}"
    )
    if require_gpu and require_gpu.lower() not in name.lower():
        raise RuntimeError(
            f"Aborting: requested GPU matching '{require_gpu}', got '{name}' ({vram_gb:.1f} GB)."
        )
    if "t4" in name.lower():
        print("[gpu] WARNING: Running on T4 (permitted ONLY for tiny smoke tests).")
    return name, vram_gb, bf16_ok


# ---------------------------------------------------------------------------
# GARL math (Algorithm 1 + Section E.4, strictly in float64 log-space)
# ---------------------------------------------------------------------------

def garl_coefficients_logspace(
    log_w: Any,
    q: float,
    log_w_floor: float = -1e4,
) -> dict[str, Any]:
    """Compute detached GARL RLOO score & pathwise coefficients in float64.

    Given log w_m = log p_theta(y* | x*, z^(m)) for m=1..M and q in [0, 1]:
      log w_bar     = logsumexp(log_w) - log(M)
      log w_not_m   = logsumexp_{j != m}(log_w[j]) - log(M - 1)
      coeff_path    = (w_m / w_bar^q) / M^q                 in [0, 1]
      coeff_score   = (w_m / w_bar^q - w_not_m^(1-q)) / M^q in [-1, 1]

    Exact surrogate loss whose gradient equals Algorithm 1 line 12:
      L = -(1/M) * sum_m [sg(coeff_score_m) * log p(z_m|x)
                          + sg(coeff_path_m) * log p(y*|x,z_m)]
    """
    import torch

    if not (0.0 <= q <= 1.0):
        raise ValueError(f"q must be in [0, 1], got {q}")

    lw = log_w.detach().to(torch.float64)
    if lw.ndim != 1 or lw.shape[0] < 2:
        raise ValueError(f"log_w must be 1D with M >= 2, got shape {tuple(lw.shape)}")
    if torch.isnan(lw).any():
        raise FloatingPointError(f"NaN detected in log_w: {lw}")

    M = lw.shape[0]
    # Guard against -inf from bf16/fp16 underflow while preserving ordering.
    num_neg_inf = int(torch.isinf(lw).sum().item())
    lw_safe = torch.where(torch.isneginf(lw), torch.full_like(lw, log_w_floor), lw)
    lw_safe = lw_safe.clamp(min=log_w_floor, max=0.0)

    log_M = math.log(M)
    log_M_minus_1 = math.log(M - 1)
    log_scale = q * log_M  # log(M^q)

    log_w_bar = torch.logsumexp(lw_safe, dim=0) - log_M

    # Exact leave-one-out logsumexp without catastrophic cancellation.
    eye = torch.eye(M, dtype=torch.bool, device=lw_safe.device)
    lw_mat = lw_safe.unsqueeze(0).expand(M, M).masked_fill(eye, float("-inf"))
    log_w_not_m = torch.logsumexp(lw_mat, dim=1) - log_M_minus_1

    # Mathematically w_m / w_bar^q <= M^q, so log_ratio <= q * log(M).
    # Subtracting log_scale keeps exponents <= 0 (zero overflow!).
    log_ratio_scaled = (lw_safe - q * log_w_bar - log_scale).clamp(max=0.0)
    log_loo_scaled = ((1.0 - q) * log_w_not_m - log_scale).clamp(max=0.0)

    coeff_pathwise = torch.exp(log_ratio_scaled)
    coeff_score = coeff_pathwise - torch.exp(log_loo_scaled)

    if not torch.isfinite(coeff_pathwise).all() or not torch.isfinite(coeff_score).all():
        raise FloatingPointError("Non-finite GARL coefficients produced.")

    return {
        "coeff_score": coeff_score,
        "coeff_pathwise": coeff_pathwise,
        "log_w_bar": float(log_w_bar.item()),
        "log_w_min": float(lw_safe.min().item()),
        "log_w_max": float(lw_safe.max().item()),
        "num_neg_inf": num_neg_inf,
    }


def run_garl_numerical_checks() -> None:
    """Verify exact equivalence to naive linear-space Alg. 1 and w_M -> 0 stability."""
    import torch

    # 1. Exact agreement with linear-space Algorithm 1 on well-conditioned weights.
    w = torch.tensor([0.02, 0.15, 0.08, 0.40], dtype=torch.float64)
    lw = torch.log(w)
    M = len(w)
    for q in (0.0, 0.25, 0.5, 0.75, 1.0):
        res = garl_coefficients_logspace(lw, q)
        w_bar = w.mean()
        w_not_m = torch.tensor([(w.sum() - w[i]) / (M - 1) for i in range(M)], dtype=torch.float64)
        ref_path = (w / (w_bar ** q)) / (M ** q)
        ref_score = (w / (w_bar ** q) - w_not_m ** (1.0 - q)) / (M ** q)
        err_p = float((res["coeff_pathwise"] - ref_path).abs().max().item())
        err_s = float((res["coeff_score"] - ref_score).abs().max().item())
        assert err_p < 1e-12 and err_s < 1e-12, f"Mismatch at q={q}: err_p={err_p}, err_s={err_s}"

    # 2. Extreme underflow / w_M -> 0 edge cases across q in {0, 0.5, 0.75, 1.0}.
    edge_cases = {
        "tiny_uniform": torch.tensor([-500.0, -501.0, -502.0, -500.5], dtype=torch.float64),
        "floor_all": torch.tensor([-1e4, -1e4, -1e4, -1e4], dtype=torch.float64),
        "winner_take_all": torch.tensor([-10.0, -200.0, -200.0, -200.0], dtype=torch.float64),
        "all_neg_inf": torch.tensor([float("-inf")] * 4, dtype=torch.float64),
        "mixed_neg_inf": torch.tensor([-50.0, float("-inf"), -120.0, float("-inf")], dtype=torch.float64),
    }
    for name, case in edge_cases.items():
        for q in (0.0, 0.5, 0.75, 1.0):
            res = garl_coefficients_logspace(case, q)
            cp, cs = res["coeff_pathwise"], res["coeff_score"]
            assert torch.isfinite(cp).all() and torch.isfinite(cs).all(), f"{name} q={q} non-finite"
            assert float(cp.min()) >= 0.0 and float(cp.max()) <= 1.0 + 1e-12
            assert float(cs.min()) >= -1.0 - 1e-12 and float(cs.max()) <= 1.0 + 1e-12

    print("[check] GARL log-space math & w_M -> 0 edge cases PASSED.")


# ---------------------------------------------------------------------------
# FinQA loading, Figure 3 linearization, and answer extraction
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
        print(f"[data] Downloading {url} ...")
        data = urllib.request.urlopen(url, timeout=30).read()
        local.write_bytes(data)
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


def build_prompt_text(tokenizer: Any, example_text: str) -> str:
    """Cold-start chat template: system message + raw example, thinking enabled."""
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
    """Paper reshaped reward extractor: last <answer>...</answer> after last </think>."""
    idx = text.rfind("</think>")
    tail = text[idx + len("</think>"):] if idx != -1 else None
    if tail is None:
        return None
    matches = ANSWER_RE.findall(tail)
    if not matches:
        return None
    return matches[-1]


# ---------------------------------------------------------------------------
# Log-probability computation
# ---------------------------------------------------------------------------

def sequence_logprob_segments(
    model: Any,
    prompt_ids: list[int],
    think_ids: list[int],
    suffix_ids: list[int],
    device: str,
    autocast_dtype: Any,
    with_grad: bool = True,
) -> tuple[Any, Any]:
    """Compute exact fp32 sum log p(z | x) and log p(y* | x, z) via one forward pass."""
    import torch
    import torch.nn.functional as F

    full = prompt_ids + think_ids + suffix_ids
    inp = torch.tensor([full], dtype=torch.long, device=device)
    p_len = len(prompt_ids)
    z_len = len(think_ids)
    s_len = len(suffix_ids)

    ctx = torch.enable_grad() if with_grad else torch.no_grad()
    with ctx:
        with torch.autocast("cuda", dtype=autocast_dtype):
            logits = model(input_ids=inp).logits  # (1, L, V)
        # Predict tokens at positions [p_len .. p_len + z_len + s_len - 1]
        # from logits at positions [p_len - 1 .. p_len + z_len + s_len - 2].
        shift_logits = logits[0, p_len - 1 : p_len + z_len + s_len - 1, :].float()
        targets = inp[0, p_len : p_len + z_len + s_len]
        log_probs = -F.cross_entropy(shift_logits, targets, reduction="none")

    log_pz = log_probs[:z_len].sum() if z_len > 0 else log_probs.new_zeros(())
    log_pw = log_probs[z_len:].sum()
    return log_pz, log_pw


# ---------------------------------------------------------------------------
# Rollout generation & eval
# ---------------------------------------------------------------------------

def strip_trailing_stops(ids: list[int], stop_ids: set[int]) -> tuple[list[int], str]:
    """Strip stop token from end and classify stop reason."""
    if ids and ids[-1] in stop_ids:
        last = ids[-1]
        # Strip any repeated trailing stop tokens just in case.
        end = len(ids)
        while end > 0 and ids[end - 1] in stop_ids:
            end -= 1
        return ids[:end], f"stop_{last}"
    return ids, "cap"


def generate_batch_rollouts(
    model: Any,
    tokenizer: Any,
    prompt_texts: list[str],
    num_samples: int,
    max_new_tokens: int,
    eos_token_ids: list[int],
    device: str,
    autocast_dtype: Any,
    batch_size: int,
) -> tuple[list[list[int]], list[list[int]], list[str], int, float]:
    """Sample num_samples rollouts per prompt with temperature=1.0 (no top-k/top-p)."""
    import torch

    stop_set = set(eos_token_ids)
    # Repeat each prompt num_samples times.
    expanded_prompts = []
    for pt in prompt_texts:
        expanded_prompts.extend([pt] * num_samples)

    all_prompt_ids: list[list[int]] = []
    all_think_ids: list[list[int]] = []
    all_reasons: list[str] = []
    total_gen_tokens = 0

    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad(), torch.autocast("cuda", dtype=autocast_dtype):
        for start in range(0, len(expanded_prompts), batch_size):
            chunk = expanded_prompts[start : start + batch_size]
            enc = tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            padded_len = input_ids.shape[1]

            out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_ids,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )

            for row_idx in range(len(chunk)):
                attn_row = attention_mask[row_idx]
                p_start = int((attn_row == 1).nonzero(as_tuple=False)[0].item())
                p_ids = input_ids[row_idx, p_start:].tolist()

                gen_raw = out[row_idx, padded_len:].tolist()
                # Trim pad tokens emitted after the first stop token in a batched row.
                trimmed = []
                reason = "cap"
                for tid in gen_raw:
                    if tid in stop_set:
                        reason = f"stop_{tid}"
                        break
                    trimmed.append(tid)
                if reason == "cap":
                    trimmed, reason = strip_trailing_stops(trimmed, stop_set)

                all_prompt_ids.append(p_ids)
                all_think_ids.append(trimmed)
                all_reasons.append(reason)
                total_gen_tokens += len(gen_raw) if reason == "cap" else len(trimmed) + 1

    elapsed = time.perf_counter() - t0
    return all_prompt_ids, all_think_ids, all_reasons, total_gen_tokens, elapsed


def evaluate_small(
    model: Any,
    tokenizer: Any,
    eval_items: list[dict[str, str]],
    n_samples: int,
    max_think_tokens: int,
    max_answer_tokens: int,
    think_end_id: int,
    eos_only_ids: list[int],
    device: str,
    autocast_dtype: Any,
    gen_batch_size: int,
) -> dict[str, Any]:
    """Two-phase eval matching paper: force </think> at think cap, then generate answer."""
    import torch

    prompt_texts = [build_prompt_text(tokenizer, it["example"]) for it in eval_items]
    stop_think = [think_end_id] + eos_only_ids
    all_p_ids, all_z_ids, all_reasons, gen_toks_1, dt_1 = generate_batch_rollouts(
        model=model,
        tokenizer=tokenizer,
        prompt_texts=prompt_texts,
        num_samples=n_samples,
        max_new_tokens=max_think_tokens,
        eos_token_ids=stop_think,
        device=device,
        autocast_dtype=autocast_dtype,
        batch_size=gen_batch_size,
    )

    # Phase 2: append </think> and generate up to max_answer_tokens stopping at EOS.
    phase2_prompts = [
        p + z + [think_end_id] for p, z in zip(all_p_ids, all_z_ids)
    ]
    all_ans_texts: list[str] = []
    gen_toks_2 = 0
    stop_ans_set = set(eos_only_ids)
    t0 = time.perf_counter()
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=autocast_dtype):
        for start in range(0, len(phase2_prompts), gen_batch_size):
            chunk = phase2_prompts[start : start + gen_batch_size]
            max_l = max(len(c) for c in chunk)
            pad_id = tokenizer.pad_token_id
            padded = [[pad_id] * (max_l - len(c)) + c for c in chunk]
            mask = [[0] * (max_l - len(c)) + [1] * len(c) for c in chunk]
            inp = torch.tensor(padded, dtype=torch.long, device=device)
            am = torch.tensor(mask, dtype=torch.long, device=device)
            out = model.generate(
                input_ids=inp,
                attention_mask=am,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
                max_new_tokens=max_answer_tokens,
                eos_token_id=eos_only_ids,
                pad_token_id=pad_id,
                use_cache=True,
            )
            for row_idx in range(len(chunk)):
                gen_raw = out[row_idx, max_l:].tolist()
                trimmed = []
                for tid in gen_raw:
                    if tid in stop_ans_set:
                        break
                    trimmed.append(tid)
                gen_toks_2 += len(trimmed)
                # Prepend </think> so extract_answer_after_think works uniformly.
                all_ans_texts.append("</think>" + tokenizer.decode(trimmed, skip_special_tokens=False))
    dt_2 = time.perf_counter() - t0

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
            idx = i * n_samples + k
            ext = extract_answer_after_think(all_ans_texts[idx])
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

    reason_counts = collections.Counter(all_reasons)
    return {
        "eval_prompts": len(eval_items),
        "eval_n": n_samples,
        f"p@1": round(100.0 * p1_hits / total_samples, 2),
        f"p@{n_samples}": round(100.0 * pk_hits / len(eval_items), 2),
        f"m@{n_samples}": round(100.0 * mk_hits / len(eval_items), 2),
        "p@1_stripped": round(100.0 * p1_strip_hits / total_samples, 2),
        "answer_parse_rate": round(parsed / total_samples, 4),
        "eval_stop_reasons": dict(reason_counts),
        "eval_gen_tokens": gen_toks_1 + gen_toks_2,
        "eval_sec": round(dt_1 + dt_2, 2),
    }


# ---------------------------------------------------------------------------
# Main smoke test
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--q", type=float, default=0.75)
    parser.add_argument("--num-prompts", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--rollouts", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-7)
    parser.add_argument("--max-think-tokens", type=int, default=512)
    parser.add_argument("--max-answer-tokens", type=int, default=128)
    parser.add_argument("--gen-batch-size", type=int, default=16)
    parser.add_argument("--eval-prompts", type=int, default=16)
    parser.add_argument("--eval-n", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-gpu", default=None)
    parser.add_argument("--output", default="metrics.jsonl")
    parser.add_argument("--data-dir", default="/tmp/finqa_cache")
    args = parser.parse_args()

    t_script_start = time.perf_counter()
    random.seed(args.seed)

    ensure_transformers()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    gpu_name, vram_gb, bf16_ok = check_gpu(args.require_gpu)
    autocast_dtype = torch.bfloat16 if bf16_ok else torch.float16
    device = "cuda"

    run_garl_numerical_checks()

    print(f"[model] Loading tokenizer & model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    think_end_id = tokenizer.convert_tokens_to_ids("</think>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    endoftext_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    assert think_end_id is not None and think_end_id != tokenizer.unk_token_id, "Missing </think> token!"
    eos_only_ids = sorted({tid for tid in (tokenizer.eos_token_id, im_end_id, endoftext_id) if tid is not None and tid >= 0})
    rollout_stop_ids = sorted(set(eos_only_ids + [think_end_id]))
    print(
        f"[tok] eos={tokenizer.eos_token}({tokenizer.eos_token_id}) | "
        f"pad={tokenizer.pad_token}({tokenizer.pad_token_id}) | "
        f"</think>={think_end_id} | rollout_stops={rollout_stop_ids}"
    )

    # Full fp32 master weights + bf16/fp16 autocast (prevents lr=5e-7 bf16 rounding to 0).
    import transformers
    tf_major = int(transformers.__version__.split(".")[0])
    dtype_kw = {"dtype": torch.float32} if tf_major >= 5 else {"torch_dtype": torch.float32}
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        attn_implementation="sdpa",
        **dtype_kw,
    ).to(device)
    model.config.use_cache = True
    model.gradient_checkpointing_enable()
    num_params = sum(p.numel() for p in model.parameters())
    print(f"[model] Loaded {num_params / 1e6:.1f}M params (fp32 master + {autocast_dtype} autocast, grad_ckpt=True)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Load FinQA (exact Figure 3 linearization + <8000 char filter).
    train_all = load_finqa_split("train", Path(args.data_dir))
    dev_all = load_finqa_split("dev", Path(args.data_dir))
    print(f"[data] FinQA <{MAX_CHARS_FINQA} chars: train={len(train_all)}, dev={len(dev_all)}")
    assert len(train_all) == 6145 and len(dev_all) == 872, "Unexpected FinQA subset counts!"

    rng = random.Random(args.seed)
    train_subset = rng.sample(train_all, args.num_prompts)
    eval_subset = rng.sample(dev_all, args.eval_prompts)

    # Adjust gen_batch_size conservatively for smaller VRAM (e.g. T4 16GB).
    gen_bs = args.gen_batch_size
    if vram_gb < 18.0:
        gen_bs = min(gen_bs, 8)
    print(f"[cfg] num_prompts={args.num_prompts} batch_size={args.batch_size} M={args.rollouts} "
          f"q={args.q} lr={args.lr} max_think={args.max_think_tokens} gen_bs={gen_bs}")

    metrics_rows: list[dict[str, Any]] = []
    out_path = Path(args.output)
    out_path.write_text("", encoding="utf-8")

    def log_row(row: dict[str, Any]) -> None:
        metrics_rows.append(row)
        line = json.dumps(row)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(f"[metric] {line}")

    # Real-model synthetic finite-gradient check simulating w_M -> 0 at high q.
    sample_p = tokenizer.encode(build_prompt_text(tokenizer, train_subset[0]["example"]), add_special_tokens=False)
    sample_z = tokenizer.encode("Let me check the numbers briefly.", add_special_tokens=False)
    sample_s = tokenizer.encode("</think>\n<answer>THIS_IS_AN_IMPOSSIBLE_LONG_WRONG_ANSWER_XYZ999888777</answer>", add_special_tokens=False)
    model.train()
    model.config.use_cache = False
    optimizer.zero_grad(set_to_none=True)
    log_pz, log_pw = sequence_logprob_segments(model, sample_p, sample_z, sample_s, device, autocast_dtype)
    fake_lw = torch.stack([log_pw.detach(), log_pw.detach() - 5.0, torch.tensor(-500.0, device=device), torch.tensor(-1e4, device=device)])
    chk = garl_coefficients_logspace(fake_lw, q=1.0)
    chk_loss = -(float(chk["coeff_score"][0].item()) * log_pz + float(chk["coeff_pathwise"][0].item()) * log_pw)
    chk_loss.backward()
    chk_gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
    assert math.isfinite(float(chk_loss.item())) and math.isfinite(chk_gn), "Non-finite grad in w_M->0 model check!"
    optimizer.zero_grad(set_to_none=True)
    print(f"[check] Real-model w_M->0 check (q=1.0) PASSED: log_w={chk['log_w_bar']:.2f}, grad_norm={chk_gn:.4f}")

    # Reset peak memory counter before main smoke loop.
    torch.cuda.reset_peak_memory_stats()

    total_train_gen_tokens = 0
    total_train_bwd_tokens = 0
    total_gen_sec = 0.0
    total_bwd_sec = 0.0

    num_steps = math.ceil(args.num_prompts / args.batch_size)
    for step in range(num_steps):
        batch = train_subset[step * args.batch_size : (step + 1) * args.batch_size]
        prompt_texts = [build_prompt_text(tokenizer, it["example"]) for it in batch]

        # Phase 1: rollout generation (KV cache enabled).
        model.config.use_cache = True
        all_p_ids, all_z_ids, all_reasons, gen_toks, gen_sec = generate_batch_rollouts(
            model=model,
            tokenizer=tokenizer,
            prompt_texts=prompt_texts,
            num_samples=args.rollouts,
            max_new_tokens=args.max_think_tokens,
            eos_token_ids=rollout_stop_ids,
            device=device,
            autocast_dtype=autocast_dtype,
            batch_size=gen_bs,
        )
        total_train_gen_tokens += gen_toks
        total_gen_sec += gen_sec

        # Phase 2: GARL forward/backward (no KV cache, grad checkpointing on).
        model.train()
        model.config.use_cache = False
        optimizer.zero_grad(set_to_none=True)
        t_bwd = time.perf_counter()

        step_loss = 0.0
        step_log_w_bars = []
        step_log_w_mins = []
        step_log_w_maxs = []
        step_neg_inf = 0
        bwd_toks = 0
        step_resp_lens = []

        for i, item in enumerate(batch):
            suffix_text = f"</think>\n<answer>{item['answer']}</answer>"
            suffix_ids = tokenizer.encode(suffix_text, add_special_tokens=False)

            p_ids_i = all_p_ids[i * args.rollouts]
            z_list = [all_z_ids[i * args.rollouts + m] for m in range(args.rollouts)]
            for z in z_list:
                step_resp_lens.append(len(z))
                bwd_toks += len(p_ids_i) + len(z) + len(suffix_ids)

            # First pass (no_grad) to obtain exact log w_m for all M rollouts
            # without keeping all M computation graphs alive in VRAM at once.
            lw_list = []
            for z in z_list:
                _, lw_m = sequence_logprob_segments(
                    model, p_ids_i, z, suffix_ids, device, autocast_dtype, with_grad=False
                )
                lw_list.append(lw_m)
            log_w_vec = torch.stack(lw_list)
            coeffs = garl_coefficients_logspace(log_w_vec, args.q)
            step_log_w_bars.append(coeffs["log_w_bar"])
            step_log_w_mins.append(coeffs["log_w_min"])
            step_log_w_maxs.append(coeffs["log_w_max"])
            step_neg_inf += coeffs["num_neg_inf"]

            # Second pass per trajectory (with_grad) accumulates exact GARL gradient.
            scale = 1.0 / (len(batch) * args.rollouts)
            for m, z in enumerate(z_list):
                log_pz, log_pw = sequence_logprob_segments(
                    model, p_ids_i, z, suffix_ids, device, autocast_dtype, with_grad=True
                )
                cs_m = float(coeffs["coeff_score"][m].item())
                cp_m = float(coeffs["coeff_pathwise"][m].item())
                loss_m = -(cs_m * log_pz + cp_m * log_pw) * scale
                if not torch.isfinite(loss_m):
                    raise FloatingPointError(f"Non-finite loss at step={step} prompt={i} m={m}")
                loss_m.backward()
                step_loss += float(loss_m.item())

        grad_norm_pre = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        assert math.isfinite(grad_norm_pre), f"Non-finite grad_norm at step={step}: {grad_norm_pre}"
        optimizer.step()
        bwd_sec = time.perf_counter() - t_bwd
        total_train_bwd_tokens += bwd_toks
        total_bwd_sec += bwd_sec

        reason_counts = collections.Counter(all_reasons)
        mean_lw_bar = sum(step_log_w_bars) / len(step_log_w_bars)
        log_row(
            {
                "type": "train_step",
                "step": step + 1,
                "q": args.q,
                "num_prompts": len(batch),
                "rollouts": args.rollouts,
                "loss": round(step_loss, 6),
                "grad_norm_pre_clip": round(grad_norm_pre, 6),
                "log_w_bar_mean": round(mean_lw_bar, 3),
                "log_w_min": round(min(step_log_w_mins), 3),
                "log_w_max": round(max(step_log_w_maxs), 3),
                "p_hat_M_mean": round(math.exp(max(mean_lw_bar, -700.0)), 12),
                "num_neg_inf": step_neg_inf,
                "mean_resp_tokens": round(sum(step_resp_lens) / len(step_resp_lens), 1),
                "stop_reasons": dict(reason_counts),
                "gen_tokens": gen_toks,
                "gen_sec": round(gen_sec, 2),
                "gen_tok_per_sec": round(gen_toks / max(gen_sec, 1e-6), 1),
                "bwd_tokens": bwd_toks,
                "bwd_sec": round(bwd_sec, 2),
                "bwd_tok_per_sec": round(bwd_toks / max(bwd_sec, 1e-6), 1),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
            }
        )

    # Small eval check (pass@1, pass@k, majority@k).
    model.config.use_cache = True
    eval_metrics = evaluate_small(
        model=model,
        tokenizer=tokenizer,
        eval_items=eval_subset,
        n_samples=args.eval_n,
        max_think_tokens=args.max_think_tokens,
        max_answer_tokens=args.max_answer_tokens,
        think_end_id=think_end_id,
        eos_only_ids=eos_only_ids,
        device=device,
        autocast_dtype=autocast_dtype,
        gen_batch_size=gen_bs,
    )
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    total_sec = time.perf_counter() - t_script_start
    log_row({"type": "eval", **eval_metrics})
    log_row(
        {
            "type": "summary",
            "gpu": gpu_name,
            "vram_total_gb": round(vram_gb, 2),
            "peak_vram_gb": round(peak_vram_gb, 2),
            "autocast_dtype": str(autocast_dtype),
            "model": args.model,
            "q": args.q,
            "num_prompts": args.num_prompts,
            "rollouts": args.rollouts,
            "max_think_tokens": args.max_think_tokens,
            "total_train_gen_tokens": total_train_gen_tokens,
            "total_gen_sec": round(total_gen_sec, 2),
            "avg_gen_tok_per_sec": round(total_train_gen_tokens / max(total_gen_sec, 1e-6), 1),
            "total_train_bwd_tokens": total_train_bwd_tokens,
            "total_bwd_sec": round(total_bwd_sec, 2),
            "avg_bwd_tok_per_sec": round(total_train_bwd_tokens / max(total_bwd_sec, 1e-6), 1),
            "total_wall_sec": round(total_sec, 2),
        }
    )

    print("===METRICS_JSONL_BEGIN===")
    print(out_path.read_text(encoding="utf-8").strip())
    print("===METRICS_JSONL_END===")
    print("[done] smoke_garl.py completed cleanly.")


if __name__ == "__main__":
    main()
