# Commitment Tuning — From-Scratch Single-GPU Replication

> **Training reasoning models directly from raw `(question, answer)` pairs — no annotated rationales, no task prompts, no external verifiers — on a single 22 GB NVIDIA L4.**

A clean, self-contained PyTorch + vLLM replication of **Gradient-Amplified RL (GARL)** from Google Research's [*How Fast Should a Model Commit to Supervision? Training Reasoning Models on the Tsallis Loss Continuum*](https://arxiv.org/abs/2604.25907) (Lin & Ie, `arXiv:2604.25907v4`).

---

## Abstract

Standard reasoning post-training relies on a fragile two-stage recipe: **SFT on human-annotated rationales**, followed by **RLVR on verifiable rewards**. Remove the annotated rationales and the pipeline collapses — SFT cannot start, and raw RLVR stalls at `0%` accuracy because an unprompted base model almost never guesses a valid formatted answer by chance.

**Commitment Tuning** reveals a remarkably clean unification behind this failure. Indexed by a single scalar **commitment parameter** *q* ∈ [0, 1], the Tsallis *J*<sub>Q</sub> loss continuum smoothly bridges:

- ***q* = 0 (RLVR / VeriFree):** unbiased and noise-robust, but trapped in cold start for Ω(1/*p*<sub>0</sub>) time.
- ***q* = 1 (log marginal likelihood / latent-trace MLE):** escapes cold start in Θ(log(1/*p*<sub>0</sub>)) time, but memorizes label noise just as aggressively.

The entire family shares **one gradient direction** and differs only by a **per-example amplification factor** *P*<sub>θ</sub><sup>−*q*</sup> (Equation 1, **Figure 1A**):

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/eq_tsallis_dark.png" />
    <img src="assets/eq_tsallis_light.png" width="90%" alt="Equation 1: Tsallis J_Q gradient identity" />
  </picture>
  <br />
  <sub><b>Equation (1).</b> Shared gradient direction across the Tsallis <i>J</i><sub>Q</sub> loss continuum; only the per-example amplification <i>P</i><sub>θ</sub><sup>−<i>q</i></sup> changes with <i>q</i>.</sub>
</p>

No global learning-rate schedule can imitate *P*<sub>θ</sub><sup>−*q*</sup>: it selectively magnifies the gradient on *hard, unmastered examples* by orders of magnitude while staying gentle on examples the model already solves (**Figure 1A**). Using **one single-GPU L4**, our from-scratch implementation replicates the cold-start escape from raw FinQA pairs with **zero task prompts and zero rationales** (**Figure 1B** shows the paper's target results): in just 50 optimizer steps (`bs=32, M=8, max_think=512`), `Qwen/Qwen3-0.6B` leaps from **`0.0%` at step 25** to **`11.3%` `p@1` / `35.9%` `p@16` / `21.1%` `m@16`** (`q=0.75`) and **`10.8%` `p@1` / `38.3%` `p@16` / `23.4%` `m@16`** (`q=1.00`), while `q=0.00` and `q=0.50` remain at `0.0%`.

<p align="center">
  <img src="assets/tsallis_continuum.png" width="100%" alt="Figure 1: Tsallis J_Q continuum gradient amplification and paper targets" />
  <br />
  <sub><b>Figure 1.</b> <i>The Commitment Tuning continuum and replication targets.</i> <b>(A)</b> Per-example gradient amplification <i>P</i><sub>θ</sub><sup>−<i>q</i></sup> versus answer probability <i>P</i><sub>θ</sub> on log-log axes across <i>q</i> ∈ {0, 0.25, 0.5, 0.75, 1.0}; in the cold-start regime (<i>p</i><sub>0</sub> ≪ 1, shaded), <i>q</i> = 0 stalls at scale 1 while <i>q</i> ≥ 0.75 amplifies gradients by 10<sup>4</sup>×–10<sup>6</sup>×. <b>(B)</b> Target FinQA test accuracy for <code>Qwen/Qwen3-0.6B</code> from Tables 1–2 of Lin &amp; Ie (2026) under clean supervision and 20% swapped answers, showing <i>q</i> = 0.75 losing ≤3% relative on <code>p@1</code> versus −29% for <i>q</i> = 1.00.</sub>
</p>

---

## Measured Cold-Start Escape (`Qwen/Qwen3-0.6B`, FinQA, Single L4)

Training starts **completely cold**: system prompt `"You are a helpful assistant."`, raw linearized FinQA document/table/question, no task instruction, no formatting hint, and no annotated chain-of-thought. **Figure 2** plots the complete 50-step dynamics across all four tested values of *q*.

<p align="center">
  <img src="assets/cold_start_escape.png" width="100%" alt="Figure 2: Measured 50-step cold-start dynamics across q=0.00, 0.50, 0.75, 1.00" />
  <br />
  <sub><b>Figure 2.</b> <i>Complete 4-point cold-start sweep on FinQA</i> (<code>Qwen/Qwen3-0.6B</code>, single NVIDIA L4, <code>bs=32, M=8, max_think=512, lr=5e-7</code>, seed 42). <b>(A)</b> Mean teacher-forced answer log-likelihood log <i>w̄<sub>M</sub></i> (nats) over training steps; <i>q</i> = 0.00 stalls flat while <i>q</i> ≥ 0.75 crosses a sharp escape cliff between steps 30 and 40 (shaded). <b>(B)</b> Pre-clip gradient norm on a log axis spanning 15 orders of magnitude, showing <i>q</i> = 0.00 underflowing below AdamW ε = 10<sup>−8</sup>, <i>q</i> = 0.50 creeping through 10<sup>−5</sup>→0.4, and <i>q</i> = 1.00 clipped at 1.0 from step 1. <b>(C)</b> Fraction of sampled rollouts voluntarily emitting <code>&lt;/think&gt;</code> before the 512-token cap.</sub>
</p>

### What Figure 2 Reveals
1. **Two-phase cold-start escape (Figure 2A):** Across all 4 commitment settings, `q = 0.00` stays frozen at `−48` nats (`0.0%`). `q = 0.50` creeps slowly (`−47.4 → −25.6` nats, still `0.0%` at step 50). Both **`q = 0.75` and `q = 1.00`** climb +16 nats during format discovery (steps 1–25, still `0.0%` exact match), then cross a sharp **escape cliff between steps 30 and 40** (`−24 → −9`, best sample reaching `−0.04`).
2. **A subtle `grad_clip` + AdamW ε finding (Figure 2B):** Gradient norms span **15 orders of magnitude** across *q* ∈ [0, 1]. At `q = 0.00`, gradients underflow below AdamW's ε = 10<sup>−8</sup> (`0.0` logged), completely freezing learning. At `q = 0.50`, `grad_norm` starts at `2.3×10⁻⁵` (≫ ε), so AdamW's scale-invariance lets it creep slowly upward. Meanwhile, `q = 1.00` starts at **`283.0`** (**7,900× larger** than `q = 0.75`'s **`0.036`**) and hits `grad_clip = 1.0` from step 1 — yet both `q = 0.75` and `q = 1.00` escape in the same window, and **`q = 0.75` edges `q = 1.00` on `p@1` (`11.28%` vs `10.84%`, Figure 3A)**.
3. **Format crystallization (Figure 2C):** The fraction of rollouts voluntarily terminating with `</think>` rises from `~38–45%` to **`~75–82%`** for `q ≥ 0.75`, tightening average trace length from `~460` → `352–382` tokens.

### Mini-Sweep Results (`bs=32`, `M=8`, `max_think=512`, `lr=5e-7`, 50 steps)

| *q* | Status | Step 25 `p@1 / m@16 / p@16` | Step 50 `p@1` | Step 50 `m@16` | Step 50 `p@16` | Parse Rate | Log File |
|---:|---|---:|---:|---:|---:|---:|---|
| `0.00` | **Done** (`3.3 hr`, ~9.0 CU) | `0.0 / 0.0 / 0.0` | `0.00%` | `0.00%` | `0.00%` | `0.0%` | [`sweep_opt_c_q000_050.jsonl`](logs/sweep_opt_c_q000_050.jsonl) |
| `0.50` | **Done** (`3.2 hr`, ~8.8 CU) | `0.0 / 0.0 / 0.0` | `0.00%` | `0.00%` | `0.00%` | `0.0%` | [`sweep_opt_c_q000_050.jsonl`](logs/sweep_opt_c_q000_050.jsonl) |
| **`0.75`** | **Done** (`3.2 hr`, ~8.7 CU) | `0.0 / 0.0 / 0.0` | **`11.28%`** | `21.09%` | `35.94%` | `63.1%` | [`sweep_opt_c_q075_100.jsonl`](logs/sweep_opt_c_q075_100.jsonl) |
| **`1.00`** | **Done** (`3.1 hr`, ~8.5 CU) | `0.0 / 0.0 / 0.0` | `10.84%` | **`23.44%`** | **`38.28%`** | **`74.6%`** | [`sweep_opt_c_q075_100.jsonl`](logs/sweep_opt_c_q075_100.jsonl) |

*Evaluated on 128 FinQA dev prompts × 16 samples using the paper's reshaped reward (last `<answer>...</answer>` after `</think>`, exact verbatim match). **Figure 3A** compares step-50 dev scores across all four *q* values, and **Figure 3B** breaks down the single-L4 optimizer step time before and after our backward/scoring optimizations. RQ2 (`--noise-frac 0.2`, `q = 0.75` vs `1.00`) is running next.*

<p align="center">
  <img src="assets/eval_and_systems.png" width="100%" alt="Figure 3: Cold-start evaluation bars and single-L4 systems breakdown" />
  <br />
  <sub><b>Figure 3.</b> <i>Evaluation summary and single-GPU engineering profile.</i> <b>(A)</b> FinQA dev metrics at step 50 (128 prompts × 16 samples, reshaped exact-match reward): all four <i>q</i> values score 0.0% at step 25; by step 50, <i>q</i> = 0.00 and <i>q</i> = 0.50 remain 0.0% while <i>q</i> = 0.75 edges <i>q</i> = 1.00 on <code>p@1</code> (11.3% vs 10.8%) and <i>q</i> = 1.00 leads on <code>m@16</code>, <code>p@16</code>, and parse rate. <b>(B)</b> Measured single-L4 wall time per optimizer step comparing the initial vLLM prototype (<code>953s</code>, <code>bs=64, M=16, max=1024</code>) against optimized Option C (<code>210s</code>, <code>bs=32, M=8, max=512</code>; vLLM prefix-cached scoring = <code>16.5s</code>, sync = <code>0.03s</code>).</sub>
</p>

---

## Exact Mathematics & Numerical Stability

For each prompt (*x*<sup>*</sup>, *y*<sup>*</sup>), draw *M* traces *z*<sup>(1)</sup>, …, *z*<sup>(*M*)</sup> ~ *p*<sub>θ</sub>(· | *x*<sup>*</sup>) and define the teacher-forced answer likelihood *w*<sub>*m*</sub> = *p*<sub>θ</sub>(*y*<sup>*</sup> | *x*<sup>*</sup>, *z*<sup>(*m*)</sup>) on `</think>\n<answer>{y*}</answer>`. GARL (Alg. 1 + Sec. E.4) yields **Equation (2)**:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/eq_garl_dark.png" />
    <img src="assets/eq_garl_light.png" width="98%" alt="Equation 2: GARL RLOO estimator with 1/M^q normalization" />
  </picture>
  <br />
  <sub><b>Equation (2).</b> GARL Monte Carlo estimator with leave-one-out control variate <i>w̄</i><sub>¬<i>m</i></sub> and 1/<i>M<sup>q</sup></i> advantage bounding (score-function term left, pathwise answer-likelihood term right).</sub>
</p>

Because *w̄*<sub>*M*</sub> = (1/*M*) ∑<sub>*j*</sub> *w*<sub>*j*</sub> ≥ *w*<sub>*m*</sub>/*M*, for every *q* ∈ [0, 1] we have *w*<sub>*m*</sub> / *w̄*<sub>*M*</sub><sup>*q*</sup> ≤ *M*<sup>*q*</sup>. Computing everything in **`float64` log-space** with exact masked leave-one-out `logsumexp` (see `garl_coefficients_logspace` in [`train_garl_vllm.py`](train_garl_vllm.py)) guarantees every exponent is ≤ 0 — **zero overflow and zero `0/0` NaNs even when *w*<sub>*m*</sub> = 10<sup>−200</sup>**.

---

## Single-GPU Systems Engineering

This codebase is **built from scratch** (not a fork of `VeriFree`, which requires multi-GPU DeepSpeed/Ray/`oat-llm`) to run cleanly on a single **22 GB NVIDIA L4** (step-time profile in **Figure 3B**):

| Component | Implementation | Why It Matters |
|---|---|---|
| **Fast rollouts** | In-process `vLLM` (`VLLM_ENABLE_V1_MULTIPROCESSING=0`) | **`2,400–2,645 tok/s`** on L4 (**16×** faster than eager HF `generate` at `154 tok/s`). |
| **Prefix-cached scoring** | `score_suffix_vllm` (`prompt_logprobs=0`) | **`16.1s` vs `120.7s`** PyTorch (`25k tok/s`, `MAE = 0.326` nats across ~10-tok suffix). |
| **Zero-OOM logits** | Packed completion-only `lm_head` + checkpointed 512-tok `fp32` CE | Slices away prompt tokens and avoids materializing `(L, 151936)` logits (`~300 MB` vs `>3 GiB`). |
| **Exact `lr = 5e-7` updates** | GPU `bf16` weights + `fp32` grad accumulator + **CPU `fp32` master AdamW** | Prevents `lr = 5e-7` updates and 128-micro-batch grads from rounding to zero in pure `bf16`. |
| **Instant policy sync** | `vllm_model.load_weights(...)` + prefix-cache reset | **`0.03–0.05s`** per step; asserted **`embed diff = 0.0`, `l0.down_proj diff = 0.0`**. |
| **Multi-*q* single-VM loop** | `--q-list 0.75,1.0` | Restores initial `fp32` CPU snapshot between *q* runs, saving `~5.5 min` of install/compile per *q*. |

---

## Quickstart

### 1. Smoke Test (pure PyTorch / HF, no `vllm`)
```bash
colab run --gpu L4 --timeout 3600 smoke_garl.py
```

### 2. Multi-*q* Cold-Start Run (`vLLM`, single 22 GB L4)
```bash
caffeinate -i colab run --gpu L4 --timeout 86400 train_garl_vllm.py \
  --q-list 0.75,1.0 \
  --batch-size 32 --rollouts 8 --max-think-tokens 512 --max-steps 50 \
  --eval-every 25 --eval-prompts 128 --eval-n 16 \
  --vllm-gpu-mem 0.45 --mb-max-tokens 16384 --mb-max-bs 8 --lm-chunk-size 512 \
  --grad-ckpt --score-backend vllm --require-gpu L4
```

### 3. 20% Label-Noise Test (Paper RQ2)
Add `--noise-frac 0.2` to swap 20% of training answers to random answers drawn from other training examples.

### 4. Regenerate Figures & Equation Images
```bash
uv run --with matplotlib --with numpy python scripts/plot_results.py
```

---

## Repository Layout

```text
commitment-tuning/
├── train_garl_vllm.py          # Main single-GPU vLLM + packed fp32-master GARL trainer
├── smoke_garl.py               # Minimal HF/PyTorch smoke test + w_M -> 0 edge checks
├── probe_gpu.py                # Tiny GPU/VRAM probe
├── scripts/plot_results.py     # Reproducible script generating assets/*.png from logs/
├── assets/                     # README figures + dark/light equation renders
├── logs/                       # Exact raw JSONL logs from every benchmark & sweep run
├── AGENTS.md                   # Compute guardrails & paper reference targets (GEMINI.md -> AGENTS.md)
└── LICENSE                     # MIT
```

> **Dataset note:** `dreamerdeo/finqa` on Hugging Face relies on a legacy `finqa.py` loading script unsupported in `datasets >= 4.0`. Our scripts load `train/dev/test.json` directly from [`czyssrs/FinQA`](https://github.com/czyssrs/FinQA) with the paper's Figure 3 linearization and `<8000`-character filter, matching the paper's split sizes **exactly**: `6145 / 872 / 1132`.

---

## Planned Follow-Ups
1. **RQ2 (20% answer-swap noise, queued):** comparing `q = 0.75` vs `q = 1.00`.
2. Isolate **unclipped vs clipped (`grad_clip=1.0`)** dynamics on `q = 0.75` vs `q = 1.00`.
3. Test **annealed *q* schedules** (1.0 → 0.75 → 0.0, explicitly left as future work in Sec. 5.1 of the paper).

---

## References
- Lin, C.-C., & Ie, E. (2026). *How Fast Should a Model Commit to Supervision? Training Reasoning Models on the Tsallis Loss Continuum.* [`arXiv:2604.25907`](https://arxiv.org/abs/2604.25907) | [Google Research Blog](https://research.google/blog/commitment-tuning-training-reasoning-models-without-annotated-rationales/)
- Zhou, X. et al. (2025). *Reinforcing General Reasoning without Verifiers (VeriFree).* [`arXiv:2505.21493`](https://arxiv.org/abs/2505.21493) | [`sail-sg/VeriFree`](https://github.com/sail-sg/VeriFree)
- Chen, Z. et al. (2021). *FinQA: A Dataset of Numerical Reasoning over Financial Data.* [`czyssrs/FinQA`](https://github.com/czyssrs/FinQA)
