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

No global learning-rate schedule can imitate *P*<sub>θ</sub><sup>−*q*</sup>: it selectively magnifies the gradient on *hard, unmastered examples* by orders of magnitude while staying gentle on examples the model already solves (**Figure 1A**). Using **one single-GPU L4**, our from-scratch implementation replicates **both** core findings of the paper (**Figure 1B** shows the paper's target results) from raw FinQA pairs with **zero task prompts and zero rationales**:

1. **Cold-start phase transition (Figure 2–3):** in 50 optimizer steps (`bs=32, M=8, max_think=512`), `Qwen/Qwen3-0.6B` leaps from **`0.0%` at step 25** to **`11.3%` `p@1` / `35.9%` `p@16` / `21.1%` `m@16`** (`q=0.75`) and **`10.8%` `p@1` / `38.3%` `p@16` / `23.4%` `m@16`** (`q=1.00`), while `q=0.00` and `q=0.50` remain at `0.0%`.
2. **Label-noise robustness (RQ2, Figure 4):** swapping 20% of training answers barely touches **`q=0.75`** (`p@1`: **`−2.1%`** rel, `p@16`: **`0.0%`**, `m@16`: **`+7.4%`**), whereas **`q=1.00`** drops sharply (`p@1`: **`−16.2%`**, `m@16`: **`−30.0%`**, `p@16`: **`−12.3%`**) even though its format parse rate stays flat (`74.6% → 75.5%`).
3. **100-step clean crossover (Figure 5):** extending to 100 steps reveals why `q=0.75` wins in Paper Table 1 — `q=1.00` stalls at `9.9%` `p@1` while compressing traces to `298` tokens (`93.7%` parse), whereas **`q=0.75`** keeps climbing to **`15.9%` `p@1` (+61% rel vs `q=1.00`) and `45.3%` `p@16`** (`best m@16 = 25.8%`).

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

*Evaluated on 128 FinQA dev prompts × 16 samples using the paper's reshaped reward (last `<answer>...</answer>` after `</think>`, exact verbatim match). **Figure 3A** compares step-50 dev scores across all four *q* values, and **Figure 3B** breaks down the single-L4 optimizer step time before and after our backward/scoring optimizations.*

<p align="center">
  <img src="assets/eval_and_systems.png" width="100%" alt="Figure 3: Cold-start evaluation bars and single-L4 systems breakdown" />
  <br />
  <sub><b>Figure 3.</b> <i>Evaluation summary and single-GPU engineering profile.</i> <b>(A)</b> FinQA dev metrics at step 50 (128 prompts × 16 samples, reshaped exact-match reward): all four <i>q</i> values score 0.0% at step 25; by step 50, <i>q</i> = 0.00 and <i>q</i> = 0.50 remain 0.0% while <i>q</i> = 0.75 edges <i>q</i> = 1.00 on <code>p@1</code> (11.3% vs 10.8%) and <i>q</i> = 1.00 leads on <code>m@16</code>, <code>p@16</code>, and parse rate. <b>(B)</b> Measured single-L4 wall time per optimizer step comparing the initial vLLM prototype (<code>953s</code>, <code>bs=64, M=16, max=1024</code>) against optimized Option C (<code>210s</code>, <code>bs=32, M=8, max=512</code>; vLLM prefix-cached scoring = <code>16.5s</code>, sync = <code>0.03s</code>).</sub>
</p>

---

## Measured Noise Robustness — RQ2 (20% Swapped Answers)

To test the paper's second claim (**RQ2**), we ran the exact same single-L4 setup (`bs=32, M=8, max_think=512, lr=5e-7, grad_clip=1.0`, seed 42, 50 steps) with **`--noise-frac 0.2`**: 1,229 of 6,145 FinQA training answers replaced by random answers drawn from other training examples. **Figure 4** compares clean and noisy step-50 scores side by side against Tables 1–2 of Lin & Ie (2026).

<p align="center">
  <img src="assets/noise_robustness.png" width="100%" alt="Figure 4: RQ2 clean vs 20% noise comparison and relative drop vs paper" />
  <br />
  <sub><b>Figure 4.</b> <i>RQ2 noise robustness on FinQA with 20% swapped answers</i> (<code>Qwen/Qwen3-0.6B</code>, single NVIDIA L4, 50 steps, seed 42; 128 dev prompts × 16 samples). <b>(A)</b> Step-50 scores under clean supervision (solid) versus 20% answer-swap noise (hatched): format parse rates remain intact (+0.9 to +1.5 pp), isolating the accuracy drop at <i>q</i> = 1.00 to wrong-answer memorization rather than format collapse. <b>(B)</b> Relative change under 20% noise compared against Tables 1–2 of Lin &amp; Ie (2026), with the paper's ±3% robustness band shaded; <i>q</i> = 0.75 stays robust across all three metrics while <i>q</i> = 1.00 loses 12–30% relative.</sub>
</p>

| *q* | Metric | Clean (Step 50) | 20% Noise (Step 50) | Abs Δ | Rel Δ (Ours) | Paper Rel Δ |
|---:|---|---:|---:|---:|---:|---:|
| **`0.75`** | `p@1` | `11.28%` | `11.04%` | `−0.24 pp` | **`−2.1%`** | `−3.0%` |
| **`0.75`** | `m@16` | `21.09%` | `22.66%` | `+1.57 pp` | **`+7.4%`** | `−1.3%` |
| **`0.75`** | `p@16` | `35.94%` | `35.94%` | `0.00 pp` | **`0.0%`** | `−0.3%` |
| **`0.75`** | Parse | `63.09%` | `64.60%` | `+1.51 pp` | `+2.4%` | — |
| **`1.00`** | `p@1` | `10.84%` | `9.08%` | `−1.76 pp` | **`−16.2%`** | `−28.8%` |
| **`1.00`** | `m@16` | `23.44%` | `16.41%` | `−7.03 pp` | **`−30.0%`** | `−18.5%` |
| **`1.00`** | `p@16` | `38.28%` | `33.59%` | `−4.69 pp` | **`−12.3%`** | `−12.4%` |
| **`1.00`** | Parse | `74.61%` | `75.49%` | `+0.88 pp` | `+1.2%` | — |

*Raw log: [`sweep_opt_c_noise20_q075_100.jsonl`](logs/sweep_opt_c_noise20_q075_100.jsonl) (step 25 was `0.0%` for both *q* = 0.75 and *q* = 1.00; wall time `3.2 hr` per *q*, ~8.9 CU per *q*).*

### What Figure 4 Reveals
1. **Tight directional and quantitative replication (Figure 4B):** Even at 50 steps (`bs=32, M=8`), `q = 0.75` matches the paper's noise-insensitivity signature (`p@1`: **`−2.1%`** vs paper `−3.0%`; `p@16`: **`0.0%`** vs paper `−0.3%`; `m@16` ticks `+7.4%` within 128-prompt eval variance), while `q = 1.00` collapses **`−12.3%` to `−30.0%`** across all three metrics (matching the paper's `−12.4%` `p@16` drop almost to the decimal).
2. **Memorization, not format collapse (Figure 4A):** Under 20% noise, `q = 1.00`'s `<answer>...</answer>` parse rate actually nudges *up* (`74.6% → 75.5%`), and its `</think>` stop rate hits `80.1%` (vs `82.4%` clean). The model learns formatting identically — the drop comes purely from fitting the corrupted answers harder.
3. **Why `grad_clip = 1.0` did *not* mask RQ2:** Global clipping only rescales the total norm of the *batch-summed* gradient. Within each batch, the *relative* weight of a low-probability swapped answer versus an easy clean example still scales as *P*<sub>θ</sub><sup>−*q*</sup> — so `q = 1.00` still steers the clipped update direction disproportionately toward corrupted pairs compared with `q = 0.75`.

---

## 100-Step Clean Extension — Why *q* = 0.75 Overtakes *q* = 1.00

At step 50, `q = 0.75` and `q = 1.00` were still neck-and-neck (`q = 1.00` even led parse rate and early `m@16`). Extending **both** runs to **100 steps** (`~0.52` FinQA epoch, identical seed 42, single NVIDIA L4, `eval@25,50,75,100`) cleanly reproduces Paper Table 1's accuracy ordering — and exposes `q = 1.00`'s **over-commitment** mechanism (**Figure 5**).

<p align="center">
  <img src="assets/horizon_100steps.png" width="100%" alt="Figure 5: 100-step clean extension showing q=0.75 overtaking q=1.00" />
  <br />
  <sub><b>Figure 5.</b> <i>100-step clean extension on FinQA</i> (<code>Qwen/Qwen3-0.6B</code>, single NVIDIA L4, <code>bs=32, M=8, max_think=512, lr=5e-7</code>, seed 42; 128 dev prompts × 16 samples). <b>(A)</b> <code>p@1</code> climbs steadily for <i>q</i> = 0.75 (11.8% → 13.4% → 15.9%) while <i>q</i> = 1.00 stalls after step 50 (10.5% → 10.2% → 9.9%). <b>(B)</b> <code>p@16</code> crosses over between steps 50 and 75, ending at 45.3% vs 39.8% (+5.5 pp); <i>q</i> = 0.75 peaks at <code>m@16</code> = 25.8% at step 75. <b>(C)</b> <i>Over-commitment signature:</i> <i>q</i> = 1.00 drives higher answer parse rate (93.7% vs 88.7%, dotted) while compressing thinking traces further (298 vs 325 tokens, solid 5-step average).</sub>
</p>

| Step | `q=0.75` `p@1` | `q=1.00` `p@1` | `q=0.75` `p@16` | `q=1.00` `p@16` | `q=0.75` `m@16` | `q=1.00` `m@16` | `q=0.75` Parse | `q=1.00` Parse |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `25` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.0%` | `0.0%` |
| `50` | `11.82%` | `10.45%` | `35.16%` | `36.72%` | `24.22%` | `17.97%` | `63.8%` | `71.3%` |
| `75` | `13.38%` | `10.16%` | `42.97%` | `37.50%` | **`25.78%`** | `19.53%` | `82.0%` | `87.6%` |
| **`100`** | **`15.92%`** | `9.91%` | **`45.31%`** | `39.84%` | `22.66%` | `25.00%` | `88.7%` | **`93.7%`** |

*Raw logs: [`sweep_opt_c_100steps_q075.jsonl`](logs/sweep_opt_c_100steps_q075.jsonl) (`6.2 hr`, ~16.7 CU) and [`sweep_opt_c_100steps_q100.jsonl`](logs/sweep_opt_c_100steps_q100.jsonl) (`5.9 hr`, ~15.9 CU). Step 50 closely matches our independent 50-step runs above.*

### What Figure 5 Reveals
1. **Clean crossover matching Paper Table 1 (Figure 5A–B):** By step 100, **`q = 0.75`** outperforms `q = 1.00` by **`+60.6%` relative on `p@1` (`15.92%` vs `9.91%`)** and **`+5.47 pp` on `p@16` (`45.31%` vs `39.84%`)** — mirroring the paper's advantage (`30.5%` vs `21.9%` `p@1`, `+39%` rel).
2. **Mechanism — premature sharpening under *q* = 1.00 (Figure 5C):** `q = 1.00` pushes training log-likelihood higher (`−5.06` nats at step 75 vs `−6.52` for `q = 0.75`), hits **`93.7%` parse rate**, and shrinks average thinking length down to **`298` tokens** (`−26` tokens shorter than `q = 0.75`) — yet stops gaining `p@1` after step 50. `q = 0.75` trades a slightly gentler format-lock rate for substantially stronger reasoning generalization.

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
1. ~~**RQ2 (20% answer-swap noise):** comparing `q = 0.75` vs `q = 1.00`.~~ **Done** (see **Figure 4**).
2. ~~**100-step clean extension:** `q = 0.75` vs `q = 1.00`.~~ **Done** (see **Figure 5**).
3. Test **annealed *q* schedules** (`--q-schedule 1-33:1.0,34-66:0.75,67-100:0.0`, already implemented in [`train_garl_vllm.py`](train_garl_vllm.py); left as future work in Sec. 5.1 of the paper).

---

## References
- Lin, C.-C., & Ie, E. (2026). *How Fast Should a Model Commit to Supervision? Training Reasoning Models on the Tsallis Loss Continuum.* [`arXiv:2604.25907`](https://arxiv.org/abs/2604.25907) | [Google Research Blog](https://research.google/blog/commitment-tuning-training-reasoning-models-without-annotated-rationales/)
- Zhou, X. et al. (2025). *Reinforcing General Reasoning without Verifiers (VeriFree).* [`arXiv:2505.21493`](https://arxiv.org/abs/2505.21493) | [`sail-sg/VeriFree`](https://github.com/sail-sg/VeriFree)
- Chen, Z. et al. (2021). *FinQA: A Dataset of Numerical Reasoning over Financial Data.* [`czyssrs/FinQA`](https://github.com/czyssrs/FinQA)
