# Commitment Tuning Replication — Guardrails & Project Conventions

Replicating core claims of *How Fast Should a Model Commit to Supervision? Training Reasoning Models on the Tsallis Loss Continuum* (Lin & Ie, arXiv:2604.25907v4) starting with `Qwen/Qwen3-0.6B` on FinQA.

## Compute Guardrails (`google-colab-cli`)
1. **Check balance & leaks before and after every run:** Always run `colab usage` and `colab sessions` before allocating compute and after finishing runs to confirm zero leaked VMs.
2. **Always set an explicit `--timeout`:** Never rely on the default 30s timeout; pass e.g. `--timeout 3600` for smoke tests and `--timeout 86400` for full sweeps.
3. **Prevent host sleep mid-run:** Wrap blocking `colab run` commands in `caffeinate -i` on macOS so sleep cannot drop the WebSocket.
4. **Verify GPU & VRAM immediately on startup:** Print `torch.cuda.get_device_name(0)` and total VRAM on script startup; abort loudly on an unexpected T4 during full sweeps (T4/L4 fallback allowed only for tiny smoke tests). Watch for intermittent HTTP 503s on A100/L4/G4 allocations.
5. **Prefer `colab run` over long-lived `colab new` sessions:** `colab run` auto-releases the VM on exit. Emit compact `metrics.jsonl` logs between sentinel markers so unattended runs leave zero leaked state.
6. **Auth recovery (`google-colab-cli` has no `colab login`):** Run `colab --auth=oauth2 sessions` or use `--auth=adc` with the required scopes; check active identity with `colab whoami`.
7. **GARL numerical stability:** Compute `w_m`, `w_bar_M`, `w_bar_not_m`, and centered weights `c_m` strictly in log-space (`float64`) to prevent underflow/NaN as `w_M -> 0` at high `q`. Log pre-clip gradient norms every step, assert finite loss/gradients, and note that `w_m / w_bar_M^q <= M^q` mathematically for `q in [0, 1]`.

## Paper Reference Settings (arXiv:2604.25907v4)
- **Model:** `Qwen/Qwen3-0.6B` (cold-start: system message `"You are a helpful assistant."`, user message = raw linearized example only, no task prompt or format instructions, `enable_thinking=True`).
- **Dataset:** FinQA from `czyssrs/FinQA` JSONs (`dreamerdeo/finqa` uses legacy `finqa.py` unsupported in `datasets>=4.0`). Exact `<8000`-char subset matches the paper: `6145` train / `872` val / `1132` test.
- **Canonical completion:** `</think>\n<answer>{y*}</answer>` (`</think>` token id `151668`).
- **Loss (GARL, Alg. 1 + Sec. E.4):** `c_m = (w_m / w_bar_M^q - w_bar_not_m^(1-q)) / M^q in [-1, 1]`, pathwise coeff `(w_m / w_bar_M^q) / M^q in [0, 1]`.
- **Training hyperparams:** AdamW, `lr=5e-7` constant (use fp32 master weights + bf16 autocast so `5e-7` updates do not round to zero in pure bf16), batch size 64, 2 epochs (192 steps), `M=32`, temp 1.0 (no top-k/top-p), no KL penalty, eval every 50 steps (`n=16`, reshaped reward: last `<answer>...</answer>` after `</think>` exact verbatim match).
- **Target replication numbers (Tables 1 & 2, Qwen3-0.6B, FinQA):**
  - Plain GRPO / GARL `q <= 0.5`: `0 / 0 / 0` (p@1 / p@16 / m@16)
  - GARL `q = 0.75` clean: `30.5±0.3 / 61.5±0.4 / 38.6±0.6`
  - GARL `q = 1.0` clean: `21.9 / 58.7 / 33.5`
  - GARL `q = 0.75` 20% noise: `29.6 / 61.3 / 38.1` (<=3% rel drop)
  - GARL `q = 1.0` 20% noise: `15.6 / 51.4 / 27.3` (12–29% rel drop)
