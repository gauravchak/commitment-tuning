#!/usr/bin/env python3
"""Generate publication-quality README figures for Commitment Tuning replication.

Reads measured JSONL logs from `logs/` and writes 5 high-DPI PNG figures into `assets/`:
  1. assets/tsallis_continuum.png   — Theoretical P_theta^(-q) amplification + paper targets
  2. assets/cold_start_escape.png   — Measured 50-step dynamics (q=0.75 vs q=1.0)
  3. assets/eval_and_systems.png    — Eval jump (step 25 -> 50) + single-L4 systems breakdown
  4. assets/noise_robustness.png    — RQ2: clean vs 20%-noise accuracy & paper rel-Δ comparison
  5. assets/horizon_100steps.png    — 100-step clean extension: q=0.75 overtakes q=1.00
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

# Clean publication palette (colorblind-safe, high contrast on light background)
BG = "#ffffff"
PANEL = "#f8fafc"
GRID = "#e2e8f0"
TEXT = "#0f172a"
MUTED = "#475569"
C_Q0 = "#94a3b8"
C_Q25 = "#64748b"
C_Q50 = "#0ea5e9"
C_Q75 = "#0f766e"   # deep teal (hero sweet-spot)
C_Q100 = "#d97706"  # warm amber
C_ACCENT = "#dc2626"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.frameon": True,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#cbd5e1",
    "legend.fontsize": 8.5,
    "font.family": "DejaVu Sans",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
})


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def make_tsallis_continuum() -> None:
    fig = plt.figure(figsize=(11.6, 4.4), dpi=220)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.2, 1.0], wspace=0.28)

    # Left: Exact gradient amplification factor P_theta^(-q)
    ax1 = fig.add_subplot(gs[0])
    p = np.logspace(-6, 0, 500)
    curves = [
        (0.00, C_Q0,   "--", 1.8, r"$q = 0.00$  (RLVR / VeriFree — $\Omega(1/p_0)$)"),
        (0.25, C_Q25,  ":",  1.6, r"$q = 0.25$"),
        (0.50, C_Q50,  "-.", 1.9, r"$q = 0.50$"),
        (0.75, C_Q75,  "-",  2.8, r"$q = 0.75$  (sweet spot — escapes & resists noise)"),
        (1.00, C_Q100, "-",  2.3, r"$q = 1.00$  (log-MLE / IWAE — $\Theta(\log(1/p_0))$)"),
    ]
    for q, col, ls, lw, lbl in curves:
        ax1.loglog(p, p ** (-q), color=col, linestyle=ls, linewidth=lw, label=lbl)

    # Highlight cold-start regime
    ax1.axvspan(1e-6, 1e-3, color="#fef3c7", alpha=0.45, zorder=0)
    ax1.text(2.2e-6, 2.2e5, "Cold-start\nregime\n($p_0 \\ll 1$)", fontsize=8, color="#92400e", va="top")

    ax1.set_xlim(1e-6, 1.0)
    ax1.set_ylim(0.8, 1.8e6)
    ax1.grid(True, which="major", alpha=0.9)
    ax1.grid(True, which="minor", alpha=0.3, linestyle=":")
    ax1.set_xlabel(r"Model answer probability  $P_\theta = p_\theta(y^* \mid x^*)$")
    ax1.set_ylabel(r"Per-example gradient amplification  $P_\theta^{-q}$")
    ax1.set_title(r"A.  Tsallis $J_Q$ Continuum: Same Direction, $P_\theta^{-q}$ Scale")
    ax1.legend(loc="lower left", borderpad=0.5)

    # Right: Paper Table 1 & 2 reference (Qwen3-0.6B, FinQA cold-start)
    ax2 = fig.add_subplot(gs[1])
    labels = ["GRPO /\n$q\\leq 0.5$", "$q=0.75$\nClean", "$q=0.75$\n20% Noise", "$q=1.00$\nClean", "$q=1.00$\n20% Noise"]
    x = np.arange(len(labels))
    w = 0.25
    p1 = [0.0, 30.5, 29.6, 21.9, 15.6]
    m16 = [0.0, 38.6, 38.1, 33.5, 27.3]
    p16 = [0.0, 61.5, 61.3, 58.7, 51.4]

    ax2.bar(x - w, p1, width=w, color="#0ea5e9", edgecolor="white", linewidth=0.6, label="p@1")
    ax2.bar(x, m16, width=w, color=C_Q75, edgecolor="white", linewidth=0.6, label="m@16")
    ax2.bar(x + w, p16, width=w, color="#6366f1", edgecolor="white", linewidth=0.6, label="p@16")

    # Annotate 20% noise drops on p@1
    ax2.annotate("−3%", xy=(2 - w, 29.6), xytext=(2 - w, 34.5), ha="center",
                 fontsize=7.6, fontweight="bold", color=C_Q75, zorder=5,
                 bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_Q75, lw=0.7))
    ax2.annotate("−29%", xy=(4 - w, 15.6), xytext=(4 - w, 21.5), ha="center",
                 fontsize=7.6, fontweight="bold", color=C_ACCENT, zorder=5,
                 bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_ACCENT, lw=0.7))

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_ylim(0, 72)
    ax2.grid(True, axis="y", alpha=0.9)
    ax2.set_ylabel("FinQA test accuracy (%)")
    ax2.set_title("B.  Paper Target (arXiv:2604.25907, Tables 1–2)")
    ax2.legend(loc="upper left", ncol=3, borderpad=0.4)

    fig.suptitle(
        "Commitment Tuning: Unifying RLVR ($q=0$) and Latent-Trace MLE ($q=1$) via One Scalar $q$",
        fontsize=12.6, fontweight="bold", color=TEXT, y=0.955,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.80, bottom=0.16)
    out = ASSETS / "tsallis_continuum.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    print(f"Wrote {out}")


def make_cold_start_escape() -> None:
    rows = load_jsonl(LOGS / "sweep_opt_c_q000_050.jsonl") + load_jsonl(LOGS / "sweep_opt_c_q075_100.jsonl")
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.5), dpi=220)

    series = {}
    for q in (0.0, 0.5, 0.75, 1.0):
        ts = sorted([r for r in rows if r["type"] == "train_step" and r["q"] == q], key=lambda r: r["step"])
        series[q] = {
            "step": np.array([r["step"] for r in ts]),
            "lw_bar": np.array([r["log_w_bar_mean"] for r in ts]),
            "lw_max": np.array([r["log_w_max"] for r in ts]),
            "gn": np.array([max(r["grad_norm_pre_clip"], 1e-12) for r in ts]),
            "resp": np.array([r["mean_resp_tokens"] for r in ts]),
            "stop_frac": np.array([
                100.0 * r["stop_reasons"].get("stop_151668", 0) / max(sum(r["stop_reasons"].values()), 1)
                for r in ts
            ]),
        }

    styles = [
        (0.0,  C_Q0,   "--", 1.8, "$q = 0.00$ (stalled)"),
        (0.5,  C_Q50,  "-.", 2.0, "$q = 0.50$ (creeping)"),
        (0.75, C_Q75,  "-",  2.5, "$q = 0.75$ (escaped)"),
        (1.0,  C_Q100, "-",  2.3, "$q = 1.00$ (escaped)"),
    ]

    # Panel A: log_w_bar_mean across all 4 q values
    ax = axes[0]
    for q, col, ls, lw, lbl in styles:
        s = series[q]
        ax.plot(s["step"], s["lw_bar"], color=col, linestyle=ls, linewidth=lw, label=lbl)
    ax.axvspan(30, 40, color="#d1fae5", alpha=0.5, zorder=0)
    ax.text(35, -39.5, "Escape cliff\n(q≥0.75:\nsteps 30–40)", fontsize=7.3, ha="center", color="#065f46",
            va="center", bbox=dict(boxstyle="round,pad=0.18", fc="#ecfdf5", ec="#6ee7b7", lw=0.7))
    ax.set_xlabel("Training step (bs=32, M=8, max=512)")
    ax.set_ylabel(r"Mean answer log-likelihood  $\log \bar{w}_M$  (nats)")
    ax.set_title("A.  4-Point Phase Transition (Mean log w)")
    ax.set_xlim(1, 50)
    ax.set_ylim(-55, -2)
    ax.grid(True, alpha=0.9)
    ax.legend(loc="upper left", fontsize=7.5)

    # Panel B: Pre-clip gradient norm (log scale across 15 orders of magnitude!)
    ax = axes[1]
    for q, col, ls, lw, lbl in styles:
        s = series[q]
        ax.semilogy(s["step"], s["gn"], color=col, linestyle=ls, linewidth=lw, label=lbl)
    ax.axhline(1.0, color=C_ACCENT, linestyle=":", linewidth=1.6, label="grad_clip = 1.0")
    ax.axhline(1e-8, color="#64748b", linestyle=":", linewidth=1.1, alpha=0.8)
    ax.text(2.5, 2.8e-8, r"AdamW $\epsilon = 10^{-8}$ (q=0.0 underflows)", fontsize=7.1, color=MUTED)
    ax.text(2.5, 2.0e-12, "q=0.0 logged 0.0\n(plotted at 1e-12 floor)", fontsize=7.0, color="#64748b")
    ax.set_xlabel("Training step")
    ax.set_ylabel(r"Pre-clip gradient norm  $\|\nabla_\theta \mathcal{L}\|$")
    ax.set_title("B.  15-Order-of-Magnitude Gradient Span")
    ax.set_xlim(1, 50)
    ax.set_ylim(5e-13, 1.5e3)
    ax.grid(True, which="major", alpha=0.9)
    ax.grid(True, which="minor", alpha=0.22, linestyle=":")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.34), fontsize=7.3)

    # Panel C: </think> termination rate
    ax = axes[2]
    for q, col, ls, lw, lbl in styles:
        s = series[q]
        ax.plot(s["step"], s["stop_frac"], color=col, linestyle=ls, linewidth=lw, label=lbl)
    ax.axvspan(30, 40, color="#d1fae5", alpha=0.5, zorder=0)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Rollouts emitting </think> (%)")
    ax.set_title("C.  Cold-Start Format Crystallization")
    ax.set_xlim(1, 50)
    ax.set_ylim(25, 92)
    ax.grid(True, alpha=0.9)
    ax.legend(loc="upper left", fontsize=7.5)

    fig.suptitle(
        "Complete 4-Point Cold-Start Sweep — Qwen/Qwen3-0.6B on FinQA (Single NVIDIA L4, Zero Task Prompts)",
        fontsize=12.4, fontweight="bold", color=TEXT, y=0.955,
    )
    fig.subplots_adjust(left=0.058, right=0.985, top=0.79, bottom=0.155, wspace=0.27)
    out = ASSETS / "cold_start_escape.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    print(f"Wrote {out}")


def make_eval_and_systems() -> None:
    rows = load_jsonl(LOGS / "sweep_opt_c_q000_050.jsonl") + load_jsonl(LOGS / "sweep_opt_c_q075_100.jsonl")
    ev = {(r["q"], r["step"]): r for r in rows if r["type"] == "eval"}
    b1 = [r for r in load_jsonl(LOGS / "bench_l4_1step_metrics.jsonl") if r["type"] == "train_step"][0]
    b2 = [r for r in load_jsonl(LOGS / "bench_l4_opt_c_metrics.jsonl") if r["type"] == "train_step" and r["step"] == 2][0]

    fig = plt.figure(figsize=(12.2, 4.45), dpi=220)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.39)

    # Left: Step-50 eval across all 4 q values
    ax1 = fig.add_subplot(gs[0])
    metrics = [("p@1", "p@1 (%)"), ("m@16", "m@16 (%)"), ("p@16", "p@16 (%)"), ("answer_parse_rate", "Parse (%)")]
    x = np.arange(len(metrics))
    w = 0.19

    def get_val(q: float, step: int, key: str) -> float:
        v = ev[(q, step)][key]
        return v * 100.0 if key == "answer_parse_rate" else v

    q_meta = [
        (0.0,  -1.5 * w, C_Q0,   "q = 0.00"),
        (0.5,  -0.5 * w, C_Q50,  "q = 0.50"),
        (0.75, +0.5 * w, C_Q75,  "q = 0.75"),
        (1.0,  +1.5 * w, C_Q100, "q = 1.00"),
    ]
    for q, offset, col, lbl in q_meta:
        vals = [get_val(q, 50, k) for k, _ in metrics]
        bars = ax1.bar(x + offset, vals, width=w, color=col, edgecolor="white", linewidth=0.6, label=lbl)
        if q in (0.75, 1.0):
            for b in bars:
                h = b.get_height()
                dx = -0.02 if q == 0.75 else 0.02
                ax1.text(b.get_x() + b.get_width() / 2 + dx, h + 1.4, f"{h:.1f}", ha="center", va="bottom",
                         fontsize=6.6, fontweight="bold", color=TEXT)
    ax1.axhline(0.0, color=TEXT, linewidth=0.8)
    ax1.text(0.5, 0.94, "Step 25: 0.0% across all q  |  Step 50: q=0.00 & q=0.50 still 0.0%",
             transform=ax1.transAxes, ha="center", va="top", fontsize=7.4, color=MUTED,
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cbd5e1"))

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in metrics], fontsize=9.2)
    ax1.set_ylim(0, 94)
    ax1.grid(True, axis="y", alpha=0.9)
    ax1.set_ylabel("FinQA Dev Score (128 prompts × 16 samples)")
    ax1.set_title("A.  4-Point Cold-Start Eval at Step 50")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 0.84), ncol=2, fontsize=7.8)

    # Right: Single-L4 step-time breakdown (proto vs optimized Option C)
    ax2 = fig.add_subplot(gs[1])
    cats = ["vLLM Proto\n(bs=64, M=16,\nmax=1024)", "Optimized Opt. C\n(bs=32, M=8,\nmax=512)"]
    y = np.arange(len(cats))
    gen = np.array([b1["gen_sec"], b2["gen_sec"]])
    score = np.array([b1["score_sec"], b2["score_sec"]])
    bwd = np.array([b1["bwd_sec"], b2["bwd_sec"]])
    opt = np.array([b1["opt_sec"] + b1["sync_sec"], b2["opt_sec"] + b2["sync_sec"]])

    h = 0.48
    ax2.barh(y, gen, height=h, color="#0ea5e9", edgecolor="white", label="vLLM rollout")
    ax2.barh(y, score, left=gen, height=h, color="#8b5cf6", edgecolor="white", label="Suffix scoring")
    ax2.barh(y, bwd, left=gen + score, height=h, color=C_Q75, edgecolor="white", label="Packed backward")
    ax2.barh(y, opt, left=gen + score + bwd, height=h, color=C_Q100, edgecolor="white", label="CPU AdamW + sync")

    for i, total in enumerate(gen + score + bwd + opt):
        ax2.text(total + 18, y[i], f"{total:.0f}s\n({total/60:.1f} min)", va="center", fontsize=8.5,
                 fontweight="bold", color=TEXT)

    ax2.set_yticks(y)
    ax2.set_yticklabels(cats, fontsize=8.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1140)
    ax2.grid(True, axis="x", alpha=0.9)
    ax2.set_xlabel("Wall time per optimizer step (seconds, NVIDIA L4)")
    ax2.set_title("B.  Single-L4 Step-Time Breakdown (Measured)")
    ax2.legend(loc="lower right", fontsize=8.0, ncol=2)

    fig.suptitle(
        "Measured FinQA Cold-Start Evaluation & Single-GPU Engineering Profile",
        fontsize=12.4, fontweight="bold", color=TEXT, y=0.955,
    )
    fig.subplots_adjust(left=0.068, right=0.985, top=0.80, bottom=0.16)
    out = ASSETS / "eval_and_systems.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    print(f"Wrote {out}")


def render_equation(filename: str, tex_lines: list[str], fontsize: int = 16, width: float = 9.2, height: float = 1.15) -> None:
    """Render display math to light + dark PNGs so GitHub mobile renders crisply."""
    for theme, fg, bg in [("light", "#0f172a", "#ffffff"), ("dark", "#e6edf3", "#0d1117")]:
        fig = plt.figure(figsize=(width, height), dpi=220, facecolor=bg)
        fig.patch.set_facecolor(bg)
        n = len(tex_lines)
        for i, line in enumerate(tex_lines):
            y = 0.5 if n == 1 else (0.72 - i * 0.44)
            fig.text(0.5, y, line, ha="center", va="center", fontsize=fontsize, color=fg)
        out = ASSETS / f"{filename}_{theme}.png"
        fig.savefig(out, dpi=220, facecolor=bg)
        plt.close(fig)
        print(f"Wrote {out}")


def make_equation_images() -> None:
    render_equation(
        "eq_tsallis",
        [
            r"$\nabla_{\theta}\,\ell_q(x^*, y^*) \;=\; -P_{\theta}^{-q}\,\nabla_{\theta} P_{\theta}, \qquad "
            r"P_{\theta} \;=\; \sum_{z}\, p_{\theta}(z \mid x^*)\, p_{\theta}(y^* \mid x^*, z)$"
        ],
        fontsize=15.5,
        width=9.2,
        height=0.95,
    )
    render_equation(
        "eq_garl",
        [
            r"$\hat{g} \;=\; -\frac{1}{M}\sum_{m=1}^{M}\left["
            r"\frac{w_m / \bar{w}_M^{\,q} - \bar{w}_{\neg m}^{\,1-q}}{M^{q}}"
            r"\,\nabla_{\theta}\log p_{\theta}(z^{(m)} \mid x^*)"
            r"\;+\;\frac{w_m}{M^{q}\,\bar{w}_M^{\,q}}"
            r"\,\nabla_{\theta}\log p_{\theta}(y^* \mid x^*, z^{(m)})"
            r"\right]$"
        ],
        fontsize=14.2,
        width=10.6,
        height=1.25,
    )


def make_noise_robustness() -> None:
    clean_rows = load_jsonl(LOGS / "sweep_opt_c_q075_100.jsonl")
    noise_rows = load_jsonl(LOGS / "sweep_opt_c_noise20_q075_100.jsonl")
    ec = {(r["q"], r["step"]): r for r in clean_rows if r["type"] == "eval"}
    en = {(r["q"], r["step"]): r for r in noise_rows if r["type"] == "eval"}

    fig = plt.figure(figsize=(12.8, 4.7), dpi=220)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.18, 1.0], wspace=0.28)

    # Panel A: Step-50 dev metrics, Clean (solid) vs 20% Noise (hatched)
    ax1 = fig.add_subplot(gs[0])
    metrics = [
        ("p@1", "p@1"),
        ("m@16", "m@16"),
        ("p@16", "p@16"),
        ("answer_parse_rate", "Parse Rate"),
    ]
    x = np.arange(len(metrics))
    w = 0.19

    def val(ev_map: dict, q: float, key: str) -> float:
        v = ev_map[(q, 50)][key]
        return v * 100.0 if key == "answer_parse_rate" else v

    bars_spec = [
        (-1.5 * w, ec, 0.75, C_Q75,  "",    1.0,  "q=0.75 Clean"),
        (-0.5 * w, en, 0.75, C_Q75,  "///", 0.58, "q=0.75 20% Noise"),
        (+0.5 * w, ec, 1.00, C_Q100, "",    1.0,  "q=1.00 Clean"),
        (+1.5 * w, en, 1.00, C_Q100, "///", 0.58, "q=1.00 20% Noise"),
    ]
    nudge_a = {-1.5 * w: -0.025, -0.5 * w: -0.015, +0.5 * w: +0.015, +1.5 * w: +0.025}
    for offset, ev_map, q, col, hatch, alpha, lbl in bars_spec:
        vals = [val(ev_map, q, k) for k, _ in metrics]
        bars = ax1.bar(
            x + offset, vals, width=w, color=col, alpha=alpha,
            edgecolor="white", linewidth=0.6, hatch=hatch, label=lbl,
        )
        for b in bars:
            h = b.get_height()
            ax1.text(
                b.get_x() + b.get_width() / 2 + nudge_a[offset], h + 1.3, f"{h:.1f}",
                ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=TEXT,
            )

    ax1.axhline(0.0, color=TEXT, linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in metrics], fontsize=9.2)
    ax1.set_ylim(0, 92)
    ax1.grid(True, axis="y", alpha=0.9)
    ax1.set_ylabel("FinQA Dev Score (%, 128 prompts × 16)")
    ax1.set_title("A.  Step-50 Scores: Clean vs 20% Swapped Answers")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.6, borderpad=0.4)
    ax1.text(
        0.38, 0.77,
        "Format intact under noise (parse +0.9 to +1.5 pp)\n→ drop is wrong-answer memorization,\nnot format collapse",
        transform=ax1.transAxes, ha="center", va="top", fontsize=6.9, color=MUTED,
        bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#cbd5e1", lw=0.7),
    )

    # Panel B: Relative change under 20% noise — Ours (solid) vs Paper Tables 1-2 (light/hatched)
    ax2 = fig.add_subplot(gs[1])
    rel_keys = [("p@1", "p@1"), ("m@16", "m@16"), ("p@16", "p@16")]
    xr = np.arange(len(rel_keys))
    wr = 0.19

    ours_75 = [100.0 * (val(en, 0.75, k) - val(ec, 0.75, k)) / val(ec, 0.75, k) for k, _ in rel_keys]
    ours_100 = [100.0 * (val(en, 1.00, k) - val(ec, 1.00, k)) / val(ec, 1.00, k) for k, _ in rel_keys]
    # Paper Tables 1-2 (arXiv:2604.25907): q=0.75 (30.5->29.6, 38.6->38.1, 61.5->61.3), q=1.0 (21.9->15.6, 33.5->27.3, 58.7->51.4)
    paper_75 = [100.0 * (29.6 - 30.5) / 30.5, 100.0 * (38.1 - 38.6) / 38.6, 100.0 * (61.3 - 61.5) / 61.5]
    paper_100 = [100.0 * (15.6 - 21.9) / 21.9, 100.0 * (27.3 - 33.5) / 33.5, 100.0 * (51.4 - 58.7) / 58.7]

    ax2.axhspan(-3.0, 3.0, color="#d1fae5", alpha=0.55, zorder=0, label="±3% robustness band")
    ax2.axhline(0.0, color=TEXT, linewidth=0.9, zorder=1)

    rel_spec = [
        (-1.5 * wr, ours_75,   C_Q75,  "",    1.0,  "q=0.75 Ours"),
        (-0.5 * wr, paper_75,  C_Q75,  "//",  0.42, "q=0.75 Paper"),
        (+0.5 * wr, ours_100,  C_Q100, "",    1.0,  "q=1.00 Ours"),
        (+1.5 * wr, paper_100, C_Q100, "//",  0.42, "q=1.00 Paper"),
    ]
    nudge_b = {-1.5 * wr: -0.03, -0.5 * wr: -0.01, +0.5 * wr: -0.025, +1.5 * wr: +0.035}
    for offset, vals, col, hatch, alpha, lbl in rel_spec:
        bars = ax2.bar(
            xr + offset, vals, width=wr, color=col, alpha=alpha,
            edgecolor="white", linewidth=0.6, hatch=hatch, label=lbl, zorder=3,
        )
        for b, v in zip(bars, vals):
            va = "bottom" if v >= 0 else "top"
            y_pos = v + (0.9 if v >= 0 else -0.9)
            ax2.text(
                b.get_x() + b.get_width() / 2 + nudge_b[offset], y_pos, f"{v:+.1f}%",
                ha="center", va=va, fontsize=6.0, fontweight="bold",
                color=C_Q75 if col == C_Q75 else "#9a3412", zorder=4,
            )

    ax2.set_xticks(xr)
    ax2.set_xticklabels([lbl for _, lbl in rel_keys], fontsize=9.4)
    ax2.set_ylim(-36.5, 22.0)
    ax2.grid(True, axis="y", alpha=0.9, zorder=0)
    ax2.set_ylabel("Relative change under 20% noise (%)")
    ax2.set_title("B.  Relative Noise Drop: Ours vs Paper Tables 1–2")
    ax2.legend(loc="upper center", ncol=3, fontsize=6.9, borderpad=0.35, columnspacing=1.0)

    fig.suptitle(
        "RQ2 Noise Robustness — Qwen/Qwen3-0.6B on FinQA with 20% Swapped Answers (Single L4, 50 Steps)",
        fontsize=12.4, fontweight="bold", color=TEXT, y=0.955,
    )
    fig.subplots_adjust(left=0.060, right=0.985, top=0.79, bottom=0.145)
    out = ASSETS / "noise_robustness.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    print(f"Wrote {out}")


def make_horizon_100steps() -> None:
    rows75 = load_jsonl(LOGS / "sweep_opt_c_100steps_q075.jsonl")
    rows100 = load_jsonl(LOGS / "sweep_opt_c_100steps_q100.jsonl")
    ev75 = sorted([r for r in rows75 if r["type"] == "eval"], key=lambda r: r["step"])
    ev100 = sorted([r for r in rows100 if r["type"] == "eval"], key=lambda r: r["step"])
    ts75 = sorted([r for r in rows75 if r["type"] == "train_step"], key=lambda r: r["step"])
    ts100 = sorted([r for r in rows100 if r["type"] == "train_step"], key=lambda r: r["step"])

    steps_e = np.array([r["step"] for r in ev75])
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.55), dpi=220)

    # Panel A: p@1 trajectory (q=0.75 keeps climbing, q=1.00 stalls)
    ax = axes[0]
    p1_75 = np.array([r["p@1"] for r in ev75])
    p1_100 = np.array([r["p@1"] for r in ev100])
    ax.plot(steps_e, p1_75, color=C_Q75, marker="o", linewidth=2.6, markersize=6.5, label="q = 0.75 (keeps climbing)")
    ax.plot(steps_e, p1_100, color=C_Q100, marker="s", linewidth=2.4, markersize=6.2, label="q = 1.00 (stalls after step 50)")
    for x_v, y_v in zip(steps_e, p1_75):
        if x_v >= 50:
            ax.text(x_v - (2.0 if x_v == 100 else 0.0), y_v + 0.75, f"{y_v:.1f}%", ha="center", va="bottom",
                    fontsize=7.3, fontweight="bold", color=C_Q75)
    for x_v, y_v in zip(steps_e, p1_100):
        if x_v >= 50:
            ax.text(x_v + (2.5 if x_v == 50 else (-2.0 if x_v == 100 else 0.0)), y_v - 0.95, f"{y_v:.1f}%", ha="center", va="top",
                    fontsize=7.3, fontweight="bold", color="#b45309")
    ax.annotate("+61% rel\nat step 100", xy=(99.5, 15.65), xytext=(86, 12.25),
                ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_Q75,
                arrowprops=dict(arrowstyle="->", color=C_Q75, lw=1.05),
                bbox=dict(boxstyle="round,pad=0.24", fc="#ecfdf5", ec="#6ee7b7", lw=0.75))
    ax.set_xticks([25, 50, 75, 100])
    ax.set_xlim(20, 107)
    ax.set_ylim(-0.8, 20.5)
    ax.grid(True, alpha=0.9)
    ax.set_xlabel("Training step (bs=32, M=8, max=512)")
    ax.set_ylabel("FinQA Dev p@1 (%)")
    ax.set_title("A.  p@1 Divergence Beyond Step 50")
    ax.legend(loc="upper left", fontsize=7.4)

    # Panel B: p@16 and m@16 trajectories (crossover between step 50 and 75)
    ax = axes[1]
    p16_75 = np.array([r["p@16"] for r in ev75])
    p16_100 = np.array([r["p@16"] for r in ev100])
    m16_75 = np.array([r["m@16"] for r in ev75])
    m16_100 = np.array([r["m@16"] for r in ev100])
    ax.plot(steps_e, p16_75, color=C_Q75, marker="o", linewidth=2.5, markersize=6.0, label="q = 0.75  p@16")
    ax.plot(steps_e, p16_100, color=C_Q100, marker="s", linewidth=2.3, markersize=5.8, label="q = 1.00  p@16")
    ax.plot(steps_e, m16_75, color=C_Q75, marker="^", linestyle="--", linewidth=1.9, markersize=5.6, alpha=0.85, label="q = 0.75  m@16")
    ax.plot(steps_e, m16_100, color=C_Q100, marker="v", linestyle="--", linewidth=1.9, markersize=5.6, alpha=0.85, label="q = 1.00  m@16")
    ax.text(98.5, p16_75[-1] + 1.5, f"{p16_75[-1]:.1f}%", ha="right", va="bottom", fontsize=7.1, fontweight="bold", color=C_Q75)
    ax.text(98.5, p16_100[-1] - 1.7, f"{p16_100[-1]:.1f}%", ha="right", va="top", fontsize=7.1, fontweight="bold", color="#b45309")
    ax.text(75, m16_75[2] + 1.7, f"best {m16_75[2]:.1f}%", ha="center", va="bottom", fontsize=6.6, color=C_Q75)
    ax.set_xticks([25, 50, 75, 100])
    ax.set_xlim(20, 107)
    ax.set_ylim(-1.5, 52.5)
    ax.grid(True, alpha=0.9)
    ax.set_xlabel("Training step")
    ax.set_ylabel("FinQA Dev Score (%)")
    ax.set_title("B.  p@16 Crossover & m@16 Peak")
    ax.legend(loc="upper left", ncol=1, fontsize=7.2)

    # Panel C: Over-commitment signature (parse rate vs mean thinking length)
    ax = axes[2]
    pr75 = np.array([r["answer_parse_rate"] * 100.0 for r in ev75])
    pr100 = np.array([r["answer_parse_rate"] * 100.0 for r in ev100])
    # Rolling 5-step mean response length for clean readability
    def smooth(arr: list[float], w: int = 5) -> np.ndarray:
        a = np.array(arr, dtype=float)
        return np.convolve(a, np.ones(w) / w, mode="valid")

    st_s = np.arange(5, len(ts75) + 1)
    l1 = ax.plot(st_s, smooth([r["mean_resp_tokens"] for r in ts75]), color=C_Q75, linewidth=2.2,
                 label="q = 0.75 resp tokens (left)")
    l2 = ax.plot(st_s, smooth([r["mean_resp_tokens"] for r in ts100]), color=C_Q100, linewidth=2.1,
                 label="q = 1.00 resp tokens (left)")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Mean thinking length (tokens, 5-step avg)")
    ax.set_xlim(1, 104)
    ax.set_ylim(275, 480)
    ax.grid(True, alpha=0.9)

    ax_r = ax.twinx()
    l3 = ax_r.plot(steps_e, pr75, color=C_Q75, linestyle=":", marker="o", markersize=5.0, linewidth=1.8,
                   label="q = 0.75 parse % (right)")
    l4 = ax_r.plot(steps_e, pr100, color=C_Q100, linestyle=":", marker="s", markersize=5.0, linewidth=1.8,
                   label="q = 1.00 parse % (right)")
    ax_r.set_ylabel("Answer parse rate (%)", color=MUTED)
    ax_r.tick_params(axis="y", colors=MUTED, labelsize=8.6)
    ax_r.set_ylim(-4, 106)
    ax_r.spines["right"].set_color("#cbd5e1")
    ax.set_title("C.  Over-Commitment: Shorter Trace, Higher Parse")
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], loc="center left", bbox_to_anchor=(0.01, 0.25),
              fontsize=6.5, frameon=True, facecolor="white", edgecolor="#cbd5e1")

    fig.suptitle(
        "100-Step Clean Extension — q = 0.75 Overtakes q = 1.00 as q = 1.00 Over-Commits (Single NVIDIA L4)",
        fontsize=12.4, fontweight="bold", color=TEXT, y=0.955,
    )
    fig.subplots_adjust(left=0.056, right=0.945, top=0.79, bottom=0.15, wspace=0.28)
    out = ASSETS / "horizon_100steps.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    print(f"Wrote {out}")


def main() -> None:
    make_tsallis_continuum()
    make_cold_start_escape()
    make_eval_and_systems()
    make_noise_robustness()
    make_horizon_100steps()
    make_equation_images()


if __name__ == "__main__":
    main()
