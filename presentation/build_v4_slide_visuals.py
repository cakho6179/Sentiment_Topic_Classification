"""Generates 3 STIX LaTeX equation PNGs (300 DPI) and 8 unified Vietnamese charts (240 DPI) from measured V4 outputs."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset

ROOT_BENCH = Path(r"D:\VSF\tweet_topic_benchmark")
if str(ROOT_BENCH) not in sys.path:
    sys.path.insert(0, str(ROOT_BENCH))

from tweet_topic.data.taxonomy import TOPIC_CLASSES  # noqa: E402

BENCH_OUT = ROOT_BENCH / "outputs"
FIG_OUT = Path(r"D:\VSF\Sentiment_Topic_Classification\presentation\figures")

# Unified Sky Blue & White Clouds Editorial Color System
INK = "#0C3B6E"
SLATE_DARK = "#123456"
SLATE_MUTED = "#4B6B8A"
SURFACE = "#F0F9FF"
BORDER = "#BAE6FD"
CANVAS = "#FFFFFF"

TEAL = "#0284C7"
TEAL_TINT = "#E0F2FE"
EMERALD = "#059669"
EMERALD_TINT = "#ECFDF5"
CORAL = "#E14949"
CORAL_TINT = "#FEF2F2"
AMBER = "#D97706"
AMBER_TINT = "#FFFBEB"


def _set_style() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans"]
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["axes.edgecolor"] = BORDER
    plt.rcParams["axes.linewidth"] = 0.85


def make_sky_cloud_backdrops() -> None:
    """Generates silky-smooth volumetric Sky Blue & White Clouds backdrops (zero hard oval rings)."""
    from matplotlib.colors import hex2color

    def _render_sky_field(w_in: float, h_in: float, px_w: int, px_h: int,
                          sky_stops: list[tuple[float, str]],
                          lobes: list[tuple[float, float, float, float, float]],
                          horizon_boost: tuple[float, float] | None = None,
                          dpi: int = 200, out_name: str = "sky.png") -> None:
        xs = np.linspace(0.0, w_in, px_w)
        ys = np.linspace(0.0, h_in, px_h)
        X, Y = np.meshgrid(xs, ys)
        y_norm = Y / h_in

        # Vertical gradient sky RGB
        stop_pos = np.array([s[0] for s in sky_stops])
        stop_rgb = np.array([hex2color(s[1]) for s in sky_stops])
        sky = np.zeros((px_h, px_w, 3), dtype=np.float32)
        for ch in range(3):
            sky[:, :, ch] = np.interp(y_norm, stop_pos, stop_rgb[:, ch])

        # Volumetric Gaussian cloud density accumulation
        density = np.zeros((px_h, px_w), dtype=np.float32)
        for cx, cy, sx, sy, strength in lobes:
            g = np.exp(-(((X - cx) / sx) ** 2 + ((Y - cy) / sy) ** 2))
            density = 1.0 - (1.0 - density) * (1.0 - np.clip(strength * g, 0.0, 1.0))

        if horizon_boost is not None:
            h_height, h_strength = horizon_boost
            hg = h_strength * np.exp(-((Y / h_height) ** 2))
            density = 1.0 - (1.0 - density) * (1.0 - np.clip(hg, 0.0, 1.0))

        # Soft S-curve shaping for billowy sunlit cloud crests (#FFFFFF) + subtle cool cloud base (#EAF5FE)
        density = np.clip(density, 0.0, 1.0)
        sunlit = np.clip((Y - 0.15) / 1.4, 0.0, 1.0)
        cloud_col = np.zeros_like(sky)
        cloud_col[:, :, 0] = 0.94 + 0.06 * sunlit
        cloud_col[:, :, 1] = 0.97 + 0.03 * sunlit
        cloud_col[:, :, 2] = 1.00

        rgb = sky * (1.0 - density[:, :, None]) + cloud_col * density[:, :, None]

        fig = plt.figure(figsize=(w_in, h_in), dpi=dpi)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.imshow(np.clip(rgb, 0.0, 1.0), extent=(0, w_in, 0, h_in), aspect="auto", origin="lower")
        fig.savefig(FIG_OUT / out_name, dpi=dpi, bbox_inches=None, pad_inches=0)
        plt.close(fig)
        print("Saved", out_name)

    # 1. Cover backdrop: vibrant clear azure sky above, lush billowing white cumulus horizon across bottom
    _render_sky_field(
        13.333, 7.5, 1000, 562,
        sky_stops=[(0.0, "#E0F2FE"), (0.28, "#7DD3FC"), (0.58, "#0EA5E9"), (0.82, "#0284C7"), (1.0, "#0369A1")],
        lobes=[
            (0.9, 0.55, 1.45, 0.85, 0.88),
            (2.2, 1.10, 1.25, 0.92, 0.86),
            (3.6, 0.72, 1.55, 0.88, 0.90),
            (5.1, 1.02, 1.35, 0.90, 0.86),
            (6.7, 0.68, 1.65, 0.82, 0.88),
            (8.2, 1.14, 1.28, 0.92, 0.85),
            (9.8, 0.65, 1.55, 0.85, 0.88),
            (11.6, 1.08, 1.45, 0.95, 0.84),
            (12.9, 0.75, 1.15, 0.82, 0.86),
        ],
        horizon_boost=(0.95, 0.94),
        dpi=200,
        out_name="sky_cover_bg.png",
    )

    # 2. Content backdrop: ultra-light pale morning sky + gentle corner cumulus wisps
    _render_sky_field(
        13.333, 7.5, 800, 450,
        sky_stops=[(0.0, "#FAFDFE"), (0.55, "#F1F9FF"), (1.0, "#E0F2FE")],
        lobes=[
            (11.4, 7.25, 1.55, 0.52, 0.68),
            (12.6, 6.95, 1.15, 0.45, 0.62),
            (1.6, 0.08, 2.10, 0.42, 0.75),
            (6.5, 0.05, 2.80, 0.36, 0.72),
            (11.5, 0.10, 2.20, 0.45, 0.75),
        ],
        horizon_boost=(0.35, 0.65),
        dpi=150,
        out_name="sky_content_bg.png",
    )

    # 3. Slide 15 synthesis panel backdrop: clear azure above + soft volumetric cumulus horizon at bottom
    _render_sky_field(
        5.86, 5.74, 586, 574,
        sky_stops=[(0.0, "#93C5FD"), (0.28, "#38BDF8"), (0.60, "#0EA5E9"), (0.85, "#0284C7"), (1.0, "#0369A1")],
        lobes=[
            (0.95, 0.55, 1.15, 0.68, 0.88),
            (2.25, 0.88, 1.10, 0.72, 0.86),
            (3.65, 0.58, 1.25, 0.65, 0.90),
            (4.95, 0.84, 1.10, 0.70, 0.86),
        ],
        horizon_boost=(0.70, 0.92),
        dpi=200,
        out_name="sky_panel_bg.png",
    )


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_preds(folder: str, split: str = "test_2021", mode: str = "default"):
    s = _load_json(BENCH_OUT / folder / "metrics_summary.json")
    p = _load_json(BENCH_OUT / folder / "test_predictions.json")[split]
    yt = np.asarray(p["y_true"], dtype=int)
    pr = np.asarray(p.get("y_probs", p.get("y_probs_raw")), dtype=float)
    if mode == "shrinkage":
        tau = np.asarray(s["threshold_comparison"]["tau_shrinkage"], dtype=float)
        yp = (pr >= tau[None, :]).astype(int)
    else:
        yp = np.asarray(p["y_pred"], dtype=int)
    return yt, yp, pr, s


def _render_equation(formula: str, filename: str, fontsize: int = 19, color: str = INK, figsize=(7.0, 1.0)) -> None:
    fig = plt.figure(figsize=figsize, dpi=300)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.patch.set_alpha(0.0)
    ax.text(0.5, 0.5, formula, ha="center", va="center", fontsize=fontsize, color=color)
    out = FIG_OUT / filename
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06, transparent=True)
    plt.close(fig)
    print("Saved equation:", out.name)


def make_all_equations() -> None:
    _render_equation(
        r"$\alpha_i = \mathrm{softmax}_i\!\left(\mathbf{v}^\top \tanh(\mathbf{W}_a \mathbf{h}_i + \mathbf{b}_a)\right),\quad \mathbf{h}_{\mathrm{attn}} = \sum_{i=1}^{L} \alpha_i \mathbf{h}_i$",
        "eq_attn_pool.png",
        fontsize=14.5,
        color=INK,
        figsize=(7.6, 0.95),
    )
    _render_equation(
        r"$\mathbf{h}_{\mathrm{hybrid}} = \mathrm{LayerNorm}\!\left(\mathbf{h}_{\mathrm{CLS}} + w_m \mathbf{h}_{\mathrm{mean}} + w_a \mathbf{h}_{\mathrm{attn}}\right)$",
        "eq_hybrid_pool.png",
        fontsize=17,
        color=INK,
        figsize=(6.8, 0.8),
    )
    _render_equation(
        r"$w_c = \min\!\left(\left(\frac{N - N_c}{N_c}\right)^{0.5},\, 6.0\right) \in [1.44,\, 6.00]$"
        + "\n"
        + r"$\mathcal{L}_{\mathrm{W-BCE}} = -\frac{1}{19}\sum_{c=1}^{19}\left[w_c y_c \log \hat{p}_c + (1 - y_c)\log(1 - \hat{p}_c)\right]$",
        "eq_damped_wbce.png",
        fontsize=16,
        color=INK,
        figsize=(7.6, 1.55),
    )
    _render_equation(
        r"$\alpha_c = \frac{n_c}{n_c + k},\qquad \tau_c^{\mathrm{shrink}} = \alpha_c \tau_c^{\mathrm{val}} + (1 - \alpha_c)\tau_{\mathrm{global}}\quad (k = 20)$",
        "eq_shrinkage.png",
        fontsize=16,
        color=INK,
        figsize=(7.8, 0.9),
    )


def make_fig_01_arch() -> None:
    """Slide 3: Clean visual architecture comparison S0 vs S1-S5."""
    fig, ax = plt.subplots(figsize=(10.2, 6.3), dpi=240)
    fig.patch.set_facecolor(CANVAS)
    ax.set_facecolor(CANVAS)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def panel_box(x, y, w, h, title, sub, bg, ec, lw=1.4, badge=None, badge_bg=TEAL):
        shp = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.4",
            facecolor=bg, edgecolor=ec, linewidth=lw, zorder=2
        )
        ax.add_patch(shp)
        if badge:
            bw = max(5.2, len(badge) * 1.1 + 1.6)
            tb = mpatches.FancyBboxPatch(
                (x + 1.2, y + h - 1.3), bw, 2.7, boxstyle="round,pad=0.15,rounding_size=0.8",
                facecolor=badge_bg, edgecolor=CANVAS, linewidth=0.9, zorder=4
            )
            ax.add_patch(tb)
            ax.text(x + 1.2 + bw / 2, y + h + 0.05, badge, ha="center", va="center",
                    fontsize=7.2, fontweight="bold", color=CANVAS, zorder=5)
        cy = y + h * 0.62 if sub else y + h * 0.50
        ax.text(x + w / 2, cy, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color=INK, zorder=3)
        if sub:
            ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=8.0, color=SLATE_MUTED, zorder=3)

    def arrow(x1, y1, x2, y2, col=SLATE_MUTED):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.65", lw=1.6, color=col), zorder=1)

    # Outer containers
    ax.add_patch(mpatches.FancyBboxPatch((1.2, 2.5), 43.5, 91.5, boxstyle="round,pad=0.4,rounding_size=1.8",
                                         facecolor=SURFACE, edgecolor=BORDER, linewidth=1.1, linestyle="--", zorder=0))
    ax.add_patch(mpatches.FancyBboxPatch((48.2, 2.5), 50.6, 91.5, boxstyle="round,pad=0.4,rounding_size=1.8",
                                         facecolor="#EBF7FF", edgecolor=TEAL, linewidth=1.4, zorder=0))

    ax.text(22.95, 96.8, "Mốc Cơ sở S0: Stock HuggingFace Head", ha="center", va="center", fontsize=11.5, fontweight="bold", color=SLATE_DARK)
    ax.text(73.5, 96.8, "Kiến trúc Đề xuất (S1 → S5): BERT Cải tiến", ha="center", va="center", fontsize=11.5, fontweight="bold", color=TEAL)

    # Left: S0
    panel_box(4.2, 80.0, 37.5, 9.6, "Tweet thô x (Độ dài L ≤ 128)",
              "Mặt nạ {{USERNAME}}, {@Entity@}, {{URL}}, Emoji → [UNK]", CANVAS, BORDER)
    arrow(22.95, 79.4, 22.95, 74.2)
    panel_box(4.2, 63.5, 37.5, 9.8, "bert-base-uncased Encoder",
              "12 Layers, d = 768  |  lr = 2e-5 đồng nhất toàn mạng", AMBER_TINT, AMBER, badge="110M", badge_bg=INK)
    arrow(22.95, 62.9, 22.95, 57.7)
    panel_box(4.2, 47.2, 37.5, 9.6, "Stock [CLS] + Tanh Pooler",
              "Chỉ dùng vector [CLS] → Dense(768) + tanh + Dropout(0.1)", CANVAS, BORDER)
    arrow(22.95, 46.6, 22.95, 41.4)
    panel_box(4.2, 31.0, 37.5, 9.6, "Linear Head (768 → 19)",
              "lr = 2e-5 quá nhỏ cho lớp mới → thiếu khớp đến ep 8/10", CORAL_TINT, CORAL)
    arrow(22.95, 30.4, 22.95, 25.2)
    panel_box(4.2, 14.8, 37.5, 9.6, "BCE Tiêu chuẩn + Ngưỡng 0.50 / Global",
              "Gradient âm (91.01%) đè bẹp xác suất lớp hiếm về 0.14", CORAL_TINT, CORAL)
    ax.text(22.95, 7.6, "test_2021: 0.6705 / 0.3151 (6 lớp chết @ 0.50)\n0.6854 / 0.4623 (1 lớp chết @ τ = 0.30)",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color=CORAL)

    # Right: S1 -> S5
    panel_box(51.2, 80.2, 44.6, 9.5, "TweetTextCleaner (Hướng WordPiece)",
              "@user | @ Entity | http link | tách #camelCase | 0 [UNK]", EMERALD_TINT, EMERALD, badge="S2", badge_bg=EMERALD)
    arrow(73.5, 79.6, 73.5, 74.8, TEAL)
    panel_box(51.2, 64.5, 44.6, 9.5, "bert-base-uncased Encoder",
              "lr_backbone = 2e-5  |  Cố định Seed tái lập toàn bộ thí nghiệm", TEAL_TINT, TEAL)
    arrow(73.5, 63.9, 73.5, 59.1, TEAL)
    panel_box(51.2, 47.8, 44.6, 10.4, "ResidualHybridPooling + LayerNorm",
              "LayerNorm(h_CLS + w_m · h_mean + w_a · h_attn) giữ đa chủ đề", TEAL_TINT, TEAL, badge="S3", badge_bg=TEAL)
    arrow(73.5, 47.2, 73.5, 42.4, TEAL)
    panel_box(51.2, 32.0, 44.6, 9.6, "Multi-Sample Dropout + Linear (768 → 19)",
              "K = 5 mặt nạ (p = 0.2) chia sẻ trọng số  |  lr_head = 5e-4 (25×)", TEAL_TINT, TEAL, badge="S1 + S3", badge_bg=INK)
    arrow(73.5, 31.4, 73.5, 26.5, TEAL)

    panel_box(51.2, 14.8, 21.5, 11.0, "Damped W-BCE",
              "Lũy thừa 0.5, chặn 6.0\nDải trọng số [1.44, 6.00]", EMERALD_TINT, EMERALD, badge="S4", badge_bg=EMERALD)
    panel_box(74.3, 14.8, 21.5, 11.0, "Shrinkage (k = 20)",
              "Co cụm ngưỡng hiếm theo n_c\nvề ngưỡng toàn cục τ_g = 0.60", EMERALD_TINT, EMERALD, badge="S5", badge_bg=INK)
    arrow(72.9, 20.3, 74.1, 20.3, EMERALD)

    ax.text(73.5, 7.6, "test_2021: 0.7186 / 0.5808 (S4 Global, EM 45.32%)\n0.7140 / 0.5842 (S5 Shrinkage, TP = 1,910, 0 lớp chết)",
            ha="center", va="center", fontsize=8.2, fontweight="bold", color=EMERALD)

    fig.tight_layout(pad=0.25)
    out = FIG_OUT / "slide_fig_01_arch.png"
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor=CANVAS)
    plt.close(fig)
    print("Saved", out.name)


def make_fig_01b_attn_pool_msd() -> None:
    """Slide 4: Detailed Vietnamese architecture of Additive Attention Pooling, Residual Hybrid Pooling, and MSD."""
    fig, ax = plt.subplots(figsize=(13.6, 4.15), dpi=240)
    fig.patch.set_facecolor(CANVAS)
    ax.set_facecolor(CANVAS)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, title, sub, bg, ec, lw=1.2, tfs=8.5, sfs=7.2, title_y=0.66, sub_y=0.29):
        shp = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.18,rounding_size=1.0",
            facecolor=bg, edgecolor=ec, linewidth=lw, zorder=2
        )
        ax.add_patch(shp)
        cy = y + h * (title_y if sub else 0.50)
        ax.text(x + w / 2, cy, title, ha="center", va="center", fontsize=tfs, fontweight="bold", color=INK, zorder=3)
        if sub:
            ax.text(x + w / 2, y + h * sub_y, sub, ha="center", va="center", fontsize=sfs, color=SLATE_MUTED, zorder=3)

    def arr(x1, y1, x2, y2, col=SLATE_MUTED, lw=1.4):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", lw=lw, color=col), zorder=3)

    def seg(x1, y1, x2, y2, col=SLATE_MUTED, lw=1.4):
        ax.plot([x1, x2], [y1, y2], color=col, lw=lw, zorder=2)

    # Outer containers
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.8, 2.5), 61.2, 94.0, boxstyle="round,pad=0.3,rounding_size=1.5",
        facecolor=SURFACE, edgecolor=BORDER, linewidth=1.1, linestyle="--", zorder=0
    ))
    ax.text(31.4, 92.2, "(a) Residual Hybrid Pooling với Additive Attention (S3 \u2022 ~199K tham số)",
            ha="center", va="center", fontsize=10.4, fontweight="bold", color=INK)

    ax.add_patch(mpatches.FancyBboxPatch(
        (63.4, 2.5), 35.8, 94.0, boxstyle="round,pad=0.3,rounding_size=1.5",
        facecolor=SURFACE, edgecolor=BORDER, linewidth=1.1, linestyle="--", zorder=0
    ))
    ax.text(81.3, 92.2, "(b) Multi-Sample Dropout Head (K = 5, p = 0.2)",
            ha="center", va="center", fontsize=10.4, fontweight="bold", color=INK)

    # Panel (a) Left: Input H -> 3 Branches -> Fusion Output
    box(2.0, 38.5, 9.5, 21.0, "BERT\nOutput H", "L \u00d7 768\n(Token States)", CANVAS, INK, lw=1.4, tfs=8.4, sfs=7.1, title_y=0.68, sub_y=0.28)

    # Orthogonal split spine from (11.7, 49.0) -> (13.3, y in [23.2, 56.7, 77.7])
    seg(11.7, 49.0, 13.3, 49.0, TEAL)
    seg(13.3, 23.2, 13.3, 77.7, TEAL)
    arr(13.3, 77.7, 14.8, 77.7, SLATE_MUTED)
    arr(13.3, 56.7, 14.8, 56.7, TEAL)
    arr(13.3, 23.2, 14.8, 23.2, EMERALD)

    # Branch 1 & Branch 2
    box(15.0, 71.0, 30.8, 13.5, "Nhánh 1: Token [CLS] (Đường trục ổn định)",
        r"$h_{\mathrm{CLS}} = H[0] \in \mathbb{R}^{768}$" + " \u2014 giữ tri thức tiền huấn luyện",
        CANVAS, SLATE_MUTED, lw=1.1, tfs=8.5, sfs=7.4)
    box(15.0, 50.0, 30.8, 13.5, "Nhánh 2: Masked Mean Pooling",
        r"$h_{\mathrm{mean}}$" + " \u2014 trung bình cộng các token thực (bỏ [PAD])",
        TEAL_TINT, TEAL, lw=1.2, tfs=8.5, sfs=7.4)

    # Branch 3: Highlighted Additive Attention Pooling container
    ax.add_patch(mpatches.FancyBboxPatch(
        (14.3, 7.0), 32.2, 37.0, boxstyle="round,pad=0.25,rounding_size=1.2",
        facecolor="#ECFDF5", edgecolor=EMERALD, linewidth=1.3, linestyle="--", zorder=1
    ))
    ax.text(30.4, 41.0, "Nhánh 3: Learned Additive Attention Pooling",
            ha="center", va="center", fontsize=8.6, fontweight="bold", color=EMERALD, zorder=3)

    box(15.0, 10.5, 9.1, 25.5, "Chiếu + tanh", "W_a: 768\u2192256\nu_i = tanh(\u2026)", AMBER_TINT, AMBER, lw=1.1, tfs=8.0, sfs=7.0, title_y=0.73, sub_y=0.32)
    arr(24.3, 23.2, 25.8, 23.2, EMERALD, lw=1.3)
    box(26.0, 10.5, 9.0, 25.5, "Điểm + Mask", r"$v_a \in \mathbb{R}^{256}$" + "\n\u03b1_i = softmax\n(chặn [PAD])", AMBER_TINT, AMBER, lw=1.1, tfs=8.0, sfs=6.8, title_y=0.76, sub_y=0.33)
    arr(35.2, 23.2, 36.7, 23.2, EMERALD, lw=1.3)
    box(36.9, 10.5, 8.9, 25.5, "Tổng Trọng số", "h_attn =\n\u03a3 \u03b1_i \u00b7 h_i\n" + r"$\in \mathbb{R}^{768}$", EMERALD_TINT, EMERALD, lw=1.2, tfs=8.0, sfs=7.0, title_y=0.76, sub_y=0.33)

    # Orthogonal merge spine into Residual Fusion
    seg(46.0, 77.7, 47.4, 77.7, SLATE_MUTED)
    seg(46.0, 56.7, 47.4, 56.7, TEAL)
    seg(46.0, 23.2, 47.4, 23.2, EMERALD)
    seg(47.4, 23.2, 47.4, 77.7, TEAL)
    arr(47.4, 49.0, 49.0, 49.0, TEAL, lw=1.6)

    box(49.2, 28.0, 11.6, 42.0, "Residual\nFusion +\nLayerNorm",
        "h_CLS\n+ w_m\u00b7h_mean\n+ w_a\u00b7h_attn\n\u2192 h_hybrid", TEAL_TINT, TEAL, lw=1.7, tfs=8.5, sfs=7.3, title_y=0.72, sub_y=0.30)

    # Panel (b) Right: Multi-Sample Dropout Head
    box(64.5, 38.5, 6.6, 21.0, "h_hybrid", "B \u00d7 768", TEAL_TINT, TEAL, lw=1.4, tfs=8.2, sfs=7.3)

    drop_specs = [
        (68.5, "Dropout 1", "mask 1 (p=0.2)"),
        (41.8, "Dropout 2..4", "3 mặt nạ độc lập"),
        (15.0, "Dropout 5", "mask 5 (p=0.2)"),
    ]
    for dy, dtitle, dsub in drop_specs:
        box(73.5, dy, 8.4, 14.5, dtitle, dsub, CANVAS, SLATE_MUTED, lw=1.1, tfs=8.1, sfs=7.0)
        mid_y = dy + 7.25
        arr(71.3, 49.0, 73.3, mid_y, SLATE_MUTED, lw=1.2)
        arr(82.1, mid_y, 83.8, 49.0 + (mid_y - 49.0) * 0.55, AMBER, lw=1.2)

    box(84.0, 22.0, 6.6, 54.0, "Shared\nLinear\n768\u219219", "lr = 5e-4\n(25\u00d7)", AMBER_TINT, AMBER, lw=1.6, tfs=8.2, sfs=7.2, title_y=0.66, sub_y=0.26)
    arr(90.8, 49.0, 92.1, 49.0, EMERALD, lw=1.6)
    box(92.3, 24.0, 5.9, 50.0, "Train:\nTB 5 Loss", "Eval:\n1 lượt\n(0 ms)", EMERALD_TINT, EMERALD, lw=1.6, tfs=8.0, sfs=7.4, title_y=0.68, sub_y=0.28)

    ax.text(81.3, 7.2, "Chỉ khác mặt nạ dropout; chia sẻ chung 1 ma trận trọng số",
            ha="center", va="center", fontsize=7.6, style="italic", color=SLATE_MUTED, zorder=3)

    fig.tight_layout(pad=0.2)
    out = FIG_OUT / "slide_fig_01b_attn_pool_msd.png"
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor=CANVAS)
    plt.close(fig)
    print("Saved", out.name)


def make_fig_02_prob_separation() -> None:
    """Slide 4: Measured Head vs Tail probability separation on test_2021."""
    head_idx = [TOPIC_CLASSES.index(c) for c in ["news_&_social_concern", "sports", "music", "diaries_&_daily_life", "film_tv_&_video", "celebrity_&_pop_culture"]]
    tail_idx = [TOPIC_CLASSES.index(c) for c in ["fashion_&_style", "youth_&_student_life", "travel_&_adventure", "food_&_dining", "learning_&_educational", "arts_&_culture"]]

    models = [
        ("S0: Stock BCE", "v4_s0_stock_bce"),
        ("S3: Hybrid BCE", "v4_s3_hybrid_pool_msd_bce"),
        ("ASL (g-=2, m=0.05)", "v4_loss_asl"),
        ("Naive W-BCE (w=30)", "v4_loss_naive_wbce"),
        ("S4: Damped W-BCE", "v4_s4_damped_wbce"),
    ]
    rows = []
    for label, folder in models:
        yt, _, pr, _ = _load_preds(folder, "test_2021", "default")
        rows.append({
            "label": label,
            "h_pos": float(pr[:, head_idx][yt[:, head_idx] == 1].mean()),
            "h_neg": float(pr[:, head_idx][yt[:, head_idx] == 0].mean()),
            "t_pos": float(pr[:, tail_idx][yt[:, tail_idx] == 1].mean()),
            "t_neg": float(pr[:, tail_idx][yt[:, tail_idx] == 0].mean()),
        })

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 5.2), dpi=240, sharey=True)
    fig.patch.set_facecolor(CANVAS)
    y = np.arange(len(rows))

    for ax, pos_k, neg_k, title in [
        (axes[0], "h_pos", "h_neg", "A. 6 Lớp Đầu bảng (Head)"),
        (axes[1], "t_pos", "t_neg", "B. 6 Lớp Đuôi dài (Tail Hiếm)"),
    ]:
        ax.set_facecolor(CANVAS)
        ax.axvline(0.50, color=BORDER, linestyle="--", lw=1.2, zorder=1)
        ax.grid(axis="x", linestyle=":", lw=0.7, color=BORDER, alpha=0.8)
        ax.set_axisbelow(True)

        for yi, r in enumerate(rows):
            vn, vp = r[neg_k], r[pos_k]
            is_s4 = r["label"].startswith("S4")
            lcol = EMERALD if is_s4 else ("#94A3B8" if "S0" in r["label"] else TEAL)
            ax.plot([vn, vp], [yi, yi], color=lcol, lw=3.6 if is_s4 else 2.4, alpha=0.85, zorder=2)

            ax.scatter([vn], [yi], color=CORAL, s=85, zorder=4, edgecolors=CANVAS, linewidths=0.8,
                       label="TB xác suất mẫu Âm (y=0)" if yi == 0 and ax == axes[0] else "")
            ax.scatter([vp], [yi], color=EMERALD if is_s4 else TEAL, s=95, zorder=5, edgecolors=CANVAS, linewidths=0.8,
                       label="TB xác suất mẫu Dương (y=1)" if yi == 0 and ax == axes[0] else "")

            ax.text(vn, yi - 0.25, f"{vn:.3f}", ha="center", va="top", fontsize=7.6,
                    fontweight="bold" if vn > 0.12 else "normal", color=CORAL)
            ax.text(vp, yi + 0.22, f"{vp:.3f}", ha="center", va="bottom", fontsize=7.9,
                    fontweight="bold", color=INK if is_s4 else SLATE_DARK)

        ax.set_xlim(-0.04, 1.04 if ax == axes[1] else 0.96)
        ax.set_ylim(-0.65, len(rows) - 0.35)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=INK, pad=8)
        ax.set_xlabel("Xác suất Dự đoán Trung bình trên test_2021", fontsize=8.8, fontweight="bold", color=SLATE_DARK)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r["label"] for r in rows], fontsize=9.0, fontweight="bold", color=INK)
    axes[1].annotate("S0 sụp đổ (0.140)", xy=(0.140, 0), xytext=(0.35, 0.08),
                     fontsize=7.6, fontweight="bold", color=CORAL,
                     arrowprops=dict(arrowstyle="-|>,head_width=0.25", lw=0.9, color=CORAL))
    axes[1].annotate("ASL rò âm tính\n(0.132 = 4.1x S4)", xy=(0.132, 2), xytext=(0.28, 1.48),
                     fontsize=7.4, fontweight="bold", color=AMBER,
                     arrowprops=dict(arrowstyle="-|>,head_width=0.25", lw=0.9, color=AMBER))
    axes[1].annotate("S4 nâng 4x (0.547)\nâm = 0.032 (thấp)", xy=(0.560, 4), xytext=(0.66, 3.88),
                     fontsize=7.4, fontweight="bold", color=EMERALD,
                     arrowprops=dict(arrowstyle="-|>,head_width=0.25", lw=0.9, color=EMERALD))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True, facecolor=SURFACE, edgecolor=BORDER,
               fontsize=8.4, bbox_to_anchor=(0.55, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.6)
    out = FIG_OUT / "slide_fig_02_prob_separation.png"
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor=CANVAS)
    plt.close(fig)
    print("Saved", out.name)


def make_fig_03_epochs() -> None:
    """Slide 5: Clean 2-panel Vietnamese training dynamics across 10 epochs."""
    targets = [
        ("S0: Stock Head + BCE (Ep 8/10)", "v4_s0_stock_bce", "#64748B", "--"),
        ("S1: Custom Head + BCE (Ep 6/9)", "v4_s1_custom_head_bce", "#6366F1", "-."),
        ("S3: Hybrid Pool + MSD + BCE (Ep 3/6)", "v4_s3_hybrid_pool_msd_bce", AMBER, "-"),
        ("S4: + Damped W-BCE (Ep 3/6)", "v4_s4_damped_wbce", EMERALD, "-"),
        ("Naive W-BCE w=30 (Ep 9/10)", "v4_loss_naive_wbce", CORAL, ":"),
    ]
    loaded = [(lbl, _load_json(BENCH_OUT / f / "metrics_summary.json"), col, ls) for lbl, f, col, ls in targets]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 5.1), dpi=240)
    fig.patch.set_facecolor(CANVAS)

    panels = [
        ("val_bce_loss", "A. Validation BCE Loss (Thang đo Chuẩn hóa)"),
        ("val_macro_f1_shrinkage", "B. Validation Macro-F1 (Shrinkage)"),
    ]
    for ax, (key, title) in zip(axes, panels):
        ax.set_facecolor(CANVAS)
        ax.grid(True, linestyle=":", lw=0.7, color=BORDER, alpha=0.85)
        ax.set_axisbelow(True)
        for lbl, s, col, ls in loaded:
            hist = s["training_history"]
            xs = [h["epoch"] for h in hist]
            ys = [h[key] for h in hist]
            ax.plot(xs, ys, marker="o", ms=4.5, lw=2.3, color=col, linestyle=ls, label=lbl, zorder=3)
            be = s["best_epoch"]
            bx, by = be, ys[xs.index(be)]
            ax.scatter([bx], [by], s=140, facecolors="none", edgecolors=INK, linewidths=1.8, zorder=6)

        ax.set_xticks(range(1, 11))
        ax.set_xlabel("Epoch (Tối đa 10, Early Stopping patience = 3)", fontsize=9.0, fontweight="bold", color=SLATE_DARK)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=INK, pad=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("BCE Loss", fontsize=9.2, fontweight="bold", color=SLATE_DARK)
    axes[0].set_ylim(0.108, 0.324)
    axes[1].set_ylabel("Macro-F1", fontsize=9.2, fontweight="bold", color=SLATE_DARK)

    # Insight callout arrows cleanly in empty space
    axes[0].annotate("Naive W-BCE sốc ep 1\n(val_bce = 0.309)", xy=(1, 0.3088), xytext=(2.8, 0.285),
                     fontsize=7.8, fontweight="bold", color=CORAL,
                     arrowprops=dict(arrowstyle="-|>,head_width=0.25", lw=1.0, color=CORAL))
    axes[0].annotate("S3 & S4 tối ưu ngay ep 3 (dừng ep 6)", xy=(3, 0.1303), xytext=(4.4, 0.115),
                     fontsize=7.8, fontweight="bold", color=TEAL,
                     arrowprops=dict(arrowstyle="-|>,head_width=0.25", lw=1.0, color=TEAL))
    axes[1].annotate("S0 thiếu khớp ep 4 (0.417)\nchỉ đạt đỉnh ở ep 8 (0.547)", xy=(4, 0.4173), xytext=(4.3, 0.24),
                     fontsize=8.0, fontweight="bold", color=SLATE_MUTED,
                     arrowprops=dict(arrowstyle="-|>,head_width=0.25", lw=1.0, color=SLATE_MUTED))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True, facecolor=SURFACE, edgecolor=BORDER,
               fontsize=8.2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.11, 1, 1.0), w_pad=1.8)
    out = FIG_OUT / "slide_fig_03_epochs.png"
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor=CANVAS)
    plt.close(fig)
    print("Saved", out.name)


def make_fig_04_ladder() -> None:
    """Slide 6: In-Time vs Out-of-Time progression S0 -> S5 in Vietnamese."""
    summary = _load_json(BENCH_OUT / "v4_error_analysis_summary.json")["ladder"]
    steps = [r["short"] for r in summary]
    xlabels = {
        "S0": "S0\nStock",
        "S1": "S1\n+Head",
        "S2": "S2\n+Clean",
        "S3": "S3\n+Pool/MSD",
        "S4": "S4\n+Damped",
        "S5": "S5\n+Shrink",
    }
    x = np.arange(len(steps))
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 5.2), dpi=240, sharey=True)
    fig.patch.set_facecolor(CANVAS)

    for ax, sp, title, sota, tf in [
        (axes[0], "test_2020", "A. Đánh giá Cùng thời gian (test_2020)", (0.6780, 0.5340), (0.6890, 0.5227)),
        (axes[1], "test_2021", "B. Đánh giá Ngoài thời gian (test_2021)", (0.6550, 0.4510), (0.6154, 0.3997)),
    ]:
        ax.set_facecolor(CANVAS)
        ax.grid(True, linestyle=":", lw=0.7, color=BORDER, alpha=0.8)
        ax.set_axisbelow(True)
        mi = [r[sp]["micro_f1"] for r in summary]
        ma = [r[sp]["macro_f1"] for r in summary]
        ax.plot(x, mi, marker="o", ms=7.0, lw=2.6, color=TEAL, label="Micro-F1 (BERT Đề xuất)")
        ax.plot(x, ma, marker="s", ms=6.8, lw=2.6, color=EMERALD, label="Macro-F1 (BERT Đề xuất)")

        for xi, (v1, v2) in enumerate(zip(mi, ma)):
            ax.annotate(f"{v1:.4f}", (xi, v1), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.0, fontweight="bold", color=TEAL)
            ax.annotate(f"{v2:.4f}", (xi, v2), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8.0, fontweight="bold", color=EMERALD)

        ax.axhline(sota[0], color=TEAL, ls="--", lw=1.1, alpha=0.65, label=f"COLING 2022 Micro ({sota[0]:.3f})")
        ax.axhline(sota[1], color=EMERALD, ls="--", lw=1.1, alpha=0.65, label=f"COLING 2022 Macro ({sota[1]:.3f})")
        ax.axhline(tf[0], color="#94A3B8", ls=":", lw=1.2, label=f"TF-IDF Micro ({tf[0]:.3f})")

        ax.set_xticks(x)
        ax.set_xticklabels([xlabels[s] for s in steps], fontsize=8.4, fontweight="bold", color=INK)
        ax.set_ylim(0.32, 0.83)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=INK, pad=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("F1-Score", fontsize=9.5, fontweight="bold", color=SLATE_DARK)
    axes[0].annotate("S1/S2 đỉnh 2020\n(0.753 / 0.662)", xy=(2, 0.7527), xytext=(1.55, 0.44),
                     fontsize=7.8, fontweight="bold", color=SLATE_MUTED, ha="center",
                     arrowprops=dict(arrowstyle="-|>,head_width=0.25", lw=0.9, color=SLATE_MUTED))
    axes[1].annotate("S4 đỉnh Micro 2021 (0.7186)\n& S5 đỉnh Macro (0.5842)", xy=(4, 0.7186), xytext=(2.8, 0.37),
                     fontsize=8.0, fontweight="bold", color=INK, ha="center",
                     bbox=dict(boxstyle="round,pad=0.28", facecolor=EMERALD_TINT, edgecolor=EMERALD, lw=0.8),
                     arrowprops=dict(arrowstyle="-|>,head_width=0.25", lw=1.0, color=EMERALD))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, facecolor=SURFACE, edgecolor=BORDER,
               fontsize=7.9, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.11, 1, 1.0), w_pad=1.5)
    out = FIG_OUT / "slide_fig_04_ladder.png"
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor=CANVAS)
    plt.close(fig)
    print("Saved", out.name)


def make_fig_05_ablation() -> None:
    """Slide 8: (A) 5 Losses on S3; (B) Val vs Test_2021 Overfitting Gap across Thresholding Strategies."""
    loss_cfg = [
        ("BCE\n(S3)", "v4_s3_hybrid_pool_msd_bce"),
        ("Focal\n(g=2)", "v4_loss_focal_noalpha"),
        ("Naive W-BCE\n(w=30)", "v4_loss_naive_wbce"),
        ("ASL\n(g-=2, m=.05)", "v4_loss_asl"),
        ("Damped W-BCE\n(S4/S5)", "v4_s4_damped_wbce"),
    ]
    mi_g, ma_g, ma_s = [], [], []
    for _, folder in loss_cfg:
        tc21 = _load_json(BENCH_OUT / folder / "metrics_summary.json")["threshold_comparison"]["test_2021"]
        mi_g.append(tc21["global_tuned"]["micro_f1"])
        ma_g.append(tc21["global_tuned"]["macro_f1"])
        ma_s.append(tc21["shrinkage_tuned"]["macro_f1"])

    s4_tc = _load_json(BENCH_OUT / "v4_s4_damped_wbce" / "metrics_summary.json")["threshold_comparison"]
    thresh_modes = [
        ("Cố định\n0.50", "default_0.5"),
        ("Global\n(tau=0.60)", "global_tuned"),
        ("Per-Class\nThô", "per_class_tuned"),
        ("Shrinkage\n(k=20, S5)", "shrinkage_tuned"),
    ]
    val_ma = [s4_tc["validation"][m]["macro_f1"] for _, m in thresh_modes]
    t21_ma = [s4_tc["test_2021"][m]["macro_f1"] for _, m in thresh_modes]
    t21_mi = [s4_tc["test_2021"][m]["micro_f1"] for _, m in thresh_modes]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.35), dpi=240)
    fig.patch.set_facecolor(CANVAS)

    # Panel A
    ax = axes[0]
    ax.set_facecolor(CANVAS)
    x1 = np.arange(len(loss_cfg))
    w = 0.25
    b1 = ax.bar(x1 - w, mi_g, w, label="Micro-F1 (Global)", color=INK)
    b2 = ax.bar(x1, ma_g, w, label="Macro-F1 (Global)", color=TEAL)
    b3 = ax.bar(x1 + w, ma_s, w, label="Macro-F1 (Shrinkage)", color=EMERALD)
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=SLATE_DARK)
    ax.set_xticks(x1)
    ax.set_xticklabels([r[0] for r in loss_cfg], fontsize=8.4, fontweight="bold", color=INK)
    ax.set_ylim(0.50, 0.78)
    ax.set_ylabel("test_2021 F1", fontsize=9.2, fontweight="bold", color=SLATE_DARK)
    ax.set_title("A. Đối chứng 5 Hàm Mất mát trên Cùng Kiến trúc S3", fontsize=10.5, fontweight="bold", color=INK, pad=8)
    ax.grid(axis="y", linestyle=":", lw=0.7, color=BORDER, alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.6, loc="upper left", ncol=3, frameon=True, facecolor=SURFACE, edgecolor=BORDER)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Val Macro vs Test 2021 Macro & Micro
    ax2 = axes[1]
    ax2.set_facecolor(CANVAS)
    x2 = np.arange(len(thresh_modes))
    wb = 0.26
    bv = ax2.bar(x2 - wb, val_ma, wb, label="Val_2020 Macro-F1", color="#94A3B8")
    bt = ax2.bar(x2, t21_ma, wb, label="test_2021 Macro-F1", color=EMERALD)
    bm = ax2.bar(x2 + wb, t21_mi, wb, label="test_2021 Micro-F1", color=TEAL)
    for bars in (bv, bt, bm):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=SLATE_DARK)

    # Overfitting callout arrow on Per-Class Thô
    ax2.annotate("Quá khớp Val!\n0.677 -> 0.573\n(-10.4 pts)", xy=(2, 0.585), xytext=(2.05, 0.755),
                 ha="center", fontsize=7.6, fontweight="bold", color=CORAL,
                 bbox=dict(boxstyle="round,pad=0.22", facecolor=CORAL_TINT, edgecolor=CORAL, lw=0.8),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.25", lw=1.0, color=CORAL))

    ax2.set_xticks(x2)
    ax2.set_xticklabels([r[0] for r in thresh_modes], fontsize=8.6, fontweight="bold", color=INK)
    ax2.set_ylim(0.50, 0.81)
    ax2.set_ylabel("F1-Score (Val vs. test_2021)", fontsize=9.2, fontweight="bold", color=SLATE_DARK)
    ax2.set_title("B. Khoảng cách Tổng quát hóa Ngưỡng trên S4 (Val → 2021)", fontsize=10.5, fontweight="bold", color=INK, pad=8)
    ax2.grid(axis="y", linestyle=":", lw=0.7, color=BORDER, alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.legend(fontsize=7.6, loc="upper left", frameon=True, facecolor=SURFACE, edgecolor=BORDER)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.2)
    out = FIG_OUT / "slide_fig_05_ablation.png"
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor=CANVAS)
    plt.close(fig)
    print("Saved", out.name)


def make_fig_06_seeds_shrinkage() -> None:
    """Slide 9: Unified 3-Seed Mean+/-Std & Shrinkage Pull Geometry."""
    s4 = _load_json(BENCH_OUT / "v4_s4_damped_wbce" / "metrics_summary.json")
    s1337 = _load_json(BENCH_OUT / "v4_s4_damped_wbce_s1337" / "metrics_summary.json")
    s2024 = _load_json(BENCH_OUT / "v4_s4_damped_wbce_s2024" / "metrics_summary.json")
    seed_objs = [s4, s1337, s2024]

    def stats(split: str, mode: str, metric: str):
        vals = [obj["threshold_comparison"][split][mode][metric] for obj in seed_objs]
        return float(np.mean(vals)), float(np.std(vals, ddof=0))

    ds_val = load_dataset("cardiffnlp/tweet_topic_multi", split="validation_2020")
    y_val = np.asarray([ex["label"] for ex in ds_val], dtype=int)
    n_pos = np.sum(y_val, axis=0)
    tc = s4["threshold_comparison"]
    tau_g = float(tc["tau_global"])
    tau_pc = np.asarray(tc["tau_per_class"], dtype=float)
    tau_sh = np.asarray(tc["tau_shrinkage"], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.3), dpi=240)
    fig.patch.set_facecolor(CANVAS)

    ax = axes[0]
    ax.set_facecolor(CANVAS)
    groups = ["Micro 2020", "Macro 2020", "Micro 2021", "Macro 2021"]
    xg = np.arange(len(groups))
    w = 0.21
    tfidf_vals = [0.6890, 0.5227, 0.6154, 0.3997]
    sota_vals = [0.6780, 0.5340, 0.6550, 0.4510]
    s4_m = [stats("test_2020", "global_tuned", "micro_f1")[0], stats("test_2020", "global_tuned", "macro_f1")[0],
            stats("test_2021", "global_tuned", "micro_f1")[0], stats("test_2021", "global_tuned", "macro_f1")[0]]
    s4_s = [stats("test_2020", "global_tuned", "micro_f1")[1], stats("test_2020", "global_tuned", "macro_f1")[1],
            stats("test_2021", "global_tuned", "micro_f1")[1], stats("test_2021", "global_tuned", "macro_f1")[1]]
    s5_m = [stats("test_2020", "shrinkage_tuned", "micro_f1")[0], stats("test_2020", "shrinkage_tuned", "macro_f1")[0],
            stats("test_2021", "shrinkage_tuned", "micro_f1")[0], stats("test_2021", "shrinkage_tuned", "macro_f1")[0]]
    s5_s = [stats("test_2020", "shrinkage_tuned", "micro_f1")[1], stats("test_2020", "shrinkage_tuned", "macro_f1")[1],
            stats("test_2021", "shrinkage_tuned", "micro_f1")[1], stats("test_2021", "shrinkage_tuned", "macro_f1")[1]]

    ax.bar(xg - 1.5 * w, tfidf_vals, w, label="TF-IDF + LR Baseline", color="#CBD5E1")
    ax.bar(xg - 0.5 * w, sota_vals, w, label="Antypas et al. (COLING 2022)", color="#64748B")
    b3 = ax.bar(xg + 0.5 * w, s4_m, w, yerr=s4_s, capsize=3, label="S4 Global (TB 3 Seeds)", color=TEAL)
    b4 = ax.bar(xg + 1.5 * w, s5_m, w, yerr=s5_s, capsize=3, label="S5 Shrinkage (TB 3 Seeds)", color=EMERALD)
    for b in list(b3) + list(b4):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=INK)

    ax.set_xticks(xg)
    ax.set_xticklabels(groups, fontsize=9.0, fontweight="bold", color=INK)
    ax.set_ylim(0.32, 0.86)
    ax.set_ylabel("F1-Score", fontsize=9.3, fontweight="bold", color=SLATE_DARK)
    ax.set_title("A. Ổn định qua 3 Lần chạy (Seeds 42, 1337, 2024) vs. Mốc chuẩn", fontsize=10.5, fontweight="bold", color=INK)
    ax.grid(axis="y", linestyle=":", lw=0.7, color=BORDER, alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.6, loc="upper right", frameon=True, facecolor=SURFACE, edgecolor=BORDER)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax2 = axes[1]
    ax2.set_facecolor(CANVAS)
    ax2.axhline(tau_g, color=INK, linestyle="--", lw=1.4, label=f"Ngưỡng Toàn cục tau_g = {tau_g:.2f}")
    for n, t_pc, t_sh in zip(n_pos, tau_pc, tau_sh):
        ax2.plot([n, n], [t_pc, t_sh], color=BORDER, lw=1.1, zorder=1)
    ax2.scatter(n_pos, tau_pc, color=CORAL, marker="o", s=46, alpha=0.88, label="Per-Class Thô (lệch mạnh khi n < 25)", zorder=3)
    ax2.scatter(n_pos, tau_sh, color=TEAL, marker="D", s=50, label="Shrinkage k = 20 (Co cụm theo n_c)", zorder=4)

    highlights = {
        "travel_&_adventure": (44, 0.25),
        "fashion_&_style": (48, 0.53),
        "relationships": (48, 0.41),
        "film_tv_&_video": (118, 0.77),
        "news_&_social_concern": (146, 0.45),
    }
    for cname, (tx, ty) in highlights.items():
        idx = TOPIC_CLASSES.index(cname)
        short = cname.split("_&_")[0]
        ax2.annotate(f"{short} (n={n_pos[idx]})\n{tau_pc[idx]:.2f} → {tau_sh[idx]:.2f}",
                     xy=(n_pos[idx], tau_sh[idx]), xytext=(tx, ty), textcoords="data",
                     fontsize=7.3, fontweight="bold", color=INK,
                     bbox=dict(boxstyle="round,pad=0.22", facecolor=CANVAS, edgecolor=BORDER, alpha=0.95),
                     arrowprops=dict(arrowstyle="-|>,head_width=0.25", lw=0.9, color=SLATE_MUTED))

    ax2.set_xlabel("Số mẫu Dương trên validation_2020 (n_c)", fontsize=9.3, fontweight="bold", color=SLATE_DARK)
    ax2.set_ylabel("Ngưỡng Quyết định (tau_c)", fontsize=9.3, fontweight="bold", color=SLATE_DARK)
    ax2.set_title("B. Co cụm Ngưỡng Shrinkage (k = 20) Theo Độ Tin cậy Cỡ mẫu", fontsize=10.5, fontweight="bold", color=INK)
    ax2.set_xlim(0, 212)
    ax2.set_ylim(0.18, 0.85)
    ax2.grid(True, linestyle=":", lw=0.7, color=BORDER, alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.legend(fontsize=7.6, loc="lower right", frameon=True, facecolor=SURFACE, edgecolor=BORDER)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.2)
    out = FIG_OUT / "slide_fig_06_seeds_shrinkage.png"
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor=CANVAS)
    plt.close(fig)
    print("Saved", out.name)


def make_fig_07_error_pareto() -> None:
    """Slide 10: 3-panel Vietnamese Error Pareto, TP/FN/FP, & Label Cardinality."""
    ladder = _load_json(BENCH_OUT / "v4_error_analysis_summary.json")["ladder"]
    yt, yp_s5, _, _ = _load_preds("v4_s4_damped_wbce", "test_2021", "shrinkage")
    fp_c = np.sum((yt == 0) & (yp_s5 == 1), axis=0)
    fn_c = np.sum((yt == 1) & (yp_s5 == 0), axis=0)
    tot_c = fp_c + fn_c

    order = np.argsort(-tot_c)
    top6 = order[:6]
    rest = order[6:]
    pareto_labels = [TOPIC_CLASSES[i].split("_&_")[0] for i in top6] + ["13 lớp còn lại"]
    pareto_fp = [int(fp_c[i]) for i in top6] + [int(fp_c[rest].sum())]
    pareto_fn = [int(fn_c[i]) for i in top6] + [int(fn_c[rest].sum())]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.35), dpi=240)
    fig.patch.set_facecolor(CANVAS)

    # Panel A: Error Pareto
    ax = axes[0]
    ax.set_facecolor(CANVAS)
    y_p = np.arange(len(pareto_labels))[::-1]
    ax.barh(y_p, pareto_fp, color=CORAL, height=0.58, label="False Positives (FP)")
    ax.barh(y_p, pareto_fn, left=pareto_fp, color=INK, height=0.58, alpha=0.85, label="False Negatives (FN)")
    for yi, fpv, fnv in zip(y_p, pareto_fp, pareto_fn):
        ax.text(fpv + fnv + 10, yi, f"{fpv+fnv} ({fpv} FP)", va="center", ha="left", fontsize=7.4, fontweight="bold", color=SLATE_DARK)
    ax.set_yticks(y_p)
    ax.set_yticklabels(pareto_labels, fontsize=8.4, fontweight="bold", color=INK)
    ax.set_xlim(0, max(np.array(pareto_fp) + np.array(pareto_fn)) * 1.48)
    ax.set_xlabel("Số ca Lỗi trên test_2021 (S5)", fontsize=8.8, fontweight="bold", color=SLATE_DARK)
    ax.set_title("A. Tập trung Pareto Lỗi ở S5", fontsize=10.3, fontweight="bold", color=INK)
    ax.grid(axis="x", linestyle=":", lw=0.7, color=BORDER, alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.3, loc="center right", bbox_to_anchor=(0.99, 0.30), frameon=True, facecolor=SURFACE, edgecolor=BORDER)
    ax.annotate("celebrity + diaries\n= 38.5% tổng FP!", xy=(270, y_p[0]), xytext=(375, y_p[2] + 0.15),
                fontsize=7.6, fontweight="bold", color=CORAL,
                bbox=dict(boxstyle="round,pad=0.22", facecolor=CORAL_TINT, edgecolor=CORAL, lw=0.8),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25", lw=0.9, color=CORAL))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: TP / FN / FP across S0 -> S5
    ax2 = axes[1]
    ax2.set_facecolor(CANVAS)
    steps = [r["short"] for r in ladder]
    x = np.arange(len(steps))
    w = 0.26
    tp = [r["test_2021"]["tp"] for r in ladder]
    fn = [r["test_2021"]["fn"] for r in ladder]
    fp = [r["test_2021"]["fp"] for r in ladder]
    b1 = ax2.bar(x - w, tp, w, label="True Positives (TP)", color=EMERALD)
    b2 = ax2.bar(x, fn, w, label="False Negatives (FN)", color=CORAL)
    b3 = ax2.bar(x + w, fp, w, label="False Positives (FP)", color=AMBER)
    for grp in (b1, b2, b3):
        for b in grp:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 20, f"{int(h)}", ha="center", va="bottom", fontsize=6.0, color=SLATE_DARK)
    ax2.set_xticks(x)
    ax2.set_xticklabels(steps, fontsize=8.8, fontweight="bold", color=INK)
    ax2.set_ylim(0, max(tp) * 1.24)
    ax2.set_ylabel("Số Quyết định (N×19 = 31,901)", fontsize=8.8, fontweight="bold", color=SLATE_DARK)
    ax2.set_title("B. Cân bằng TP vs. FN & FP (test_2021)", fontsize=10.3, fontweight="bold", color=INK)
    ax2.grid(axis="y", linestyle=":", lw=0.7, color=BORDER, alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.legend(fontsize=7.0, loc="upper center", ncol=2, frameon=True, facecolor=SURFACE, edgecolor=BORDER)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel C: Cardinality Slices
    ax3 = axes[2]
    ax3.set_facecolor(CANVAS)
    c1 = [r["test_2021"]["card1_micro_f1"] for r in ladder]
    c2 = [r["test_2021"]["card2_micro_f1"] for r in ladder]
    c3 = [r["test_2021"]["card3p_micro_f1"] for r in ladder]
    ax3.plot(x, c1, marker="o", ms=6, lw=2.3, color=INK, label="Tweet 1 nhãn (Đỉnh S4: 0.766)")
    ax3.plot(x, c2, marker="s", ms=6, lw=2.3, color=TEAL, label="Tweet 2 nhãn (S3: 0.674)")
    ax3.plot(x, c3, marker="^", ms=6.5, lw=2.5, color=EMERALD, label="Tweet 3+ nhãn (+5.12 pts -> 0.724)")
    ax3.annotate("+5.12 pts", xy=(5, c3[-1]), xytext=(3.1, 0.742), fontsize=8.0, fontweight="bold", color=EMERALD,
                 arrowprops=dict(arrowstyle="-|>,head_width=0.25", lw=0.9, color=EMERALD))
    ax3.set_xticks(x)
    ax3.set_xticklabels(steps, fontsize=8.8, fontweight="bold", color=INK)
    ax3.set_ylim(0.57, 0.80)
    ax3.set_ylabel("Micro-F1", fontsize=8.8, fontweight="bold", color=SLATE_DARK)
    ax3.set_title("C. Hiệu năng theo Số Nhãn Gốc", fontsize=10.3, fontweight="bold", color=INK)
    ax3.grid(True, linestyle=":", lw=0.7, color=BORDER, alpha=0.8)
    ax3.set_axisbelow(True)
    ax3.legend(fontsize=7.3, loc="lower right", frameon=True, facecolor=SURFACE, edgecolor=BORDER)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.6)
    out = FIG_OUT / "slide_fig_07_error_pareto.png"
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor=CANVAS)
    plt.close(fig)
    print("Saved", out.name)


def make_fig_08_per_class_recovery() -> None:
    """Slide 11: All 19 classes S0 -> S5 F1 recovery with strategic zones."""
    data = _load_json(BENCH_OUT / "v4_detailed_error_cases.json")["per_class_test_2021"]
    rows = sorted(data, key=lambda r: r["S5"]["f1"])

    names = [f"{r['class']} (n={r['support']})" for r in rows]
    f0 = np.array([r["S0"]["f1"] for r in rows])
    f5 = np.array([r["S5"]["f1"] for r in rows])
    deltas = f5 - f0
    y = np.arange(len(rows))

    fig, ax = plt.subplots(figsize=(7.8, 6.4), dpi=240)
    fig.patch.set_facecolor(CANVAS)
    ax.set_facecolor(CANVAS)

    # Subtle vertical zone marker at F1 = 0.70 with clean top badge above all rows
    ax.axvline(0.70, color=TEAL, linestyle="--", lw=1.2, alpha=0.65, zorder=1)
    ax.text(0.70, 18.85, "Mốc ổn định ≥ 0.70", fontsize=7.8, color=TEAL, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.2", facecolor=TEAL_TINT, edgecolor=TEAL, lw=0.7))

    ax.grid(axis="x", linestyle=":", lw=0.7, color=BORDER, alpha=0.8)
    ax.set_axisbelow(True)

    for yi, v0, v5, d in zip(y, f0, f5, deltas):
        lcol = EMERALD if d >= 0.05 else (TEAL if d >= 0 else CORAL)
        ax.plot([v0, v5], [yi, yi], color=lcol, lw=2.5, alpha=0.85, zorder=2)

    ax.scatter(f0, y, color=CORAL, s=68, label="S0: Stock Head + BCE (Macro 0.4623)", zorder=4, edgecolors=CANVAS, linewidths=0.7)
    ax.scatter(f5, y, color=TEAL, s=80, label="S5: BERT Đề xuất + Shrinkage (Macro 0.5842)", zorder=5, edgecolors=CANVAS, linewidths=0.8)

    for yi, v0, v5, d in zip(y, f0, f5, deltas):
        xmax = max(v0, v5)
        sign = "+" if d >= 0 else ""
        dcol = EMERALD if d >= 0.05 else (TEAL if d >= 0 else CORAL)
        ax.text(xmax + 0.018, yi, f"{v0:.2f} → {v5:.2f} ({sign}{d*100:.1f} pts)",
                va="center", ha="left", fontsize=7.9, fontweight="bold" if abs(d) >= 0.09 else "normal", color=dcol)

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.5, fontweight="bold", color=INK)
    ax.set_xlim(-0.02, 1.28)
    ax.set_ylim(-0.7, 19.45)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("F1-Score trên test_2021 (19 Chủ đề)", fontsize=9.2, fontweight="bold", color=SLATE_DARK)
    ax.set_title("Bước nhảy F1 Từng Lớp (S0 → S5 trên test_2021)", fontsize=11.0, fontweight="bold", color=INK, pad=8)
    ax.legend(loc="lower right", frameon=True, facecolor=SURFACE, edgecolor=BORDER, fontsize=8.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    out = FIG_OUT / "slide_fig_08_per_class_recovery.png"
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor=CANVAS)
    plt.close(fig)
    print("Saved", out.name)


def make_fig_09_10_case_studies() -> None:
    """Slides 13 & 14: 8 measured case-study probability vs. threshold charts on test_2021."""
    stages = [
        ("S0", "v4_s0_stock_bce", "default"),
        ("S1", "v4_s1_custom_head_bce", "default"),
        ("S2", "v4_s2_cleaner_bce", "default"),
        ("S3", "v4_s3_hybrid_pool_msd_bce", "default"),
        ("S4", "v4_s4_damped_wbce", "default"),
        ("S5", "v4_s4_damped_wbce", "shrinkage"),
    ]
    loaded = {}
    for short, folder, mode in stages:
        _, yp, pr, s = _load_preds(folder, "test_2021", mode)
        if mode == "shrinkage":
            tau = np.asarray(s["threshold_comparison"]["tau_shrinkage"], dtype=float)
        else:
            tau = np.full(19, float(s["threshold_comparison"]["tau_global"]), dtype=float)
        loaded[short] = (yp, pr, tau)

    stage_names = [s[0] for s in stages]

    def _single_class_strip(idx: int, cls_name: str, is_positive: bool, title: str,
                            out_name: str, callouts: list[tuple]):
        ci = TOPIC_CLASSES.index(cls_name)
        vals = [float(loaded[st][1][idx, ci]) for st in stage_names]
        taus = [float(loaded[st][2][ci]) for st in stage_names]
        preds = [int(loaded[st][0][idx, ci]) for st in stage_names]

        fig, ax = plt.subplots(figsize=(5.85, 1.34), dpi=240)
        fig.patch.set_facecolor(CANVAS)
        ax.set_facecolor(CANVAS)
        x = np.arange(len(stage_names))

        colors = []
        for p in preds:
            if is_positive:
                colors.append(EMERALD if p == 1 else CORAL)
            else:
                colors.append(CORAL if p == 1 else TEAL)

        ax.bar(x, vals, width=0.52, color=colors, edgecolor=CANVAS, linewidth=0.6, zorder=2)
        for xi, (v, t) in enumerate(zip(vals, taus)):
            ax.plot([xi - 0.33, xi + 0.33], [t, t], color=INK, linestyle="--", lw=1.5, zorder=4)
            y_txt = t + 0.04 if (v < t and (t - v) <= 0.20) else v + 0.035
            t_col = CORAL if ((is_positive and preds[xi] == 0) or (not is_positive and preds[xi] == 1)) else SLATE_DARK
            ax.text(xi, y_txt, f"{v:.2f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=t_col)

        for txt, xy, xytext, col in callouts:
            ax.annotate(
                txt, xy=xy, xytext=xytext, ha="center", va="center",
                fontsize=6.9, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.18", facecolor=CANVAS, edgecolor=col, lw=0.75, alpha=0.96),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22", lw=0.85, color=col),
                zorder=6,
            )

        ax.axhline(0.5, color=BORDER, ls=":", lw=0.75, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels(stage_names, fontsize=7.5, fontweight="bold", color=INK)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_yticklabels(["0", "0.5", "1.0"], fontsize=6.4, color=SLATE_MUTED)
        ax.set_ylim(0, 1.38)
        ax.set_xlim(-0.55, 5.55)
        ax.set_title(title, fontsize=8.1, fontweight="bold", color=INK, pad=3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout(pad=0.22)
        out = FIG_OUT / out_name
        fig.savefig(out, dpi=240, bbox_inches="tight", facecolor=CANVAS)
        plt.close(fig)
        print("Saved", out.name)

    # 09a: Idx 48 travel_&_adventure (True = 1)
    _single_class_strip(
        48, "travel_&_adventure", True,
        "Xác suất travel_&_adventure (True = 1) vs. Ngưỡng nét đứt τ",
        "slide_fig_09a_idx48.png",
        [("S1 mở khóa 13.4x!", (0.85, 0.72), (0.28, 1.15), EMERALD)],
    )

    # 09b: Idx 141 celebrity (True = 0)
    _single_class_strip(
        141, "celebrity_&_pop_culture", False,
        "Xác suất nhiễu celebrity (True = 0) vs. Ngưỡng nét đứt τ",
        "slide_fig_09b_idx141.png",
        [("S2 Cleaner cắt -0.38 (<τ=0.40)!", (2.05, 0.43), (3.55, 1.08), TEAL)],
    )

    # 09d: Idx 159 science_&_technology (True = 1)
    _single_class_strip(
        159, "science_&_technology", True,
        "Xác suất nhãn phụ science_&_tech (True = 1) vs. Ngưỡng nét đứt τ",
        "slide_fig_09d_idx159.png",
        [
            ("S3 Attention cứu", (2.75, 0.62), (1.75, 1.18), EMERALD),
            ("S4 W-BCE -> 0.96", (4.24, 0.85), (4.68, 1.25), TEAL),
        ],
    )

    # 09c: Idx 150 multi-label (music + news across S1..S5)
    s15 = ["S1", "S2", "S3", "S4", "S5"]
    ci_m = TOPIC_CLASSES.index("music")
    ci_n = TOPIC_CLASSES.index("news_&_social_concern")
    vm = [float(loaded[st][1][150, ci_m]) for st in s15]
    tm = [float(loaded[st][2][ci_m]) for st in s15]
    pm = [int(loaded[st][0][150, ci_m]) for st in s15]
    vn = [float(loaded[st][1][150, ci_n]) for st in s15]
    tn = [float(loaded[st][2][ci_n]) for st in s15]
    pn = [int(loaded[st][0][150, ci_n]) for st in s15]

    fig, ax = plt.subplots(figsize=(5.85, 1.34), dpi=240)
    fig.patch.set_facecolor(CANVAS)
    ax.set_facecolor(CANVAS)
    x = np.arange(len(s15))
    w = 0.33
    cm = [EMERALD if p == 1 else CORAL for p in pm]
    cn = [TEAL if p == 1 else AMBER for p in pn]
    ax.bar(x - w / 2 - 0.02, vm, width=w, color=cm, edgecolor=CANVAS, lw=0.6, label="music (trái)", zorder=2)
    ax.bar(x + w / 2 + 0.02, vn, width=w, color=cn, edgecolor=CANVAS, lw=0.6, label="news (phải)", zorder=2)
    for xi in range(len(s15)):
        xl = xi - w / 2 - 0.02
        xr = xi + w / 2 + 0.02
        ax.plot([xl - w / 2, xl + w / 2], [tm[xi], tm[xi]], color=INK, ls="--", lw=1.4, zorder=4)
        ax.plot([xr - w / 2, xr + w / 2], [tn[xi], tn[xi]], color=INK, ls="--", lw=1.4, zorder=4)
        ym_txt = tm[xi] + 0.04 if (vm[xi] < tm[xi] and (tm[xi] - vm[xi]) <= 0.16) else vm[xi] + 0.035
        yn_txt = tn[xi] + 0.04 if (vn[xi] < tn[xi] and (tn[xi] - vn[xi]) <= 0.16) else vn[xi] + 0.035
        ax.text(xl, ym_txt, f"{vm[xi]:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold",
                color=CORAL if pm[xi] == 0 else SLATE_DARK)
        ax.text(xr, yn_txt, f"{vn[xi]:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold",
                color=AMBER if pn[xi] == 0 else SLATE_DARK)

    ax.annotate("S3 cứu 12.5x!", xy=(2 - w / 2 - 0.02, 0.68), xytext=(1.78, 1.33),
                ha="center", va="center", fontsize=6.7, fontweight="bold", color=EMERALD,
                bbox=dict(boxstyle="round,pad=0.16", facecolor=CANVAS, edgecolor=EMERALD, lw=0.7),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22", lw=0.85, color=EMERALD), zorder=6)
    ax.annotate("S5 cứu (τ=0.49)", xy=(4 + w / 2 + 0.02, 0.77), xytext=(4.05, 1.32),
                ha="center", va="center", fontsize=6.7, fontweight="bold", color=TEAL,
                bbox=dict(boxstyle="round,pad=0.16", facecolor=CANVAS, edgecolor=TEAL, lw=0.7),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22", lw=0.85, color=TEAL), zorder=6)
    ax.axhline(0.5, color=BORDER, ls=":", lw=0.75, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(s15, fontsize=7.5, fontweight="bold", color=INK)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1.0"], fontsize=6.4, color=SLATE_MUTED)
    ax.set_ylim(0, 1.50)
    ax.set_xlim(-0.55, 4.65)
    ax.set_title("Đa nhãn 3 chủ đề: music & news (True = 1) qua S1 → S5 (τ nét đứt)", fontsize=7.9, fontweight="bold", color=INK, pad=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.22)
    out = FIG_OUT / "slide_fig_09c_idx150.png"
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor=CANVAS)
    plt.close(fig)
    print("Saved", out.name)

    def _grouped_stage_compare(idx: int, cls_specs: list[tuple[str, str, bool]],
                               stage_specs: list[tuple[str, str, str]],
                               title: str, out_name: str, callouts: list[tuple]):
        fig, ax = plt.subplots(figsize=(5.85, 1.38), dpi=240)
        fig.patch.set_facecolor(CANVAS)
        ax.set_facecolor(CANVAS)
        xg = np.arange(len(cls_specs))
        n_st = len(stage_specs)
        bw = 0.25 if n_st == 3 else 0.34
        offsets = (np.arange(n_st) - (n_st - 1) / 2.0) * (bw + 0.025)

        for si, (st_code, st_lbl, st_col) in enumerate(stage_specs):
            vals, taus, preds = [], [], []
            for cname, _, _ in cls_specs:
                ci = TOPIC_CLASSES.index(cname)
                vals.append(float(loaded[st_code][1][idx, ci]))
                taus.append(float(loaded[st_code][2][ci]))
                preds.append(int(loaded[st_code][0][idx, ci]))
            xs = xg + offsets[si]
            ax.bar(xs, vals, width=bw, color=st_col, edgecolor=CANVAS, lw=0.6, label=st_lbl, zorder=2)
            for bxi, v, t, p, (_, _, is_pos) in zip(xs, vals, taus, preds, cls_specs):
                ax.plot([bxi - bw / 2, bxi + bw / 2], [t, t], color=INK, ls="--", lw=1.35, zorder=4)
                is_err = (is_pos and p == 0) or ((not is_pos) and p == 1)
                t_col = CORAL if is_err else SLATE_DARK
                yt = t + 0.04 if (v < t and (t - v) <= 0.18) else v + 0.032
                ax.text(bxi, yt, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=t_col)

        for txt, xy, xytext, col in callouts:
            ax.annotate(
                txt, xy=xy, xytext=xytext, ha="center", va="center",
                fontsize=6.5, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.15", facecolor=CANVAS, edgecolor=col, lw=0.7, alpha=0.96),
                arrowprops=dict(arrowstyle="-|>,head_width=0.20", lw=0.8, color=col),
                zorder=6,
            )

        ax.axhline(0.5, color=BORDER, ls=":", lw=0.7, zorder=1)
        ax.set_xticks(xg)
        ax.set_xticklabels([f"{short}\n({'True' if pos else 'False'})" for _, short, pos in cls_specs],
                           fontsize=7.2, fontweight="bold", color=INK)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_yticklabels(["0", "0.5", "1.0"], fontsize=6.2, color=SLATE_MUTED)
        ax.set_ylim(0, 1.50)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), borderaxespad=0.0,
                  ncol=n_st, frameon=True, facecolor=SURFACE, edgecolor=BORDER, fontsize=6.5)
        ax.set_title(title, fontsize=8.0, fontweight="bold", color=INK, pad=20)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout(pad=0.18)
        out = FIG_OUT / out_name
        fig.savefig(out, dpi=240, bbox_inches="tight", facecolor=CANVAS)
        plt.close(fig)
        print("Saved", out.name)

    # 10a: Idx 172 (S0 empty [], S2 FP film_tv, S5 exact match)
    _grouped_stage_compare(
        172,
        [("arts_&_culture", "arts", True), ("learning_&_educational", "learning", True), ("film_tv_&_video", "film_tv", False)],
        [("S0", "S0 (Rỗng [])", "#94A3B8"), ("S2", "S2 (FP film_tv)", AMBER), ("S5", "S5 (Đúng 100%)", EMERALD)],
        "Xác suất vs. Ngưỡng τ: S0 Rỗng [] → S2 Dư film_tv → S5 Exact Match",
        "slide_fig_10a_idx172.png",
        [("S5 chặn (.56<.72)", (2.28, 0.88), (2.02, 1.28), EMERALD)],
    )

    # 10b: Idx 44 (S1 FP diaries, S4 exact match tau=0.60, S5 Shrinkage 2 FPs)
    _grouped_stage_compare(
        44,
        [("film_tv_&_video", "film_tv", True), ("diaries_&_daily_life", "diaries", False), ("music", "music", False)],
        [("S1", "S1 (FP diaries)", "#94A3B8"), ("S4", "S4 (Đúng, τ=.60)", TEAL), ("S5", "S5 (2 FP do hạ τ)", CORAL)],
        "Đánh đổi S4 vs. S5 trên lớp âm: Cùng xác suất, khác ngưỡng τ",
        "slide_fig_10b_idx44.png",
        [
            ("S4<.60 | S5>=.42", (1.28, 0.65), (1.15, 1.24), CORAL),
            ("S4<.60 | S5>=.46", (2.28, 0.76), (2.05, 1.26), CORAL),
        ],
    )

    # 10c: Idx 8 horizontal bar chart (Bayes Ceiling Hidden {{URL}} on S5)
    c8_specs = [
        ("news_&_social_concern", "news (True)", True),
        ("other_hobbies", "hobbies (True)", True),
        ("gaming", "gaming (False)", False),
    ]
    fig, ax = plt.subplots(figsize=(5.85, 1.32), dpi=240)
    fig.patch.set_facecolor(CANVAS)
    ax.set_facecolor(CANVAS)
    y8 = np.arange(len(c8_specs))
    for yi, (cname, lbl, is_pos) in enumerate(c8_specs):
        ci = TOPIC_CLASSES.index(cname)
        v = float(loaded["S5"][1][8, ci])
        t = float(loaded["S5"][2][ci])
        tag = f"BÁO GIẢ (FP): {v:.2f} >= τ={t:.2f}" if not is_pos else f"BỎ SÓT (FN): {v:.2f} < τ={t:.2f}"
        ax.barh(yi, v, height=0.52, color=CORAL, edgecolor=CANVAS, lw=0.6, zorder=2)
        ax.plot([t, t], [yi - 0.34, yi + 0.34], color=INK, ls="--", lw=1.6, zorder=4)
        ax.text(max(v, t) + 0.04, yi, tag, va="center", ha="left", fontsize=6.9, fontweight="bold", color=CORAL)

    ax.set_yticks(y8)
    ax.set_yticklabels([x[1] for x in c8_specs], fontsize=7.4, fontweight="bold", color=INK)
    ax.set_xlim(0, 1.85)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1.0"], fontsize=6.4, color=SLATE_MUTED)
    ax.set_title("Mô hình S5 dự đoán sai [gaming] do từ 'Level 7/badge' khi {{URL}} bị ẩn", fontsize=7.8, fontweight="bold", color=INK, pad=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", ls=":", lw=0.7, color=BORDER, alpha=0.8)
    fig.tight_layout(pad=0.20)
    out = FIG_OUT / "slide_fig_10c_idx8.png"
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor=CANVAS)
    plt.close(fig)
    print("Saved", out.name)

    # 10d: Idx 11 (S1 vs S5 across celebrity, film_tv, music, news)
    _grouped_stage_compare(
        11,
        [
            ("celebrity_&_pop_culture", "celebrity", True),
            ("film_tv_&_video", "film_tv", True),
            ("music", "music", False),
            ("news_&_social_concern", "news", False),
        ],
        [("S1", "S1 (Chưa Cleaner)", "#94A3B8"), ("S5", "S5 (Cuối cùng)", TEAL)],
        "Xác suất vs. Ngưỡng τ: S5 xóa FP news (.67→.11), nhưng vẫn sót #HTGAWM",
        "slide_fig_10d_idx11.png",
        [
            ("Sót (#HTGAWM)", (1.18, 0.36), (1.18, 1.12), CORAL),
            ("FP từ 'queen'", (2.24, 0.88), (2.66, 1.26), CORAL),
            ("Xóa FP news!", (3.18, 0.28), (3.22, 1.06), EMERALD),
        ],
    )


def main() -> None:
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    _set_style()
    make_sky_cloud_backdrops()
    make_all_equations()
    make_fig_01_arch()
    make_fig_01b_attn_pool_msd()
    make_fig_02_prob_separation()
    make_fig_03_epochs()
    make_fig_04_ladder()
    make_fig_05_ablation()
    make_fig_06_seeds_shrinkage()
    make_fig_07_error_pareto()
    make_fig_08_per_class_recovery()
    make_fig_09_10_case_studies()


if __name__ == "__main__":
    main()
