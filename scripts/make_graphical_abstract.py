#!/usr/bin/env python3
"""Generate publication-quality Okabe-Ito Graphical Abstract for Paper 9."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent / "submission"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OI_BLUE = "#0072B2"
OI_VERM = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_PURPLE = "#CC79A7"
BG_LIGHT = "#F8FAFC"
INK = "#1E293B"
MUTED = "#475569"

fig, ax = plt.subplots(figsize=(10.5, 4.2), dpi=200)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
ax.set_xlim(0, 108)
ax.set_ylim(0, 42)
ax.axis("off")

# Top conceptual banner (no "Graphical Abstract" text inside artwork)
ax.text(54, 39.2, "Ghost-Free Commuting Extensions & Mixed Stabilization on Branched D-THB Posets",
        ha="center", va="center", fontsize=13.0, fontweight="bold", color=INK)
ax.text(54, 36.4, "Exact Signed-Incidence Locality   |   All-ε Coercivity & Thin-Film QR   |   Mixed Outlets   |   p = 1 Lifted H(div)-DG",
        ha="center", va="center", fontsize=8.8, color=MUTED)

def add_card(x, y, w, h, title, color, badge):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.30,rounding_size=1.1",
                         facecolor=BG_LIGHT, edgecolor=color, linewidth=1.6)
    ax.add_patch(box)
    hdr = FancyBboxPatch((x, y + h - 4.4), w, 4.4, boxstyle="round,pad=0.30,rounding_size=1.0",
                         facecolor=color, edgecolor=color, linewidth=0.8)
    ax.add_patch(hdr)
    ax.text(x + 1.3, y + h - 2.2, badge, ha="center", va="center", fontsize=8.0, fontweight="bold",
            color="white", bbox=dict(boxstyle="round,pad=0.22", facecolor="#0F172A", alpha=0.30, edgecolor="none"))
    ax.text(x + 2.9 + (w - 3.1) / 2, y + h - 2.2, title, ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="white")

# 4 Cards with generous gaps
w_c, h_c, y0 = 23.6, 29.0, 2.8
xs = [1.8, 28.4, 55.0, 81.6]

# Card 1: Local Signed Incidence DAG
add_card(xs[0], y0, w_c, h_c, "Local DAG Inverse", OI_BLUE, "1")
cx = xs[0] + w_c / 2
for gx in np.linspace(xs[0] + 1.4, xs[0] + 8.6, 5):
    ax.plot([gx, gx], [14.8, 24.4], color="#CBD5E1", lw=0.8)
for gy in np.linspace(14.8, 24.4, 5):
    ax.plot([xs[0] + 1.4, xs[0] + 8.6], [gy, gy], color="#CBD5E1", lw=0.8)
ax.plot([xs[0] + 1.4, xs[0] + 6.8], [19.6, 19.6], color=OI_VERM, lw=2.4)
ax.scatter([xs[0] + 2.3, xs[0] + 4.1], [15.9, 23.2], color=OI_GREEN, s=34, zorder=5)
ax.scatter([xs[0] + 2.3, xs[0] + 4.1], [18.3, 20.9], color=OI_BLUE, s=24, marker="s", zorder=5)
ax.annotate("", xy=(xs[0] + 2.3, 16.5), xytext=(xs[0] + 2.3, 17.9),
            arrowprops=dict(arrowstyle="-|>", color=OI_BLUE, lw=1.2))
ax.text(xs[0] + 16.2, 21.8, r"$\mathbf{B}_{\mathrm{inc}} \in \{-1,0,+1\}$", ha="center", va="center",
        fontsize=7.6, fontweight="bold", color=OI_BLUE)
ax.text(xs[0] + 16.2, 18.2, "≤ 2 nnz / col\n∀ p ≥ 1, d ∈ {2,3}", ha="center", va="center",
        fontsize=7.3, color=INK)
ax.text(cx, 8.6, r"Radius $\leq 1.27\,h$ (circle)" + "\n" + r"$\|\nabla\cdot\mathbf{u}_h\|_{L^2} \leq 1.45\times 10^{-14}$",
        ha="center", va="center", fontsize=7.3, color=INK,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#CBD5E1", lw=0.9))

# Card 2: Slivers & Thin-Film QR
add_card(xs[1], y0, w_c, h_c, "Thin Films & Slivers", OI_GREEN, "2")
cx = xs[1] + w_c / 2
px = np.linspace(xs[1] + 2.0, xs[1] + w_c - 2.0, 30)
t_norm = np.linspace(0, 1, 30)
ax.plot([xs[1] + 2.0, xs[1] + w_c - 2.0], [23.3, 23.3], color=OI_GREEN, lw=2.3)
ax.plot(px, 22.8 - 8.2 * (t_norm ** 1.65), "--", color=OI_VERM, lw=1.8)
ax.text(cx, 24.4, r"Agg $h_{\perp,\mathcal{A}(r)}$: exact $1.000$", ha="center", va="bottom",
        fontsize=7.3, fontweight="bold", color=OI_GREEN)
ax.text(xs[1] + 2.2, 15.2, r"Ghost $(1+192g_u/t_h^3)^{-1}$", ha="left", va="bottom",
        fontsize=7.0, color=OI_VERM, bbox=dict(boxstyle="round,pad=0.12", facecolor=BG_LIGHT, edgecolor="none", alpha=0.85))
ax.text(cx, 8.6, r"$\mathbf{R}^{-1}$ QR: $\kappa_2\!: 10^{18} \to 8.1\text{–}31.9$" + "\n" + r"Flat $\beta_h, \kappa_2$ to $\epsilon = 10^{-6}$",
        ha="center", va="center", fontsize=7.3, color=INK,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#CBD5E1", lw=0.9))

# Card 3: Mixed D-N & Pinholes
add_card(xs[2], y0, w_c, h_c, "Mixed D–N Outlets", OI_ORANGE, "3")
cx = xs[2] + w_c / 2
ax.plot([xs[2] + 2.2, xs[2] + w_c - 4.4], [24.2, 24.2], color=INK, lw=1.6)
ax.plot([xs[2] + 2.2, xs[2] + w_c - 4.4], [15.4, 15.4], color=INK, lw=1.6)
ax.plot([xs[2] + 2.2, xs[2] + 2.2], [15.4, 24.2], color=INK, lw=1.6)
ax.plot([xs[2] + w_c - 4.4, xs[2] + w_c - 4.4], [15.4, 18.6], color=INK, lw=1.6)
ax.plot([xs[2] + w_c - 4.4, xs[2] + w_c - 4.4], [21.0, 24.2], color=INK, lw=1.6)
ax.plot([xs[2] + w_c - 4.4, xs[2] + w_c - 4.4], [18.6, 21.0], color=OI_ORANGE, lw=3.0)
ax.annotate("", xy=(xs[2] + w_c - 1.4, 19.8), xytext=(xs[2] + w_c - 5.8, 19.8),
            arrowprops=dict(arrowstyle="-|>", color=OI_ORANGE, lw=1.8))
ax.text(xs[2] + w_c - 2.6, 22.4, r"$w_N$", ha="center", va="center", fontsize=7.8, fontweight="bold", color=OI_VERM)
ax.text(cx - 1.5, 19.8, r"Zero $\Gamma_N$ tail" + "\n" + r"beyond $R_{\mathrm{ext}} h$", ha="center", va="center",
        fontsize=7.3, color=INK)
ax.text(cx, 8.6, r"$M > 2R_{\mathrm{ext}} \Rightarrow \kappa(G_{\mathrm{norm}})=1.0$" + "\n" + r"2D $\beta_h/\beta_{\mathrm{cont}} \geq 0.196$ ($w_N/h=10^{-3}$)",
        ha="center", va="center", fontsize=7.1, color=INK,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#CBD5E1", lw=0.9))

# Card 4: p=1 Lifted H(div)-DG
add_card(xs[3], y0, w_c, h_c, r"$p=1$ Lifted DG", OI_PURPLE, "4")
cx = xs[3] + w_c / 2
rect = plt.Rectangle((xs[3] + 1.8, 15.6), 4.6, 4.6, facecolor="#E2E8F0", edgecolor=OI_BLUE, lw=1.3)
ax.add_patch(rect)
cut = plt.Rectangle((xs[3] + 6.4, 15.6), 1.4, 4.6, facecolor="#FDE68A", edgecolor=OI_VERM, lw=1.3)
ax.add_patch(cut)
ax.scatter([xs[3] + 4.1, xs[3] + 4.1, xs[3] + 7.1], [17.9, 22.6, 17.9], color=OI_BLUE, s=24, zorder=5)
ax.text(xs[3] + 15.8, 21.8, r"$\mathcal{G}_h \leftarrow \mathrm{LSQ}(\mathcal{R}_{\mathrm{rel}})$",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color=OI_PURPLE)
ax.text(xs[3] + 15.8, 18.0, "Rot. err ≤ 1.14e-14\nZero leak in 2D/3D", ha="center", va="center",
        fontsize=7.2, color=INK)
ax.text(cx, 8.6, r"Broken Korn $c_K > 0$ ($\epsilon=10^{-6}$)" + "\n" + r"Herrmann $\lambda/\mu=5\times 10^4$ lock-free",
        ha="center", va="center", fontsize=7.1, color=INK,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#CBD5E1", lw=0.9))

# Connectors between cards
for i in range(3):
    x_start = xs[i] + w_c + 0.55
    x_end = xs[i + 1] - 0.55
    ax.annotate("", xy=(x_end, 17.3), xytext=(x_start, 17.3),
                arrowprops=dict(arrowstyle="-|>", color="#94A3B8", lw=1.6))

fig.savefig(OUT_DIR / "graphical_abstract.png", dpi=200, bbox_inches="tight", pad_inches=0.14)
fig.savefig(OUT_DIR / "graphical_abstract.pdf", bbox_inches="tight", pad_inches=0.14)
plt.close(fig)
print("Saved graphical_abstract.{png,pdf}")
