"""Generate the six main figures of the LigandGPT reward scheduling paper.

Every figure is drawn with matplotlib from the raw logs in runs/final/ and written
as vector PDF to paper/figures/. Arm colours are fixed once in
ligandgpt_analysis.py and reused here, so an arm has the same colour in every
figure of the paper.

Usage (from the repository root):
    python paper/scripts/make_figures.py

Requires: numpy, matplotlib, rdkit. No network access, no GPU.
"""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ligandgpt_analysis import (  # noqa: E402
    PROPS,
    ARM_COLOUR,
    ARM_LABEL,
    ARM_STYLE,
    ARMS,
    FIXED_W,
    PAIRS_STAGES,
    ROOT,
    STAGE_W,
    TARGETS,
    WARMUP,
    boot_ci,
    cell_summary,
    final_window,
    load_detail,
    load_metrics,
    ols,
    ring_sizes,
    size_correction,
)

FIG = ROOT / "paper" / "figures"
# manuscript.tex resets the sn-jnl geometry to a 409.72pt text block, which is
# 5.669in. Figures are drawn at exactly that width so
# \includegraphics[width=\textwidth] does not rescale them, and the point sizes
# below are therefore the point sizes on the printed page.
FIGW = 5.669
POCKET = {0: "P0 BSD_ASPTE", 1: "P1 GLMU_STRPN", 2: "P2 GRK4_HUMAN"}
RNG = np.random.default_rng(7)

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.1,
        "pdf.fonttype": 42,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)

OBJ = ["docking", "bioactivity", "qed", "sa", "energy", "torsion"]
OBJ_LABEL = {
    "docking": "docking",
    "bioactivity": "bioactivity",
    "qed": "QED",
    "sa": "SA",
    "energy": "energy",
    "torsion": "torsion",
}
OBJ_COLOUR = dict(
    zip(OBJ, ["#1b3f6b", "#4a7fb5", "#8fb8d8", "#f0b67f", "#d1603d", "#7a5c3e"])
)


def save(fig, name):
    path = FIG / name
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def legend_handles():
    return [
        Line2D([0], [0], color=ARM_COLOUR[a], ls=ARM_STYLE[a], label=ARM_LABEL[a])
        for a in ARMS
    ]


# --------------------------------------------------------------------------
# Figure 1: generation and scoring pipeline, and the four schedules
# --------------------------------------------------------------------------
P_INK = "#2d3640"
P_SLATE = "#30455c"
P_MUTED = "#8a949e"


def light(hexcol, f=0.80):
    """Blend a colour toward white, for a chip fill under a coloured spine."""
    r, g, b = (int(hexcol[i:i + 2], 16) for i in (1, 3, 5))
    r, g, b = (int(v + (255 - v) * f) for v in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


def _is_dark(hexcol):
    r, g, b = (int(hexcol[i:i + 2], 16) for i in (1, 3, 5))
    return (0.299 * r + 0.587 * g + 0.114 * b) < 150


def box(ax, x, y, w, h, text, fc="#ffffff", ec=P_INK, fs=6.4, lw=0.7,
        ls="-", r=1.2, tc=None, weight="normal", z=3):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
        )
    )
    if text:
        ax.text(
            x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, zorder=z + 1, linespacing=1.25, fontweight=weight,
            color=tc if tc else ("white" if _is_dark(fc) else P_INK),
        )


def chip(ax, x, y, w, h, label, key, fs=6.1, dashed=False):
    """A scorer box: a colour spine over a tinted fill, or grey and dashed
    when the quantity is logged but never rewarded."""
    if dashed:
        box(ax, x, y, w, h, label, fc="#ffffff", ec=P_MUTED,
            ls=(0, (2.2, 1.6)), lw=0.8, tc=P_MUTED, fs=fs, r=0.9)
        return
    box(ax, x, y, w, h, label, fc=light(OBJ_COLOUR[key]), ec=OBJ_COLOUR[key],
        lw=1.0, fs=fs, r=0.9)
    ax.add_patch(
        FancyBboxPatch(
            (x, y + h - 0.8), w, 0.8,
            boxstyle="round,pad=0,rounding_size=0.3",
            facecolor=OBJ_COLOUR[key], edgecolor="none", zorder=4,
        )
    )


def arrow(ax, p, q, rad=0.0, lw=0.9, color=P_INK, ls="-", ms=8, z=2):
    ax.add_patch(
        FancyArrowPatch(
            p, q, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
            mutation_scale=ms, linewidth=lw, linestyle=ls, color=color,
            zorder=z, shrinkA=0, shrinkB=0,
        )
    )


def rule(ax, xs, ys, lw=0.9, color=P_INK, ls="-", z=2):
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z,
            solid_capstyle="round")


def enumerate_chips():
    """The graph only route, with the long label set a shade smaller."""
    return enumerate([("QED", "qed", 6.1), ("SA", "sa", 6.1),
                      ("GNN activity\nprior", "bioactivity", 5.8)])


def panel_pipeline(ax):
    """The pipeline as the code runs it, in three banded stages.

    The three scoring routes are not cosmetic. score_batch() in
    generation_finetuning.py sends each generated SMILES three ways:
    QED, SA and the activity prior need the graph only; torsion strain and the
    clash score are read off an ETKDGv3 conformer as embedded, and the internal
    energy off the same conformer after a UFF relaxation; and
    perform_qvina_docking() builds a second, separate 3D structure of its own
    before QuickVina 2 sees it. The clash score is drawn grey and dashed
    because it is logged and never rewarded.
    """
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 55.0)
    ax.axis("off")
    ax.text(0, 52.9, "(a) Generation and scoring pipeline",
            fontsize=8.5, ha="left", va="center", color=P_INK)

    for by, bh, lab, bc in [(39.0, 10.5, "GENERATE", "#eef3f8"),
                            (16.5, 21.0, "SCORE", "#f8f4ef"),
                            (0.8, 14.5, "REWARD AND UPDATE", "#eef3f8")]:
        ax.add_patch(
            FancyBboxPatch(
                (0, by), 100, bh,
                boxstyle="round,pad=0,rounding_size=1.0",
                facecolor=bc, edgecolor="none", zorder=0,
            )
        )
        ax.text(2.0, by + bh / 2, lab, rotation=90, fontsize=5.5,
                ha="center", va="center", color=P_MUTED, fontweight="bold")

    # ---- generate: the pocket in, ligand SMILES out, no model coordinates
    gy, gh = 40.2, 6.2
    chain = [(5, 19, "pocket residues\n+ 3D coordinates", "#ffffff"),
             (28, 18, "prompt tokens\n1577 to 1765", "#ffffff"),
             (50, 19, "dual channel\ntransformer, 92M", P_SLATE),
             (73, 20, "ligand SMILES,\nno coordinates", "#ffffff")]
    for x, w, t, fc in chain:
        box(ax, x, gy, w, gh, t, fc=fc, ec=P_SLATE if fc == P_SLATE else P_INK,
            weight="bold" if fc == P_SLATE else "normal")
    for (x1, w1, _, _), (x2, _, _, _) in zip(chain, chain[1:]):
        arrow(ax, (x1 + w1, gy + gh / 2), (x2, gy + gh / 2), lw=1.1)

    # ---- score: three routes out of the generated SMILES
    fan = 35.3
    rule(ax, [83.0, 83.0], [gy, fan], lw=1.1)
    rule(ax, [20.0, 86.0], [fan, fan], lw=1.1)
    for gx, gw, lab in [(4.0, 32.0, "graph only, no 3D"),
                        (38.5, 36.0, "ETKDGv3 conformer"),
                        (77.0, 18.0, "second 3D build, Meeko")]:
        ax.add_patch(
            FancyBboxPatch(
                (gx, 18.5), gw, 14.5,
                boxstyle="round,pad=0,rounding_size=1.0",
                facecolor="#ffffff", edgecolor="#e2d9cd",
                linewidth=0.8, zorder=1,
            )
        )
        ax.text(gx + gw / 2, 31.4, lab, fontsize=5.9, ha="center",
                va="center", color=P_MUTED, style="italic", zorder=5)
        arrow(ax, (gx + gw / 2, fan), (gx + gw / 2, 33.0), lw=1.0)

    cy, ch = 24.0, 6.2
    for i, (lab, key, fs) in enumerate_chips():
        chip(ax, 5.5 + i * 10.2, cy, 9.6, ch, lab, key, fs=fs)
    chip(ax, 40.0, cy, 11.0, ch, "torsion\nstrain", "torsion")
    chip(ax, 52.0, cy, 10.5, ch, "steric clash\nlogged only", None,
         dashed=True, fs=5.7)
    box(ax, 40.0, 19.3, 22.5, 3.8, "then UFF relax", fc="#f4f0ea",
        ec="#d8cfc2", lw=0.8, fs=5.9, tc=P_MUTED, r=0.9)
    arrow(ax, (51.2, cy), (51.2, 23.1), lw=0.9)
    chip(ax, 64.0, cy, 10.0, ch, "UFF internal\nenergy", "energy")
    arrow(ax, (62.5, 21.2), (69.0, 21.2), lw=0.9)
    rule(ax, [69.0, 69.0], [21.2, cy], lw=0.9)
    chip(ax, 78.5, cy, 15.0, ch, "QuickVina2\ndocking", "docking")

    # ---- reward and update
    bo = 14.0
    for x in (10.3, 20.5, 30.7, 45.5, 69.0, 86.0):
        rule(ax, [x, x], [cy, bo], lw=0.9)
    rule(ax, [10.3, 86.0], [bo, bo], lw=1.1)

    ry, rh = 6.6, 6.4
    agg = [(5, 20, "normalise to [0,1]\nprior $q^{5}$ to $q^{95}$", "#ffffff"),
           (29, 17, "schedule\nweighting", "#ffffff"),
           (50, 16, "reward $R$\nEq. (4)", P_SLATE),
           (70, 20, "policy update\nEq. (11)", P_SLATE)]
    arrow(ax, (15.0, bo), (15.0, ry + rh), lw=1.1)
    for x, w, t, fc in agg:
        box(ax, x, ry, w, rh, t, fc=fc,
            ec=P_SLATE if fc == P_SLATE else P_INK,
            lw=1.0, fs=6.6, weight="bold" if fc == P_SLATE else "normal")
    for (x1, w1, _, _), (x2, _, _, _) in zip(agg, agg[1:]):
        arrow(ax, (x1 + w1, ry + rh / 2), (x2, ry + rh / 2), lw=1.1)

    box(ax, 29, 1.5, 17, 4.0, "frozen prior $\\pi_0$", fc="#ffffff",
        ec=P_MUTED, lw=0.8, fs=6.3, tc=P_MUTED)
    rule(ax, [46, 80], [3.5, 3.5], lw=0.8, color=P_MUTED)
    arrow(ax, (80, 3.5), (80, ry), color=P_MUTED, lw=0.8)
    ax.text(63, 4.8, "KL anchor", fontsize=5.8, ha="center", color=P_MUTED)

    lane = 47.8
    rule(ax, [90, 97.5], [ry + rh / 2, ry + rh / 2], lw=1.1)
    rule(ax, [97.5, 97.5], [ry + rh / 2, lane], lw=1.1)
    rule(ax, [97.5, 59.5], [lane, lane], lw=1.1)
    arrow(ax, (59.5, lane), (59.5, gy + gh), lw=1.1)
    ax.text(78, lane + 1.5, "update the policy", fontsize=6.0,
            ha="center", va="center", color=P_INK)


def weight_series(arm: str, n_steps: int, intro: list[dict] | None):
    """Weight on each objective at every step, as it enters the reward."""
    W = np.zeros((len(OBJ), n_steps))
    for s in range(n_steps):
        if s < WARMUP:
            continue
        post = s - WARMUP
        if arm == "no_curriculum":
            coef = {o: 9.0 * FIXED_W[o] for o in OBJ}
        elif arm == "curriculum_weights":
            stage = min(3, 1 + post // 150)
            coef = {o: 9.0 * STAGE_W[stage][o] for o in OBJ}
        elif arm == "curriculum_pairs":
            stage = min(3, 1 + post // 150)
            coef = {o: (1.5 if o in PAIRS_STAGES[stage] else 0.0) for o in OBJ}
        else:
            active = ["docking"] + [r["objective"] for r in intro if r["step"] <= s]
            coef = {o: (1.5 if o in active else 0.0) for o in OBJ}
        total = 2.5 + sum(coef.values())
        for i, o in enumerate(OBJ):
            W[i, s] = coef[o] / total
    return W


def panel_schedules(axes, intros, n_steps=525):
    x = np.arange(n_steps)
    for ax, arm in zip(axes, ARMS):
        W = weight_series(arm, n_steps, intros.get(str(TARGETS[0])))
        ax.stackplot(
            x,
            W,
            colors=[OBJ_COLOUR[o] for o in OBJ],
            labels=[OBJ_LABEL[o] for o in OBJ],
            edgecolor="white",
            linewidth=0.2,
        )
        ax.axvspan(0, WARMUP, color="#d9d9d9", alpha=0.85, zorder=3)
        ax.text(WARMUP / 2, 0.55, "warmup", rotation=90, fontsize=6.5, ha="center", va="center",
                zorder=4)
        ax.set_xlim(0, n_steps - 1)
        ax.set_ylim(0, 0.8)
        ax.set_ylabel("weight share", fontsize=7)
        ax.set_title(ARM_LABEL[arm], loc="left", fontsize=7.5, color=ARM_COLOUR[arm])
        if arm in ("curriculum_weights", "curriculum_pairs"):
            for b in (225, 375):
                ax.axvline(b, color="black", lw=0.5, ls=(0, (3, 2)))
        if arm == "adaptive":
            for r in intros[str(TARGETS[0])]:
                ax.axvline(r["step"], color="black", lw=0.5, ls=(0, (3, 2)))
            ax.set_xlabel("training step")
        else:
            ax.set_xticklabels([])


def figure1(numbers):
    """Panel (a) is given its own full width axes rather than a gridspec row.

    Spanning the whole figure makes its 100 data units exactly the 5.669in text
    block, so the panel is drawn on square units and the point sizes set in
    panel_pipeline are the ones that reach the page. Routing it through the
    gridspec instead would hand it the subplot margins, which are narrower and
    shorter, and the boxes would be squeezed under their own labels.
    """
    PA_H, GAP, PB_H = 3.12, 0.46, 3.45
    H = PA_H + GAP + PB_H
    fig = plt.figure(figsize=(FIGW, H))

    panel_pipeline(fig.add_axes([0.0, (GAP + PB_H) / H, 1.0, PA_H / H]))

    gs = fig.add_gridspec(4, 1, left=0.105, right=0.995,
                          bottom=0.50 / H, top=PB_H / H, hspace=0.42)
    axes = [fig.add_subplot(gs[i]) for i in range(4)]
    panel_schedules(axes, numbers["adaptive_introductions"])
    axes[0].text(
        0.0,
        1.52,
        "(b) Weight share of each objective in the reward, over training",
        transform=axes[0].transAxes,
        fontsize=8.5,
    )
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].legend(
        handles,
        labels,
        ncol=6,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.52),
        frameon=False,
        handlelength=1.2,
        columnspacing=1.0,
    )
    save(fig, "fig1_design.pdf")


# --------------------------------------------------------------------------
# Figure 2: training dynamics
# --------------------------------------------------------------------------
def moving_average(y, k=15):
    y = np.asarray(y, float)
    out = np.full_like(y, np.nan)
    for i in range(y.size):
        lo = max(0, i - k + 1)
        seg = y[lo : i + 1]
        seg = seg[~np.isnan(seg)]
        if seg.size:
            out[i] = seg.mean()
    return out


def figure2():
    cols = [
        ("docking_mean", "docking score (kcal/mol)"),
        ("qed_mean", "QED"),
        ("heavy_atoms_mean", "heavy atoms"),
    ]
    fig, axs = plt.subplots(3, 3, figsize=(FIGW, 6.3), sharex=True)
    for i, t in enumerate(TARGETS):
        for j, (key, ylab) in enumerate(cols):
            ax = axs[i, j]
            for arm in ARMS:
                m = load_metrics(arm, t)
                ax.plot(
                    m["step"],
                    moving_average(m[key]),
                    color=ARM_COLOUR[arm],
                    ls=ARM_STYLE[arm],
                    label=ARM_LABEL[arm],
                )
            ax.axvspan(0, WARMUP, color="#e8e8e8", zorder=0)
            # the column title carries the quantity, so only the first column
            # needs an axis label, which keeps neighbouring panels from colliding
            if j == 0:
                ax.set_ylabel(POCKET[t], fontsize=7)
            if i == 2:
                ax.set_xlabel("training step")
            if i == 0:
                ax.set_title(
                    ["docking score", "QED", "heavy atoms"][j], loc="left"
                )
    # one shared y range per column; the size column is clipped so that the arms
    # remain distinguishable after the warmup transient
    for j in range(3):
        lo = min(axs[i, j].get_ylim()[0] for i in range(3))
        hi = max(axs[i, j].get_ylim()[1] for i in range(3))
        if j == 2:
            lo, hi = 18, 45
        for i in range(3):
            axs[i, j].set_ylim(lo, hi)
    axs[0, 0].legend(
        handles=legend_handles(), ncol=4, loc="upper center",
        bbox_to_anchor=(1.75, 1.34), frameon=False, handlelength=1.8, columnspacing=1.2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965), w_pad=1.3)
    save(fig, "fig4_training.pdf")
# --------------------------------------------------------------------------
# Figure 6: the size check, one panel supporting one subsection
# --------------------------------------------------------------------------
def figure6_size(cells, fits):
    fig, axs = plt.subplots(1, 2, figsize=(FIGW, 2.8),
                            gridspec_kw={"width_ratios": [2.3, 1]})
    t0 = 0
    ax = axs[0]
    for arm in ARMS:
        c = cells[(arm, t0)]
        jitter = RNG.uniform(-0.35, 0.35, c["_h"].size)
        ax.scatter(c["_h"] + jitter, c["_d"], s=2.0, alpha=0.22, linewidths=0,
                   color=ARM_COLOUR[arm], label=ARM_LABEL[arm], rasterized=True)
    f = fits[t0]
    xs = np.array([8.0, 48.0])
    ax.plot(xs, f["intercept"] + f["slope"] * xs, color="black", lw=1.3, zorder=5)
    ax.set_xlim(8, 48)
    ax.set_xlabel("heavy atom count")
    ax.set_ylabel("Vina score (kcal/mol)")
    ax.set_title(f"(a) Docking against size, {POCKET[t0]}", loc="left")
    ax.text(0.98, 0.04,
            f"slope {f['slope']:.3f} kcal/mol per atom\n"
            f"$r$ = {f['r']:.2f}, $n$ = {f['n']}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#999999", lw=0.5))
    ax.legend(handles=legend_handles(), loc="upper right", frameon=False,
              fontsize=6.2, handlelength=1.4)

    ax = axs[1]
    width = 0.36
    for k, (key, hatch) in enumerate([("dock_mean", ""), ("res_mean", "///")]):
        vals = np.array([cells[(a, t0)][key] for a in ARMS])
        ax.bar(np.arange(4) + (k - 0.5) * width, vals - vals.mean(), width=width,
               color=[ARM_COLOUR[a] for a in ARMS], hatch=hatch,
               edgecolor="white", linewidth=0.4)
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["A1", "A2", "A3", "A4"])
    ax.set_ylim(-0.32, 0.32)
    ax.set_ylabel("deviation from\narm mean (kcal/mol)", fontsize=6.5)
    ax.set_title(f"(b) $\\eta^2$ {f['eta2_raw']:.3f} to {f['eta2_residual']:.3f}",
                 loc="left", fontsize=7.5)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc="#777777", label="raw"),
                       Rectangle((0, 0), 1, 1, fc="#777777", hatch="///",
                                 ec="white", label="size corrected")],
              loc="lower left", frameon=False, fontsize=6.0, handlelength=1.1)
    fig.tight_layout(w_pad=1.4)
    save(fig, "fig6_size.pdf")




# --------------------------------------------------------------------------
# Figure 4: property distributions
# --------------------------------------------------------------------------
def figure5(cells):
    panels = [
        ("_qed", "QED", None),
        ("_sa", "SA (raw, lower better)", None),
        ("_tors", "torsion strain", (0, 4)),
        ("_le", "ligand efficiency", (-0.6, -0.08)),
    ]
    fig, axs = plt.subplots(1, 4, figsize=(FIGW, 2.7))
    t0 = 0
    for ax, (key, lab, clip) in zip(axs, panels):
        data = [cells[(a, t0)][key] for a in ARMS]
        if clip:
            data = [d[(d >= clip[0]) & (d <= clip[1])] for d in data]
        parts = ax.violinplot(data, vert=False, showextrema=False, widths=0.85)
        for body, arm in zip(parts["bodies"], ARMS):
            body.set_facecolor(ARM_COLOUR[arm])
            body.set_alpha(0.75)
            body.set_edgecolor("white")
            body.set_linewidth(0.4)
        for i, d in enumerate(data):
            ax.plot(np.mean(d), i + 1, "o", ms=2.6, color="black", zorder=4)
        ax.set_yticks(range(1, 5))
        ax.set_yticklabels(["A1", "A2", "A3", "A4"] if ax is axs[0] else [])
        ax.set_xlabel(lab, fontsize=7)
    axs[0].set_ylabel("arm")
    fig.suptitle(
        f"Property distributions over the final window, {POCKET[t0]} "
        "(black dot: mean)",
        fontsize=8, y=1.02, x=0.02, ha="left",
    )
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig5_properties.pdf")


# --------------------------------------------------------------------------
# Figure 6: ring chemistry
# --------------------------------------------------------------------------
# Reference values quoted from MolCRAFT (Qu et al., ICML 2024), Table 1:
# percentage of molecules containing a ring of the given size.
MOLCRAFT_REF = {"CrossDocked test set": {3: 4.0, 4: 0.0, 5: 49.0, 6: 84.0},
                "CrossDocked training set": {3: 3.8, 4: 0.6, 5: 56.1, 6: 90.9}}


def figure6(numbers):
    rings = numbers["rings"]
    fig = plt.figure(figsize=(FIGW, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.75, wspace=0.38)

    # (a) ring size distribution, pooled over the three pockets
    ax = fig.add_subplot(gs[0, :])
    sizes = list(range(3, 16))
    series = [("prior", "frozen prior", "#111111", (0, (1, 1))),
              ("warmup", "warmup policy", "#888888", (0, (4, 2)))]
    series += [(a, ARM_LABEL[a], ARM_COLOUR[a], ARM_STYLE[a]) for a in ARMS]
    for key, lab, col, ls in series:
        prof = rings["pooled"][key]["pct_rings_by_size"]
        y = [prof.get(str(s), 0.0) for s in sizes]
        tail = sum(v for k, v in prof.items() if int(k) > 15)
        ax.plot(sizes + [16], y + [tail], marker="o", ms=2.6, color=col, ls=ls, label=lab)
    ax.axvspan(4.5, 6.5, color="#dfeadf", zorder=0)
    ax.set_ylim(0, 19)
    ax.text(5.5, 0.6, "5 and 6\nmembered", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(sizes + [16])
    ax.set_xticklabels([str(s) for s in sizes] + ["16+"])
    ax.set_xlabel("ring size (atoms)")
    ax.set_ylabel("percentage of all rings")
    ax.set_title(
        "(a) Ring size distribution, pooled over the three pockets", loc="left"
    )
    ax.legend(
        ncol=3, frameon=False, fontsize=6.5, handlelength=1.8,
        loc="upper center", bbox_to_anchor=(0.5, -0.30), columnspacing=1.4,
    )

    # (b) percentage of molecules containing a ring of each small size
    ax = fig.add_subplot(gs[1, 0])
    small = [3, 4, 5, 6]
    width = 0.15
    for i, (key, lab, col) in enumerate(
        [("prior", "frozen prior", "#111111")] + [(a, ARM_LABEL[a], ARM_COLOUR[a]) for a in ARMS]
    ):
        prof = rings["pooled"][key]["pct_mol_containing"]
        ax.bar(
            np.arange(4) + (i - 2) * width,
            [prof[str(s)] for s in small],
            width=width, color=col, label=lab,
        )
    for name, col, ls in [
        ("CrossDocked test set", "#b5179e", "-"),
        ("CrossDocked training set", "#4361ee", (0, (3, 1.5))),
    ]:
        for j, sz in enumerate(small):
            ax.plot(
                [j - 0.42, j + 0.42], [MOLCRAFT_REF[name][sz]] * 2,
                color=col, ls=ls, lw=1.3,
                label=name + " (MolCRAFT)" if j == 0 else None,
            )
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{s}-ring" for s in small])
    ax.set_ylim(0, 135)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("molecules containing (%)")
    ax.set_title("(b) Small rings", loc="left")
    handles, labels = ax.get_legend_handles_labels()
    ref = [(h, l) for h, l in zip(handles, labels) if l.startswith("CrossDocked")]
    ax.legend([h for h, _ in ref], [l for _, l in ref], frameon=False, fontsize=6.3,
              handlelength=1.4, loc="upper left", borderpad=0.1)

    # (c) fraction of molecules whose rings are all 7 atoms or fewer
    ax = fig.add_subplot(gs[1, 1])
    width = 0.19
    for i, arm in enumerate(ARMS):
        vals = [rings["arms"][f"{arm}|{t}"]["pct_mol_all_rings_le7"] for t in TARGETS]
        ax.bar(
            np.arange(3) + (i - 1.5) * width, vals, width=width,
            color=ARM_COLOUR[arm], label=ARM_LABEL[arm],
        )
    for j, t in enumerate(TARGETS):
        ax.plot(
            [j - 0.42, j + 0.42],
            [rings["prior"][str(t)]["pct_mol_all_rings_le7"]] * 2,
            color="#111111", ls=(0, (1, 1)), lw=1.0,
        )
    ax.set_xticks(range(3))
    ax.set_xticklabels([POCKET[t][:2] for t in TARGETS])
    ax.set_ylabel("all rings $\\leq$ 7 atoms (%)")
    ax.set_ylim(0, 62)
    ax.set_title("(c) All rings 7 atoms or fewer", loc="left")
    ax.text(0.02, 0.95, "dotted line: frozen prior", transform=ax.transAxes,
            fontsize=6.3, va="top")
    save(fig, "fig7_rings.pdf")


# --------------------------------------------------------------------------
# Figure 2: what filtering costs, and what the learned constraints buy
# --------------------------------------------------------------------------
PRIOR_COLOUR = "#8c4a9e"


def figure2_yield(numbers):
    y = numbers["yield"]
    fig, axs = plt.subplots(1, 2, figsize=(FIGW, 2.9),
                            gridspec_kw={"width_ratios": [1.35, 1]})

    # (a) molecules generated per molecule passing the joint bar, log scale
    ax = axs[0]
    width = 0.16
    for t in TARGETS:
        pr = y["prior"][str(t)]
        # no molecule passed on P2, so the prior bar there is a lower bound
        val = pr["per_hit"] if pr["per_hit"] else pr["n_generated"]
        bounded = pr["per_hit"] is None
        ax.bar(t - 2 * width, val, width=width, color=PRIOR_COLOUR,
               hatch="//" if bounded else "", edgecolor="white", linewidth=0.4,
               label="prior" if t == 0 else None)
        if bounded:
            ax.annotate("", xy=(t - 2 * width, val * 1.9), xytext=(t - 2 * width, val),
                        arrowprops=dict(arrowstyle="-|>", color=PRIOR_COLOUR, lw=0.8))
        for i, arm in enumerate(ARMS):
            ax.bar(t + (i - 1) * width, y["arms"][f"{arm}|{t}"]["per_hit"],
                   width=width, color=ARM_COLOUR[arm],
                   label=ARM_LABEL[arm] if t == 0 else None)
    ax.set_yscale("log")
    ax.set_ylim(1, 6000)
    ax.set_xticks(list(TARGETS))
    ax.set_xticklabels([POCKET[t] for t in TARGETS], fontsize=6.5)
    ax.set_ylabel("molecules generated\nper molecule passing")
    ax.set_title("(a) Cost of reaching the joint bar", loc="left")
    ax.legend(ncol=3, frameon=False, fontsize=6.2, loc="upper center",
              bbox_to_anchor=(0.5, 1.02), handlelength=1.1, columnspacing=0.8)

    # (b) is the gain only validity? validity against pass rate among docked
    ax = axs[1]
    width = 0.19
    xs = np.arange(3)
    for k, (key, lab, col) in enumerate([
        ("validity", "validity", "#b0b0b0"),
        ("pass_rate_docked", "pass rate among docked", "#2a8a48"),
    ]):
        ax.bar(xs + (2 * k - 1.5) * width, [y["prior"][str(t)][key] for t in TARGETS],
               width=width, color=col, edgecolor="white", linewidth=0.4,
               hatch="///", label=f"{lab}, prior")
        ax.bar(xs + (2 * k - 0.5) * width,
               [y["arms"][f"adaptive|{t}"][key] for t in TARGETS],
               width=width, color=col, label=f"{lab}, adaptive")
    ax.set_xticks(xs)
    ax.set_xticklabels([POCKET[t][:2] for t in TARGETS])
    ax.set_ylabel("percent")
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    for j, t in enumerate(TARGETS):
        v = y["prior"][str(t)]["pass_rate_docked"]
        ax.text(j + 0.5 * width, v + 2.5, f"{v:.2f}", ha="center", fontsize=5.6,
                color="#2a8a48")
    ax.set_title("(b) Validity against quality", loc="left")
    ax.legend(frameon=False, fontsize=5.5, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, 1.03), handlelength=1.0, borderpad=0.1,
              labelspacing=0.2, columnspacing=0.6)
    fig.tight_layout(w_pad=1.4)
    save(fig, "fig2_yield.pdf")


# --------------------------------------------------------------------------
# Figure 3: every objective moves at once
# --------------------------------------------------------------------------
def figure3_before_after(numbers):
    p2f = numbers["prior_to_final"]
    # the two objectives that barely move are drawn differently, on purpose
    flat = {"steric", "bioactivity"}
    fig, axs = plt.subplots(1, 3, figsize=(FIGW, 3.2), sharey=True)
    labels = [lab for _, lab, _ in PROPS]
    for ax, t in zip(axs, TARGETS):
        d = p2f[str(t)]
        for i, (key, lab, better) in enumerate(PROPS):
            a, b = d["prior"][key], d["final"][key]
            lo, hi = min(a, b), max(a, b)
            rng = (hi - lo) or 1.0
            # scale each objective onto its own 0 to 1 span so slopes compare
            ya, yb = (a - lo) / rng, (b - lo) / rng
            if better == "lower":
                ya, yb = 1 - ya, 1 - yb
            elif better is None:
                ya, yb = 0.5, 0.5 + (0.45 if abs(b - a) else 0) * (1 if b > a else -1)
                ya, yb = (a - lo) / rng, (b - lo) / rng
            y0, y1 = i + 0.30 * (2 * ya - 1), i + 0.30 * (2 * yb - 1)
            dashed = key in flat
            ax.plot([0, 1], [y0, y1],
                    color="#999999" if dashed else ARM_COLOUR["adaptive"],
                    ls=(0, (2, 1.5)) if dashed else "-",
                    marker="o", ms=2.6, lw=1.1, zorder=3)
            ax.text(-0.10, y0, f"{a:.2f}", ha="right", va="center", fontsize=5.8)
            ax.text(1.10, y1, f"{b:.2f}", ha="left", va="center", fontsize=5.8)
        ax.set_xlim(-0.95, 1.95)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["prior", "final"], fontsize=7)
        ax.set_title(POCKET[t], loc="left", fontsize=7.5)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(range(len(PROPS)))
    axs[0].set_yticklabels(labels, fontsize=6.5)
    axs[0].set_ylim(-0.8, len(PROPS) - 0.2)
    fig.suptitle(
        "Prior against trained policy. Dashed grey: the two objectives that "
        "barely move.", fontsize=7, y=1.0, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=2.0)
    save(fig, "fig3_before_after.pdf")


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# Figure: the structure of Algorithm 1, with every equation in its place
# --------------------------------------------------------------------------
INK = "#3b4651"
ACC = "#1f6fb4"


def _eqbox(ax, x, y, w, h, title, eqs, fc="#f4f6f8", ls="-", fs=6.5):
    """A flow box: bold-ish title line, then the equations it realises."""
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=INK,
                           linewidth=0.7, linestyle=ls, zorder=2))
    if eqs:
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center",
                fontsize=fs, zorder=3)
        ax.text(x + w / 2, y + h * 0.24, eqs, ha="center", va="center",
                fontsize=fs - 0.7, color=ACC, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=fs, zorder=3)


def _elbow(ax, pts, ls="-", color=INK):
    """Route a connector along explicit corners, arrowhead on the last leg."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs[:-1], ys[:-1], ls=ls, color=color, linewidth=0.7, zorder=1,
            solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>",
                                 mutation_scale=7, linewidth=0.7,
                                 linestyle=ls, color=color, zorder=1))


def figure_algorithm():
    fig, ax = plt.subplots(figsize=(FIGW, 4.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    X, W = 21.0, 58.0
    cx = X + W / 2

    # container for the steps that only run after warmup
    ax.add_patch(Rectangle((X - 3.0, 36.0), W + 6.0, 31.5, facecolor="#eef2f6",
                           edgecolor="#9aa7b3", linewidth=0.6, zorder=0))
    ax.text(X - 1.0, 64.6, "steps 75 onward only", ha="left", va="center",
            fontsize=6.0, style="italic", color="#5a6672", zorder=1)

    rows = [
        (89.0, 8.0, "policy $\\pi_\\theta$, initialised from the frozen prior $\\pi_0$", ""),
        (76.0, 8.0, "sample 32 ligand SMILES for the pocket",
         "Eq. (1)  grammar and top ten support"),
        (51.5, 10.0, "ETKDGv3 conformer, UFF relaxation, six oracles",
         "Eq. (3)  normalise on frozen prior percentiles"),
        (38.5, 10.0, "the schedule sets the weights or the active set",
         "A1 (6)   A2 (7)   A3 and A4 (8)   A4 gate (9)"),
        (24.5, 9.0, "reward of each molecule",
         "Eq. (4)  validity, size Eq. (5), quality"),
        (12.5, 9.0, "advantage, then one clipped gradient step",
         "Eq. (12), then Eq. (10) and Eq. (11)"),
    ]
    for y, h, t, e in rows:
        _eqbox(ax, X, y, W, h, t, e)

    for (y0, _, _, _), (y1, h1, _, _) in zip(rows, rows[1:]):
        arrow(ax, (cx, y0), (cx, y1 + h1), lw=0.7, ms=7, color=INK)

    # warmup bypass, routed down the left margin past the container
    _elbow(ax, [(X, 78.0), (10.0, 78.0), (10.0, 29.0), (X, 29.0)],
           ls=(0, (3, 2)))
    ax.text(1.0, 52.0, "warmup\nbypass",
            ha="left", va="center", fontsize=6.0, color=ACC, zorder=3)

    # loop back, routed down the right margin
    _elbow(ax, [(X + W, 17.0), (90.0, 17.0), (90.0, 93.0), (X + W, 93.0)])
    ax.text(98.0, 52.0, "next\nstep",
            ha="right", va="center", fontsize=6.0, color=ACC, zorder=3)

    ax.text(cx, 7.6, "the update also carries 8 replayed molecules,\ndrawn from the 100 best seen since the last reset",
            ha="center", va="center", fontsize=5.9, color="#5a6672", zorder=3)
    arrow(ax, (cx, 12.5), (cx, 9.8), lw=0.7, ms=7, color=INK)

    save(fig, "fig8_algorithm.pdf")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    numbers = json.loads((ROOT / "paper" / "numbers.json").read_text())
    cells = {(a, t): cell_summary(a, t) for a in ARMS for t in TARGETS}
    fits = size_correction(cells)
    figure1(numbers)
    figure_algorithm()
    figure2_yield(numbers)
    figure3_before_after(numbers)
    figure2()
    figure6_size(cells, fits)
    figure5(cells)
    figure6(numbers)


if __name__ == "__main__":
    sys.exit(main())
