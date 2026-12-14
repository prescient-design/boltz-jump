#!/usr/bin/env python3
"""Paper versions of the HDX, ligand-refinement, folding and Abl kinase figures.

Same data and colours as the talk figures (make_talk_figures.py and the scripts in
scripts/hdx/, scripts/eval/abl_dfg.py), but sized for a 7-inch text width, saved
as PDF, and without titles or caption text (those belong in the LaTeX caption).
Panel letters are added where a figure has several panels.

    figures/paper/hdx.pdf                Start2Fold STRONG > MEDIUM AUC per protein, crystal vs ensemble
    figures/paper/hdx_per_amide.pdf      the same per amide: crystal vs ensemble ln P, coloured by HDX class
    figures/paper/ligand_refinement.pdf  ligand RMSD CDFs, seed vs walk-jump: (a) Runs N' Poses, (b) PoseBusters
    figures/paper/guidance_sweep.pdf     native contacts Q vs step at several guidance weights
    figures/paper/folding_from_coil.pdf  unguided runs from random coil vs native
    figures/paper/trpcage_{folding,unfolding}_strip.pdf, trpcage_rmsd.pdf
    figures/paper/abl_dfg.pdf            DFG distances of every Abl kinase sample
    figures/paper/abl_dfg_xray.pdf       the same with X-ray method conditioning (diffusion and walk-jump)
    figures/paper/convergence.pdf        RMWD to MD vs number of samples (ATLAS, mdCATH)
    figures/paper/convergence_nfe.pdf    the same vs network function evaluations

The trpcage, folding_from_coil and abl_dfg panels reuse renders/tables written by
trpcage_figures.py, folding_from_coil_figure.py and abl_dfg.py into figures/;
rerun those first if the runs change. Pose figures: make_pose_figure.py --paper.

Usage:
    python scripts/make_paper_figures.py --hdx_dir $HDX_DIR --docking_dir $DOCKING_DIR --trpcage_runs $TRPCAGE_RUNS
"""

import argparse
import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import mdtraj as md
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "hdx"))
from folding_from_coil_figure import ROWS as COIL_ROWS  # noqa: E402
from plot_guidance_sweep import PROTEINS, RAMP, WEIGHTS, native_contacts, q_curve  # noqa: E402
from trpcage_figures import FRAMES, NATIVE, load  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
INK, INK2, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#8a8984", "#ffffff", "#e6e5e0"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
LIGHT_BLUE, LIGHT_ORANGE = "#86b6ef", "#f4a582"  # lighter steps: same method, other seed / conditioning
WIDTH = 7.0


def style(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=INK2, width=0.6)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def panel_letter(ax, letter, x=-0.12, y=1.04):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK, va="bottom")


def save(fig, out):
    fig.savefig(out, bbox_inches="tight", facecolor=SURFACE, dpi=300)
    preview = out.parent / "preview" / f"{out.stem}.png"  # for a quick look without a PDF viewer
    preview.parent.mkdir(exist_ok=True)
    fig.savefig(preview, bbox_inches="tight", facecolor=SURFACE, dpi=200)
    plt.close(fig)
    print(f"-> {out}")


def hdx(out, hdx_dir):
    """Per-protein STRONG > MEDIUM AUC: crystal structure (x) vs ensemble (y), one panel per ensemble."""
    s2f = Path(hdx_dir) / "start2fold"
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH * 0.62, 2.35), sharex=True, sharey=True)
    for ax, letter, (name, label, color) in zip(axes, "ab", [("native", "Boltz-Jump", BLUE),
                                                             ("repel_h0.15", "Boltz-Jump + RMSD diversity", AQUA)]):
        d = pd.read_csv(s2f / f"benchmark_{name}_vs_static.csv").dropna(subset=["strong_vs_medium_gain"])
        # entries of one protein (UniProt id) averaged, as for the reported numbers
        per = d.groupby("uniprot")[["strong_vs_medium_static", "strong_vs_medium_wj"]].mean()
        x, y = per.strong_vs_medium_static.values, per.strong_vs_medium_wj.values
        style(ax, grid="both")
        lim = (0.3, 1.0)
        ax.plot(lim, lim, color=MUTED, lw=0.6, zorder=1)
        ax.axhline(0.5, color=GRID, lw=0.8, ls="--", zorder=1)
        ax.axvline(0.5, color=GRID, lw=0.8, ls="--", zorder=1)
        ax.scatter(x, y, s=16, color=color, edgecolor=SURFACE, lw=0.5, zorder=3)
        ax.text(0.97, 0.04, f"{int((y > x).sum())}/{len(x)} above diagonal\nmean {x.mean():.2f} → {y.mean():.2f}",
                transform=ax.transAxes, ha="right", va="bottom", color=INK2, fontsize=7)
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal")
        ax.set_title(f"$\\bf{{({letter})}}$  {label}", color=INK, loc="left")
        ax.set_xlabel("AUC, crystal structure", color=INK2)
    axes[0].set_ylabel("AUC, ensemble", color=INK2)
    fig.tight_layout()
    save(fig, out)


def hdx_per_amide(out):
    """Each labelled amide: Best-Vendruscolo ln P from the crystal structure (x) and the ensemble (y).

    Reads figures/paper/hdx_per_amide.csv (STRONG/MEDIUM amides of the 21 proteins in hdx.pdf)."""
    d = pd.read_csv(ROOT / "figures" / "paper" / "hdx_per_amide.csv")

    def auc(x, y):
        return float((x[:, None] > y[None]).mean() + 0.5 * (x[:, None] == y[None]).mean())

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH * 0.66, 2.5), sharex=True, sharey=True)
    rng = np.random.default_rng(0)
    for ax, letter, (col, title) in zip(axes, "ab", [("wj", "Boltz-Jump"), ("repel", "Boltz-Jump + RMSD diversity")]):
        style(ax, grid="both")
        lim = (-0.5, max(d.static.max(), d[col].max()) + 0.5)
        ax.plot(lim, lim, color=MUTED, lw=0.6, zorder=1)
        for label, color in [("MEDIUM", ORANGE), ("STRONG", BLUE)]:
            g = d[d.label == label]
            x = g.static + rng.uniform(-0.12, 0.12, len(g))  # crystal ln P is discrete: small jitter for visibility
            ax.scatter(x, g[col], s=4, color=color, alpha=0.45, lw=0, zorder=3, label=f"{label} ({len(g)})")
        s_, m_ = d[d.label == "STRONG"], d[d.label == "MEDIUM"]
        ax.text(0.97, 0.04, f"pooled AUC {auc(s_.static.values, m_.static.values):.3f} → "
                f"{auc(s_[col].values, m_[col].values):.3f}", transform=ax.transAxes, ha="right", color=INK2, fontsize=6.5)
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal")
        ax.set_title(f"$\\bf{{({letter})}}$  {title}", color=INK, loc="left")
        ax.set_xlabel("ln P, crystal structure", color=INK2)
    axes[0].set_ylabel("ln P, ensemble", color=INK2)
    h_, l_ = axes[0].get_legend_handles_labels()
    leg = fig.legend(h_, l_, loc="upper center", ncol=2, frameon=False, labelcolor=INK2, bbox_to_anchor=(0.5, 1.08),
                     markerscale=2.5)
    for hnd in leg.legend_handles:
        hnd.set_alpha(1)
    fig.tight_layout()
    save(fig, out)


def ligand(out, docking_dir, xmax=12):
    """Cumulative fraction of targets with ligand RMSD below x: seed vs walk-jump (oracle and medoid pick)."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.3), sharey=True)
    for ax, letter, (ds, title) in zip(axes, "ab", [("runs_n_poses", "Runs N' Poses"), ("posebusters", "PoseBusters")]):
        t = pd.read_csv(Path(docking_dir) / ds / "analysis" / "targets.csv")
        t = t[t.sigma == 4.0].dropna(subset=["best_ideal_rmsd"])
        style(ax, grid="both")
        x = np.linspace(0, xmax, 600)
        for col, label, color, ls in [("best_start_lig_rmsd", "co-folded seed (best of 5)", ORANGE, "-"),
                                      ("best_ideal_rmsd", "Boltz-Jump, best frame (oracle)", BLUE, "-"),
                                      ("medoid_rmsd", "Boltz-Jump, medoid frame", BLUE, "--")]:
            v = t[col].values
            ax.plot(x, (v[None] <= x[:, None]).mean(1), color=color, ls=ls, lw=1.2, label=label)
        ax.axvline(2, color=MUTED, lw=0.6, ls=":")
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, 1)
        ax.set_title(f"$\\bf{{({letter})}}$  {title} ({len(t)} targets)", color=INK, loc="left")
        ax.set_xlabel("ligand RMSD to the crystal pose (Å)", color=INK2)
    axes[0].set_ylabel("fraction of targets", color=INK2)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=3, frameon=False, labelcolor=INK2, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, out)


def guidance_sweep(out, hdx_dir, stride=10):
    h = Path(hdx_dir)
    fig, axes = plt.subplots(1, len(PROTEINS), figsize=(WIDTH, 2.2), sharey=True)
    for ax, letter, (p, title) in zip(axes, "ab", PROTEINS):
        ref = md.load(str(h / "structures" / f"{p}.cif"))
        ii, jj, d0 = native_contacts(ref.atom_slice(ref.topology.select("protein")))
        style(ax)
        for cond, color, label, ls in ([("unguided", MUTED, "unguided", "--")]
                                       + [(f"guided_w{w}", c, f"weight {w}", "-") for w, c in zip(WEIGHTS, RAMP)]):
            files = sorted(glob.glob(str(h / f"runs_fold_{p}" / cond / "start*" / "boltz_jump_results_*"
                                         / "predictions" / "*" / "*_model_0.xtc")))
            curves = [q_curve(f, ii, jj, d0, stride) for f in files]
            n = min(len(q) for q, _ in curves)
            ax.plot(curves[0][1][:n], np.median(np.stack([c[0][:n] for c in curves]), axis=0), color=color, lw=1.1,
                    ls=ls, label=label)
        ax.set_title(title, color=INK, loc="left")
        ax.set_xlabel("walk-jump step", color=INK2)
        panel_letter(ax, letter, x=-0.1)
    axes[0].set_ylabel("native contacts Q\n(median of 3 starts)", color=INK2)
    axes[0].set_ylim(0, 1)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=6, frameon=False, labelcolor=INK2, bbox_to_anchor=(0.5, 1.08),
               handlelength=1.8)
    fig.tight_layout()
    save(fig, out)


def folding_from_coil(out):
    d = ROOT / "figures" / "folding"
    fig, axes = plt.subplots(2, 4, figsize=(WIDTH, 4.2))
    for r, (pdb, title, labels) in enumerate(COIL_ROWS):
        for c, (tag, label) in enumerate(zip(["start", "bestQ", "final", "native"], labels)):
            ax = axes[r, c]
            ax.imshow(mpimg.imread(d / f"{pdb}_{tag}.png"))
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(label, color=INK2, fontsize=7)
        axes[r, 0].set_ylabel(title, color=INK, fontsize=8)
    fig.tight_layout(h_pad=1.5)
    save(fig, out)


def trpcage(out_dir, runs):
    native = md.load(str(NATIVE))
    shown = {"folding": 1, "unfolding": 2}  # the seeds rendered by trpcage_figures.py
    traces = {}
    for kind in shown:
        traces[kind] = {}
        for path in sorted(glob.glob(f"{runs}/{kind}/seed*/boltz_jump_results_*/predictions/*/*_model_0.xtc")):
            traces[kind][int(path.split(f"/{kind}/seed")[1].split("/")[0])] = load(path, native)[1]
        fig, axes = plt.subplots(1, len(FRAMES), figsize=(WIDTH, 1.5))
        for ax, i in zip(axes, FRAMES):
            ax.imshow(mpimg.imread(ROOT / "figures" / "folding" / "trpcage" / f"trpcage_{kind}_frame_{i:04d}.png"))
            ax.axis("off")
            ax.set_title(f"step {i}\n{traces[kind][shown[kind]][i]:.1f} Å", color=INK2, fontsize=7)
        fig.tight_layout(w_pad=0.2)
        save(fig, out_dir / f"trpcage_{kind}_strip.pdf")

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.9), sharey=True)
    for ax, letter, (kind, color, title) in zip(axes, "ab", [("folding", BLUE, "Folding from an extended chain, no guidance"),
                                                             ("unfolding", ORANGE, "Unfolding with guidance")]):
        style(ax)
        for seed, r in sorted(traces[kind].items()):
            main = seed == shown[kind]
            ax.plot(r, color=color if main else MUTED, lw=1.0 if main else 0.6, alpha=1.0 if main else 0.6,
                    zorder=3 if main else 2)
        ax.set_title(title, color=INK, loc="left")
        ax.set_xlabel("walk-jump step", color=INK2)
        panel_letter(ax, letter, x=-0.1)
    axes[0].set_ylabel("Cα RMSD to native (Å)", color=INK2)
    fig.tight_layout()
    save(fig, out_dir / "trpcage_rmsd.pdf")


def abl_dfg(out, table="abl_dfg.csv"):
    """DFG distances: one panel per sample set, both reference states marked on each.

    abl_dfg.csv: MD method conditioning throughout; abl_dfg_xray.csv: X-ray (scripts/eval/abl_dfg.py)."""
    df = pd.read_csv(ROOT / "figures" / "abl_kinase" / table)
    sets = [("Boltz-2 diffusion", "Boltz-2 diffusion", ORANGE, 12, 0.85),
            ("Boltz-Jump from active", "Boltz-Jump from active (6XR6)", BLUE, 3, 0.4),
            ("Boltz-Jump from inactive", "Boltz-Jump from inactive (6XR7)", AQUA, 3, 0.4)]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.45), sharex=True, sharey=True)
    for ax, letter, (key, title, color, size, alpha) in zip(axes, "abc", sets):
        style(ax, grid="both")
        g = df[df.set == key]
        ax.scatter(g.D1, g.D2, s=size, color=color, alpha=alpha, lw=0, zorder=3)
        for label, marker in [("active (6XR6)", "*"), ("inactive I1 (6XR7)", "P")]:
            r = df[df.set == label]
            ax.scatter(r.D1, r.D2, s=60, marker=marker, color=INK, edgecolor=SURFACE, lw=0.6, zorder=5, label=label)
        ax.set_title(f"$\\bf{{({letter})}}$  {title}", color=INK, loc="left", fontsize=7.5)
        ax.set_xlabel("D1 (Å)", color=INK2)
        ax.set_xlim(3.5, 16.5)  # same range for the MD and X-ray versions, so they can be compared
        ax.set_ylim(3.5, 16.5)
    axes[0].set_ylabel("D2 (Å)", color=INK2)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=2, frameon=False, labelcolor=INK2, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, out)


def load_convergence(subdir, ds):
    """Per-target RMWD-vs-N tables (scripts/slurm/convergence.sh); <subdir>_method_md/ adds MD-conditioned diffusion."""
    files = sorted((ROOT / "results_analysis" / subdir / ds).glob("*.csv"))
    files += sorted((ROOT / "results_analysis" / f"{subdir}_method_md" / ds).glob("*.csv"))
    files += sorted((ROOT / "results_analysis" / f"{subdir}_jump1000" / ds).glob("*.csv"))  # 1000-frame Boltz-2-seed chains
    d = pd.concat(pd.read_csv(f) for f in files)
    complete = d.groupby("target")["model"].nunique()  # only proteins every model covers
    return d[d.target.isin(complete[complete == d.model.nunique()].index)]


CONVERGENCE_MODELS = [  # model, label, colour, NFE for n samples (None: not shown against NFE)
    ("boltz2_jump_msa_d1", "Boltz-Jump (crystal seed)", BLUE, lambda n: n),
    ("boltz2_jump_msa_no_init_d1_1000", "Boltz-Jump (Boltz-2 seed)", LIGHT_BLUE, lambda n: 200 + n),  # 1000-frame chains
    # main text: MD-conditioned diffusion only (same conditioning as Boltz-Jump); X-ray in the appendix tables
    ("boltz2_full_msa_method_md", "Boltz-2 diffusion", ORANGE, lambda n: 200 * n),
    ("alphaflow_md_base", "AlphaFlow-MD", MUTED, None),
    ("bioemu", "BioEmu", "#c3c2b7", None),
]


def convergence(out, nfe=False, subdir="convergence_seeded"):
    """Median RMWD to the MD ensemble vs number of samples (or score-model evaluations)."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4))
    for ax, letter, (ds, title) in zip(axes, "ab", [("atlas_test", "ATLAS"), ("mdcath", "mdCATH, 320 K")]):
        d = load_convergence(subdir, ds)
        style(ax, grid="both")
        for model, label, color, cost in CONVERGENCE_MODELS:
            if model not in set(d.model) or (nfe and cost is None):
                continue
            q = d[d.model == model].groupby("n")["rmwd"].median()
            x = [cost(n) for n in q.index] if nfe else q.index
            ax.plot(x, q.values, color=color, lw=1.2, marker="o", ms=3.5, label=label, zorder=3)
        ax.set_xscale("log")
        if nfe:
            ax.set_xticks([1, 10, 100, 1000, 10000])
            ax.set_xticklabels(["1", "10", "100", "1,000", "10,000"])
            ax.set_xlabel("score-model evaluations", color=INK2)
        else:
            ax.set_xticks([2, 5, 10, 20, 50, 100])
            ax.set_xticklabels(["2", "5", "10", "20", "50", "100"])
            ax.set_xlabel("number of samples", color=INK2)
        ax.set_title(f"$\\bf{{({letter})}}$  {title} ({d.target.nunique()} proteins)", color=INK, loc="left")
        w = d[d.n == 100].pivot(index="target", columns="model", values="rmwd")
        print(f"{out.name} {ds}: at N=100, Boltz-Jump (crystal seed) has lower RMWD than "
              + ", ".join(f"{m} on {(w['boltz2_jump_msa_d1'] < w[m]).sum()}/{len(w)}"
                          for m in ("boltz2_full_msa", "boltz2_full_msa_method_md") if m in w))
    axes[0].set_ylabel("RMWD to MD (Å)", color=INK2)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=3 if not nfe else 2, frameon=False, labelcolor=INK2,
               bbox_to_anchor=(0.5, 1.13 if not nfe else 1.13))
    fig.tight_layout()
    save(fig, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hdx_dir", required=True)
    parser.add_argument("--docking_dir", required=True)
    parser.add_argument("--trpcage_runs", required=True)
    args = parser.parse_args()
    out = ROOT / "figures" / "paper"
    out.mkdir(parents=True, exist_ok=True)
    hdx(out / "hdx.pdf", args.hdx_dir)
    hdx_per_amide(out / "hdx_per_amide.pdf")
    ligand(out / "ligand_refinement.pdf", args.docking_dir)
    guidance_sweep(out / "guidance_sweep.pdf", args.hdx_dir)
    folding_from_coil(out / "folding_from_coil.pdf")
    trpcage(out, args.trpcage_runs)
    abl_dfg(out / "abl_dfg.pdf")
    abl_dfg(out / "abl_dfg_xray.pdf", "abl_dfg_xray.csv")
    convergence(out / "convergence.pdf")
    convergence(out / "convergence_nfe.pdf", nfe=True)


if __name__ == "__main__":
    main()
