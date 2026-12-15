#!/usr/bin/env python3
"""Stage the HDX, folding and ligand-refinement data for the Zenodo release.

Companion to stage_zenodo.py (the ATLAS/mdCATH ensembles). Each section becomes
one zip with its own README, manifest and checksums:

    hdx.zip                Start2Fold protection-factor benchmark
    folding.zip            Trp-cage, ubiquitin and protein G folding runs
    ligand_refinement.zip  Runs N' Poses and PoseBusters pose refinement
    conformational_states.zip  ConforMix benchmark and Abl kinase DFG runs

Only the runs behind reported numbers are included, and from each run only the
denoised trajectory and its topology (<id>_model_0.xtc/.cif); the noisy
y-trajectories are dropped. Absolute paths inside configs and tables are
reduced to file names. Nothing is uploaded.

Usage:
    python scripts/data/stage_zenodo_extras.py --hdx_dir $HDX_DIR --docking_dir $DOCKING_DIR \
        --trpcage_dir $TRPCAGE_DIR --out_dir /path/to/staging
"""

import argparse
import csv
import glob
import hashlib
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEXT = {".csv", ".tsv", ".yaml", ".yml", ".json", ".md", ".txt", ".a3m"}
ABS_PATH = re.compile(r"/(?:cv|tmp|home)/[^\s,'\"]*/([^/\s,'\"]+)")
FOLD_CONDITIONS = ["unguided", "guided_w0.001", "guided_w0.003", "guided_w0.01", "guided_w0.02", "guided_w0.1"]


class Section:
    def __init__(self, out, name):
        self.root = out / name
        self.name = name
        self.rows = []

    def add(self, src, rel, note=""):
        src, dst = Path(src), self.root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix in TEXT:
            dst.write_text(ABS_PATH.sub(r"\1", src.read_text()))
        else:
            shutil.copy2(src, dst)
        self.rows.append({"file": str(rel), "note": note})

    def add_config(self, src, rel_dir):
        """Copy a boltz-jump YAML and every file it references (MSA, start/target structure) next to it."""
        self.add(src, Path(rel_dir) / Path(src).name)
        for ref in re.findall(r"(?:msa|pdb|cif):\s*(/\S+)", Path(src).read_text()):
            if not (self.root / rel_dir / Path(ref).name).exists():
                self.add(ref, Path(rel_dir) / Path(ref).name, "input referenced by a config")

    def add_predictions(self, run_glob, rel_dir, note=""):
        """Copy <id>_model_0.{cif,xtc} from every boltz-jump output matching run_glob."""
        xtcs = sorted(glob.glob(f"{run_glob}/boltz_jump_results_*/predictions/*/*_model_0.xtc"))
        for xtc in xtcs:
            xtc = Path(xtc)
            for f in (xtc, xtc.with_suffix(".cif")):
                self.add(f, Path(rel_dir) / f.name, note)
        return len(xtcs)

    def finish(self, readme):
        (self.root / "README.md").write_text(readme)
        with open(self.root / "manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["file", "note"])
            w.writeheader()
            w.writerows(self.rows)
        with open(self.root / "SHA256SUMS", "w") as f:
            for r in sorted(self.rows, key=lambda r: r["file"]):
                f.write(f"{sha256(self.root / r['file'])}  {r['file']}\n")
        zpath = self.root.with_suffix(".zip")
        with zipfile.ZipFile(zpath, "w") as z:
            for p in sorted(self.root.rglob("*")):
                if p.is_file():
                    mode = zipfile.ZIP_STORED if p.suffix == ".xtc" else zipfile.ZIP_DEFLATED
                    z.write(p, Path(self.name) / p.relative_to(self.root), compress_type=mode)
        print(f"{self.name}: {len(self.rows)} files, {zpath.stat().st_size / 2**30:.2f} GiB -> {zpath}")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def add_samples(s, pred_dir, name, rel_dir, note=""):
    """Join independent diffusion samples <name>_model_<k>.cif into traj.xtc + system.cif."""
    import mdtraj
    cifs = sorted(glob.glob(f"{pred_dir}/{name}_model_*.cif"), key=lambda p: int(Path(p).stem.rsplit("_", 1)[1]))
    if not cifs:
        return 0
    t = mdtraj.join([mdtraj.load(c) for c in cifs])
    dst = s.root / rel_dir
    dst.mkdir(parents=True, exist_ok=True)
    t.save_xtc(str(dst / "traj.xtc"))
    shutil.copy2(cifs[0], dst / "system.cif")  # topology: the first sample's own CIF
    s.rows += [{"file": str(Path(rel_dir) / f), "note": note} for f in ("traj.xtc", "system.cif")]
    return len(cifs)


def stage_states(out, results_dir):
    s = Section(out, "conformational_states")
    cfx = ROOT / "conformix_benchmark"
    subsets = ("domainmotion", "crypticpockets", "foldswitching", "membranetransporters")
    for f in sorted((cfx / "eval_kabsch").glob("*/*.csv")):
        if f.parent.name in ("diffusion_10", "diffusion_100", "msa_boltz2init_d2_1000", "msa_boltz2init_d2_1000_xray"):
            s.add(f, Path("conformix/coverage") / f.parent.name / f.name)
    for sub in subsets:
        s.add(cfx / f"{sub}.csv", Path("conformix/datasets") / f"{sub}.csv")
        s.add(cfx / f"{sub}_sequences.csv", Path("conformix/datasets") / f"{sub}_sequences.csv")
    targets = set()
    n = {"walkjump_md": 0, "walkjump_xray": 0, "diffusion": 0}
    for tag, run in (("walkjump_md", "baseline"), ("walkjump_xray", "baseline_xray")):
        for sub in subsets:
            for xtc in sorted(glob.glob(str(results_dir / "conformix_diversity" / run / sub / "chain0"
                                            / "boltz_jump_results_*" / "predictions" / "*" / "*_model_0.xtc"))):
                name = Path(xtc).parent.name
                if not (cfx / "eval_kabsch" / "msa_boltz2init_d2_1000_xray" / f"{sub}.csv").exists():
                    continue
                for f in (Path(xtc), Path(xtc).with_suffix(".cif")):
                    s.add(f, Path("conformix") / tag / sub / name / f.name.replace(f"{name}_model_0", "traj")
                          .replace("traj.cif", "system.cif"))
                targets.add((sub, name))
                n[tag] += 1
    for sub, name in sorted(targets):
        d = glob.glob(str(results_dir / "conformix_diffusion_100" / sub / f"boltz_results_*_{name}" / "predictions" / name))
        if d and add_samples(s, d[0], name, Path("conformix/diffusion") / sub / name, "100 independent samples"):
            n["diffusion"] += 1
        s.add(ROOT / "configs" / "conformix_benchmark" / sub / f"{name}.yaml", Path("conformix/configs") / sub / f"{name}.yaml")
        msa = ROOT / "conformix_msa" / f"{name}.csv"
        if msa.exists():
            s.add(msa, Path("conformix/msa") / msa.name)
    print("conformix:", n)

    abl = results_dir / "abl_kinase_states"
    add_samples(s, glob.glob(str(abl / "boltz_results_*_abl_kinase" / "predictions" / "abl_kinase"))[0], "abl_kinase",
                "abl_kinase/diffusion_xray", "100 independent samples, X-ray conditioning")
    add_samples(s, glob.glob(str(results_dir / "abl_kinase_states_method_md" / "boltz_results_*_abl_kinase" / "predictions"
                                 / "abl_kinase"))[0], "abl_kinase", "abl_kinase/diffusion_md", "100 independent samples, MD conditioning")
    for start in ("6XR6", "6XR7"):
        for xtc in glob.glob(str(abl / f"boltz_jump_results_*_from_{start}" / "predictions" / "*" / "*_model_0.xtc")):
            for f in (Path(xtc), Path(xtc).with_suffix(".cif")):
                s.add(f, Path(f"abl_kinase/walkjump_from_{start}") / f.name)
        for xtc in glob.glob(str(results_dir / "abl_kinase_states_method_xray" / f"boltz_jump_results_*_from_{start}"
                                  / "predictions" / "*" / "*_model_0.xtc")):
            for f in (Path(xtc), Path(xtc).with_suffix(".cif")):
                s.add(f, Path(f"abl_kinase/walkjump_xray_from_{start}") / f.name)
        for run in sorted(glob.glob(str(results_dir / "abl_kinase_metad_centroid" / f"boltz_jump_results_*_from_{start}"))):
            h = re.search(r"_h=([0-9.]+)_", run).group(1)
            for xtc in glob.glob(f"{run}/predictions/*/*_model_0.xtc"):
                for f in (Path(xtc), Path(xtc).with_suffix(".cif")):
                    s.add(f, Path(f"abl_kinase/metad_centroid_h{h}_from_{start}") / f.name)
    for f in sorted((ROOT / "configs" / "abl_kinase").glob("*.yaml")):
        s.add(f, Path("abl_kinase/configs") / f.name)
    for f in sorted((ROOT / "configs" / "abl_kinase" / "msa").glob("*")):
        s.add(f, Path("abl_kinase/configs/msa") / f.name)
    for code in ("6XR6", "6XR7"):
        s.add(ROOT / "structures" / f"{code}.cif", Path("abl_kinase/structures") / f"{code}.cif")
    s.add(ROOT / "figures" / "abl_kinase" / "abl_dfg.csv", "abl_kinase/abl_dfg.csv")  # diffusion rows: MD conditioning
    s.add(ROOT / "figures" / "abl_kinase" / "abl_dfg_xray.csv", "abl_kinase/abl_dfg_xray.csv")  # X-ray throughout
    s.finish(STATES_README)


def stage_hdx(out, hdx_dir):
    s = Section(out, "hdx")
    s2f = hdx_dir / "start2fold"
    for f in ["manifest.csv", "benchmark_entries.csv", *sorted(p.name for p in s2f.glob("benchmark_*_vs_*.csv"))]:
        s.add(s2f / f, f)
    for sub, pattern in (("scores", "*.csv"), ("structures", "*.cif"), ("configs", "*.yaml"), ("msa", "*.csv")):
        for f in sorted((s2f / sub).glob(pattern)):
            s.add(f, Path(sub) / f.name)
    n = {}
    for cond, run_dir in [("boltz_jump", "runs"), ("repel_h0.04", "runs_repel_h0.04"),
                          ("repel_h0.08", "runs_repel_h0.08"), ("repel_h0.15", "runs_repel_h0.15")]:
        n[cond] = 0
        for entry in sorted((s2f / run_dir).iterdir()):
            for seed in sorted(entry.glob("seed*")):
                n[cond] += s.add_predictions(seed, Path("ensembles") / cond / entry.name / seed.name, cond)
    print("hdx trajectories:", n)
    s.finish(HDX_README)


def stage_folding(out, hdx_dir, trpcage_dir):
    s = Section(out, "folding")
    for mode in ("folding", "unfolding"):
        for seed in sorted((trpcage_dir / mode).glob("seed*")):
            s.add_predictions(seed, Path("trpcage") / mode / seed.name, f"trpcage {mode}")
    for f in sorted((trpcage_dir / "configs").glob("*.yaml")):
        s.add_config(f, "trpcage/configs")
    s.add(trpcage_dir / "tasks.tsv", "trpcage/tasks.tsv")
    for prot in ("1ubq", "1pga"):
        for cond in FOLD_CONDITIONS:
            for start in sorted((hdx_dir / f"runs_fold_{prot}" / cond).glob("start*")):
                k = s.add_predictions(start, Path(prot) / cond / start.name, f"{prot} {cond}")
                assert k == 1, f"{start}: {k} trajectories"
        s.add(hdx_dir / "structures" / f"{prot}.cif", Path(prot) / "native" / f"{prot}.cif")
        for f in sorted((hdx_dir / "starts").glob(f"{prot}_unfolded*")):
            s.add(f, Path(prot) / "starts" / f.name)
        for f in sorted((hdx_dir / "configs").glob(f"{prot}_fold_*.yaml")):
            s.add_config(f, Path(prot) / "configs")
    for f in ("tasks_folding.tsv", "tasks_guided_sweep.tsv"):
        s.add(hdx_dir / f, f)
    s.finish(FOLDING_README)


def stage_ligand(out, docking_dir):
    s = Section(out, "ligand_refinement")
    rnp = docking_dir / "runs_n_poses"
    for f in ("targets.csv", "starts.csv", "final_5start.tsv"):
        s.add(rnp / f, Path("runs_n_poses") / f)
    for f in sorted((rnp / "analysis").glob("*.csv")):
        s.add(f, Path("runs_n_poses/analysis") / f.name)
    systems = [r["system"] for r in csv.DictReader(open(rnp / "targets.csv"))]
    n = 0
    for system in systems:
        for start in sorted(rnp.glob(f"walkjump/{system}__start*")):
            n += s.add_predictions(start / "sigma4" / "seed0", Path("runs_n_poses/walkjump") / start.name, "sigma=4")
            s.add(rnp / "walkjump_configs" / f"{start.name}.yaml", Path("runs_n_poses/configs") / f"{start.name}.yaml")
    print(f"runs_n_poses: {len(systems)} systems, {n} trajectories")

    pb = docking_dir / "posebusters"
    for f in ("screen.csv", "failures.csv", "cofold_scores.csv"):
        s.add(pb / f, Path("posebusters") / f)
    for f in sorted((pb / "analysis").glob("*.csv")):
        s.add(f, Path("posebusters/analysis") / f.name)
    entries = [r["entry"] for r in csv.DictReader(open(pb / "failures.csv"))]
    n = 0
    for entry in entries:
        for f in sorted(glob.glob(str(pb / "cofold" / f"boltz_results_*_{entry}" / "predictions" / entry / "*"))):
            if f.endswith(".cif") or Path(f).name.startswith("confidence_"):
                s.add(f, Path("posebusters/cofold") / entry / Path(f).name, "co-folded seed")
        for start in sorted(pb.glob(f"walkjump/{entry}__start*")):
            n += s.add_predictions(start / "sigma4" / "seed0", Path("posebusters/walkjump") / start.name, "sigma=4")
            s.add(pb / "walkjump_configs" / f"{start.name}.yaml", Path("posebusters/configs") / f"{start.name}.yaml")
    print(f"posebusters: {len(entries)} entries, {n} trajectories")
    s.finish(LIGAND_README)


HDX_README = """\
# Boltz-Jump: hydrogen-deuterium exchange (Start2Fold) benchmark

Do Boltz-Jump ensembles rank native-state amide protection better than the
crystal structure? Code: https://github.com/prescient-design/boltz-jump
(`scripts/hdx/prepare_start2fold.py`, `benchmark_start2fold.py`,
`protection_factors.py`).

## Method

- Labels: Start2Fold native-state exchange classes (STRONG / MEDIUM / WEAK
  protection) per residue. Only labelled residues are scored.
- Predicted protection (Best-Vendruscolo): ln P = 0.35 N_c + 2.0 N_h, with N_c the
  heavy atoms within 6.5 A of the amide N (residues i-2..i+2 excluded) and N_h = 1
  if the amide N-H donates an H-bond (H...O < 2.5 A, angle > 120 deg; the amide H
  is placed from the backbone). ln P is averaged over frames (stride 5), then over
  3 seeds.
- AUC = P(a STRONG amide has higher predicted ln P than a MEDIUM amide), ties 1/2
  (normalised Mann-Whitney U; 0.5 = chance). Gain = AUC(ensemble) - AUC(crystal)
  on the same residues; entries of the same UniProt protein are averaged.

Headline (STRONG > MEDIUM, 21 proteins): crystal 0.64; Boltz-Jump 0.67 (better on
12/21, Wilcoxon p = 0.13); Boltz-Jump with an RMSD diversity term (h = 0.15) 0.70
(better on 16/21, Wilcoxon p = 0.009).

## Layout

```
manifest.csv                        Start2Fold entries, PDB, chain, MSA depth, status
benchmark_entries.csv               per-entry AUCs, crystal vs Boltz-Jump
benchmark_<cond>_vs_<ref>.csv       per-entry AUCs and gains for each condition
scores/<entry>_<cond>_seed<k>.csv   per-residue ln P, N_c, N_h and the Start2Fold label
scores/<entry>_static.csv           same, for the crystal structure
structures/<pdb>.cif                seed (crystal) structures
configs/, msa/                      boltz-jump inputs and the MSAs used
ensembles/<cond>/<entry>/seed<k>/   <entry>_model_0.xtc (1000 frames) + .cif topology
```

Conditions: `boltz_jump` (sigma = 2 A, delta = 1, friction 0.1, 1000 steps, from
the crystal structure) and `repel_h<h>` (the same with an RMSD diversity term
pushing away from the seed, strength h; h = 0.15 is the reported setting, 0.04
and 0.08 are the sweep around it).

Raw Start2Fold records are not redistributed; see https://start2fold.eu and
cite Pancsa et al., NAR 2016.
"""

FOLDING_README = """\
# Boltz-Jump: folding and unfolding trajectories

Code: https://github.com/prescient-design/boltz-jump (`scripts/hdx/`).
Each run is `<id>_model_0.xtc` (denoised walk-jump trajectory) with its
`<id>_model_0.cif` topology. `configs/` holds the boltz-jump inputs together with
the files they reference (start and target structures, MSAs), by file name.

## Trp-cage (`trpcage/`, PDB 1L2Y, no MSA)

sigma = 2 A, delta = 2, friction 0.1, 1000 steps.
- `folding/seed0-3`: unguided, from a fully extended chain. 2 of 4 seeds fold to
  < 1 A C-alpha RMSD from 1L2Y.
- `unfolding/seed0-3`: from the folded structure with structure guidance towards
  an unfolded target (a single long helix). Every seed opens the cage.

## Ubiquitin (`1ubq/`) and protein G (`1pga/`) from random coil

sigma = 2 A, delta = 1, friction 0.1, 3000 steps, 3 random-coil starts per condition
(`starts/`). Conditions: `unguided`, and `guided_w<w>`, structure guidance towards
the native structure (`native/`) with a constant weight w (no schedule).
Unguided runs collapse but do not fold (native-contact fraction Q ~ 0.2); at
w = 0.003 both proteins fold gradually (ubiquitin best start Q = 0.87); larger
w folds in tens of steps. Q is defined in `scripts/hdx/plot_guidance_sweep.py`.
"""

LIGAND_README = """\
# Boltz-Jump: ligand pose refinement

Walk-jump seeded from co-folded Boltz-2 poses whose fold and pocket are right
but whose ligand pose is wrong. Code: https://github.com/prescient-design/boltz-jump
(`scripts/docking/`). Each run is `<id>_model_0.xtc` (200 denoised frames) with
its `<id>_model_0.cif` topology; sigma = 4 A, delta = sigma/5, friction 2.

## Runs N' Poses (`runs_n_poses/`)

81 single-ligand systems where none of the released Boltz-2 samples (22-25 per
system) is within 2 A of the crystal pose although the pocket is right
(`targets.csv`). Walk-jump from 5 diverse co-folded seeds per system
(`starts.csv`; start0 is the top-ranked pose): 23/81 reach < 2 A (oracle choice
of frame); start0 alone 12/81. Per-frame and per-target scores are in
`analysis/`. The seed poses themselves are the Runs N' Poses release
(https://zenodo.org/records/18366081, CC-BY-4.0) and are not redistributed;
`starts.csv` names the file used for each start.

## PoseBusters (`posebusters/`)

Our MSA-conditioned Boltz-2 co-folding screen (`screen.csv`, `cofold_scores.csv`)
gives 30 clean pose failures (`failures.csv`) among the 424 entries that fit in GPU
memory (4 complexes of 2,800-5,300 residues do not); their co-folded samples are in
`cofold/` and seed the walk-jump runs. 16/30 reach < 2 A (oracle). Crystal
structures: PoseBusters benchmark, https://zenodo.org/records/8278563.

Note: one-step-denoised side chains at sigma = 4 A have rough geometry; the
ligand RMSDs are computed after pocket superposition with idealised ligand
conformers (see `scripts/docking/analyze_walkjump.py`).
"""


STATES_README = """\
# Boltz-Jump: conformational states (ConforMix benchmark, Abl kinase)

Code: https://github.com/prescient-design/boltz-jump. Trajectories are
`traj.xtc` with a `system.cif` topology (walk-jump: denoised frames; diffusion:
independent samples, one per frame).

## Method conditioning

Boltz-2 is conditioned on the experimental method of the structure it generates.
`boltz predict` uses X-ray diffraction when none is given; `boltz-jump` defaults to
MD. Runs below are labelled accordingly.

## ConforMix (`conformix/`)

Datasets (`datasets/`) are the ConforMix benchmark sets (Richman et al. 2025):
two reference states per protein and the RMSD between them.

```
diffusion/<subset>/<protein>/       Boltz-2 diffusion, 100 samples, X-ray conditioning
                                    (the first 10 samples give the "10 samples" column)
walkjump_md/<subset>/<protein>/     Boltz-Jump, MD conditioning
walkjump_xray/<subset>/<protein>/   Boltz-Jump, X-ray conditioning
coverage/<method>/<subset>.csv      closest-sample RMSD to each reference state, as a
                                    fraction of the inter-state RMSD (best_frac, alt_frac)
configs/, msa/                      inputs
```

Walk-jump: seeded from a Boltz-2 prediction (same conditioning as the walk),
sigma = 2 A, delta = 2, friction 0.1, 1000 steps. Coverage at 50% is the fraction of
proteins with best_frac (or alt_frac) <= 0.5; computed with
`conformix_benchmark/scripts/eval_coverage_kabsch.py`. Reference structures are not
redistributed (RCSB; `conformix_benchmark/scripts/download_refs.py`).

## Abl kinase (`abl_kinase/`)

Construct starting at Ser248 (isoform 1b numbering = construct position + 247);
`structures/` holds the active (6XR6) and inactive I1 (6XR7) states.

```
diffusion_md/, diffusion_xray/      Boltz-2 diffusion, 100 samples, MD / X-ray conditioning
walkjump_from_<pdb>/                Boltz-Jump from each crystal structure (MD conditioning,
                                    sigma = 2 A, delta = 1, 1000 steps)
walkjump_xray_from_<pdb>/           the same with X-ray conditioning
metad_centroid_h<h>_from_<pdb>/     the same with well-tempered metadynamics (bias factor 10,
                                    width 1 A, a hill every 10 steps, height h kT) on the
                                    distances from the F401 ring centroid to the alphaC
                                    C-alphas 307-311 and the beta3 C-alphas 289-291; 2000 steps
abl_dfg.csv                         DFG distances D1 = M309 CA - F401 CZ and
                                    D2 = K290 CA - F401 CZ of every sample (Modi & Dunbrack 2019);
                                    MD conditioning throughout (abl_dfg_xray.csv: X-ray
                                    conditioning throughout, from diffusion_xray and walkjump_xray_*)
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hdx_dir", required=True)
    parser.add_argument("--docking_dir", required=True)
    parser.add_argument("--trpcage_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--results_dir", help="RESULTS_DIR of the run scripts (conformational_states)")
    parser.add_argument("--sections", nargs="+", default=["hdx", "folding", "ligand", "states"])
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hdx_dir, docking_dir = Path(args.hdx_dir), Path(args.docking_dir)
    if "hdx" in args.sections:
        stage_hdx(out, hdx_dir)
    if "folding" in args.sections:
        stage_folding(out, hdx_dir, Path(args.trpcage_dir))
    if "ligand" in args.sections:
        stage_ligand(out, docking_dir)
    if "states" in args.sections:
        stage_states(out, Path(args.results_dir))


if __name__ == "__main__":
    main()
