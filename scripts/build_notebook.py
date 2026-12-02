"""
Generate notebooks/Hunteria_umbellata_Vina_Docking.ipynb programmatically
with valid nbformat v4 schema for one-click Google Colab execution.
"""

import json
from pathlib import Path


def _md_cell(text: str) -> dict:
    lines = text.splitlines()
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + ("\n" if i < len(lines) - 1 else "") for i, line in enumerate(lines)],
    }


def _code_cell(code: str) -> dict:
    lines = code.splitlines()
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + ("\n" if i < len(lines) - 1 else "") for i, line in enumerate(lines)],
    }


def build_colab_notebook(
    out_ipynb: Path = Path("notebooks/Hunteria_umbellata_Vina_Docking.ipynb"),
) -> Path:
    cells = [
        _md_cell(
            "# *Hunteria umbellata* Seed Extract — Multi-Target Molecular Docking (AutoDock Vina v1.2.7 & py3Dmol)\n\n"
            "End-to-end docking of the **14 GC-MS constituents** reported by Chijioke, Akoh & Okoro (2025) "
            "against **7 anti-ulcer and antibacterial targets** (`5YLU`, `5IKR`, `4XCT`, `6ZJA`, `3TTZ`, `4DUH`, `4G4K`).\n\n"
            "**How to run (no coding required):**\n"
            "1. In **Cell 1**, type your GitHub username in the box on the right (or leave as `YOUR_USERNAME` to upload the `.zip` file directly).\n"
            "2. Click the **Play** button on each cell in order from Cell 1 to Cell 9.\n"
            "3. Leave `FAST_MODE` checked in Cell 2 for your first test run (~5-10 min), then uncheck it for the full 3-seed publication run."
        ),
        _code_cell(
            """# @title Cell 1 — Install Docking Software & Load Project Files
import os, sys, zipfile
from pathlib import Path

# Type your GitHub username below (or leave as YOUR_USERNAME to upload the ZIP file directly)
GITHUB_USERNAME = "YOUR_USERNAME"  # @param {type:"string"}
REPO_NAME = "hunteria-umbellata-docking"  # @param {type:"string"}

# 1. Install Ubuntu system binaries (OpenBabel + AutoGrid4 for AD4/AutoDock4Zn maps)
!apt-get update -qq
!apt-get install -qq -y openbabel autogrid

# 2. Install Python 3.12 docking & visualization stack (prebuilt Vina 1.2.7 wheel)
!pip install -q vina==1.2.7 "meeko>=0.7.1" rdkit py3Dmol spyrmsd prolif MDAnalysis biopython gemmi seaborn openpyxl ipywidgets

# 3. Load repository files (from GitHub OR direct ZIP upload)
REPO_DIR = Path(REPO_NAME)
if not Path("src/dock_vina.py").exists():
    if GITHUB_USERNAME.strip() and GITHUB_USERNAME.strip() != "YOUR_USERNAME":
        repo_url = f"https://github.com/{GITHUB_USERNAME.strip()}/{REPO_NAME.strip()}.git"
        if not REPO_DIR.exists():
            print(f"Cloning {repo_url} ...")
            !git clone --depth 1 {repo_url}
        os.chdir(REPO_DIR)
    else:
        print("No GitHub username entered. Please click 'Choose Files' below and select hunteria-umbellata-docking.zip:")
        from google.colab import files
        uploaded = files.upload()
        zip_name = next((k for k in uploaded if k.endswith(".zip")), None)
        if not zip_name:
            raise FileNotFoundError("Please upload hunteria-umbellata-docking.zip or enter your GITHUB_USERNAME above.")
        with zipfile.ZipFile(zip_name, "r") as zf:
            zf.extractall(".")
        if REPO_DIR.exists():
            os.chdir(REPO_DIR)

sys.path.insert(0, str(Path.cwd()))

import vina, meeko, rdkit, py3Dmol
print("\\n--- Environment Ready ---")
print(f"Working dir  : {Path.cwd()}")
print(f"Python       : {sys.version.split()[0]}")
print(f"AutoDock Vina: {vina.__version__}")
print(f"Meeko        : {meeko.__version__}")
print(f"RDKit        : {rdkit.__version__}")
!which autogrid4 && which obabel"""
        ),
        _code_cell(
            """# @title Cell 2 — Configure Docking Speed (Start with FAST_MODE checked)
from pathlib import Path

# Keep FAST_MODE checked for a quick test run (exhaustiveness=8, 1 seed);
# Uncheck FAST_MODE for final publication-grade runs (exhaustiveness=32, 3 seeds).
FAST_MODE = True  # @param {type:"boolean"}

EXHAUSTIVENESS = 8 if FAST_MODE else 32
SEEDS = (42,) if FAST_MODE else (42, 137, 2026)
WORK_DIR = Path("work")
RESULTS_DIR = Path("results")

print(f"Mode: {'FAST TEST RUN' if FAST_MODE else 'PUBLICATION MULTI-SEED RUN'}")
print(f"Exhaustiveness={EXHAUSTIVENESS} | Seeds={SEEDS}")"""
        ),
        _code_cell(
            """# @title Cell 3 — Prepare 14 Curated GC-MS Ligands + Controls (RDKit 3D + Meeko PDBQT + PAINS/Brenk)
import pandas as pd
from IPython.display import display
from src.prep_ligands import prepare_ligand_library

profile_df, controls_df = prepare_ligand_library(
    ligands_csv=Path("data/ligands_14.csv"),
    controls_csv=Path("data/controls.csv"),
    out_dir=WORK_DIR / "ligands",
    seed=42,
)

display(
    profile_df[
        [
            "ligand_id", "peak_no", "area_pct", "curated_name",
            "calc_mw", "clogp", "rotatable_bonds", "rg_A",
            "feinstein_box_A", "lipinski_violations", "brenk_alerts"
        ]
    ]
)"""
        ),
        _code_cell(
            """# @title Cell 4 — Download & Prepare 7 RCSB PDB Targets (Including MMP-9 AutoDock4Zn & Urease AD4 Maps)
from src.prep_receptors import prepare_all_receptors

manifest = prepare_all_receptors(
    targets_json=Path("config/targets.json"),
    controls_resolved_csv=WORK_DIR / "ligands/controls_resolved.csv",
    work_dir=WORK_DIR / "receptors",
)

summary_rec = pd.DataFrame([
    {
        "PDB": k, "Target": v["name"], "Track": v["track"],
        "Res (A)": v["resolution_A"], "pH Mode": v["compartment_ph"],
        "Scoring": ",".join(v["scoring_modes"]),
        "Box Center": v["box"]["center"], "Box Size (A)": v["box"]["size"]
    }
    for k, v in manifest.items()
])
display(summary_rec)"""
        ),
        _code_cell(
            """# @title Cell 5 — Symmetry-Corrected In-Place Redocking Validation (sPyRMSD, Target < 2.0 A)
from src.dock_vina import run_redocking_validation

val_df = run_redocking_validation(
    receptors_manifest=WORK_DIR / "receptors/receptors_manifest.json",
    out_dir=RESULTS_DIR,
    exhaustiveness=EXHAUSTIVENESS,
    seed=42,
)
display(val_df)"""
        ),
        _code_cell(
            """# @title Cell 6 — Run Multi-Target Docking Campaign (14 GC-MS Ligands + Reference Drugs)
from src.dock_vina import run_production_campaign

raw_df, summary_df = run_production_campaign(
    receptors_manifest=WORK_DIR / "receptors/receptors_manifest.json",
    ligand_profile_csv=WORK_DIR / "ligands/ligand_adme_profile.csv",
    controls_resolved_csv=WORK_DIR / "ligands/controls_resolved.csv",
    ligand_pdbqt_dir=WORK_DIR / "ligands/pdbqt",
    out_dir=RESULTS_DIR,
    seeds=SEEDS,
    exhaustiveness=EXHAUSTIVENESS,
)

top_chunks = []
for (_, _), grp in summary_df.groupby(["pdb_id", "scoring_mode"]):
    top_chunks.append(grp[grp["entity_type"] == "GCMS_Compound"].nsmallest(3, "best_affinity_kcal_mol"))
    top_chunks.append(grp[grp["entity_type"] == "Reference_Control"])
top_view = pd.concat(top_chunks, ignore_index=True)

display(
    top_view[
        [
            "pdb_id", "scoring_mode", "entity_type", "ligand_id",
            "curated_name", "best_affinity_kcal_mol", "mean_affinity_kcal_mol",
            "sd_affinity_kcal_mol", "best_LE"
        ]
    ]
)"""
        ),
        _code_cell(
            """# @title Cell 7 — ProLIF Interaction Fingerprinting, Affinity Heatmap & Master Excel Export
from IPython.display import Image, display
from src.analyze_interactions import (
    export_excel_report,
    plot_affinity_heatmap,
    profile_top_hits_interactions,
)

inter_df = profile_top_hits_interactions(
    receptors_manifest=WORK_DIR / "receptors/receptors_manifest.json",
    summary_csv=RESULTS_DIR / "docking_results_summary.csv",
    out_csv=RESULTS_DIR / "prolif_top_interactions.csv",
    top_n_per_target=5,
)

heatmap_path = plot_affinity_heatmap(
    summary_csv=RESULTS_DIR / "docking_results_summary.csv",
    out_png=RESULTS_DIR / "figures/affinity_heatmap.png",
)

xlsx_path = export_excel_report(
    adme_csv=WORK_DIR / "ligands/ligand_adme_profile.csv",
    val_csv=RESULTS_DIR / "validation/redocking_validation_summary.csv",
    summary_csv=RESULTS_DIR / "docking_results_summary.csv",
    interactions_csv=RESULTS_DIR / "prolif_top_interactions.csv",
    out_xlsx=RESULTS_DIR / "Hunteria_umbellata_Docking_Report.xlsx",
)

display(Image(filename=str(heatmap_path)))
display(inter_df.head(20))"""
        ),
        _code_cell(
            """# @title Cell 8 — Interactive 3D Structural Pose Explorer (py3Dmol)
from src.visualize_py3dmol import launch_colab_pose_explorer

launch_colab_pose_explorer(
    receptors_manifest=WORK_DIR / "receptors/receptors_manifest.json",
    summary_csv=RESULTS_DIR / "docking_results_summary.csv",
)"""
        ),
        _code_cell(
            """# @title Cell 9 — Zip & Download Publication Outputs (Excel, CSVs, Heatmap, Docked SDFs)
import shutil

archive_path = shutil.make_archive("hunteria_umbellata_docking_outputs", "zip", root_dir="results")
print("Created archive:", archive_path)
try:
    from google.colab import files
    files.download(archive_path)
except ImportError:
    print("Running locally; outputs saved under ./results/")"""
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": [], "toc_visible": True},
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12"},
        },
        "cells": cells,
    }
    out_ipynb.parent.mkdir(parents=True, exist_ok=True)
    out_ipynb.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Generated Colab notebook -> {out_ipynb}")
    return out_ipynb


if __name__ == "__main__":
    build_colab_notebook()
