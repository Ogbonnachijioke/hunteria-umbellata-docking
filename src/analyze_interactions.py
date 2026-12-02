"""
Post-docking interaction fingerprinting (ProLIF + MDAnalysis), affinity heatmap
generation, and multi-sheet Excel reporting.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import MDAnalysis as mda
import pandas as pd
import prolif as plf
import seaborn as sns
from rdkit import Chem

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_prolif_protein(receptor_h_pdb: Path) -> plf.Molecule:
    """Load explicit-H receptor PDB into ProLIF via MDAnalysis with RDKit fallback."""
    try:
        u = mda.Universe(str(receptor_h_pdb))
        return plf.Molecule.from_mda(u)
    except Exception:
        rd_prot = Chem.MolFromPDBFile(str(receptor_h_pdb), removeHs=False)
        if rd_prot is None:
            raise RuntimeError(f"Both MDAnalysis and RDKit failed to parse {receptor_h_pdb}")
        return plf.Molecule(rd_prot)


def compute_prolif_contacts(
    protein_mol: plf.Molecule,
    docked_sdf: Path,
    pose_index: int = 0,
) -> pd.DataFrame:
    """Compute ProLIF protein-ligand interaction fingerprint for a single docked pose."""
    poses = list(plf.sdf_supplier(str(docked_sdf)))
    if pose_index >= len(poses):
        return pd.DataFrame(columns=["residue", "interaction_type"])

    interactions = [
        "Hydrophobic",
        "HBDonor",
        "HBAcceptor",
        "PiStacking",
        "Anionic",
        "Cationic",
        "CationPi",
        "PiCation",
        "MetalAcceptor",
        "MetalDonor",
    ]
    avail = set(plf.Fingerprint.list_available())
    selected = [i for i in interactions if i in avail]

    fp = plf.Fingerprint(selected)
    fp.run_from_iterable([poses[pose_index]], protein_mol, progress=False)
    df = fp.to_dataframe()
    if df.empty:
        return pd.DataFrame(columns=["residue", "interaction_type"])

    records = []
    for (_, prot_res, inter_type), present in df.iloc[0].items():
        if bool(present):
            records.append({"residue": str(prot_res), "interaction_type": str(inter_type)})
    return pd.DataFrame(records)


def profile_top_hits_interactions(
    receptors_manifest: Path,
    summary_csv: Path,
    out_csv: Path,
    top_n_per_target: int = 5,
) -> pd.DataFrame:
    """Run ProLIF across the top-N GC-MS hits and reference controls for every target."""
    manifest = json.loads(receptors_manifest.read_text(encoding="utf-8"))
    summary_df = pd.read_csv(summary_csv)
    rows: List[Dict[str, object]] = []
    protein_cache: Dict[str, plf.Molecule] = {}

    for (pdb_id, mode), grp in summary_df.groupby(["pdb_id", "scoring_mode"]):
        rec_pdb = Path(manifest[pdb_id]["receptor_h_pdb"])
        if pdb_id not in protein_cache:
            try:
                protein_cache[pdb_id] = load_prolif_protein(rec_pdb)
            except Exception as exc:
                logger.warning("ProLIF skipped receptor %s: %s", pdb_id, exc)
                continue

        protein_mol = protein_cache[pdb_id]
        top_gcms = grp[grp["entity_type"] == "GCMS_Compound"].nsmallest(
            top_n_per_target, "best_affinity_kcal_mol"
        )
        ctrls = grp[grp["entity_type"] == "Reference_Control"]
        subset = pd.concat([top_gcms, ctrls], ignore_index=True)

        for _, r in subset.iterrows():
            sdf_path = Path(str(r["best_pose_sdf"]))
            if not sdf_path.exists():
                continue
            try:
                cdf = compute_prolif_contacts(protein_mol, sdf_path, pose_index=0)
                if cdf.empty:
                    contact_str = "None detected within default cutoffs"
                    n_hbond = 0
                    n_hydro = 0
                else:
                    grouped = (
                        cdf.groupby("interaction_type")["residue"]
                        .apply(lambda s: ", ".join(sorted(set(s))))
                        .to_dict()
                    )
                    contact_str = " | ".join(f"{k}: {v}" for k, v in sorted(grouped.items()))
                    n_hbond = int(cdf["interaction_type"].isin(["HBDonor", "HBAcceptor"]).sum())
                    n_hydro = int((cdf["interaction_type"] == "Hydrophobic").sum())
            except Exception as exc:
                logger.warning("ProLIF skipped for %s/%s: %s", pdb_id, r["ligand_id"], exc)
                contact_str, n_hbond, n_hydro = f"ProLIF warning: {exc}", 0, 0

            rows.append(
                {
                    "pdb_id": pdb_id,
                    "scoring_mode": mode,
                    "ligand_id": r["ligand_id"],
                    "curated_name": r["curated_name"],
                    "best_affinity_kcal_mol": r["best_affinity_kcal_mol"],
                    "best_LE": r["best_LE"],
                    "n_hbonds": n_hbond,
                    "n_hydrophobic": n_hydro,
                    "prolif_contacts": contact_str,
                }
            )

    inter_df = pd.DataFrame(rows)
    inter_df.to_csv(out_csv, index=False)
    return inter_df


def plot_affinity_heatmap(summary_csv: Path, out_png: Path) -> Path:
    """Plot a publication-ready Vina binding affinity heatmap across all targets and ligands."""
    df = pd.read_csv(summary_csv)
    vina_df = df[(df["scoring_mode"] == "vina") & (df["entity_type"] == "GCMS_Compound")].copy()
    vina_df["label"] = vina_df["ligand_id"] + " | " + vina_df["curated_name"].str.slice(0, 32)
    vina_df["col"] = vina_df["pdb_id"] + " (" + vina_df["track"].str.slice(0, 12) + ")"

    pivot = vina_df.pivot(index="label", columns="col", values="best_affinity_kcal_mol")
    pivot = pivot.loc[sorted(pivot.index)]

    fig, ax = plt.subplots(figsize=(11, 7.5), dpi=300)
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".2f",
        cmap="Blues_r",
        linewidths=0.6,
        linecolor="#FFFFFF",
        cbar_kws={"label": "AutoDock Vina Best Affinity (kcal/mol; more negative = stronger)"},
        ax=ax,
    )
    ax.set_title(
        "Hunteria umbellata 14 GC-MS Constituents vs. Anti-Ulcer & Antibacterial Targets",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Curated Protein Target (PDB ID)", fontsize=10)
    ax.set_ylabel("GC-MS Constituent", fontsize=10)
    plt.xticks(rotation=25, ha="right", fontsize=9)
    plt.yticks(fontsize=8.5)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    logger.info("Saved affinity heatmap -> %s", out_png)
    return out_png


def export_excel_report(
    adme_csv: Path,
    val_csv: Path,
    summary_csv: Path,
    interactions_csv: Path,
    out_xlsx: Path,
) -> Path:
    """Combine ADME, validation, docking affinities, and ProLIF contacts into one workbook."""
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        pd.read_csv(adme_csv).to_excel(writer, sheet_name="1_Ligand_ADME_Alerts", index=False)
        pd.read_csv(val_csv).to_excel(writer, sheet_name="2_Redocking_Validation", index=False)
        pd.read_csv(summary_csv).to_excel(writer, sheet_name="3_Docking_Summary", index=False)
        pd.read_csv(interactions_csv).to_excel(writer, sheet_name="4_ProLIF_Interactions", index=False)
    logger.info("Exported master Excel report -> %s", out_xlsx)
    return out_xlsx
