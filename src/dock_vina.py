"""
AutoDock Vina v1.2.7 multi-target, multi-engine (Vina, AD4, AutoDock4Zn),
multi-seed docking runner with sPyRMSD redocking validation and Meeko SDF export.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from meeko import PDBQTMolecule, RDKitMolCreate
from rdkit import Chem
from spyrmsd import molecule as spy_mol
from spyrmsd import rmsd as spy_rmsd
from vina import Vina

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def pdbqt_poses_to_sdf(docked_pdbqt: Path, out_sdf: Path) -> List[Chem.Mol]:
    """Round-trip Meeko-prepared Vina PDBQT output back to bond-order-accurate SDF."""
    pmol = PDBQTMolecule.from_file(str(docked_pdbqt), skip_typing=True)
    rdkit_out = RDKitMolCreate.from_pdbqt_mol(pmol)
    mol = rdkit_out[0] if isinstance(rdkit_out, list) else rdkit_out
    if mol is None:
        raise RuntimeError(f"Meeko RDKitMolCreate returned None for {docked_pdbqt}")

    out_sdf.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(out_sdf))
    poses: List[Chem.Mol] = []
    for conf_id in range(mol.GetNumConformers()):
        pose_mol = Chem.Mol(mol, False)
        pose_mol.AddConformer(mol.GetConformer(conf_id), assignId=True)
        pose_mol.SetProp("_Name", f"{docked_pdbqt.stem}_pose{conf_id + 1}")
        writer.write(pose_mol)
        poses.append(pose_mol)
    writer.close()
    return poses


def compute_inplace_symm_rmsd(crystal_sdf: Path, docked_sdf: Path) -> Tuple[float, float]:
    """
    Compute symmetry-corrected IN-PLACE heavy-atom RMSD (minimize=False, center=False)
    for top-1 pose and best-of-all poses using sPyRMSD.
    """
    ref_rd = Chem.RemoveHs(Chem.SDMolSupplier(str(crystal_sdf), removeHs=False)[0])
    ref_s = spy_mol.Molecule.from_rdkit(ref_rd)

    docked_mols = [
        Chem.RemoveHs(m) for m in Chem.SDMolSupplier(str(docked_sdf), removeHs=False) if m is not None
    ]
    rmsd_vals = []
    for dm in docked_mols:
        d_s = spy_mol.Molecule.from_rdkit(dm)
        val = float(
            spy_rmsd.symmrmsd(
                ref_s.coordinates,
                d_s.coordinates,
                ref_s.atomicnums,
                d_s.atomicnums,
                ref_s.adjacency_matrix,
                d_s.adjacency_matrix,
                center=False,
                minimize=False,
            )
        )
        rmsd_vals.append(val)
    return round(rmsd_vals[0], 3), round(min(rmsd_vals), 3)


def dock_single_pair(
    receptor_pdbqt: Path,
    ligand_pdbqt: Path,
    center: List[float],
    box_size: List[float],
    out_pdbqt: Path,
    scoring_mode: str = "vina",
    ad4_map_prefix: Optional[str] = None,
    exhaustiveness: int = 32,
    n_poses: int = 9,
    seed: int = 42,
    cpu: int = 0,
) -> Dict[str, float]:
    """Execute one AutoDock Vina v1.2.7 calculation and return top-pose energy metrics."""
    out_pdbqt.parent.mkdir(parents=True, exist_ok=True)
    sf_name = "ad4" if scoring_mode in ("ad4", "ad4zn") else "vina"

    v = Vina(sf_name=sf_name, cpu=cpu, seed=seed, verbosity=0)
    if sf_name == "ad4":
        if not ad4_map_prefix:
            raise ValueError(f"{scoring_mode} scoring requires precomputed AutoGrid4 map prefix")
        v.load_maps(map_prefix_filename=ad4_map_prefix)
    else:
        v.set_receptor(str(receptor_pdbqt))
        v.compute_vina_maps(center=center, box_size=box_size)

    v.set_ligand_from_file(str(ligand_pdbqt))
    t0 = time.perf_counter()
    v.dock(exhaustiveness=exhaustiveness, n_poses=n_poses)
    elapsed = round(time.perf_counter() - t0, 2)

    v.write_poses(str(out_pdbqt), n_poses=n_poses, energy_range=5.0, overwrite=True)
    energies = v.energies(n_poses=n_poses, energy_range=5.0)
    row0 = energies[0]
    top_total = float(row0[0])
    top_inter = float(row0[1]) if len(row0) > 1 else np.nan
    top_intra = float(row0[2]) if len(row0) > 2 else np.nan

    return {
        "affinity_kcal_mol": round(top_total, 3),
        "inter_kcal_mol": round(top_inter, 3) if not np.isnan(top_inter) else np.nan,
        "intra_kcal_mol": round(top_intra, 3) if not np.isnan(top_intra) else np.nan,
        "n_poses_written": int(len(energies)),
        "runtime_sec": elapsed,
    }


def run_redocking_validation(
    receptors_manifest: Path,
    out_dir: Path,
    exhaustiveness: int = 32,
    seed: int = 42,
) -> pd.DataFrame:
    """Validate every target with a co-crystallized ligand via symmetry-corrected redocking."""
    manifest = json.loads(receptors_manifest.read_text(encoding="utf-8"))
    val_rows = []

    for pdb_id, cfg in manifest.items():
        if not cfg.get("native_pdbqt"):
            val_rows.append(
                {
                    "pdb_id": pdb_id,
                    "target": cfg["name"],
                    "scoring_mode": "vina",
                    "native_ligand": "None (apo cleft)",
                    "affinity_kcal_mol": np.nan,
                    "top1_rmsd_A": np.nan,
                    "best_pose_rmsd_A": np.nan,
                    "validation_status": "APO_POCKET (no native drug)",
                }
            )
            continue

        for mode in cfg["scoring_modes"]:
            vdir = out_dir / "validation" / pdb_id / mode
            out_pdbqt = vdir / f"{pdb_id}_redock_{mode}.pdbqt"
            out_sdf = vdir / f"{pdb_id}_redock_{mode}.sdf"
            metrics = dock_single_pair(
                receptor_pdbqt=Path(cfg["receptor_pdbqt"]),
                ligand_pdbqt=Path(cfg["native_pdbqt"]),
                center=cfg["box"]["center"],
                box_size=cfg["box"]["size"],
                out_pdbqt=out_pdbqt,
                scoring_mode=mode,
                ad4_map_prefix=cfg.get("ad4_map_prefixes", {}).get(mode),
                exhaustiveness=exhaustiveness,
                seed=seed,
            )
            pdbqt_poses_to_sdf(out_pdbqt, out_sdf)
            top1_rmsd, best_rmsd = compute_inplace_symm_rmsd(Path(cfg["native_sdf"]), out_sdf)
            status = (
                "PASS (<2.0 A)"
                if top1_rmsd < 2.0
                else ("ACCEPTABLE_TOP9" if best_rmsd < 2.0 else "REVIEW (>2.0 A)")
            )
            val_rows.append(
                {
                    "pdb_id": pdb_id,
                    "target": cfg["name"],
                    "scoring_mode": mode,
                    "native_ligand": cfg["native_ligand_resname"],
                    "affinity_kcal_mol": metrics["affinity_kcal_mol"],
                    "top1_rmsd_A": top1_rmsd,
                    "best_pose_rmsd_A": best_rmsd,
                    "validation_status": status,
                }
            )
            logger.info(
                "Redock %-4s [%-5s] (%s) | Score=%.2f kcal/mol | Top1 RMSD=%.2f A | Best=%.2f A -> %s",
                pdb_id,
                mode,
                cfg["native_ligand_resname"],
                metrics["affinity_kcal_mol"],
                top1_rmsd,
                best_rmsd,
                status,
            )

    val_df = pd.DataFrame(val_rows)
    (out_dir / "validation").mkdir(parents=True, exist_ok=True)
    val_df.to_csv(out_dir / "validation" / "redocking_validation_summary.csv", index=False)
    return val_df


def run_production_campaign(
    receptors_manifest: Path,
    ligand_profile_csv: Path,
    controls_resolved_csv: Path,
    ligand_pdbqt_dir: Path,
    out_dir: Path,
    seeds: Tuple[int, ...] = (42, 137, 2026),
    exhaustiveness: int = 32,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Dock all 14 curated Hunteria umbellata compounds (compartment-matched protonation)
    plus external positive controls across all 7 targets and multiple random seeds.
    """
    manifest = json.loads(receptors_manifest.read_text(encoding="utf-8"))
    lig_df = pd.read_csv(ligand_profile_csv)
    ctrl_df = pd.read_csv(controls_resolved_csv)

    raw_rows: List[Dict[str, object]] = []

    for pdb_id, cfg in manifest.items():
        ph_suffix = "neutral" if cfg["compartment_ph"] == "acidic_lumen" else "ph74"

        for mode in cfg["scoring_modes"]:
            map_prefix = cfg.get("ad4_map_prefixes", {}).get(mode)

            for _, lrow in lig_df.iterrows():
                lid = str(lrow["ligand_id"])
                lig_pdbqt = ligand_pdbqt_dir / f"{lid}_{ph_suffix}.pdbqt"
                eff_box = [
                    round(min(30.0, max(b, float(lrow["feinstein_box_A"]))), 2)
                    for b in cfg["box"]["size"]
                ]

                for seed in seeds:
                    pose_dir = out_dir / "poses" / pdb_id / mode / lid
                    out_pdbqt = pose_dir / f"{lid}_{pdb_id}_{mode}_seed{seed}.pdbqt"
                    metrics = dock_single_pair(
                        receptor_pdbqt=Path(cfg["receptor_pdbqt"]),
                        ligand_pdbqt=lig_pdbqt,
                        center=cfg["box"]["center"],
                        box_size=eff_box,
                        out_pdbqt=out_pdbqt,
                        scoring_mode=mode,
                        ad4_map_prefix=map_prefix,
                        exhaustiveness=exhaustiveness,
                        seed=seed,
                    )
                    if seed == seeds[0]:
                        pdbqt_poses_to_sdf(out_pdbqt, out_pdbqt.with_suffix(".sdf"))

                    ha = int(lrow["heavy_atoms"])
                    le = round(-metrics["affinity_kcal_mol"] / ha, 3) if ha > 0 else np.nan
                    raw_rows.append(
                        {
                            "pdb_id": pdb_id,
                            "target": cfg["name"],
                            "track": cfg["track"],
                            "scoring_mode": mode,
                            "entity_type": "GCMS_Compound",
                            "ligand_id": lid,
                            "curated_name": lrow["curated_name"],
                            "primary_unique": bool(lrow["primary_unique"]),
                            "protonation_state": ph_suffix,
                            "area_pct": float(lrow["area_pct"]),
                            "heavy_atoms": ha,
                            "rotatable_bonds": int(lrow["rotatable_bonds"]),
                            "seed": seed,
                            "affinity_kcal_mol": metrics["affinity_kcal_mol"],
                            "ligand_efficiency": le,
                            "pose_sdf": str(out_pdbqt.with_suffix(".sdf")) if seed == seeds[0] else "",
                        }
                    )

            for ext_cid in cfg.get("external_controls", []):
                c_match = ctrl_df[ctrl_df["control_id"] == ext_cid]
                if c_match.empty:
                    continue
                crow = c_match.iloc[0]
                ctrl_pdbqt = ligand_pdbqt_dir / f"{ext_cid}.pdbqt"
                ctrl_box = [
                    round(min(30.0, max(b, round(2.857 * float(crow["rg_A"]), 2))), 2)
                    for b in cfg["box"]["size"]
                ]
                for seed in seeds:
                    pose_dir = out_dir / "poses" / pdb_id / mode / ext_cid
                    out_pdbqt = pose_dir / f"{ext_cid}_{pdb_id}_{mode}_seed{seed}.pdbqt"
                    metrics = dock_single_pair(
                        receptor_pdbqt=Path(cfg["receptor_pdbqt"]),
                        ligand_pdbqt=ctrl_pdbqt,
                        center=cfg["box"]["center"],
                        box_size=ctrl_box,
                        out_pdbqt=out_pdbqt,
                        scoring_mode=mode,
                        ad4_map_prefix=map_prefix,
                        exhaustiveness=exhaustiveness,
                        seed=seed,
                    )
                    if seed == seeds[0]:
                        pdbqt_poses_to_sdf(out_pdbqt, out_pdbqt.with_suffix(".sdf"))

                    ha = int(crow["heavy_atoms"])
                    raw_rows.append(
                        {
                            "pdb_id": pdb_id,
                            "target": cfg["name"],
                            "track": cfg["track"],
                            "scoring_mode": mode,
                            "entity_type": "Reference_Control",
                            "ligand_id": ext_cid,
                            "curated_name": crow["name"],
                            "primary_unique": True,
                            "protonation_state": "control",
                            "area_pct": np.nan,
                            "heavy_atoms": ha,
                            "rotatable_bonds": np.nan,
                            "seed": seed,
                            "affinity_kcal_mol": metrics["affinity_kcal_mol"],
                            "ligand_efficiency": round(-metrics["affinity_kcal_mol"] / ha, 3),
                            "pose_sdf": str(out_pdbqt.with_suffix(".sdf")) if seed == seeds[0] else "",
                        }
                    )

    raw_df = pd.DataFrame(raw_rows)
    summary_df = (
        raw_df.groupby(
            [
                "pdb_id",
                "target",
                "track",
                "scoring_mode",
                "entity_type",
                "ligand_id",
                "curated_name",
                "primary_unique",
                "protonation_state",
                "heavy_atoms",
            ],
            as_index=False,
        )
        .agg(
            best_affinity_kcal_mol=("affinity_kcal_mol", "min"),
            mean_affinity_kcal_mol=("affinity_kcal_mol", "mean"),
            sd_affinity_kcal_mol=("affinity_kcal_mol", "std"),
            best_LE=("ligand_efficiency", "max"),
            area_pct=("area_pct", "first"),
            best_pose_sdf=("pose_sdf", "first"),
        )
        .sort_values(["pdb_id", "scoring_mode", "best_affinity_kcal_mol"])
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(out_dir / "docking_results_all_seeds.csv", index=False)
    summary_df.to_csv(out_dir / "docking_results_summary.csv", index=False)
    logger.info("Docking campaign complete: %d total runs summarized.", len(raw_df))
    return raw_df, summary_df
