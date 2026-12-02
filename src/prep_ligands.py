"""
Ligand curation, physicochemical profiling, 3D conformer generation,
and Meeko PDBQT preparation for Hunteria umbellata GC-MS compounds and controls.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import requests
from meeko import MoleculePreparation, PDBQTWriterLegacy
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Descriptors3D, Lipinski, QED, rdMolDescriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def build_alert_catalogs() -> Tuple[FilterCatalog, FilterCatalog]:
    """Initialize RDKit PAINS and Brenk structural alert filter catalogs."""
    pains_params = FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
    brenk_params = FilterCatalogParams()
    brenk_params.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
    return FilterCatalog(pains_params), FilterCatalog(brenk_params)


def fetch_rcsb_chemcomp_smiles(comp_id: str) -> str:
    """Fetch canonical isomeric SMILES for an RCSB PDB 3-letter ligand code."""
    url = f"https://data.rcsb.org/rest/v1/core/chemcomp/{comp_id.upper()}"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    descriptors = data.get("pdbx_chem_comp_descriptor", [])
    preferred = [
        ("SMILES_CANONICAL", "OpenEye OEToolkits"),
        ("SMILES_CANONICAL", "CACTVS"),
        ("SMILES", "OpenEye OEToolkits"),
        ("SMILES", "CACTVS"),
    ]
    for dtype, prog in preferred:
        for entry in descriptors:
            if entry.get("type") == dtype and entry.get("program") == prog:
                return entry["descriptor"]
    for entry in descriptors:
        if "SMILES" in entry.get("type", ""):
            return entry["descriptor"]
    raise ValueError(f"No SMILES descriptor found in RCSB ChemComp for {comp_id}")


def embed_and_optimize_3d(smiles: str, seed: int = 42, n_confs: int = 10) -> Chem.Mol:
    """Generate a low-energy 3D conformer using ETKDGv3 + MMFF94s/UFF minimization."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit failed to parse SMILES: {smiles}")
    mol_h = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=n_confs, params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=n_confs, params=params))
    if not cids:
        raise RuntimeError(f"3D embedding failed for SMILES: {smiles}")

    energies: List[Tuple[float, int]] = []
    has_mmff = AllChem.MMFFHasAllMoleculeParams(mol_h)
    for cid in cids:
        if has_mmff:
            props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
            ff = AllChem.MMFFGetMoleculeForceField(mol_h, props, confId=cid)
        else:
            ff = AllChem.UFFGetMoleculeForceField(mol_h, confId=cid)
        if ff is None:
            energies.append((0.0, cid))
            continue
        ff.Minimize(maxIts=500)
        energies.append((ff.CalcEnergy(), cid))

    energies.sort(key=lambda item: item[0])
    best_cid = energies[0][1]

    best_mol = Chem.Mol(mol_h)
    best_conf = Chem.Conformer(mol_h.GetConformer(best_cid))
    best_mol.RemoveAllConformers()
    best_mol.AddConformer(best_conf, assignId=True)
    return best_mol


def mol_to_pdbqt_meeko(mol_3d: Chem.Mol, out_pdbqt: Path) -> str:
    """Convert an explicit-H 3D RDKit molecule into a Meeko PDBQT string and file."""
    prep = MoleculePreparation()
    mol_setups = prep.prepare(mol_3d)
    if not mol_setups:
        raise RuntimeError(f"Meeko returned empty MoleculeSetup list for {out_pdbqt.name}")
    pdbqt_str, is_ok, err_msg = PDBQTWriterLegacy.write_string(mol_setups[0])
    if not is_ok:
        raise RuntimeError(f"Meeko PDBQT export failed for {out_pdbqt.name}: {err_msg}")
    out_pdbqt.parent.mkdir(parents=True, exist_ok=True)
    out_pdbqt.write_text(pdbqt_str, encoding="utf-8")
    return pdbqt_str


def compute_descriptors(
    mol_neutral: Chem.Mol,
    mol_3d: Chem.Mol,
    pains_cat: FilterCatalog,
    brenk_cat: FilterCatalog,
) -> Dict[str, object]:
    """Compute Lipinski, Veber, QED, PAINS/Brenk alerts, and 3D radius of gyration."""
    mw = round(Descriptors.MolWt(mol_neutral), 2)
    logp = round(Descriptors.MolLogP(mol_neutral), 2)
    hbd = Lipinski.NumHDonors(mol_neutral)
    hba = Lipinski.NumHAcceptors(mol_neutral)
    tpsa = round(rdMolDescriptors.CalcTPSA(mol_neutral), 2)
    rot_bonds = Lipinski.NumRotatableBonds(mol_neutral)
    heavy_atoms = mol_neutral.GetNumHeavyAtoms()
    qed_score = round(QED.qed(mol_neutral), 3)
    rg_angstrom = round(Descriptors3D.RadiusOfGyration(mol_3d), 3)

    lipinski_viol = sum([mw > 500, logp > 5.0, hbd > 5, hba > 10])
    veber_pass = (tpsa <= 140.0) and (rot_bonds <= 10)

    pains_hits = [m.GetDescription() for m in pains_cat.GetMatches(mol_neutral)]
    brenk_hits = [m.GetDescription() for m in brenk_cat.GetMatches(mol_neutral)]

    return {
        "calc_mw": mw,
        "clogp": logp,
        "hbd": hbd,
        "hba": hba,
        "tpsa": tpsa,
        "rotatable_bonds": rot_bonds,
        "heavy_atoms": heavy_atoms,
        "qed": qed_score,
        "rg_A": rg_angstrom,
        "feinstein_box_A": round(2.857 * rg_angstrom, 2),
        "lipinski_violations": lipinski_viol,
        "veber_pass": veber_pass,
        "pains_alerts": "; ".join(pains_hits) if pains_hits else "None",
        "brenk_alerts": "; ".join(brenk_hits) if brenk_hits else "None",
    }


def prepare_ligand_library(
    ligands_csv: Path,
    controls_csv: Path,
    out_dir: Path,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare all 14 GC-MS compounds (both neutral and pH 7.4 states) and control ligands."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sdf_dir = out_dir / "sdf"
    pdbqt_dir = out_dir / "pdbqt"
    sdf_dir.mkdir(exist_ok=True)
    pdbqt_dir.mkdir(exist_ok=True)

    pains_cat, brenk_cat = build_alert_catalogs()
    lig_df = pd.read_csv(ligands_csv)
    profile_rows: List[Dict[str, object]] = []

    for _, row in lig_df.iterrows():
        lid = str(row["ligand_id"])
        smi_neu = str(row["smiles_neutral"])
        smi_74 = str(row["smiles_ph74"])

        mol_neu_2d = Chem.MolFromSmiles(smi_neu)
        mol_neu_3d = embed_and_optimize_3d(smi_neu, seed=seed)
        mol_neu_3d.SetProp("_Name", f"{lid}_neutral")
        Chem.SDWriter(str(sdf_dir / f"{lid}_neutral.sdf")).write(mol_neu_3d)
        mol_to_pdbqt_meeko(mol_neu_3d, pdbqt_dir / f"{lid}_neutral.pdbqt")

        if smi_74 != smi_neu:
            mol_74_3d = embed_and_optimize_3d(smi_74, seed=seed)
        else:
            mol_74_3d = mol_neu_3d
        mol_74_3d.SetProp("_Name", f"{lid}_ph74")
        Chem.SDWriter(str(sdf_dir / f"{lid}_ph74.sdf")).write(mol_74_3d)
        mol_to_pdbqt_meeko(mol_74_3d, pdbqt_dir / f"{lid}_ph74.pdbqt")

        desc = compute_descriptors(mol_neu_2d, mol_neu_3d, pains_cat, brenk_cat)
        profile_rows.append(
            {
                "ligand_id": lid,
                "peak_no": int(row["peak_no"]),
                "rt_min": float(row["rt_min"]),
                "area_pct": float(row["area_pct"]),
                "curated_name": row["curated_name"],
                "chem_class": row["chem_class"],
                "primary_unique": bool(row["primary_unique"]),
                "ionizable_ffa": bool(row["ionizable_ffa"]),
                **desc,
                "curation_note": row["curation_note"],
            }
        )
        logger.info(
            "Prepared %-6s | MW=%6.2f | RotB=%2d | Rg=%.2f A | Brenk=%s",
            lid,
            desc["calc_mw"],
            desc["rotatable_bonds"],
            desc["rg_A"],
            desc["brenk_alerts"],
        )

    profile_df = pd.DataFrame(profile_rows)
    profile_df.to_csv(out_dir / "ligand_adme_profile.csv", index=False)

    ctrl_df = pd.read_csv(controls_csv)
    resolved_controls = []
    for _, crow in ctrl_df.iterrows():
        cid = str(crow["control_id"])
        smi = str(crow["smiles_docking"])
        if smi.startswith("FETCH_RCSB:"):
            comp_id = smi.split(":", 1)[1].strip()
            smi = fetch_rcsb_chemcomp_smiles(comp_id)
            if comp_id == "07N" and "C(=O)O" in smi:
                smi = smi.replace("C(=O)O", "C(=O)[O-]")
        mol_c3d = embed_and_optimize_3d(smi, seed=seed)
        mol_c3d.SetProp("_Name", cid)
        Chem.SDWriter(str(sdf_dir / f"{cid}.sdf")).write(mol_c3d)
        mol_to_pdbqt_meeko(mol_c3d, pdbqt_dir / f"{cid}.pdbqt")
        resolved_controls.append(
            {
                **crow.to_dict(),
                "resolved_smiles": smi,
                "heavy_atoms": Chem.MolFromSmiles(smi).GetNumHeavyAtoms(),
                "rg_A": round(Descriptors3D.RadiusOfGyration(mol_c3d), 3),
            }
        )
        logger.info("Prepared control %-9s (%s)", cid, crow["name"])

    ctrl_out_df = pd.DataFrame(resolved_controls)
    ctrl_out_df.to_csv(out_dir / "controls_resolved.csv", index=False)
    return profile_df, ctrl_out_df


if __name__ == "__main__":
    prepare_ligand_library(
        Path("data/ligands_14.csv"),
        Path("data/controls.csv"),
        Path("work/ligands"),
    )
