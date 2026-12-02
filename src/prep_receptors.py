"""
Automated RCSB PDB/mmCIF receptor retrieval, biological-unit cleanup,
metalloprotein curation (MMP-9 AutoDock4Zn, H. pylori urease Ni->Zn + KCX219 + AD4,
COX-2 Co->Fe), native ligand template extraction, and grid-box definition.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
from Bio.PDB import MMCIFParser, PDBIO, PDBParser, Select
from meeko import MoleculePreparation, PDBQTWriterLegacy
from rdkit import Chem
from rdkit.Chem import AllChem

from src.prep_ligands import fetch_rcsb_chemcomp_smiles

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

AD4ZN_URL = (
    "https://raw.githubusercontent.com/ccsb-scripps/AutoDock-Vina/develop/"
    "example/docking_with_zinc_metalloproteins/data/AD4Zn.dat"
)


def download_structure(pdb_id: str, dest_dir: Path) -> Tuple[Path, str]:
    """Download PDB file from RCSB, falling back automatically to mmCIF for large entries."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    code = pdb_id.upper()
    pdb_path = dest_dir / f"{code}_raw.pdb"
    cif_path = dest_dir / f"{code}_raw.cif"

    if pdb_path.exists():
        return pdb_path, "pdb"
    if cif_path.exists():
        return cif_path, "cif"

    r = requests.get(f"https://files.rcsb.org/download/{code}.pdb", timeout=60)
    if r.status_code == 200:
        pdb_path.write_text(r.text, encoding="utf-8")
        logger.info("Downloaded %s (PDB) -> %s", code, pdb_path)
        return pdb_path, "pdb"

    r_cif = requests.get(f"https://files.rcsb.org/download/{code}.cif", timeout=90)
    r_cif.raise_for_status()
    cif_path.write_text(r_cif.text, encoding="utf-8")
    logger.info("Downloaded %s (mmCIF fallback) -> %s", code, cif_path)
    return cif_path, "cif"


def load_structure(struct_path: Path, fmt: str, struct_id: str):
    """Parse PDB or mmCIF into a BioPython Structure using author chain IDs."""
    parser = MMCIFParser(QUIET=True, auth_chains=True) if fmt == "cif" else PDBParser(QUIET=True)
    return parser.get_structure(struct_id, str(struct_path))


class CleanReceptorSelect(Select):
    """Select protein chains, altloc A (or blank), and explicitly retained cofactors."""

    def __init__(self, keep_chains: List[str], keep_cofactors: List[str]) -> None:
        self.keep_chains = set(keep_chains)
        self.keep_cofactors = {c.upper() for c in keep_cofactors}

    def accept_chain(self, chain) -> bool:
        return chain.id in self.keep_chains

    def accept_residue(self, residue) -> bool:
        hetflag = residue.id[0]
        resname = residue.get_resname().strip().upper()
        if hetflag == " ":
            return True
        return resname in self.keep_cofactors

    def accept_atom(self, atom) -> bool:
        if not atom.is_disordered():
            return True
        return atom.get_altloc() in (" ", "A", "1")


class NativeLigandSelect(Select):
    """Extract a single co-crystallized reference ligand instance from its author chain."""

    def __init__(self, chain_id: str, resname: str) -> None:
        self.chain_id = chain_id
        self.resname = resname.upper()
        self._captured_id = None

    def accept_chain(self, chain) -> bool:
        return chain.id == self.chain_id

    def accept_residue(self, residue) -> bool:
        if residue.get_resname().strip().upper() != self.resname:
            return False
        if self._captured_id is None:
            self._captured_id = residue.id
        return residue.id == self._captured_id

    def accept_atom(self, atom) -> bool:
        return (not atom.is_disordered()) or (atom.get_altloc() in (" ", "A", "1"))


def apply_metal_substitutions_pdb(pdb_path: Path, substitutions: Dict[str, str]) -> None:
    """
    Replace unsupported Vina metal elements (e.g., NI->ZN in urease 6ZJA,
    CO->FE in COX-2 5IKR heme COH) in-place while preserving exact 3D coordinates.
    """
    if not substitutions:
        return
    out_lines: List[str] = []
    for raw_line in pdb_path.read_text(encoding="utf-8").splitlines():
        if raw_line.startswith(("ATOM  ", "HETATM")):
            line = raw_line.ljust(80)
            elem = line[76:78].strip().upper()
            atom_name = line[12:16].strip().upper()
            res_name = line[17:20].strip().upper()
            if elem in substitutions:
                new_el = substitutions[elem].upper()
                new_res = new_el.rjust(3) if res_name == elem else line[17:20]
                new_aname = f"{new_el:<4}" if atom_name == elem else line[12:16]
                line = f"{line[:12]}{new_aname}{line[16:17]}{new_res}{line[20:76]}{new_el:>2}{line[78:]}"
            out_lines.append(line.rstrip())
        else:
            out_lines.append(raw_line)
    pdb_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def protonate_and_convert_receptor(clean_pdb: Path, out_h_pdb: Path, out_pdbqt: Path) -> None:
    """
    Add physiological (pH 7.4) explicit hydrogens using OpenBabel and export a
    rigid receptor PDBQT with verified AutoDock4 metal atom types and +2.000 charges.
    """
    subprocess.run(
        ["obabel", str(clean_pdb), "-O", str(out_h_pdb), "-p", "7.4"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["obabel", str(out_h_pdb), "-O", str(out_pdbqt), "-xr", "--partialcharge", "gasteiger"],
        check=True,
        capture_output=True,
        text=True,
    )
    metal_fix = {
        "ZN": ("Zn", 2.0),
        "CA": ("Ca", 2.0),
        "MG": ("Mg", 2.0),
        "MN": ("Mn", 2.0),
        "FE": ("Fe", 2.0),
    }
    fixed_lines: List[str] = []
    for line in out_pdbqt.read_text(encoding="utf-8").splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 66:
            aname = line[12:16].strip().upper()
            rname = line[17:20].strip().upper()
            for m_key, (m_type, m_chg) in metal_fix.items():
                if rname == m_key or (aname == m_key and rname in (m_key, "COH", "HEM")):
                    line = f"{line[:66]}{m_chg:10.3f} {m_type:<2}"
                    break
        fixed_lines.append(line)
    out_pdbqt.write_text("\n".join(fixed_lines) + "\n", encoding="utf-8")


def extract_native_ligand_sdf_and_pdbqt(
    structure,
    chain_id: str,
    resname: str,
    out_prefix: Path,
    override_smiles: Optional[str] = None,
) -> Tuple[Path, Path, np.ndarray]:
    """
    Extract native crystal ligand coordinates, assign exact bond orders from RCSB
    ChemComp template SMILES, and export both crystal SDF (for RMSD) and PDBQT.
    """
    lig_pdb = out_prefix.with_suffix(".pdb")
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(lig_pdb), NativeLigandSelect(chain_id, resname))

    raw_mol = Chem.MolFromPDBFile(str(lig_pdb), removeHs=True, sanitize=False)
    if raw_mol is None:
        raise RuntimeError(f"Failed to read extracted native ligand PDB: {lig_pdb}")

    smiles = override_smiles or fetch_rcsb_chemcomp_smiles(resname)
    tmpl = Chem.MolFromSmiles(smiles)
    if tmpl is None:
        raise ValueError(f"Invalid template SMILES for {resname}: {smiles}")

    try:
        lig_bo = AllChem.AssignBondOrdersFromTemplate(tmpl, raw_mol)
    except ValueError:
        tmpl_neu = Chem.MolFromSmiles(fetch_rcsb_chemcomp_smiles(resname))
        lig_bo = AllChem.AssignBondOrdersFromTemplate(tmpl_neu, raw_mol)

    lig_h = Chem.AddHs(lig_bo, addCoords=True)
    lig_h.SetProp("_Name", f"NATIVE_{resname}")
    sdf_path = out_prefix.with_suffix(".sdf")
    Chem.SDWriter(str(sdf_path)).write(lig_h)

    prep = MoleculePreparation()
    setups = prep.prepare(lig_h)
    pdbqt_str, ok, msg = PDBQTWriterLegacy.write_string(setups[0])
    if not ok:
        raise RuntimeError(f"Meeko failed on native ligand {resname}: {msg}")
    pdbqt_path = out_prefix.with_suffix(".pdbqt")
    pdbqt_path.write_text(pdbqt_str, encoding="utf-8")

    coords = lig_bo.GetConformer().GetPositions()
    return sdf_path, pdbqt_path, coords


def compute_box_from_coords(
    coords: np.ndarray,
    padding: float = 5.0,
    min_box: float = 22.0,
    max_box: float = 30.0,
) -> Dict[str, List[float]]:
    """Compute Vina grid center and box dimensions bounded within [min_box, max_box]."""
    cmin = coords.min(axis=0)
    cmax = coords.max(axis=0)
    center = ((cmin + cmax) / 2.0).tolist()
    span = (cmax - cmin) + 2.0 * padding
    size = np.clip(span, min_box, max_box).tolist()
    return {
        "center": [round(float(x), 3) for x in center],
        "size": [round(float(x), 3) for x in size],
    }


def compute_residue_centroid_coords(pdb_path: Path, chain_id: str, res_ids: List[int]) -> np.ndarray:
    """Return heavy-atom coordinates of pocket-lining residues (used for apo 4G4K AgrA)."""
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("rec", str(pdb_path))
    pts = []
    target_set = set(res_ids)
    for model in struct:
        chain = model[chain_id]
        for res in chain:
            if res.id[0] == " " and res.id[1] in target_set:
                for atom in res:
                    if atom.element != "H":
                        pts.append(atom.get_coord())
        break
    if not pts:
        raise ValueError(f"No atoms found for residues {res_ids} in chain {chain_id}")
    return np.asarray(pts, dtype=float)


def add_tetrahedral_zinc_pseudo_atoms(
    receptor_pdbqt: Path,
    out_tz_pdbqt: Path,
    coord_cutoff: float = 2.6,
    tz_distance: float = 2.0,
) -> int:
    """
    Pure Python 3.12 implementation of AutoDock4Zn tetrahedral TZ pseudo-atom placement:
    identifies catalytic Zn ions coordinated by 3 protein donor atoms (His NE2/ND1, Cys SG,
    Asp/Glu OD/OE) and places a TZ pseudo-atom at 2.0 A along the open tetrahedral vector.
    """
    lines = receptor_pdbqt.read_text(encoding="utf-8").splitlines()
    zn_atoms = []
    coord_donors = []
    max_serial = 0

    for line in lines:
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 77:
            serial = int(line[6:11].strip())
            max_serial = max(max_serial, serial)
            aname = line[12:16].strip()
            rname = line[17:20].strip().upper()
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            ad_type = line[77:79].strip()
            if ad_type == "Zn" or rname == "ZN":
                zn_atoms.append((serial, xyz))
            elif aname in ("NE2", "ND1", "SG", "OD1", "OD2", "OE1", "OE2"):
                coord_donors.append(xyz)

    tz_lines = []
    tz_count = 0
    for _, zn_xyz in zn_atoms:
        ligands_near = [d for d in coord_donors if np.linalg.norm(d - zn_xyz) <= coord_cutoff]
        if len(ligands_near) == 3:
            vecs = np.array([(d - zn_xyz) / np.linalg.norm(d - zn_xyz) for d in ligands_near])
            mean_vec = vecs.mean(axis=0)
            norm = np.linalg.norm(mean_vec)
            if norm > 1e-4:
                tz_xyz = zn_xyz - (mean_vec / norm) * tz_distance
                tz_count += 1
                max_serial += 1
                tz_line = (
                    f"HETATM{max_serial:5d}  TZ   TZ Z{tz_count:4d}    "
                    f"{tz_xyz[0]:8.3f}{tz_xyz[1]:8.3f}{tz_xyz[2]:8.3f}"
                    f"  1.00  0.00     0.000 TZ"
                )
                tz_lines.append(tz_line)

    out_tz_pdbqt.write_text("\n".join(lines + tz_lines) + "\n", encoding="utf-8")
    logger.info("AutoDock4Zn: added %d catalytic TZ pseudo-atom(s) to %s", tz_count, out_tz_pdbqt.name)
    return tz_count


def build_autogrid4_maps(
    rec_pdbqt: Path,
    box: Dict[str, List[float]],
    out_dir: Path,
    use_ad4zn: bool = False,
    spacing: float = 0.375,
) -> Path:
    """Generate AutoGrid4 affinity, electrostatic, and desolvation maps (standard AD4 or AD4Zn)."""
    if shutil.which("autogrid4") is None:
        raise EnvironmentError(
            "autogrid4 binary not found. On Ubuntu/Colab run: !apt-get install -qq -y autogrid"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    gpf_header: List[str] = []
    if use_ad4zn:
        ad4zn_path = out_dir / "AD4Zn.dat"
        if not ad4zn_path.exists():
            resp = requests.get(AD4ZN_URL, timeout=30)
            resp.raise_for_status()
            ad4zn_path.write_text(resp.text, encoding="utf-8")
        gpf_header.append("parameter_file AD4Zn.dat")

    local_rec = out_dir / rec_pdbqt.name
    shutil.copy2(rec_pdbqt, local_rec)

    rec_types = sorted(
        {
            line[77:79].strip()
            for line in local_rec.read_text(encoding="utf-8").splitlines()
            if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 77
        }
    )
    lig_types = ["A", "C", "HD", "N", "NA", "OA", "S", "SA", "F", "Cl", "P"]

    npts = [int(np.ceil(s / spacing / 2.0) * 2) for s in box["size"]]
    cx, cy, cz = box["center"]
    stem = local_rec.stem

    gpf_lines = gpf_header + [
        f"npts {npts[0]} {npts[1]} {npts[2]}",
        f"gridfld {stem}.maps.fld",
        f"spacing {spacing:.3f}",
        f"receptor_types {' '.join(rec_types)}",
        f"ligand_types {' '.join(lig_types)}",
        f"receptor {local_rec.name}",
        f"gridcenter {cx:.3f} {cy:.3f} {cz:.3f}",
        f"smooth 0.5",
    ]
    for lt in lig_types:
        gpf_lines.append(f"map {stem}.{lt}.map")
    gpf_lines.extend(
        [
            f"elecmap {stem}.e.map",
            f"dsolvmap {stem}.d.map",
            f"dielectric -0.1465",
        ]
    )

    gpf_path = out_dir / f"{stem}.gpf"
    glg_path = out_dir / f"{stem}.glg"
    gpf_path.write_text("\n".join(gpf_lines) + "\n", encoding="utf-8")

    res = subprocess.run(
        ["autogrid4", "-p", gpf_path.name, "-l", glg_path.name],
        cwd=str(out_dir),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        tail = glg_path.read_text(encoding="utf-8")[-1000:] if glg_path.exists() else ""
        raise RuntimeError(f"autogrid4 failed:\n{res.stderr}\n{tail}")
    logger.info("AutoGrid4 (%s) maps ready: %s/%s.*.map", "AD4Zn" if use_ad4zn else "AD4", out_dir, stem)
    return out_dir / stem


def prepare_all_receptors(
    targets_json: Path,
    controls_resolved_csv: Optional[Path],
    work_dir: Path,
) -> Dict[str, dict]:
    """Download and prepare all 7 targets, native ligands, grid boxes, and AD4/AD4Zn maps."""
    targets = json.loads(targets_json.read_text(encoding="utf-8"))
    ctrl_smiles_map: Dict[str, str] = {}
    if controls_resolved_csv and controls_resolved_csv.exists():
        import pandas as pd

        cdf = pd.read_csv(controls_resolved_csv)
        for _, r in cdf.iterrows():
            if r["role"] == "native_redock":
                ctrl_smiles_map[str(r["target_pdb"]).upper()] = str(r["resolved_smiles"])

    manifest: Dict[str, dict] = {}
    for pdb_id, cfg in targets.items():
        tdir = work_dir / pdb_id
        tdir.mkdir(parents=True, exist_ok=True)
        raw_path, fmt = download_structure(pdb_id, tdir)
        struct = load_structure(raw_path, fmt, pdb_id)

        clean_pdb = tdir / f"{pdb_id}_clean.pdb"
        io = PDBIO()
        io.set_structure(struct)
        io.save(str(clean_pdb), CleanReceptorSelect(cfg["keep_chains"], cfg["keep_cofactors"]))

        apply_metal_substitutions_pdb(clean_pdb, cfg["metal_substitutions"])

        rec_h_pdb = tdir / f"{pdb_id}_receptorH.pdb"
        rec_pdbqt = tdir / f"{pdb_id}_receptor.pdbqt"
        protonate_and_convert_receptor(clean_pdb, rec_h_pdb, rec_pdbqt)

        native_sdf = None
        native_pdbqt = None
        if cfg["pocket_mode"] == "native_ligand" and cfg["native_ligand_resname"]:
            nsdf, npdbqt, coords = extract_native_ligand_sdf_and_pdbqt(
                structure=struct,
                chain_id=cfg["native_ligand_chain"],
                resname=cfg["native_ligand_resname"],
                out_prefix=tdir / f"{pdb_id}_native_{cfg['native_ligand_resname']}",
                override_smiles=ctrl_smiles_map.get(pdb_id),
            )
            native_sdf = str(nsdf)
            native_pdbqt = str(npdbqt)
            box = compute_box_from_coords(
                coords, padding=cfg["box_padding_A"], min_box=cfg["min_box_A"]
            )
        else:
            coords = compute_residue_centroid_coords(
                clean_pdb, cfg["native_ligand_chain"], cfg["pocket_residues"]
            )
            box = compute_box_from_coords(
                coords, padding=cfg["box_padding_A"], min_box=cfg["min_box_A"]
            )

        active_modes = list(cfg["scoring_modes"])
        ad4_map_prefixes: Dict[str, str] = {}
        for mode in list(active_modes):
            if mode in ("ad4", "ad4zn"):
                try:
                    if mode == "ad4zn":
                        tz_pdbqt = tdir / f"{pdb_id}_receptor_tz.pdbqt"
                        add_tetrahedral_zinc_pseudo_atoms(rec_pdbqt, tz_pdbqt)
                        prefix = build_autogrid4_maps(tz_pdbqt, box, tdir / "ad4zn_maps", use_ad4zn=True)
                    else:
                        prefix = build_autogrid4_maps(rec_pdbqt, box, tdir / "ad4_maps", use_ad4zn=False)
                    ad4_map_prefixes[mode] = str(prefix)
                except Exception as exc:
                    logger.warning(
                        "Skipping %s maps for %s (falling back to Vina only): %s", mode, pdb_id, exc
                    )
                    active_modes.remove(mode)

        manifest[pdb_id] = {
            **cfg,
            "scoring_modes": active_modes,
            "receptor_h_pdb": str(rec_h_pdb),
            "receptor_pdbqt": str(rec_pdbqt),
            "native_sdf": native_sdf,
            "native_pdbqt": native_pdbqt,
            "box": box,
            "ad4_map_prefixes": ad4_map_prefixes,
        }
        logger.info(
            "Ready %-4s (%s) | modes=%s | center=%s | size=%s",
            pdb_id,
            cfg["name"],
            active_modes,
            box["center"],
            box["size"],
        )

    (work_dir / "receptors_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    prepare_all_receptors(
        Path("config/targets.json"),
        Path("work/ligands/controls_resolved.csv"),
        Path("work/receptors"),
    )
