"""
Interactive py3Dmol 3D visualization utilities for Google Colab / Jupyter,
supporting docked pose inspection, native-ligand redocking overlays,
pocket surface clipping, and catalytic metal highlighting.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import pandas as pd
import py3Dmol


def render_complex_py3dmol(
    receptor_pdb: Path,
    docked_sdf: Path,
    native_sdf: Optional[Path] = None,
    box_center: Optional[List[float]] = None,
    box_size: Optional[List[float]] = None,
    show_box: bool = False,
    show_surface: bool = True,
    width: int = 820,
    height: int = 540,
) -> py3Dmol.view:
    """
    Build an interactive py3Dmol view of a docked ligand pose inside its receptor pocket.
    Model 0: Receptor PDB (cartoon + pocket sticks + metal spheres)
    Model 1: Top docked pose from SDF (cyan carbons)
    Model 2 (optional): Co-crystallized native ligand SDF (magenta thin sticks)
    """
    view = py3Dmol.view(width=width, height=height)
    view.setBackgroundColor("white")

    rec_text = receptor_pdb.read_text(encoding="utf-8")
    view.addModel(rec_text, "pdb")
    view.setStyle({"model": 0}, {"cartoon": {"color": "#CBD5E1", "opacity": 0.90}})

    view.addStyle(
        {"model": 0, "elem": ["ZN", "FE", "CA", "MG", "NI"]},
        {"sphere": {"scale": 0.48, "colorscheme": "Jmol"}},
    )
    view.addStyle(
        {"model": 0, "resn": ["COH", "HEM", "KCX"]},
        {"stick": {"radius": 0.16, "colorscheme": "orangeCarbon"}},
    )

    sdf_blocks = docked_sdf.read_text(encoding="utf-8").split("$$$$")
    top_pose_sdf = sdf_blocks[0].strip() + "\n$$$$\n"
    view.addModel(top_pose_sdf, "sdf")
    view.setStyle(
        {"model": 1},
        {"stick": {"radius": 0.24, "colorscheme": "cyanCarbon"}},
    )

    pocket_sel = {"model": 0, "byres": True, "within": {"distance": 4.5, "sel": {"model": 1}}}
    view.addStyle(
        pocket_sel,
        {"stick": {"radius": 0.12, "colorscheme": "grayCarbon"}},
    )
    view.addResLabels(
        {**pocket_sel, "atom": "CA"},
        {
            "font": "Arial",
            "fontSize": 10,
            "fontColor": "#111111",
            "backgroundColor": "white",
            "backgroundOpacity": 0.70,
            "showBackground": True,
        },
    )

    if show_surface:
        view.addSurface(
            py3Dmol.VDW,
            {"opacity": 0.35, "color": "#E2E8F0"},
            {"model": 0, "within": {"distance": 6.0, "sel": {"model": 1}}},
        )

    if native_sdf and native_sdf.exists():
        nat_text = native_sdf.read_text(encoding="utf-8")
        view.addModel(nat_text, "sdf")
        view.setStyle(
            {"model": 2},
            {"stick": {"radius": 0.14, "colorscheme": "magentaCarbon", "opacity": 0.85}},
        )

    if show_box and box_center and box_size:
        view.addBox(
            {
                "center": {"x": box_center[0], "y": box_center[1], "z": box_center[2]},
                "dimensions": {"w": box_size[0], "h": box_size[1], "d": box_size[2]},
                "color": "#1A73E8",
                "wireframe": True,
                "opacity": 0.85,
            }
        )

    view.zoomTo({"model": 1})
    return view


def launch_colab_pose_explorer(receptors_manifest: Path, summary_csv: Path) -> None:
    """Launch an interactive ipywidgets selector in Colab to browse all docked poses."""
    import ipywidgets as widgets
    from IPython.display import clear_output, display

    manifest = json.loads(receptors_manifest.read_text(encoding="utf-8"))
    df = pd.read_csv(summary_csv)

    target_dd = widgets.Dropdown(
        options=[(f"{k} — {v['name']}", k) for k, v in manifest.items()],
        description="Target:",
        layout=widgets.Layout(width="460px"),
    )
    mode_dd = widgets.Dropdown(options=[], description="Engine:")
    ligand_dd = widgets.Dropdown(options=[], description="Ligand:", layout=widgets.Layout(width="460px"))
    overlay_cb = widgets.Checkbox(value=True, description="Overlay crystal ligand (magenta)")
    surface_cb = widgets.Checkbox(value=True, description="Show pocket surface")
    box_cb = widgets.Checkbox(value=False, description="Show Vina grid box")
    out = widgets.Output()

    def render_selected(*_):
        t, m, lid = target_dd.value, mode_dd.value, ligand_dd.value
        if not (t and m and lid):
            return
        match = df[(df["pdb_id"] == t) & (df["scoring_mode"] == m) & (df["ligand_id"] == lid)]
        if match.empty:
            return
        row = match.iloc[0]
        cfg = manifest[t]
        with out:
            clear_output(wait=True)
            sd_val = 0.0 if pd.isna(row["sd_affinity_kcal_mol"]) else float(row["sd_affinity_kcal_mol"])
            print(
                f"Target: {t} ({cfg['name']}) | Mode: {m} | Ligand: {lid} ({row['curated_name']})\n"
                f"Best Affinity: {row['best_affinity_kcal_mol']:.2f} kcal/mol "
                f"(Mean ± SD across seeds: {row['mean_affinity_kcal_mol']:.2f} ± {sd_val:.2f}) | "
                f"LE: {row['best_LE']:.3f} kcal/mol/HA"
            )
            nat = Path(cfg["native_sdf"]) if (overlay_cb.value and cfg.get("native_sdf")) else None
            view = render_complex_py3dmol(
                receptor_pdb=Path(cfg["receptor_h_pdb"]),
                docked_sdf=Path(row["best_pose_sdf"]),
                native_sdf=nat,
                box_center=cfg["box"]["center"],
                box_size=cfg["box"]["size"],
                show_box=box_cb.value,
                show_surface=surface_cb.value,
            )
            view.show()

    def populate_ligands(trigger_render: bool = True):
        sub = df[(df["pdb_id"] == target_dd.value) & (df["scoring_mode"] == mode_dd.value)]
        sub = sub.sort_values("best_affinity_kcal_mol")
        opts = [
            (
                f"{r['ligand_id']} ({r['best_affinity_kcal_mol']:.2f} kcal/mol) — {r['curated_name']}",
                r["ligand_id"],
            )
            for _, r in sub.iterrows()
        ]
        ligand_dd.options = opts
        if opts:
            ligand_dd.value = opts[0][1]
        if trigger_render:
            render_selected()

    def populate_modes(trigger_render: bool = True):
        modes = manifest[target_dd.value]["scoring_modes"]
        mode_dd.options = modes
        if modes:
            mode_dd.value = modes[0]
        populate_ligands(trigger_render=trigger_render)

    populate_modes(trigger_render=False)

    target_dd.observe(lambda _: populate_modes(True), names="value")
    mode_dd.observe(lambda _: populate_ligands(True), names="value")
    ligand_dd.observe(render_selected, names="value")
    overlay_cb.observe(render_selected, names="value")
    surface_cb.observe(render_selected, names="value")
    box_cb.observe(render_selected, names="value")

    controls = widgets.VBox(
        [
            widgets.HBox([target_dd, mode_dd]),
            ligand_dd,
            widgets.HBox([overlay_cb, surface_cb, box_cb]),
        ]
    )
    display(controls, out)
    render_selected()
