# *Hunteria umbellata* Seed Extract — Multi-Target Molecular Docking Pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ogbonnachijioke/hunteria-umbellata-docking/blob/main/notebooks/Hunteria_umbellata_Vina_Docking.ipynb)

Reproducible structure-based molecular docking of the **14 GC-MS-identified compounds** from the methanolic seed extract of *Hunteria umbellata* (Chijioke, Akoh & Okoro, 2025, *AJRIMPS* 14(4):164–174) against **seven anti-ulcer and antibacterial protein targets** using **AutoDock Vina v1.2.7**, **Meeko**, **RDKit**, **sPyRMSD**, **ProLIF**, and **py3Dmol**.

## Key Features
- **Audited 14-compound library (`data/ligands_14.csv`):** Resolves neral/geranial (Peaks 1–2), corrects Peak 5 OCR corruption (`3,8,11-trioxatetracyclo[4.4.1.0(2,4).0(7,9)]undecane`), completes Peak 11 (`methyl 16-methylheptadecanoate`), deduplicates Peaks 13–14 (oleic acid + *trans*-elaidic acid sensitivity control), and assigns compartment-matched protonation states (acidic gastric lumen vs. pH 7.4).
- **7 Curated RCSB PDB Targets (`config/targets.json`):** Gastric H+,K+-ATPase (`5YLU`), COX-2 (`5IKR`), MMP-9 (`4XCT`, with **AutoDock4Zn** `TZ` pseudo-atom maps), *H. pylori* urease (`6ZJA`, catalytic A/B heterodimer with `KCX219`, documented `NI->Zn` surrogate, and **AutoDock4** electrostatic maps), *S. aureus* GyrB (`3TTZ`), *E. coli* GyrB (`4DUH`), and *S. aureus* AgrA (`4G4K`).
- **Validation-First Execution:** In-place symmetry-corrected redocking RMSD (`sPyRMSD`, `minimize=False`), multi-seed docking (`42, 137, 2026`), Ligand Efficiency (`LE`), ProLIF interaction profiling, and interactive 3D `py3Dmol` exploration.

## Quick Start (Google Colab — No Local Setup Required)
1. Click the **Open in Colab** badge above (after replacing `YOUR_USERNAME` in this README with your GitHub username).
2. In **Cell 1**, type your GitHub username in the form box on the right and click the Play icon.
3. Run Cells 2 through 9 in order. Leave `FAST_MODE` checked for a quick test run, then uncheck it for the full 3-seed publication campaign.

## Quick Start (Local)
```bash
sudo apt-get install -y openbabel autogrid
pip install -r requirements.txt
python -m src.prep_ligands
python -m src.prep_receptors
python scripts/build_notebook.py
```

## Citation
- Chijioke, O., Akoh, O. U., & Okoro, T. A. (2025). GC-MS Profiling, Acute Toxicity and Anti-Ulcer Activity of the Methanolic Seed Extract of *Hunteria umbellata*. *Asian Journal of Research in Medical and Pharmaceutical Sciences*, 14(4), 164–174. https://doi.org/10.9734/ajrimps/2025/v14i4356
- Eberhardt, J., Santos-Martins, D., Tillack, A. F., & Forli, S. (2021). AutoDock Vina 1.2.0: New Docking Methods, Expanded Force Field, and Python Bindings. *J. Chem. Inf. Model.*, 61(8), 3891–3898.
