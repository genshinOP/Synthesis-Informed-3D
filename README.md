# Synthesis-Informed 3D Catalyst Structure Generation

This repository contains Python scripts for the automated construction of initial 3D structures of chiral transition-metal catalysts. The workflow combines modular SMILES-based assembly with family-specific geometric and stereochemical screening to generate catalyst structures in predefined configurations.

Two structure-generation scripts are included:

- `Spiro.py` — spiro-based catalyst structures, including SpiroPAP-like systems.
- `ferrocene.py` — ferrocene-containing catalyst structures, including `f-phamidol` and `NNP` pincer systems.

The generated structures are intended as **initial 3D structures** for subsequent geometry optimization, structural analysis, or catalyst-space construction.

## Features

The current workflow includes:

- modular catalyst construction from user-provided SMILES libraries;
- RDKit-based 3D embedding;
- family-specific geometric and stereochemical screening;
- repeated re-embedding when a generated structure does not satisfy the structural criteria;
- predefined coordination constraints for selected catalyst families;
- generation of alternative orientations for selected sp3-like donor centers;
- explicit treatment of spiro chirality and ferrocene planar chirality;
- temporary compact representation and reconstruction of bulky adamantyl (`Ad`) substituents;
- reconstruction of ferrocene (`Cp2Fe`) fragments from predefined 3D coordinates;
- steric-clash checking after large-fragment reconstruction;
- output in both `.xyz` and `.mol` formats.

## Requirements

The scripts were developed and tested using:

```text
Python 3.9.18
NumPy 1.26.2
RDKit 2023.03.3
```

The tested Python/RDKit environment was installed from `conda-forge` on 64-bit Windows.

A matching Conda environment can be created with:

```bash
conda create -n catalyst3d -c conda-forge python=3.9.18 numpy=1.26.2 rdkit=2023.03.3
conda activate catalyst3d
```

If the provided `environment.yml` file is available, the environment can alternatively be created with:

```bash
conda env create -f environment.yml
conda activate catalyst3d
```

## Input Files

The scripts read molecular modules from plain-text files. Each non-empty line should contain a SMILES string followed by a module identifier:

```text
<SMILES> <module_id>
```

For example:

```text
O=P(C1=CC=CC=C1)C2=CC=CC=C2 3
```

Some module entries use the custom token `[Ad]` to represent an adamantyl substituent. The full adamantyl fragment is reconstructed during 3D structure generation.

### Spiro catalyst modules

Depending on the selected framework, `Spiro.py` requires one phosphorus-side module file and one heteroatom-containing module file.

```text
spiro_4atom_sp2_NP.txt
spiro_4atom_sp2_P.txt
spiro_4atom_sp3_NPS.txt
spiro_4atom_sp3_P.txt

spiro_5atom_sp2_NP.txt
spiro_5atom_sp2_P.txt
spiro_5atom_sp3_NPS.txt
spiro_5atom_sp3_P.txt

spiro_6atom_sp2_NP.txt
spiro_6atom_sp2_P.txt
spiro_6atom_sp3_NPS.txt
spiro_6atom_sp3_P.txt
```

The 4- and 5-atom libraries contain the larger module sets used for catalyst-space exploration. The 6-atom files are retained mainly as representative examples of the corresponding framework branches.

### Ferrocene-containing catalyst modules

For `f-phamidol`:

```text
f-phamidol_M1.txt
f-phamidol_M2.txt
f-phamidol_M5.txt
```

For `NNP`:

```text
NNP_Aminophosphine.txt
NNP_Aldehyde.txt
```

The current `f-phamidol` and `NNP` module files contain representative examples for demonstrating the corresponding generation workflows.

## Working Directory

The directory supplied through `--output` is used as the **working directory**.

The required module `.txt` files should be placed in this directory before execution. The program changes to this directory, reads the required module files, and creates the generated structures under:

```text
path/to/workdir/
├── xyz/
└── mol/
```

This design allows a user to prepare a specific module set in any directory and generate the corresponding catalyst structures directly in the same location.

## Usage

Both scripts provide command-line interfaces through `argparse`.

### Spiro-based catalysts

General syntax:

```bash
python path/to/Spiro.py --framework FRAMEWORK --chirality R_OR_S --output path/to/workdir
```

Supported framework labels:

```text
spiro_4atom_sp3NPS
spiro_5atom_sp3NPS
spiro_6atom_sp3NPS
spiro_4atom_sp2NP
spiro_5atom_sp2NP
spiro_6atom_sp2NP
```

Example:

```bash
python path/to/Spiro.py --framework spiro_4atom_sp2NP --chirality R --output path/to/workdir
```

Additional examples:

```bash
python path/to/Spiro.py --framework spiro_6atom_sp3NPS --chirality R --output path/to/workdir

python path/to/Spiro.py --framework spiro_6atom_sp2NP --chirality R --output path/to/workdir

python path/to/Spiro.py --framework spiro_6atom_sp2NP --chirality S --output path/to/workdir
```

### Ferrocene-containing catalysts

General syntax:

```bash
python path/to/ferrocene.py --framework FAMILY --planar R_OR_S --output path/to/workdir
```

Supported catalyst families:

```text
f-phamidol
NNP
```

Examples:

```bash
python path/to/ferrocene.py --framework f-phamidol --output path/to/workdir
```

```bash
python path/to/ferrocene.py --framework NNP --output path/to/workdir
```

The default ferrocene planar-chirality setting is:

```text
S
```

The alternative orientation can be requested explicitly:

```bash
python path/to/ferrocene.py --framework NNP --planar R --output path/to/workdir
```

## Output

Generated structures are written under the working directory specified by `--output`.

For a spiro catalyst, the structure is approximately:

```text
path/to/workdir/
├── xyz/
│   └── <chirality-framework>/
│       └── *.xyz
├── mol/
│   └── <chirality-framework>/
│       └── *.mol
└── spiro_final_smiles.txt
```

For `f-phamidol` and `NNP`, additional subdirectories are created according to the corresponding module identifiers:

```text
path/to/workdir/
├── xyz/
│   ├── f-phamidol/
│   └── NNP/
├── mol/
│   ├── f-phamidol/
│   └── NNP/
├── f-phamidol_final_smiles.txt
└── NNP_final_smiles.txt
```

The exact hierarchy depends on the selected catalyst family and module identifiers.

The generated `.xyz` and `.mol` files are **initial structures**. Quantum-chemical geometry optimization is not performed by these two scripts.

## Method Overview

### `Spiro.py`

`Spiro.py` first combines the selected P-side and NP/NPS-side modules with a predefined spiro catalyst framework. RDKit is then used to generate an initial 3D structure with predefined coordinate constraints around the metal-coordination core.

Generated structures are screened using family-specific criteria including:

- coordination geometry;
- spiro chirality;
- selected donor-metal-donor angles;
- key dihedral angles;
- selected intramolecular distances.

Structures that fail the criteria are re-embedded. For selected sp3-like donor centers with nonequivalent substituents, two alternative conformational orientations can be generated.

### `ferrocene.py`

`ferrocene.py` first assembles the non-ferrocene ligand framework from family-specific modules and generates its initial 3D geometry with RDKit.

The workflow then applies catalyst-family-specific screening and reconstructs the ferrocene fragment from predefined `Cp2Fe` coordinates. The template can be mirrored to generate the alternative planar-chiral orientation.

After reconstruction, steric-clash checking is used to reject unsuitable structures and trigger re-embedding when necessary.

## Bulky-Group Reconstruction

Adamantyl-containing structures use a temporary compact representation during the initial RDKit embedding stage.

After the structure satisfies the relevant screening criteria, the full adamantyl fragment is reconstructed from predefined 3D coordinates and aligned with the corresponding attachment direction.

This strategy is used to reduce embedding difficulties for highly congested structures.

## Notes

- Structural screening rules are catalyst-family-specific and are intended to retain structures consistent with the target catalyst configuration.
- The generated structures should normally be subjected to further geometry optimization before quantitative structural or energetic analysis.
- Because RDKit embedding contains stochastic components during re-embedding, exact intermediate embedding attempts may differ between runs.

## Citation

If you use this code in published work, please cite the accompanying article:

```text
[To be added after publication]
```

## License

This project is released under the MIT License. See the `LICENSE` file for details.
