# Reconstructing the Full 3D Atomic Structure of 2D Materials from a Single Top-View STEM Image

Felipe Hawthorne, Aszad Hossain Akib, Natan Moreira Regis, Danilo Neves Silveira, Gabriel Reynald Da Silva

Entry for challenge 2.8 of Mic-Hackathon 3, "Atomic structure from STEM images". Our predictions for the 352 test images are in `csv.zip`, and `summary.pdf` is the two-page summary.

## Problem

Each example of the [challenge dataset](https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem) is a simulated STEM image of a two-dimensional material from C2DB, 256 x 256 pixels at 0.05 Å per pixel, together with its chemical formula. The task is to predict the full crystal structure, which means the cell, the element of every atom and its three coordinates. The image is taken from above, so it shows where the atoms sit in the plane but not how high they sit. There are 3,155 training images and 352 test images. The targets are a mean absolute error (MAE) below 0.3 Å for the lattice parameter a and a root-mean-square distance (RMSD) below 0.1 Å between predicted and true atomic structures.

## Approach

A crystal repeats, so the first step reads the cell from the image. The image is compared with shifted copies of itself, and the shifts at which it matches give the two cell vectors. All copies of the cell are then averaged into one picture of 64 x 64 pixels, which removes most of the noise.

The training crystals follow about 200 patterns, each given by a space group and the Wyckoff positions of its atoms, with the elements replaced by their order in electronegativity. MoS2 and WSe2, for example, share one pattern. A convolutional network looks at the averaged cell, the cell vectors and the formula. It picks the pattern and gives one height for each group of atoms that the symmetry makes equal. These heights are the only coordinates the image cannot give. We keep the three most likely patterns, fill them with the elements of the formula, draw each one as the microscope would show it and compare the drawing with the image.

The heights then go to MACE. MACE is a neural network trained on quantum-mechanical (DFT) calculations of many materials. It gives the energy of any arrangement of atoms and the force on each atom, so it can move the atoms of a guess until they rest. We use two of its pretrained models, `mace-matpes-pbe-0` for crystals that contain one of Co, Cr, Fe, Mn, Mo, Ni, V or W together with O or F, and `medium-omat-0` for all others. The cell stays fixed and the symmetry is kept. MACE can stop in the wrong minimum, so it starts a second time from the heights of the most similar training crystal of the same pattern, and the lower energy is kept. A guess is stable when MACE comes to rest and no atom moved more than 0.5 Å. The first stable guess becomes the answer. The height c of the cell, the layer plus the empty space above it, is predicted by decision trees trained on the training crystals.

Some answers stay doubtful, because no guess is stable or because the drawing fits the image below 0.95. For these we build new crystals, from small changes of the guesses and from other placements of the elements on known patterns, and MACE relaxes each one. A new crystal replaces the answer only if its energy is lower by 0.3 eV per atom, or if it fits the image better by 0.05 at an energy at most 0.02 eV per atom higher. The true structure is never used at prediction time.

## Results

The scores below come from the comparison of the JARVIS leaderboard, pymatgen's `StructureMatcher` with `stol=0.5`, `angle_tol=10` and `ltol=0.3`. It gives an RMSD only for the structures it can match, so the number of matched structures stands next to it.

| Crystals | Matched | MAE of a | Mean RMSD | Median RMSD | RMSD below 0.1 Å |
|---|---|---|---|---|---|
| 352 test images, five networks | 338 | 0.023 Å | 0.066 Å | 0.026 Å | 86.9% |
| 593 held-out training crystals (`check`), one network | 573 | 0.046 Å | 0.054 Å | 0.022 Å | 87.9% |
| 300 validation crystals (`val`), five networks | 292 | 0.013 Å | 0.061 Å | 0.023 Å | 89.0% |
| challenge target | | below 0.3 Å | below 0.1 Å | | |

The test images were run once, after the method was frozen, and scored against the structures in the test file of the dataset. The training crystals were divided by a hash of their id into `val` (300), `fresh` (313), `check` (593) and the remaining 1,949. The network that predicts `check` never saw these crystals. The rules of the method were fixed before `check` was run, but its last two steps, the second MACE start and the rebuilding of doubtful answers, were kept because of their gain on this group. On `check`, the first guess of the network brings 456 of 593 crystals to an RMSD below 0.1 Å. MACE raises this to 510, the second start alone to 515, the rebuilding alone to 517 and both together to 521. The validation crystals guided the development, so their numbers are optimistic.

Patterns seen at most five times in training remain the weak point, with 38 of the 58 such crystals in `check` at an RMSD below 0.1 Å. Of the other 52 misses, the method marks only 8 as doubtful, so the rebuilding never sees the other 44.

## The file csv.zip

`csv.zip` holds one file, `predictions.csv`, in the format of the AtomGen contributions of the JARVIS leaderboard. Its columns are `id`, `target` and `prediction`, and each crystal is written as POSCAR text with `\n` in place of its line breaks. Read back and scored the way the leaderboard script `rebuild.py` does it, the file gives 338 matched crystals of 352 and a mean of 0.0174. This number is the RMSD divided by the cube root of the volume per atom, which is how pymatgen reports it.

## Run it

The network and MACE need different package versions, so there are two conda environments.

```bash
conda env create -f environment.yml
conda env create -f environment_mace.yml
conda activate stemsym
export STEMSYM_MLIP_PYTHON=$(conda run -n stemsym_mace which python)
```

The first run downloads the challenge data (125 MB) into `data_cache/` and keeps a cache of about 300 MB there. MACE downloads its two models on first use. The networks in `networks/` were trained with these commands, each in 8 to 12 minutes on a laptop GPU.

```bash
for s in 0 1 2 3 4; do python -m stemsym.train --out seed$s --seed $s --held-out val; done    # five networks, without val
python -m stemsym.train --out check0 --held-out check                                         # one network, without check
```

The method then runs with

```bash
python run.py my_test --networks seed0 seed1 seed2 seed3 seed4 --group test    # the 352 test images
python run.py my_val  --networks seed0 seed1 seed2 seed3 seed4                 # the 300 validation crystals
python held_out.py check0                                                      # the 593 crystals of check
```

Each command prints the score and writes its files to `output/`, the test run also `output/csv.zip`. The test run took 31 minutes on a laptop with a GPU, most of it in MACE. `--no-mace` skips MACE and the rebuilding.

## Code

`run.py` runs the method in order and names the module of every step. The package `stemsym/` holds one module per step.

| Module | Step |
|---|---|
| `data.py`, `groups.py`, `prepare.py` | reading the dataset, the groups of training crystals, the cache of averaged cells |
| `fold.py` | cell vectors from the image and the averaged cell |
| `symmetry.py`, `patterns.py` | the pattern of a crystal and the list of patterns |
| `model.py`, `dataset.py`, `train.py` | the network and its training |
| `render.py`, `propose.py` | drawing a crystal as the microscope shows it, and the three guesses |
| `inplane.py` | sideways fit of the atoms to the image |
| `heights.py`, `relax.py`, `transfer.py`, `geometry.py` | MACE, and its second start from a similar training crystal |
| `box.py` | the height c of the cell |
| `choose.py`, `guess.py` | the choice of the answer |
| `build.py`, `search.py` | rebuilding doubtful answers |
| `submit.py`, `score.py`, `evaluate.py` | `csv.zip` and the score |

`relax.py` and `search.py` run in the MACE environment. Every module starts with a description of what it does.

## References

The dataset and the challenge are by Kamal Choudhary. The structures come from C2DB (Haastrup et al., 2D Materials 5, 042002, 2018). MACE is by Batatia et al. (arXiv:2206.07697), and its models `medium-omat-0` and `mace-matpes-pbe-0` are trained on the OMat24 (arXiv:2410.12771) and MatPES (arXiv:2503.04070) datasets. They are distributed under the Academic Software License, which their users accept when MACE downloads them. The comparison of structures uses pymatgen (Ong et al., Computational Materials Science 68, 314, 2013) as in the JARVIS leaderboard (Choudhary et al., npj Computational Materials 10, 93, 2024). The code also uses spglib, ASE, jarvis-tools, PyTorch and scikit-learn. Our code is under the MIT license.
