"""Writes output/csv.zip, the predictions in the format of the AtomGen contributions of the JARVIS leaderboard.

csv.zip holds one file, predictions.csv, with the columns id, target and prediction. A crystal is written as POSCAR
text with its line breaks replaced by the two characters \\n, which is how the leaderboard stores structures and how
its script rebuild.py reads them back. target is the true crystal from the dataset, in the same form. The scorer of the
leaderboard takes the true crystals from its own benchmark file and reads only id and prediction, but every AtomGen
contribution has the target column too.
"""

import zipfile

from stemsym import data, guess


def to_poscar(rec):
    """A crystal (see guess.py) as one line of POSCAR text, with \\n in place of line breaks."""
    from jarvis.core.atoms import Atoms
    from jarvis.io.vasp.inputs import Poscar

    cell = data.cell_matrix(rec["a"], rec["b"], rec["gamma"], rec["c"])
    atoms = Atoms(lattice_mat=cell, coords=rec["frac"], elements=rec["elements"], cartesian=False)
    return Poscar(atoms).to_string().replace("\n", "\\n")


def write(crystals, truth):
    """crystals: the output of choose() or improve(). truth: {id: true crystal} from evaluate.true_crystals().
    Writes output/csv.zip and returns its path."""
    import pandas as pd

    ids = [c["id"] for c in crystals]
    assert len(set(ids)) == len(ids), "one answer per image"
    table = pd.DataFrame(
        {
            "id": ids,
            "target": [to_poscar(truth[i]) for i in ids],
            "prediction": [to_poscar(c["rec"]) for c in crystals],
        }
    )
    guess.OUTPUT.mkdir(exist_ok=True)
    path = guess.OUTPUT / "csv.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("predictions.csv", table.to_csv(index=False))
    print(f"wrote output/csv.zip with {len(table)} crystals", flush=True)
    return path
