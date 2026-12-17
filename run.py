"""The whole method for one group of images: image + formula -> crystal structure -> files for the leaderboard.

    python run.py NAME --networks seed0 seed1 seed2 seed3 seed4 --group test    the 352 test images
    python run.py NAME --networks seed0 seed1 seed2 seed3 seed4                 the 300 validation crystals

--no-mace runs without MACE, which also skips the rebuilding of doubtful answers. Everything is written to output/:
NAME_proposed.pkl, NAME_heights.pkl and NAME_crystals.pkl after each stage (see stemsym/guess.py for their contents),
and csv.zip, the file for the leaderboard (see stemsym/submit.py). The score is printed at the end.
"""

import argparse

import torch

from stemsym import guess
from stemsym.build import improve
from stemsym.choose import choose
from stemsym.evaluate import measure, report, true_crystals
from stemsym.heights import improve_heights
from stemsym.propose import propose
from stemsym.submit import write

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="name of this run, used for the saved stages in output/")
    ap.add_argument("--networks", nargs="+", required=True, help="trained networks in networks/, averaged")
    ap.add_argument("--group", default="val", choices=["val", "fresh", "test"], help="which images to predict")
    ap.add_argument("--no-mace", action="store_true", help="skip MACE and the rebuilding step")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # The true crystals are used only for the files and the score, never for the prediction.
    truth = true_crystals("test" if a.group == "test" else "train")

    # 1. Cell from the image, averaged cell, and three guesses of the network per image.
    images = propose(a.networks, a.group, device=device)
    guess.save(images, f"{a.name}_proposed")

    # 2. Sideways fit to the image, MACE (two starts), height of the cell.
    images = improve_heights(images, use_mace=not a.no_mace, device=device)
    guess.save(images, f"{a.name}_heights")

    # 3. The first stable guess is the answer. 4. Doubtful answers are rebuilt. For the test images all training
    #    crystals may serve as templates, for the other groups only those the networks were trained on.
    crystals = choose(images)
    if not a.no_mace:
        crystals = improve(images, crystals, held_out=() if a.group == "test" else None)
    guess.save(crystals, f"{a.name}_crystals")

    # 5. The file for the leaderboard, and the score with the matcher of the leaderboard.
    write(crystals, truth)
    report(a.name, measure(crystals, truth)[0])
