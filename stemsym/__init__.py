"""stemsym: the full 3D crystal structure of a 2D material from one top-view STEM image and its formula.

Modules, in the order the method uses them:
    data        downloads and reads the challenge data, one record per crystal
    groups      fixed division of the training crystals into val, fresh, check and train
    fold        cell vectors from the repeat of the image, and the averaged picture of one cell
    prepare     runs fold on a whole dataset file and caches the result
    symmetry    name of a crystal's pattern (space group and Wyckoff positions), and the list of patterns
    patterns    numbers that describe each pattern by its parts, for the network
    model       the network: pattern, size factor k and one height per group of equivalent atoms
    dataset     the prepared data as tensors for the network
    train       trains one network
    render      draws a crystal as the microscope would show it and compares it with the image
    propose     the three best guesses per image
    inplane     sideways fit of the atoms to the image
    heights     MACE on the guesses, the second start of MACE, and the height c of the cell
    relax       MACE relaxation, run by heights as a separate script in the MACE environment
    transfer    heights from the most similar training crystal, for the second start of MACE
    geometry    symmetry orbits and the check for overlapping atoms, used by transfer
    box         predicts the height c of the cell
    guess       the format the steps hand to each other, and the test for a stable guess
    choose      the first stable guess becomes the answer
    build       rebuilds doubtful answers from changed guesses and other placements of the elements
    search      MACE relaxation of the rebuilt crystals, run by build as a separate script in the MACE environment
    submit      writes csv.zip, the file for the leaderboard
    score       the leaderboard's comparison of a predicted and a true crystal
    evaluate    the score of a run, as printed at the end
"""
