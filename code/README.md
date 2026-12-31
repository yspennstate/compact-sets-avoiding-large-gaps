# Code for "How much of a compact set can avoid spanning large gaps?"

`gaps.py` computes, for finite unions of intervals, the average number of gap windows containing a point of the
set and compares it with (2/a) log(D/|T|) (the lemma checked in the section "A finite check"). It prints one line
per example set and stops with an error if the inequality fails. It then writes the three figures of the paper to
`figures/`.

Run from this folder:

    python3 gaps.py > gaps.out

The random examples use a fixed seed (1). No input data is read and no network access is needed.
Tested with Python 3.9.6, NumPy 2.0.2, Matplotlib 3.9.4.

Paper: https://doi.org/10.5281/zenodo.25806795
