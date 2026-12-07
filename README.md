# TC-LRIT pipeline

These files are a collection of scripts and figures used in Paper One for the TC-LRIT theory.

Code and outputs behind the TC-LRIT papers I–IV (Robert Miles). Every number, table and figure in TC-LRIT I is
produced by a script in `paper1/` (figures in `figures/`); `MANIFEST.md` maps each result to its script and command.

## Reproduce TC-LRIT I

```sh
git clone https://github.com/rmiles43/tc-lrit-pipeline && cd tc-lrit-pipeline
pip install -r requirements.txt        # or: conda env create -f environment.yml
./setup_paths.sh                       # builds the working layout in .work/ from the repository alone
python3 paper1/reproduce.py -j 4       # reruns every Paper I script and figure and compares with the committed copies
```

`reproduce.py` reruns 65 scripts (71 text outputs, 7 figures; about 25 minutes with 4 workers) and writes
`paper1/reproduce.report`. Text outputs are compared byte for byte and figures pixel by pixel; its exit status is the
number of outputs that differ. Environment: Python 3.13, numpy 2.5.3, scipy 1.18.1, matplotlib 3.11.2.

The patched-CLASS Planck + DESI check (`paper1/ini/`, `Paper1_Planck_fit_v3.ipynb`) needs CLASS, Cobaya and the Planck
likelihoods, which are not installed by `requirements.txt`; it is optional and not part of the reproduction above.

## Licence

MIT; see `LICENSE`.
