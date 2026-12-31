# Building the six flagship papers

[Choose a paper](../README.md#flagship-papers) and open its folder here. The folder name matches the PDF in [papers](../papers). Each paper builds and runs independently. Keep the folder structure intact when copying a paper.

## Compile the manuscript

From the paper’s `source` directory, run XeLaTeX three times to resolve references. Use a TeX installation with the packages listed in `format.tex`. The Source Serif 4 fonts and their SIL Open Font License are in `fonts`. Papers with external figures include the figure PDFs in `figures`.

```sh
xelatex -no-shell-escape -halt-on-error manuscript.tex
xelatex -no-shell-escape -halt-on-error manuscript.tex
xelatex -no-shell-escape -halt-on-error manuscript.tex
```

The output is `manuscript.pdf`. The distributed PDFs have an additional finishing pass for link underlines. Compare page counts and text when checking a local build. Binary checksums apply to the distributed files.

## Reproduce the calculations

Each `proofs` directory contains a guide to the calculations, Python programs, pinned dependencies, reference logs and any associated data tables. From that directory, on a system with Python 3.12, run

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B replay.py run-01
```

Use a fresh output directory for each run. The replay script writes generated files under that directory and compares regenerated CSV tables with the supplied copies. Keep Python assertions enabled. The reference runs used Linux and Python 3.12.14. Small floating-point differences can occur on other systems.

Each supplement explains which checks use exact arithmetic, rigorous bounds or numerical examples. A successful run verifies the specified calculations. The analytical proofs require separate review.

## Check the distributed files

Run `sha256sum -c SHA256SUMS` at the repository root to check all papers, overviews, sources and supplements. The same command inside one paper’s `proofs` directory checks just that supplement.
