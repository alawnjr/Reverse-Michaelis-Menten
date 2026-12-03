# Math 336 enzyme kinetics project

The project reconstructs the qualitative high-enzyme phase portrait in
Schnell and Maini's Figure 3(b) and runs an original sweep of the
Michaelis–Menten prediction for time to 50% product formation.

## Run the experiment

From the repository root, using Python 3.12 or later:

```sh
project_venv=$(mktemp -d)
python -m venv "$project_venv"
. "$project_venv/bin/activate"
python -m pip install numpy scipy matplotlib
python experiment.py
```

The recorded run used Python 3.12.13, NumPy 2.5.5, SciPy 1.18.1, and
Matplotlib 3.11.2. The script prints numerical checks and writes the
following files. Use the optional output-directory argument to write
them elsewhere.

- [Phase portrait](results/phase_portrait.pdf)
- [Half-time error plot](results/half_time_error.pdf)
- [Half-time data for all 42 ratios](results/half_times.csv)

The paper's Figure 3(b) visibly extends past the feasible region for
the initial concentrations in its caption. The reconstruction uses
the stated equations and parameters and shows the trajectory in the
region allowed by substrate conservation.

## Report and presentation

- [Four-page report](deliverables/report.pdf)
- [Seven-slide presentation](deliverables/presentation.pdf)
- [Speaking notes with a seven-minute pacing guide](deliverables/presentation-notes.pdf)
- [One-page proposal draft](deliverables/proposal.pdf)

Editable LaTeX sources are in [writeup/](writeup/). To rebuild the PDFs
after running the experiment, use pdfLaTeX with Beamer installed. Run
from the repository root.

```sh
build_dir=$(mktemp -d)
for source in report presentation proposal; do
  for pass in 1 2; do
    pdflatex -halt-on-error -output-directory="$build_dir" "writeup/$source.tex" || exit 1
  done
  cp "$build_dir/$source.pdf" "deliverables/$source.pdf"
done
pdflatex -halt-on-error -output-directory="$build_dir" -jobname=presentation-notes \
  '\def\speakingnotes{1}\input{writeup/presentation.tex}' &&
  cp "$build_dir/presentation-notes.pdf" deliverables/presentation-notes.pdf
```
