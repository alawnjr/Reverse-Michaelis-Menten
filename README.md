# Math 336 enzyme kinetics project

The project reconstructs the qualitative high-enzyme phase portrait in
Schnell and Maini's Figure 3(b) and compares product formation in the full
mass-action model, standard Michaelis–Menten model, and reverse QSSA.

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
- [Standard Michaelis–Menten half-time error plot](results/half_time_error.pdf)
- [Standard Michaelis–Menten half-time data for all 42 ratios](results/half_times.csv)
- [Product trajectories for four representative ratios](results/product_trajectories.pdf)
- [Both models' product errors across all ratios](results/product_errors.pdf) and [error data](results/product_errors.csv)

The paper's Figure 3(b) visibly extends past the feasible region for
the initial concentrations in its caption. The reconstruction uses
the stated equations and parameters and shows the trajectory in the
region allowed by substrate conservation.

### Product comparison

The standard QSSA uses the integrated Michaelis–Menten rate law with
\(s(0)=s_0\) and \(p=s_0-s\). The reverse QSSA uses the paper's matched
solutions (29)–(30). These start with free substrate \(s_0\) and zero complex,
then approach the slow solution \(c=s_0\exp(-k_2t)\). Product is reconstructed
from the paper's substrate balance (15), \(p=s_0-s-c\). In the high-enzyme
limit this recovers the paper's leading-order slow product curve,
\(p=s_0[1-\exp(-k_2t)]\).

At each ratio, both product errors are time-weighted RMSE over the same
interval, from startup to the full model's first 95% product conversion.
They are reported as percentages of \(s_0\). In the trajectory panels, the
gray line marks \(p=s_0\). The reverse curve is evaluated throughout the
sweep to show where the approximation fails. The CSV records both regime
indicators, \(s_0/e_0\) and \(k_2/(k_1e_0)\), and flags sampled violations
of concentration bounds or monotonic product formation.

## Report and presentation

- [Four-page report](deliverables/report.pdf)
- [Nine-slide presentation](deliverables/presentation.pdf)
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
