"""Quantum CyberShield — team submission
=======================================

BEFORE YOU SUBMIT, PLEASE READ:

1. Rename this file with the name of your team, e.g.  team_qubit_hunters.py.

2. Submit this code TOGETHER WITH:
   - your predictions for the two test sets, in two separate files written by this code (see point 3):
       submission_hidden_a.csv   predictions for data/test_hidden_a.csv (Hidden A)
       submission_hidden_b.csv   predictions for data/test_hidden_b.csv (Hidden B)
   - a presentation of your approach and your results.
   - Presentation: 3 minutes.
   - Questions and answers with the judges: 2 minutes.
   Put ALL of these files (code, submission_hidden_a.csv, submission_hidden_b.csv, presentation,
   requirements.txt) inside one folder named after your team, e.g.  team_qubit_hunters/,
   and submit that folder.

3. This file must run from start to finish and write both prediction files. Each file has exactly
   two columns:
       sample_id,predicted_label
   and one row for every ID of its own test set, with
   predicted_label = 0 (benign), 1 (loud attack) or 2 (stealth attack).

4. Reproducibility: fix your random seeds, list every package you use in requirements.txt,
   and train only on data/train.csv and data/validation.csv.

5. Environment: work in a virtual environment with the library versions from requirements.txt
   (Python 3.10 or newer), so the judges can rerun your code with the same versions.
   From the participant folder:
       python -m venv .venv
       .venv\\Scripts\\activate          (Windows)
       source .venv/bin/activate        (macOS / Linux)
       python -m pip install -r requirements.txt
   If you need another package, install it in the same environment and add it, with its
   version, to requirements.txt.

"""

from pathlib import Path

from train_qiskit_kernel import run_pipeline

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SEED = 42


def main():
    run_pipeline(data_dir=DATA, out_dir=HERE)


if __name__ == "__main__":
    main()
