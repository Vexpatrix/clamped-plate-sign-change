"""Run the proof checks for the merged clamped plate manuscript."""

import os
from pathlib import Path
import subprocess
import sys


CHECKS = (
    ("Quadratic tensile intervals", "small_load.py"),
    ("Sign witness at the load 31 a^2 / 100", "witness.py"),
    ("Compact spectral gaps", "check_simplicity.py"),
    ("Beam bounds and long-ellipse gap", "beam.py"),
    ("Buckling positivity", "check_continuation.py", "buck-positive", "20", "9"),
    ("Vibration positivity", "check_continuation.py", "plate-positive", "23", "10"),
    ("Buckling sign change", "check_continuation.py", "buck-negative", "20", "9"),
    ("Vibration sign change", "check_continuation.py", "plate-negative", "22", "10"),
    ("Transversality and tip minima", "check_onset.py"),
    ("Long-ellipse trial bounds and vibrating sign test", "ellipse_tails.py"),
    ("Buckling bridge", "buckling_bridge.py"),
    ("Long-ellipse buckling sign test", "buckling_tail.py"),
    ("Aspect and tension endpoints", "check_points.py", "22", "2.0466244449267",
     "2.0466244450124", "3.4709171836579", "3.4709171837415",
     "2.1", "2.5", "3", "4", "5", "6"),
    ("Tension endpoints at aspect eight", "check_points.py", "31", "8"),
)


if __name__ == "__main__":
    env = {**os.environ, "OMP_NUM_THREADS":"1", "OPENBLAS_NUM_THREADS":"1",
           "MKL_NUM_THREADS":"1"}
    directory = Path(__file__).resolve().parent
    for title, *command in CHECKS:
        print(f"\n{title}",flush=True)
        subprocess.run([sys.executable,"-B",*command],cwd=directory,env=env,check=True)
    print("\nAll clamped plate checks passed.",flush=True)
