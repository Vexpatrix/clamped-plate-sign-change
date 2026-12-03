Sign change of first modes on elliptic and stretched clamped plates
Daniel Duncan

From this directory, run:

    python -B replay.py

Dependencies: Python, NumPy, SciPy and python-flint. The reference replay
uses Python 3.14, NumPy 2.5.5, SciPy 1.18.1 and python-flint 0.9.0.
Run with Python assertions enabled. The runner sets the numerical
libraries to one thread.

The fourteen checks cover the compact simplicity ranges, the positive
and sign-changing aspect ranges, both onset windows, the beam and
strip constants, the long-ellipse tests, the seven paired loads in
Table 2 and the witnesses for tensile loads growing quadratically.
Keep buckling-witnesses.json beside the scripts for the bridge checks.
The last line is:

    All clamped plate checks passed.

To regenerate the illustrative coordinates in Figure 1, run:

    python -B figure.py
