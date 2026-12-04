# Sign change of first modes on elliptic and stretched clamped plates

**Daniel Duncan** · Independent Researcher · ORCID [0009-0007-4983-5980](https://orcid.org/0009-0007-4983-5980) · [Research website](https://danielduncanresearch.com/)

[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24800351.svg)](https://doi.org/10.5281/zenodo.24800351) · [CC BY 4.0](LICENSE)

**Keywords** · Clamped plate, Buckling, Sign change, Ellipse, Tension, Strip spectrum, Biharmonic operator, First eigenfunction, Nodal lines, Spectral theory, Bernstein polynomials

[Paper (PDF)](clamped-plate-sign-change.pdf) · [LaTeX source](clamped-plate-sign-change.tex) · [Verification files](anc/README.txt)

## Abstract

The first vibrating mode of a clamped ellipse is simple at every aspect ratio. It is positive up to a unique critical ratio, enclosed in [3.4709171836579, 3.4709171837415], and changes sign at every larger ratio. The buckling mode has the same sign dichotomy, with critical ratio in [2.0466244449267, 2.0466244450124]. At either transition the second normal derivative first vanishes at the two long-axis tips. For a class of domains with interval cross-sections, horizontal stretching forces sign change at every fixed tension or compression and at the first buckling load. The same sign test works over a growing interval of tensile loads. On ellipses it gives sign change at load 31a<sup>2</sup>/100 for aspect ratios a ≥ 10<sup>4</sup>. The proofs use polynomial residuals near the transitions and clamped test functions on long domains. I also give seven tension comparisons and an exact formula for the change of minimizing frequency on the strip.

## Main results

**Theorem 1 (Ellipses).** The first vibrating eigenvalue is simple for all a ≥ 1. The first buckling load is simple for 1 ≤ a ≤ 3. Each first mode has a unique sign transition.

| Problem | Lower bound for critical aspect ratio | Upper bound |
| --- | ---: | ---: |
| Vibration | 3.4709171836579 | 3.4709171837415 |
| Buckling | 2.0466244449267 | 2.0466244450124 |

At the critical ratio the oriented mode remains positive in the open ellipse, and its second normal derivative first vanishes at the two long-axis tips. At larger ratios every nonzero real first mode takes both signs.

**Theorem 2 (Stretched domains).** For the stated class of domains with interval cross-sections, sufficient horizontal stretching forces sign change uniformly over each compact interval of fixed real loads. It also forces sign change at the first buckling load and for 0 ≤ τ ≤ σa<sup>2</sup> with a domain-dependent σ &gt; 0.

**Proposition 2 (Strip).** Write p = −τ for compression and C<sub>*</sub> = q<sub>*</sub><sup>2</sup> − k<sub>*</sub><sup>2</sup>, where k<sub>*</sub> tanh k<sub>*</sub> = 1 and q<sub>*</sub> tan q<sub>*</sub> = −1 with π/2 &lt; q<sub>*</sub> &lt; π. The minimizing longitudinal frequency has modulus zero for p ≤ C<sub>*</sub> and squared modulus (p − C<sub>*</sub>)/2 for p &gt; C<sub>*</sub>.

**Proposition 1 (Load comparisons).** The first eigenvalue is simple through each interval. The lower endpoint has a sign-changing first mode. At the upper endpoint the first mode has an orientation with a strictly positive weighted quotient on the closed ellipse.

| Aspect ratio | Sign-changing load | Strictly positive load |
| --- | ---: | ---: |
| 2.1 | −9.8689640 | −9.8689632 |
| 2.5 | −6.4868993 | −6.4868985 |
| 3 | −3.0015850 | −3.0015842 |
| 4 | 3.3204796 | 3.3204804 |
| 5 | 9.9195479 | 9.9195487 |
| 6 | 17.3040564 | 17.3040604 |
| 8 | 35.1256200 | 35.1256400 |

**Theorem 3 (Quadratic tensile load).** For aspect ratios a ≥ 10<sup>4</sup>, every nonzero real first mode takes both signs at τ = 31a<sup>2</sup>/100 and on an open interval of loads containing that value.

## Reproducing the verification

The packaged run used Python 3.14.2, NumPy 2.5.5, SciPy 1.18.1, and python-flint 0.9.0. Run with Python assertions enabled.

~~~sh
python -m pip install numpy==2.5.5 scipy==1.18.1 python-flint==0.9.0
cd anc
python -B replay.py
~~~

The runner uses one numerical thread, executes fourteen checks, and ends with `All clamped plate checks passed.` To regenerate the illustrative curve samples for Figure 1, run `python -B figure.py` from the same directory.

## Repository contents

| File | Contents |
| --- | --- |
| [clamped-plate-sign-change.pdf](clamped-plate-sign-change.pdf) · [clamped-plate-sign-change.tex](clamped-plate-sign-change.tex) | Manuscript and complete LaTeX source |
| [anc/replay.py](anc/replay.py) · [anc/README.txt](anc/README.txt) | Complete proof replay and instructions |
| [anc/check_continuation.py](anc/check_continuation.py) · [anc/check_onset.py](anc/check_onset.py) | Compact sign ranges and both critical windows |
| [anc/check_simplicity.py](anc/check_simplicity.py) · [anc/check_points.py](anc/check_points.py) | Spectral gaps and the aspect and load endpoints |
| [anc/buckling-witnesses.json](anc/buckling-witnesses.json) | Rational polynomial inputs for the buckling bridge |
| [anc/witness.py](anc/witness.py) · [anc/small_load.py](anc/small_load.py) | Checks for the two quadratic tensile-load arguments |
| [anc/figure.py](anc/figure.py) | Samples for the illustrative first-mode profiles |

## Citation

Cite the [Zenodo version of the manuscript](https://doi.org/10.5281/zenodo.24800351). The manuscript and verification files are covered by [CC BY 4.0](LICENSE).

~~~bibtex
@misc{duncan2026clampedplatesignchange,
  author       = {Duncan, Daniel},
  title        = {{Sign change of first modes on elliptic and stretched clamped plates}},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24800351},
  url          = {https://doi.org/10.5281/zenodo.24800351},
  keywords     = {Clamped plate, Buckling, Sign change, Ellipse, Tension, Strip spectrum, Biharmonic operator, First eigenfunction, Nodal lines, Spectral theory, Bernstein polynomials},
  copyright    = {Creative Commons Attribution 4.0 International}
}
~~~

## Related work by the author

- [Parity changes of the first mode of a strictly convex clamped plate](https://github.com/Vexpatrix/clamped-plate-parity)
- [The first clamped mode of a Pascal limaçon](https://github.com/Vexpatrix/limacon-ground-state)
- [The magnetic Neumann disk under deformation](https://github.com/Vexpatrix/magnetic-reverse-fk)
