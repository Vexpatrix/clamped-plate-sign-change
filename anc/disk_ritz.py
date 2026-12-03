"""Independent clamped-disk Ritz basis and strong residual calculations.

All integrals are taken with area measure divided by pi. Coordinates on
the physical ellipse are (a*x, y). The orthogonal polynomials are built by
slicing in y, with weight (1-x*x-y*y)**4. No project data are read.
"""

from functools import cache
from math import comb, factorial
from time import perf_counter

from flint import arb, arb_mat, ctx, fmpq
import numpy as np
from scipy.linalg import eigh


@cache
def moment(i, j, weight=0):
    """Integral of x**(2*i) y**(2*j) (1-r*r)**weight over the disk / pi."""
    return (
        fmpq(comb(2 * i, i) * comb(2 * j, j), 4 ** (i + j))
        * fmpq(factorial(i) * factorial(j) * factorial(weight), factorial(i + j + weight + 1))
    )


@cache
def jacobi(n, alpha):
    """Coefficients of a monic symmetric Jacobi polynomial."""
    if n == 0:
        return (fmpq(1),)
    if n == 1:
        return (fmpq(0), fmpq(1))
    prev, prevprev = jacobi(n - 1, alpha), jacobi(n - 2, alpha)
    k = n - 1
    recurrence = k * (k + 2 * alpha) / ((2 * k + 2 * alpha - 1) * (2 * k + 2 * alpha + 1))
    result = [fmpq(0), *prev]
    for i, coeff in enumerate(prevprev):
        result[i] -= recurrence * coeff
    return tuple(result)


def derivative_matrix(in_powers, out_powers, dx, dy):
    out_index = {p: i for i, p in enumerate(out_powers)}
    matrix = arb_mat(len(out_powers), len(in_powers))
    for col, (x, y) in enumerate(in_powers):
        if x >= dx and y >= dy:
            matrix[out_index[x - dx, y - dy], col] = (
                factorial(x) // factorial(x - dx) * (factorial(y) // factorial(y - dy))
            )
    return matrix


def gram(powers, weight=0):
    return arb_mat([
        [arb(moment((i+k)//2, (j+l)//2, weight)) for k,l in powers]
        for i,j in powers
    ])


def floats(mat):
    return np.array(mat.tolist(), dtype=float)


class DiskBasis:
    def __init__(self, degree, parity=(0, 0), max_y=None):
        px, py = parity
        max_y = degree if max_y is None else max_y
        self.powers = [
            (2*i+px, 2*j+py)
            for d in range(degree + 1) for i in range(d + 1) for j in (d-i,)
            if j <= max_y
        ]
        full = [
            (2*i+px, 2*j+py)
            for d in range(degree + 3) for i in range(d + 1) for j in (d-i,)
            if j <= max_y+2
        ]
        q_squared = {(0,0):1, (2,0):-2, (0,2):-2, (4,0):1, (2,2):2, (0,4):1}
        weighted = gram(self.powers, 4)
        reduced = arb_mat(len(self.powers), len(self.powers))
        expand = arb_mat(len(full), len(self.powers))
        full_index = {p: i for i, p in enumerate(full)}
        tip = []
        for col, (i,j) in enumerate(self.powers):
            x_poly = jacobi(i, fmpq(2*j+9, 2))
            y_poly = jacobi(j, fmpq(4))
            poly = {}
            for yi, yc in enumerate(y_poly):
                if yc == 0:
                    continue
                k = (j-yi)//2
                for xi, xc in enumerate(x_poly):
                    if xc:
                        for l in range(k+1):
                            power = (xi+2*l, yi)
                            poly[power] = poly.get(power, 0) + xc*yc*comb(k,l)*(-1)**l
            raw = arb_mat([[arb(poly.get(p, 0))] for p in self.powers])
            norm = (raw.transpose()*weighted*raw)[0,0].sqrt()
            tip.append(arb(sum(x_poly))/norm if j == 0 else arb(0))
            for row, (x,y) in enumerate(self.powers):
                if (x,y) in poly:
                    value = arb(poly[x,y])/norm
                    reduced[row,col] = value
                    for (k,l), factor in q_squared.items():
                        index = (full_index[x+k,y+l], col)
                        expand[index] = expand[index] + factor*value
        self.reduced = reduced
        self.expand = expand
        self.gram = gram(full)
        deriv = {}
        for dx,dy in ((2,0),(0,2),(4,0),(2,2),(0,4)):
            deriv[dx,dy] = derivative_matrix(full, full, dx,dy)*expand
        self.xx, self.yy = deriv[2,0], deriv[0,2]
        self.xxxx, self.xxyy, self.yyyy = deriv[4,0], deriv[2,2], deriv[0,4]

        # Project the differentiated basis through the exact mass inner product.
        project = expand.transpose()*self.gram
        self.mass = project * expand
        self.first = [-(project*self.xx), -(project*self.yy)]
        self.second = [project*self.xxxx, 2*(project*self.xxyy), project*self.yyyy]
        self.float_first = list(map(floats, self.first))
        self.float_second = list(map(floats, self.second))
        self.tip = np.array(tip, dtype=float)

    def approx(self, a, tension):
        b = 1/float(a)**2
        g = b*self.float_first[0]+self.float_first[1]
        k = b*b*self.float_second[0]+b*self.float_second[1]+self.float_second[2]
        if tension is None:
            return eigh(k, g, subset_by_index=(0,1))
        return eigh(k+float(tension)*g, subset_by_index=(0,1))

    def trial_vector(self, a, tension, index=0):
        """Return a polynomial trial, a quotient, and a certified L2 residual."""
        ev, eigenvectors = self.approx(a, tension)
        vec = arb_mat([[arb(v)] for v in eigenvectors[:,index]])
        b = arb(a)**-2
        g = b*self.first[0]+self.first[1]
        k = b*b*self.second[0]+b*self.second[1]+self.second[2]
        if tension is None:
            op = k
            mass = g
        else:
            op = k+arb(tension)*g
            mass = self.mass
        # The shift sits well away from the eigenvalue and is fixed during
        # inverse iteration. Rounding iterates defines trial coefficients.
        shifted = op-arb(float(ev[index]-0.0001))*mass
        propagator = shifted.solve(mass)
        for _ in range(4):
            vec = propagator*vec
            scale = max(abs(vec[i,0].mid()) for i in range(vec.nrows()))
            vec = arb_mat([[(vec[i,0]/scale).mid()] for i in range(vec.nrows())])
        norm = (vec.transpose()*mass*vec)[0,0].sqrt()
        vec = vec/norm
        value = (vec.transpose()*op*vec)[0,0]/(vec.transpose()*mass*vec)[0,0]
        lap = (b*self.xx+self.yy)*vec
        bilap = (b*b*self.xxxx+2*b*self.xxyy+self.yyyy)*vec
        if tension is None:
            residual = bilap+value*lap
        else:
            residual = bilap-arb(tension)*lap-value*(self.expand*vec)
        residual_norm = (residual.transpose()*self.gram*residual)[0,0].nonnegative_part().sqrt()
        polynomial = self.reduced*vec
        if polynomial[0,0] < 0:
            polynomial = -polynomial
        tip = sum((polynomial[i,0] for i,(_,j) in enumerate(self.powers) if j == 0), arb(0))
        return value, residual_norm, polynomial, tip, vec

    def trial(self, a, tension, index=0):
        return self.trial_vector(a,tension,index)[:4]


if __name__ == "__main__":
    import sys

    ctx.dps = 150
    start = perf_counter()
    basis = DiskBasis(int(sys.argv[1]))
    print(f"Basis assembled in {perf_counter()-start:.2f} s.", flush=True)
    cases = (
        ("2.0466244449267", None), ("2.0466244450124", None),
        ("3.4709171836579", 0), ("3.4709171837415", 0),
        ("6", "17.30409876"), ("8", "35.12565056"),
        ("10", "57.446583"), ("12", "84.464082"),
        ("8", 0), ("10", 0), ("11", None),
    )
    for a,tau in cases:
        value, residual, coeffs, tip = basis.trial(a, tau)
        print(a, tau, value.str(19), residual.str(5), tip.str(12), flush=True)
