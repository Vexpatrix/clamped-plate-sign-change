"""Independent outward-rounded certificate for the two polynomial ellipse witnesses.

The imported constants are the mathematical trial-polynomial coefficients.
The operator, changes of variables, Bernstein conversion and partition are
reconstructed here. Requires numpy and python-flint.
"""

from collections import defaultdict
from fractions import Fraction as Q
from math import comb
from time import perf_counter

import numpy as np
from flint import arb, ctx


ctx.dps = 40
BMAX = Q(1, 100_000_000)
COEFFICIENTS = [
    [188496243, -25071736, 1550328, -27453, 80],
    [-18540617, 2873673, -84036, 835],
    [1758069, -124018, 3229],
    [-63797, 4145],
    [1710],
]


def ball(q):
    q = Q(q)
    return arb(q.numerator) / q.denominator


def enclosure(lo, hi):
    return arb(ball((lo + hi) / 2), ball((hi - lo) / 2).upper())


def polynomial(pairs):
    result = defaultdict(Q)
    for power, c in pairs:
        result[power] += c
    return {power: c for power, c in result.items() if c}


def add(*polys):
    return polynomial(item for p in polys for item in p.items())


def mul(p, q):
    return polynomial((tuple(a+b for a,b in zip(k,l)), c*d)
                      for k,c in p.items() for l,d in q.items())


def shift(p, scale, shifts):
    return {tuple(a+b for a,b in zip(k,shifts)): c*scale for k,c in p.items()}


def derivative(p, axis):
    return {k[:axis] + (k[axis]-1,) + k[axis+1:]: c*k[axis]
            for k,c in p.items() if k[axis]}


def tilted_laplacian(p, c):
    # Coordinates U, V, x, b=a^-2.  D_X / a takes the value
    # -2x d_U + b d_x. In ytilde=aY, V=ytilde^2, so the other
    # part of the Laplacian is 2(d_V-d_U)+4V(d_V-d_U)^2.
    def across(poly):
        return add(shift(derivative(poly, 0), -2, (0, 0, 1, 0)),
                   shift(derivative(poly, 2), 1, (0, 0, 0, 1)),
                   shift(poly, c, (0, 0, 0, 0)))

    def up(poly):
        return add(derivative(poly, 1), shift(derivative(poly, 0), -1, (0, 0, 0, 0)))

    return add(across(across(p)), shift(up(p), 2, (0, 0, 0, 0)),
               shift(up(up(p)), 4, (0, 1, 0, 0)))


def residuals(eta, c=Q(11, 10)):
    # Gamma/a^4 <= b * upper when 0 <= tau=eta*a^2.
    upper = (Q(10,3)*(1+BMAX)*eta
             +40*BMAX*(1+Q(2,3)*BMAX+BMAX**2))
    witness = {(i+2,j,0,0): Q(value, 10**8)
               for i,row in enumerate(COEFFICIENTS) for j,value in enumerate(row)}
    bound = {(i,j,k,l+1): -upper*abs(v) for (i,j,k,l),v in witness.items()}

    def branch(c):
        lp = tilted_laplacian(witness, c)
        return add(tilted_laplacian(lp, c), shift(lp, -eta, (0, 0, 0, 0)))

    left, right = branch(-c), branch(c)
    even = shift(add(left, right), Q(1,2), (0, 0, 0, 0))
    return add(even, bound), add(right, bound)


def map_tip(p):
    # U=160 r, V=160 (1-r) s covers the tip triangle.
    return polynomial(((i+m,j,k,l), v*160**(i+j)*(-1)**m*comb(j,m))
                      for (i,j,k,l),v in p.items() for m in range(j+1))


def map_cone(p):
    # Multiply by e^6, U=f/e, V=(1-f)/e.
    return polynomial(((i+m,6-i-j,k,l), v*(-1)**m*comb(j,m))
                      for (i,j,k,l),v in p.items() for m in range(j+1))


def map_strip(p):
    # Multiply by V^-5, U=s/t, V=1/t^2.
    return polynomial(((i,10-i-2*j,k,l),v) for (i,j,k,l),v in p.items())


def map_wedge(p):
    # Divide by U^2 V^4, U=w^-2 r^-1, V=w^-2 r^-2.
    return polynomial(((12-2*i-2*j,10-i-2*j,k,l),v) for (i,j,k,l),v in p.items())


def power_to_bernstein(poly, ranges):
    degrees = [max(k[axis] for k in poly) for axis in range(len(ranges))]
    assert all(min(k[axis] for k in poly) >= 0 for axis in range(len(ranges)))
    tensor = np.full(tuple(d+1 for d in degrees), arb(0), dtype=object)
    for powers, value in poly.items():
        tensor[powers] += value
    for axis, (limits, degree) in enumerate(zip(ranges, degrees)):
        lo, width = ball(limits[0]), ball(limits[1] - limits[0])
        # The unit Bernstein coefficient at i of (lo+width*z)^j.
        matrix = np.empty((degree+1, degree+1), dtype=object)
        lo_powers, width_powers = [arb(1)], [arb(1)]
        for j in range(degree):
            lo_powers.append(lo_powers[-1]*lo)
            width_powers.append(width_powers[-1]*width)
        for i in range(degree+1):
            for j in range(degree+1):
                matrix[i,j] = sum((comb(j,m)*lo_powers[j-m]*width_powers[m]*comb(i,m)/comb(degree,m)
                                   for m in range(min(i,j)+1)), arb(0))
        tensor = np.moveaxis(np.tensordot(matrix, tensor, axes=(1,axis)), 0, axis)
    return tensor


def split_bernstein(tensor, axis):
    vals = np.moveaxis(tensor, axis, 0)
    degree = len(vals) - 1
    left, right = np.empty_like(vals), np.empty_like(vals)
    left[0], right[-1] = vals[0], vals[-1]
    for level in range(1, degree+1):
        vals = (vals[:-1]+vals[1:])*Q_HALF
        left[level], right[degree-level] = vals[0], vals[-1]
    return np.moveaxis(left, 0, axis), np.moveaxis(right, 0, axis)


Q_HALF = arb(1)/2


def collapse(poly, fixed):
    result = defaultdict(arb)
    for powers,value in poly.items():
        coefficient = ball(value)
        for axis, base in fixed.items():
            for _ in range(powers[axis]):
                coefficient *= base
        result[tuple(power for axis,power in enumerate(powers) if axis not in fixed)] += coefficient
    return result


def check(polynomial, ranges, is_strip=False, cap=50_000):
    tensor = power_to_bernstein(polynomial, ranges)
    stack = [(tensor, ranges, 0)]
    count, smallest = 0, None
    while stack:
        coefs, box, depth = stack.pop()
        count += 1
        if count > cap:
            raise RuntimeError(f'box cap reached near {box}')
        if is_strip and box[0][0]*box[1][0]>Q(1,7):
            continue
        lower = min(c.lower() for c in coefs.flat)
        if lower > 0:
            smallest = lower if smallest is None else min(smallest, lower)
            continue
        if depth > 45 or max(c.upper() for c in coefs.flat) < 0:
            raise ValueError(f'positivity unresolved near {box}: bound {lower}')
        # Split the variable with largest change in adjacent coefficients.
        axis = max((axis for axis,n in enumerate(coefs.shape) if n > 1),
                   key=lambda z: max(abs(float(v)) for v in np.diff(coefs, axis=z).flat))
        for part, co in enumerate(split_bernstein(coefs, axis)):
            a,b = box[axis]
            mid = (a+b)/2
            segment = (a,mid) if part == 0 else (mid,b)
            stack.append((co, box[:axis] + (segment,) + box[axis+1:], depth+1))
    return count, smallest


def run(eta):
    print(f'scaled load {eta}', flush=True)
    start = perf_counter()
    t0, t1 = residuals(eta)
    b = enclosure(Q(0), BMAX)
    unit = (Q(0), Q(1))
    # The tanh error on the tip is <10^-12. The residual is affine in T.
    tip_cases = [t1, add(shift(t1,1-Q(1,10**12),(0,0,0,0)),shift(t0,Q(1,10**12),(0,0,0,0)))]
    for case in tip_cases:
        print('tip', check(collapse(map_tip(case), {}),
                           (unit, unit, (1-160*BMAX,Q(1)), (Q(0),BMAX))), flush=True)
    for k,p in enumerate((t0,t1)):
        print('cone', k, check(collapse(map_cone(p), {3: b}),
                              ((Q(1,8),Q(1)),(Q(0),Q(1,160)),unit)), flush=True)
        print('strip', k, check(collapse(map_strip(p), {3: b}),
                               ((Q(0),Q(16)),(Q(0),Q(17,200)),unit), is_strip=True), flush=True)
        print('wedge', k, check(collapse(map_wedge(p), {3: b}),
                               ((Q(0),Q(1,16)),(Q(0),Q(1,7)),unit)), flush=True)
    print(f'time {perf_counter()-start:.3f} s', flush=True)


if __name__ == '__main__':
    import sys
    run(Q(sys.argv[1]) if len(sys.argv) > 1 else Q(31,100))
