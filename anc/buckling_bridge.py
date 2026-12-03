"""Check nine rational clamped buckling witnesses on contiguous ellipse bands."""

import json
from collections import defaultdict
from functools import cache
from math import comb, factorial
from pathlib import Path

from flint import arb
from ellipse_tails import buckling_trial
from witness import Q, ball, derivative, mul, polynomial, shift


def add_balls(*polynomials):
    result = defaultdict(arb)
    for p in polynomials:
        for exponents, value in p.items():
            result[exponents] += value
    return result


def laplacian(p):
    # U=x², V=y², beta=a^-2. Use d_x²=2d_U+4U d_U².
    du, dv = derivative(p,0), derivative(p,1)
    return add_balls(shift(du,2,(0,0,1)),shift(derivative(du,0),4,(1,0,1)),
                     shift(dv,2,(0,0,0)),shift(derivative(dv,1),4,(0,1,0)))


@cache
def basis(m,k):
    # The supplied coordinates are in the L²(D)/pi-normalised basis
    # (1-r²)^2 Re[(x+iy)^m] P_k^(4,m)(2r²-1).
    jacobi = polynomial(((r+j,0),Q(comb(k+4,r)*comb(k+m,k-r)*comb(k-r,j)*(-1)**(k-r-j)))
                        for r in range(k+1) for j in range(k-r+1))
    radial = polynomial(((u-v,v,0),value*comb(u,v))
                        for (u,_),value in jacobi.items() for v in range(u+1))
    harmonic = {(m//2-j,j,0):Q((-1)**j*comb(m,2*j)) for j in range(m//2+1)}
    q = {(0,0,0):Q(1),(1,0,0):Q(-1),(0,1,0):Q(-1)}
    norm2 = Q((2 if m==0 else 1)*factorial(k+4)*factorial(k+m),
              2*(2*k+m+5)*factorial(k)*factorial(k+m+4))
    return mul(mul(radial,harmonic),mul(q,q)), norm2


def residual(coeffs, load):
    indices = [(m,k) for m in range(0,15,2) for k in range((14-m)//2+1)]
    polys = []
    for (m,k),value in zip(indices,coeffs,strict=True):
        monomials, norm2 = basis(m,k)
        factor = ball(Q(value))/ball(norm2).sqrt()
        polys.append({uv:ball(v)*factor for uv,v in monomials.items()})
    p = add_balls(*polys)
    lp = laplacian(p)
    return add_balls(laplacian(lp),shift(lp,ball(load),(0,0,0)))


def simplex_coefficients(poly, d):
    for i in range(d+1):
        for j in range(d-i+1):
            yield sum((value*ball(Q(comb(i,p)*comb(j,q),comb(d,p+q)*comb(p+q,p)))
                       for (p,q),value in poly.items() if p <= i and q <= j), arb(0)).lower()


def load_bound(lo):
    # Inflate the independently reconstructed exact quotient to a decimal.
    ub = buckling_trial(lo)
    return Q(-(-ub*10**6//1),10**6)


def check_band(data):
    lo, hi = Q(*data['lo']), Q(*data['hi'])
    b0, b1 = 1/hi**2, 1/lo**2
    ub = load_bound(lo)
    # Evaluate both endpoints in load, then the three Bernstein levels in beta.
    print('band',lo,hi,'load upper',ub,flush=True)
    bounds = []
    for load in [Q('9.270'), ub]:
        p = residual(data['polynomial'],load)
        for i in range(3):
            q_poly = defaultdict(arb)
            for (u,v,k),value in p.items():
                q_poly[u,v] += value*ball(sum(Q(comb(k,j)*comb(i,j),comb(2,j))*b0**(k-j)*(b1-b0)**j
                                             for j in range(min(k,i)+1)))
            bounds.append(min(simplex_coefficients(q_poly,14)))
    lowest = min(bounds)
    print('  lowest Bernstein coefficient bound',lowest.str(12),flush=True)
    return lowest


if __name__=='__main__':
    import sys
    rows = json.loads(Path(__file__).with_name('buckling-witnesses.json').read_text('utf-8'))
    assert Q(*rows[0]['lo']) == Q(11,4) and Q(*rows[-1]['hi']) == 11
    assert all(a['hi']==b['lo'] for a,b in zip(rows,rows[1:]))
    if len(sys.argv)>1:
        rows=rows[int(sys.argv[1]):int(sys.argv[1])+1]
    for row in rows:
        assert check_band(row)>0
