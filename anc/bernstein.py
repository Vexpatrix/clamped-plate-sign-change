"""Bounds for even polynomials on the closed disk, via Bernstein coefficients."""

from functools import cache
from math import comb

from flint import arb, arb_mat, fmpq


@cache
def transform(powers):
    """Substitute x^2=s, y^2=(1-s)t and use Bernstein in (s,t)."""
    degree = max((i+j)//2 for i,j in powers)
    rows = []
    for k in range(degree+1):
        for l in range(degree+1):
            row = []
            for x,y in powers:
                i,j = x//2,y//2
                if i <= k and j <= min(degree-k,l):
                    factor = fmpq(comb(degree-i-j,k-i),comb(degree,k))
                    factor *= fmpq(comb(l,j),comb(degree,j))
                else:
                    factor = fmpq(0)
                row.append(arb(factor))
            rows.append(row)
    return arb_mat(rows)


def coefficients(poly, powers):
    n = max((i+j)//2 for i,j in powers)+1
    c = transform(tuple(powers))*poly
    return [tuple(c[i*n+j,0] for j in range(n)) for i in range(n)]


def bisect_line(line):
    left, right = [], []
    while line:
        left.append(line[0])
        right.append(line[-1])
        line = [(a+b)/2 for a,b in zip(line,line[1:])]
    return left, right[::-1]


def split(grid, axis):
    if axis:
        grid = list(zip(*grid))
    halves = [bisect_line(line) for line in grid]
    low, high = zip(*halves)
    return (list(zip(*low)), list(zip(*high))) if axis else (low,high)


def positive(grid, error=0, max_boxes=12000):
    work = [(grid,0)]
    visited = 0
    while work and visited < max_boxes:
        grid, depth = work.pop()
        visited += 1
        if all(x > error for row in grid for x in row):
            continue
        if min(grid[0][0].upper(), grid[0][-1].upper(),
               grid[-1][0].upper(), grid[-1][-1].upper()) <= error:
            return False, visited
        left,right = split(grid,depth%2)
        work.extend(((left,depth+1),(right,depth+1)))
    return not work, visited
