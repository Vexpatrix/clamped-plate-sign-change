"""Independent clamped-ellipse tail check and exact trial eigenvalue bounds."""

from functools import cache
from itertools import product
from math import comb, factorial

import numpy as np
from flint import arb_mat, ctx
from scipy.linalg import eigh

from witness import Q, add, ball, check, collapse, derivative, mul, polynomial, shift


@cache
def moment(i, j):
    if i % 2 or j % 2:
        return Q(0)
    p,q = i//2,j//2
    return Q(factorial(i)*factorial(j), 4**(p+q)*factorial(p)*factorial(q)*factorial(p+q+1))


def dot(p, q):
    return sum(a*b*moment(i+k,j+l) for (i,j),a in p.items() for (k,l),b in q.items())


def rayleigh(p, beta):
    lap = add(shift(derivative(derivative(p,0),0), beta, (0,0)), derivative(derivative(p,1),1))
    return dot(lap,lap)/dot(p,p), dot(lap,lap)/(beta*dot(derivative(p,0),derivative(p,0))
                                               +dot(derivative(p,1),derivative(p,1)))


def trial(a, degree, buckling=False):
    q = {(0,0):Q(1),(2,0):Q(-1),(0,2):Q(-1)}
    q2, beta = mul(q,q), Q(1,a*a)
    terms = [(2*i,2*j) for i in range(degree+1) for j in range(degree+1-i)]
    basis = [shift(q2,Q(1),powers) for powers in terms]
    dx = [derivative(p,0) for p in basis]
    dy = [derivative(p,1) for p in basis]
    lap = [add(shift(derivative(px,0),beta,(0,0)),derivative(py,1)) for px,py in zip(dx,dy)]
    num = np.empty((len(terms),len(terms)))
    den = np.empty_like(num)
    for i in range(len(terms)):
        for j in range(i+1):
            num[i,j] = num[j,i] = float(dot(lap[i],lap[j]))
            inner = beta*dot(dx[i],dx[j])+dot(dy[i],dy[j]) if buckling else dot(basis[i],basis[j])
            den[i,j] = den[j,i] = float(inner)
    _, eigvec = eigh(num,den,subset_by_index=(0,0))
    coefs = [Q(str(round(float(c),9))) for c in eigvec[:,0]]
    p = add(*(shift(b,c,(0,0)) for b,c in zip(basis,coefs)))
    bound = rayleigh(p,beta)[int(buckling)]
    print(f'a={a}, half-degree={degree}, buckling={buckling}, exact trial quotient {ball(bound).str(17)}')
    return bound, coefs


def conjugated_lap(p, c):
    # Independent variables (x,v,b), v=Y^2 and b=1/a.
    dx = derivative(p,0)
    dv = derivative(p,1)
    return add(shift(p,c*c,(0,0,0)), shift(dx,2*c,(0,0,1)),
               shift(derivative(dx,0),1,(0,0,2)), shift(dv,2,(0,0,0)),
               shift(derivative(dv,1),4,(0,1,0)))


def buckling_trial(a=11, degree=13):
    # Shifted inverse iteration supplies a candidate. The last quotient is
    # exact and does not rely on the accuracy of that approximate solve.
    q = {(0,0):Q(1),(2,0):Q(-1),(0,2):Q(-1)}
    q2, beta = mul(q,q), Q(1,a*a)
    terms = [(2*i,2*j) for i in range(degree+1) for j in range(min(degree-i,4)+1)]
    basis = [shift(q2,Q(1),powers) for powers in terms]
    dx = [derivative(p,0) for p in basis]
    dy = [derivative(p,1) for p in basis]
    lap = [add(shift(derivative(px,0),beta,(0,0)), derivative(py,1)) for px,py in zip(dx,dy)]
    ctx.dps = 65
    size = len(basis)
    num, den = arb_mat(size,size), arb_mat(size,size)
    for i in range(size):
        for j in range(i+1):
            num[i,j] = num[j,i] = ball(dot(lap[i],lap[j]))
            den[i,j] = den[j,i] = ball(beta*dot(dx[i],dx[j])+dot(dy[i],dy[j]))
    transform = (num-den*ball(Q('9.5'))).solve(den,algorithm='approx')
    vector = arb_mat(size,1,[1]+[0]*(size-1))
    for _ in range(14):
        vector = transform*vector
        largest = max(abs(vector[i,0].mid()) for i in range(size))
        vector = arb_mat(size,1,[(vector[i,0]/largest).mid() for i in range(size)])
    coeffs = [Q(v.str(32,radius=False)) for v in vector.entries()]
    p = add(*(shift(b,c,(0,0)) for b,c in zip(basis,coeffs)))
    bound = rayleigh(p,beta)[1]
    print(f'a={a}, half-degree={degree}, buckling trial {ball(bound).str(23)}')
    return bound


def tail_residual(gamma, T):
    c = Q(33,10)
    q = {(0,0,0):Q(1),(2,0,0):Q(-1),(0,1,0):Q(-1)}
    p = {(0,0,0):197169,(0,1,0):-200051,(0,2,0):56441,
         (2,0,0):142039,(2,1,0):21849,(4,0,0):-153511}
    f = shift(mul(mul(q,q),p),Q(1,10**6),(0,0,0))
    plus = conjugated_lap(conjugated_lap(f,c),c)
    minus = conjugated_lap(conjugated_lap(f,-c),-c)
    pde = add(shift(plus,Q(1+T,2),(0,0,0)), shift(minus,Q(1-T,2),(0,0,0)),
              shift(f,-gamma,(0,0,0)))
    return polynomial(((i+2*m,j,k),v*comb(j,m)*(-1)**m)
                      for (i,j,k),v in pde.items() for m in range(j+1))


if __name__ == '__main__':
    upper, coeffs = trial(10,6)
    assert upper < Q('33.4')
    print('clamped trial coefficients in x²-major lexicographic order:', coeffs)
    for gamma,T in product([Q('31.28'),Q('33.4')],[0,1]):
        bounds = ((Q(0),Q(1)),(Q(0),Q(1)),(Q(0),Q(1,10)))
        print('gamma =', gamma, 'T =', T, check(collapse(tail_residual(gamma,T), {}),bounds))
    upper = buckling_trial()
    assert upper < Q('9.542')
