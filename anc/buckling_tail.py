"""Verify the weighted transverse buckling witness for a >= 11."""

from functools import cache
from math import comb, factorial
from time import perf_counter

from flint import arb, arb_series, ctx

from witness import Q, ball, enclosure


ctx.dps = 35
ctx.cap = 5
N = 22
B = ball(Q(1,121))


@cache
def powerseries_coefficients(derivative, sine):
    terms = [Q((-1)**(j+derivative)*comb(j+derivative,derivative),
               factorial(2*(j+derivative)+int(sine))) for j in range(N+1)]
    # From the 23rd term onward the ratio is <1/2 on 0 <= z <= 10.
    error = 2*abs(terms[-1])*10**N
    return [ball(t) for t in terms[:-1]], arb(0,ball(error).upper())


def endpoint(z, derivative, sine):
    coeffs, err = powerseries_coefficients(derivative,sine)
    ans = arb(0)
    for c in reversed(coeffs):
        ans = ans*z+c
    return ans+err


def sequence(z, lam, sine):
    # For S=sin(sqrt(z))/sqrt(z) all derivatives alternate in sign
    # on [0, 9.542], by the alternating-term ratio for S^(k), k>=1;
    # S itself is positive by sqrt(z)<pi. C=cos(sqrt(z)) has C'=-S/2.
    # The coefficients are therefore monotone as functions of z.
    low, high = max(arb(0),z.lower()),z.upper()
    power, answer = arb(1), []
    for k in range(5):
        term = endpoint(low,k,sine).union(endpoint(high,k,sine))
        answer.append(power*term)
        power *= lam
    return arb_series(answer,5)


@cache
def setup(u_limits, load_limits):
    lam = enclosure(*load_limits)
    u = enclosure(*u_limits)
    z = lam*u
    ca = sequence(z,lam,False)
    a = arb_series([arb(1)],5)/sequence(z,lam,True)
    u_series = arb_series([u,arb(1)],5)
    w = 1-ball(Q(41,50))*u_series**6
    wa = w*a
    wb = wa*ca
    wu = w*u_series
    x2 = 1-u
    # ∂_x² and ∂_x⁴ act through u=1-x², holding y fixed.
    d2 = lambda f: 8*x2*f[2]-2*f[1]
    d4 = lambda f: 384*x2*x2*f[4]-288*x2*f[3]+24*f[2]
    # Residual = w + β p1 + β² p2, and each p is affine in y² and cos(k y).
    p1 = (d2(2*w-wb)/lam-d2(wu)/2, d2(w)/2, -d2(wa)/lam)
    p2 = (-d4(wu)/(2*lam)-d4(wb)/lam**2, d4(w)/(2*lam), d4(wa)/lam**2)
    return w[0], p1, p2, u, lam


def lower(box):
    ul, sl, tl = box
    w, p1, p2, u, lam = setup(ul,tl)
    v = u*enclosure(*sl)
    z = lam*v
    # cos(sqrt(z)) is decreasing throughout the range of lambda*y².
    cos_value = endpoint(max(arb(0),z.lower()),0,False).union(endpoint(z.upper(),0,False))
    p1 = p1[0]+p1[1]*v+p1[2]*cos_value
    p2 = p2[0]+p2[1]*v+p2[2]*cos_value
    coefficients = (w, w + B*p1/2, w + B*p1 + B*B*p2)
    if not all(coefficient.is_finite() for coefficient in coefficients):
        raise ArithmeticError(f"nonfinite Bernstein coefficient on box {box}")
    return min(coefficient.lower() for coefficient in coefficients)


def split(box, axis):
    lo,hi=box[axis]
    mid=(lo+hi)/2
    return (box[:axis]+((lo,mid),)+box[axis+1:], box[:axis]+((mid,hi),)+box[axis+1:])


def run():
    # Cache only the two-dimensional transverse part. Splitting s reuses it.
    load = (Q('9.270'),Q('9.542'))
    box = ((Q(0),Q(1)),(Q(0),Q(1)),load)
    start=perf_counter()
    stack = [(box,lower(box),0)]
    n, smallest = 0, None
    while stack:
        box, bound, depth = stack.pop()
        n += 1
        if n%10000==0:
            print('boxes',n,'elapsed',perf_counter()-start,flush=True)
        if bound > 0:
            smallest = bound if smallest is None else min(smallest,bound)
            continue
        if depth>65 or n>=240000:
            raise RuntimeError(f'could not certify box {box} with lower bound {bound}')
        choices = []
        for axis in range(3):
            trial_boxes = split(box,axis)
            values = [lower(trial_box) for trial_box in trial_boxes]
            choices.append((min(values),trial_boxes,values))
        _, selected, bounds = max(choices,key=lambda entry:entry[0])
        stack.extend((child,val,depth+1) for child,val in zip(selected,bounds))
    print('buckling tail',n,smallest,'elapsed',perf_counter()-start)


if __name__ == '__main__':
    run()
