"""Arb checks for the exact strip constants and the clamped simplicity tail."""

from fractions import Fraction as Q
from math import comb

from flint import acb, arb, ctx


ctx.dps = 55


def ball(q):
    q = Q(q)
    return arb(q.numerator) / q.denominator


def trap_root(lo, hi, function, *, steps=151):
    lo, hi = Q(lo), Q(hi)
    assert function(ball(lo)) < 0 and function(ball(hi)) > 0
    for _ in range(steps):
        mid = (lo+hi)/2
        val = function(ball(mid))
        if val < 0:
            lo = mid
        elif val > 0:
            hi = mid
        else:
            raise RuntimeError('Increase working precision')
    return arb(ball((lo+hi)/2), ball((hi-lo)/2).upper())


def integral(function):
    return acb.integral(lambda y, _: function(y), -1, 1).real


def moment(n, exponent):
    return sum((Q(2*(-1)**i*comb(n,i), 2*i+exponent+1) for i in range(n+1)), Q(0))


def profile_sum(d, n, exponent, shift, t0):
    """Positive moment series for the vertical and mixed trial energies."""
    terms = 24
    def coefficient(j):
        return comb(j+shift+d-1,d-1)
    total = sum((coefficient(j)*ball(moment(n,exponent+2*j))*t0**j
                 for j in range(terms)), arb(0))
    tail_ratio = t0*ball(Q(terms+shift+d,terms+shift+1))
    return (total + coefficient(terms)*ball(moment(n,exponent+2*terms))*t0**terms
            /(1-tail_ratio)) / ball(moment(8,0))


def beam_data(k):
    amp = k.cos()/k.cosh()
    phi = lambda y: (k*y).cos()-amp*(k*y).cosh()
    dphi = lambda y: -k*((k*y).sin()+amp*(k*y).sinh())
    ddphi = lambda y: -k*k*((k*y).cos()+amp*(k*y).cosh())
    phi_norm2 = integral(lambda y: phi(y)**2)
    slope2 = integral(lambda y: dphi(y)**2) / phi_norm2
    g_proj2 = (k**4-slope2**2)/slope2**2
    c_q2 = integral(lambda y: (dphi(y)/2+y*ddphi(y))**2) / (phi_norm2*slope2)
    b1_norm2 = integral(lambda y: (3*dphi(y)/2+y*ddphi(y))**2) / phi_norm2
    a1_norm2 = integral(lambda y: (phi(y)/2+y*dphi(y))**2) / phi_norm2
    a2_norm2 = integral(lambda y: (phi(y)/4+2*y*dphi(y)+y*y*ddphi(y))**2) / phi_norm2
    return slope2, g_proj2, c_q2, b1_norm2, a1_norm2, a2_norm2


def simplicity(k, k2, a0, lam_value=Q(8,5), theta_value=Q(3,5), ep_value=Q(3,100)):
    slope2, alpha2, cq2, b1_2, a1_2, a2_2 = beam_data(k)
    c0, kappa = 2*slope2, k**4
    # f=(1-s^2)^4. The formulas below are ratios to ||f||^2.
    mass = moment(8,0)
    s2 = ball(moment(8,2)/mass)
    fp2 = ball(64*moment(6,2)/mass)
    sfp2 = ball(64*moment(6,4)/mass)
    fpp2 = ball(64*(moment(4,0)-14*moment(4,2)+49*moment(4,4))/mass)
    lam = ball(lam_value)
    a0_ball = ball(a0)
    t0 = lam*lam/a0_ball
    d = 1-t0
    c1 = 2*kappa*lam**2*s2+c0*fp2/lam**2
    c2_vertical = kappa*lam**4*profile_sum(2,8,4,2,t0)
    c2_mixed = 64*c0*profile_sum(1,6,4,0,t0) + 2*b1_2*lam**2*profile_sum(3,8,2,0,t0)/a0_ball
    c2_horizontal = (fpp2/lam**4
                     + 2*a1_2*t0*fpp2.sqrt()/(lam**2*a0_ball*d**2)
                     + a1_2*(4*sfp2/d**2+(1+t0)**2/d**4)/a0_ball**2
                     + a2_2*t0**2/(a0_ball**2*d**4))
    c2 = c2_vertical+c2_mixed+c2_horizontal
    if a0 == Q(17,4) and lam_value == Q(3,2):
        assert kappa > ball(Q('31.2852'))
        assert ball(Q('20.688679')) < c1 < ball(Q('20.688680'))
        assert ball(Q('33.166465')) < c2 < ball(Q('33.166466'))
    gamma = kappa+c1/a0_ball+c2/a0_ball**2
    theta, ep = ball(theta_value), ball(ep_value)
    h02 = 1-theta**2
    delta = 2*(1-ep)*theta**2*cq2/(ep*a0_ball**2*h02**2*k2**2)
    assert (1-delta)*k2**4 > gamma > kappa
    rho_minus = 1-alpha2*(gamma-kappa)/((1-delta)*k2**4-gamma)
    rho_plus = 1+alpha2*kappa/((1-delta)*k2**4)
    lhs = (c1+c2/a0_ball)/rho_minus
    rhs = arb.pi()*(c0*(1-ep)*2*kappa/rho_plus).sqrt()/2
    assert rho_minus > 0 and delta < 1 and lhs < rhs
    assert lhs/a0_ball*rho_plus/(2*kappa) < theta**2
    assert kappa/h02**2 > gamma
    print(f'a >= {a0}: C1={c1.str(14)} C2={c2.str(14)} '
          f'and a*D0 <= {lhs.str(14)} < {rhs.str(14)}')


if __name__ == '__main__':
    k = trap_root('1.19','1.20',lambda t:t*t.tanh()-1)
    q = trap_root('2.79','2.80',lambda t:t*t.tan()+1)
    kappa = trap_root('2.36','2.37',lambda t:t.tan()+t.tanh())
    kappa2 = trap_root('5.49','5.50',lambda t:t.tan()+t.tanh())
    odd = trap_root('3.92','3.93',lambda t:t.tan()-t.tanh())
    strip, cp = k*k+q*q, q*q-k*k
    branch = (strip/2).sqrt()
    print('k*, q*', k.str(39), q.str(39))
    print('buckling strip infimum', strip.str(39))
    print('Lifshitz (load, energy)', (-cp).str(39), (k*k*q*q).str(39))
    print('branch (mu,z)', branch.str(39), (cp/2).sqrt().str(39))
    print('local predicted ellipse x', (1-(branch/kappa)**2).sqrt().str(39))
    assert odd**4 > 120
    assert odd**4 > ball(Q('237.7'))
    assert kappa**4 > ball(Q('31.28'))
    simplicity(kappa, kappa2, Q(17,4), Q(3,2), Q(7,20), Q(1,50))
