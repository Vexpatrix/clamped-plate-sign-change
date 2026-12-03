"""Exact-rational check of the original one-term ellipse tensile witness."""

from fractions import Fraction as Q


def coefficients(c, eta, a0):
    b = Q(1, a0*a0)
    A = c**4 - eta*c*c - 120*b*b - 4*eta*b
    B = 8*c*c + 16*c**3 + 24*c*c*b - 4*eta
    return A, B


def check(c, upper, a0):
    for eta in (Q(0), upper):
        A,B = coefficients(c,eta,a0)
        assert 48*c*c > 8*upper and 16*c*c > 8*upper
        assert A > 0 and B > 0 and 96*A > B*B
        print(f'a>={a0}, c={c}, eta={eta}: discriminant margin {float(96*A-B*B):.12g}')


if __name__ == '__main__':
    check(Q(1,12),Q(1,500),150)
    check(Q('0.08310'),Q('0.00231338'),2000)
