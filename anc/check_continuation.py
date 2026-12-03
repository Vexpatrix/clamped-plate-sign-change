"""Adaptive bounded pilot for positivity and post-transition sign change."""

from fractions import Fraction
from sys import argv

from flint import arb, ctx

from continuation import prove
from disk_ritz import DiskBasis


def ball(value):
    return arb(value.numerator)/value.denominator


RANGES = {
    "buck-positive": (None, "1", "2.0466244449267", True),
    "buck-negative": (None, "2.0466244450124", "2.8", False),
    "plate-positive": (0, "1", "3.4709171836579", True),
    "plate-negative": (0, "3.4709171837415", "10", False),
}


if __name__ == "__main__":
    ctx.dps = 105
    part, degree, order = argv[1], int(argv[2]), int(argv[3])
    tau, al, ar, sign = RANGES[part]
    if len(argv) > 4:
        al,ar = argv[4:6]
    lb, ub = 1/Fraction(ar)**2, 1/Fraction(al)**2
    basis = DiskBasis(degree)
    stack = [(lb,ub,0)]
    accepted = 0
    trials = 0
    while stack and trials < 240:
        lo,hi,depth = stack.pop()
        trials += 1
        try:
            valid,result = prove(basis,tau,ball(lo),ball(hi),sign,order)
        except ValueError as error:
            valid,result = False,str(error)
        if valid:
            accepted += 1
            print(f"passed [{float(hi)**-.5:.13f}, {float(lo)**-.5:.13f}] ({result})",flush=True)
        elif depth >= 19:
            raise ArithmeticError(f"unresolved [{float(hi)**-.5:.13f}, {float(lo)**-.5:.13f}] ({result})")
        else:
            mid = (lo+hi)/2
            stack.extend(((lo,mid,depth+1),(mid,hi,depth+1)))
    else:
        print(f"accepted={accepted}, tried={trials}, pending={len(stack)}",flush=True)
        assert not stack
