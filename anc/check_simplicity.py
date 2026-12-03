"""Cover compact aspect intervals using inclusion and rectangular comparisons."""

from fractions import Fraction

from flint import arb, ctx

from disk_ritz import DiskBasis
from enclosures import (
    buckling_trace_negative, hinged_below, odd_x_tension_lower, rectangle_count_buckling, root,
)


def rat(f):
    return arb(f.numerator)/f.denominator


def gap_at(a_left, a_right, buckling):
    """Test exact trial at the left endpoint and lower bounds at the right."""
    tau = None if buckling else 0
    upper, _, _, _ = ee.trial(rat(a_left), tau)
    threshold = (upper+arb("0.0001")).upper()
    if buckling:
        even_count = rectangle_count_buckling(rat(a_right), threshold, False)
        if even_count > 1:
            if even_count != 2 or not buckling_trace_negative(rat(a_right),threshold,False):
                return False
        odd_count = rectangle_count_buckling(rat(a_right), threshold, True)
        if odd_count and (odd_count != 1 or not buckling_trace_negative(rat(a_right),threshold,True)):
            value,r,_,_ = oe.trial(rat(a_right),None)
            second = hinged_below(rat(a_right),None,True,2*value)
            if second <= value:
                second = (value+arb("0.01")).upper()
                if rectangle_count_buckling(rat(a_right),second,True) != 2:
                    return False
                if not buckling_trace_negative(rat(a_right),second,True):
                    return False
            r *= 2/arb.pi()
            if not (value-r*r/(second-value)>threshold):
                return False
        return True

    # For clamping, all the odd-X hinged branches are increasing in k^2.
    p = arb.pi()
    k = p/rat(a_right)
    q = root(lambda q: q*q.tan()+(q*q+2*k*k).sqrt()*(q*q+2*k*k).sqrt().tanh(),
             p/2+arb("1e-8"),p)
    odd_x = max(((q*q+k*k)**2).lower(),odd_x_tension_lower(rat(a_right),0))
    if odd_x <= threshold:
        value,r,_,_ = oe.trial(rat(a_right),0)
        second = hinged_below(rat(a_right),0,True,2*value)
        odd_x = (value-r*r/(second-value)).lower() if second > value else arb(0)
    return bool(
        hinged_below(rat(a_right),0,False,2*threshold)>threshold
        and odd_x>threshold
    )


if __name__ == "__main__":
    ctx.dps = 65
    ee = DiskBasis(8)
    oe = DiskBasis(9,(1,0))
    for buckling, right in ((True,Fraction(3)), (False,Fraction(17,4))):
        stack = [(Fraction(1),right,0)]
        cover = []
        while stack:
            lo,hi,level = stack.pop()
            if gap_at(lo,hi,buckling):
                cover.append((lo,hi))
            elif level < 10:
                mid = (lo+hi)/2
                stack.extend(((mid,hi,level+1),(lo,mid,level+1)))
            else:
                raise ArithmeticError(f"unresolved {buckling=} {lo=} {hi=}")
        else:
            print("covered",buckling,len(cover),cover,flush=True)
