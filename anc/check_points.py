"""Verify major-axis tip signs at the reported benchmark parameters."""

from math import inf
import sys

from flint import arb, ctx

from bernstein import coefficients, positive
from disk_ritz import DiskBasis
from enclosures import eigenfunction_error, hinged_below, odd_x_tension_lower


ASPECT = [
    ("2.0466244449267", None, 1), ("2.0466244450124", None, -1),
    ("3.4709171836579", "0", 1), ("3.4709171837415", "0", -1),
]
TENSION = [
    ("2.1", "-9.8689640", "-9.8689632"), ("2.5", "-6.4868993", "-6.4868985"),
    ("3", "-3.0015850", "-3.0015842"), ("4", "3.3204796", "3.3204804"),
    ("5", "9.9195479", "9.9195487"), ("6", "17.3040564", "17.3040604"),
    ("8", "35.1256200", "35.1256400"),
]


if __name__ == "__main__":
    ctx.dps = 110
    degree = int(sys.argv[1])
    ee = DiskBasis(degree)
    oe = DiskBasis(min(degree, 19), parity=(1,0))
    cases = ASPECT + [(a,t,sign) for a,t0,t1 in TENSION for t,sign in ((t0,-1),(t1,1))]
    if len(sys.argv) > 2:
        cases = [(a,t,sign) for a,t,sign in cases if a in sys.argv[2:]]
    tension_aspects = {a for a,_,_ in TENSION}
    lower_load_shifts = {}
    print("a, tau, quotient, L2 residual, tip, weighted error, global EE, tip sign", flush=True)
    for a,tau,sign in cases:
        value, rr, poly, tip = ee.trial(a,tau)
        other, orr, _, _ = oe.trial(a,tau)
        shift = hinged_below(a,tau,False,2*value.abs_upper()+1)
        other_shift = hinged_below(a,tau,True,2*other.abs_upper()+1)
        error = arb(inf)
        if shift > value:
            _, error = eigenfunction_error(a,tau,value,rr,shift)
        if tau is None:
            odd_y = 2*arb.pi()**2
        elif arb(tau) < 0:
            odd_y = (1+arb(tau)/(2*arb.pi()**2))*arb("237.7")
        else:
            odd_y = arb("237.7")+arb(tau)*arb.pi()**2
        other_lower = odd_x_tension_lower(a,tau) if tau is not None else arb(0)
        if other_shift > other:
            oe_res = orr*2/arb.pi() if tau is None else orr
            other_lower = max(other_lower,(other-oe_res*oe_res/(other_shift-other)).lower())
        global_ee = all(lower > value for lower in (other_lower, odd_y, shift))
        signs = bool(sign*tip > error and poly[0,0] > error) if error.is_finite() else False
        positive_on_disk = positive(coefficients(poly,ee.powers),error) if sign > 0 and signs else None
        print(
            a,tau,value.str(11),rr.str(4),tip.str(8),error.str(4),global_ee,
            signs, positive_on_disk,
            "shifts",shift.str(7),other_shift.str(7),"OE lower",other_lower.str(7),flush=True
        )
        assert global_ee and signs and (sign < 0 or positive_on_disk[0]), (a,tau)
        if a in tension_aspects:
            if sign < 0:
                lower_load_shifts[a] = (other_lower,odd_y,shift)
            else:
                assert all(lower > value for lower in lower_load_shifts[a]), a
                print(f"a={a}: simple EE throughout the tension bracket",flush=True)
