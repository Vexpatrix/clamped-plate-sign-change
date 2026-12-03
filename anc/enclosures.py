"""Hinged-end spectral comparison and validated polynomial enclosures."""

from flint import arb


def root(fn, left, right, steps=75):
    """Enclose a sign-bracketed root with dyadic endpoints."""
    left, right = arb(left).mid(), arb(right).mid()
    assert fn(left) < 0 < fn(right), (left, right, fn(left), fn(right))
    for _ in range(steps):
        mid = ((left+right)/2).mid()
        value = fn(mid)
        if value < 0:
            left = mid
        elif value > 0:
            right = mid
        else:
            break
    return left.union(right)


def hinged_below(a, tension, x_odd, threshold):
    """Certified lower bound on the second eigenvalue even in y.

    Work in the containing rectangle, clamped in y and hinged in x.
    Replace each second vertical mode by a variational bound.
    """
    p = arb.pi()
    threshold = arb(threshold)
    a = arb(a)
    first_vertical = []
    higher = []
    for mode in range(1, 100):
        frequency = (mode if x_odd else mode-arb("0.5"))*p/a
        k = frequency*frequency
        if tension is None:
            if k > threshold:
                break
            load = frequency * frequency.tanh()
            q = root(lambda z: z*z.tan()+load, p/2+arb("1e-9"), p+arb("1e-9"))
            first_vertical.append((k+q*q).lower())
            higher.append((k+9*p*p/4).lower())
        else:
            tau = arb(tension)
            # A pointwise-in-frequency form lower bound, increasing from here.
            if k+tau > 0 and k*(k+tau) > threshold:
                break
            shift = tau + 2*k
            minimum = max(p/2, (-shift).sqrt().upper()) if shift < 0 else p/2
            minimum += arb("1e-9")

            def secular(q):
                s = (q*q+shift).sqrt()
                return q*q.tan()+s*s.tanh()

            q = root(secular, minimum, p+arb("1e-9"))
            first_vertical.append(((q*q+shift)*q*q+k*(k+tau)).lower())
            # Beam eigenvalue n>=2 is >= (3*pi/2)^4 when uncompressed, and
            # >= (1 + shift/pi^2) times that value for negative shift.
            scale = 1+shift/(p*p) if shift < 0 else arb(1)
            assert scale > 0
            higher.append((scale*(3*p/2)**4+k*(k+tau)).lower())
    else:
        raise ValueError("frequency cap reached")
    return sorted([threshold.lower(), threshold.lower(), *first_vertical, *higher])[1]


def weighted_constant(a):
    """A loose H4-to-weighted-C0 bound for the pulled-back ellipse."""
    a = arb(a)
    m1 = 2/arb.pi()+8/(arb.pi()**2*a)+2*a*(a+1)*(a+6)/9
    m2 = 1+2*arb(2).sqrt()*a*(a+1)*(a+6)/3
    m3 = (2/a)*(a*a*m2+2*(a*a-1)*m1/arb(3).sqrt()
                +(a*a+1)*m1+2*a*a*m1/arb(3).sqrt()+a*m2)
    m4 = (16/arb(9))*((1+8*m1+16+52+128+64)/arb(6).sqrt()+8*m1+118)
    return (arb(5).sqrt()/8*((a**8+1).sqrt()*m2+(a*a-1)**2*(m3*m3+m4*m4).sqrt())).upper()


def odd_x_tension_lower(a, tau):
    """Lower EO-complement bound from clamped-beam slices and Wirtinger."""
    a, tau = arb(a), arb(tau)
    if tau < 0:
        return arb(0)
    p = arb.pi()
    q = root(lambda z: z*z.tan()+(z*z+tau).sqrt()*(z*z+tau).sqrt().tanh(),
             p/2+arb("1e-9"), p)
    g = q*q*(q*q+tau)
    zenith = arb("31.285")
    b = zenith+g
    kinetic = 2*(p/2)**2+tau
    candidates = []
    for t in ("0.4","0.5","0.6","0.7"):
        theta = arb(t)
        h2 = 1-theta*theta
        for e in ("0.01","0.02","0.04","0.07"):
            eps = arb(e)
            err = kinetic*(1-eps)/eps*theta**2/(a*h2)**2*g.sqrt()
            candidates.append(min(
                ((3*p/2)**4-err).lower(),
                (g/h2+zenith*theta**2/h2**2).lower(),
                (g+b*theta**2).lower(),
                (g+p/2*(kinetic*(1-eps)*b).sqrt()/a).lower(),
            ))
    return max(candidates)


def rectangle_count_buckling(a, value, x_odd):
    """Count Y-even modes below value on the rectangle hinged at its ends."""
    value, a = arb(value), arb(a)
    p = arb.pi()
    count = 0
    for n in range(1, 30):
        k = (n if x_odd else n-arb("0.5"))*p/a
        if k*k+p*p/4 > value:
            return count
        q = root(lambda q: q*q.tan()+k*k.tanh(),p/2+arb("1e-8"),p+arb("1e-8"))
        count += not (q*q+k*k > value)
        if k*k+9*p*p/4 <= value:
            raise ValueError("comparison would need more vertical modes")
    raise ValueError("frequency cap reached")


def buckling_trace_negative(a, value, x_odd, terms=96):
    """Check that imposing the mean clamped trace removes a negative direction.

    Independent audit's parity comparison, specialized to the ellipse and
    written in scaled longitudinal frequency. See parity/verify.py for the
    general trace constraint and the parity proof notes for the argument.
    """
    a, value = arb(a), arb(value)
    p = arb.pi()
    total = arb(0)
    first = arb(1) if x_odd else arb("0.5")
    for m in range(terms):
        k = (m+first)*p/a
        squared = value-k*k
        if squared.contains(0):
            return False
        rate = abs(squared).sqrt()
        b = rate.tan()/rate if squared > 0 else rate.tanh()/rate
        d = -squared*b
        c = k.tanh()/k
        e = k*k*c
        if (e-d).contains(0):
            return False
        total += (2/squared)*((e*b-d*c)/(e-d)-1)
    next_frequency = (terms+first)*p/a
    c = 1-value/next_frequency**2
    return bool(c > 0 and total+2*(a/p)**2/(c*(terms-1+first)) < 0)


def eigenfunction_error(a, tau, value, residual, shift):
    """Return weighted uniform error against a unit first sector eigenfunction."""
    p = arb.pi()
    shift = arb(shift)
    gap = (shift-value).lower()
    if gap <= 0:
        raise ValueError(f"no valid shift, {shift} <= {value}")
    if tau is None:
        residual_dual = (2*residual/p).abs_upper()
        s = (residual_dual/gap)**2
        assert s < arb("0.25")
        eig_err = residual_dual*residual_dual/gap
        lap_err = (value*s*s+shift*s).sqrt()
        bilap_err = value*lap_err+eig_err*value.sqrt()+residual
    else:
        s = (residual/gap)**2
        assert s < arb("0.25")
        eig_err = residual*residual/gap
        l2 = (s+s*s).sqrt()
        op_err = value.abs_upper()*l2+eig_err+residual
        # For compression, H^2 error follows from ||Delta e||^2 <=
        # ||Le|| ||e|| + |tau| ||e|| ||Delta e||.
        t = max(arb(0), -arb(tau))*l2
        lap_err = t+(op_err*l2).sqrt()
        bilap_err = op_err+abs(arb(tau))*lap_err
    return (value-eig_err).lower(), (weighted_constant(a)*bilap_err).abs_upper()
