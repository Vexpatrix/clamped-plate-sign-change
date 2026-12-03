"""Parameter-polynomial inclusion checks on aspect intervals.

The approximate eigenpair jets come from a bordered finite-dimensional
linear solve. Every accepted result is established from the strong
residual of the resulting polynomial, including all its higher terms.
"""

from functools import cache
from math import comb

from flint import arb, arb_mat

from bernstein import coefficients, positive
from enclosures import (
    buckling_trace_negative, hinged_below, rectangle_count_buckling, weighted_constant,
)


def rounded(mat):
    return arb_mat([[a.mid() for a in row] for row in mat.tolist()])


def norm(vec, gram):
    return (vec.transpose()*gram*vec)[0,0].nonnegative_part().sqrt().abs_upper()


def interval_poly(coeffs, low, high):
    # Convert to Bernstein coefficients on [low,high].
    degree = len(coeffs)-1
    p = [sum((coeffs[j]*comb(j,k)*low**(j-k)*(high-low)**k
              for j in range(k,degree+1)), arb(0)) for k in range(degree+1)]
    bern = [sum((p[k]*arb(comb(j,k))/comb(degree,k) for k in range(j+1)),arb(0))
            for j in range(degree+1)]
    return min(v.lower() for v in bern).union(max(v.upper() for v in bern))


def jets(basis, beta, tau, order):
    value, _, polynomial, _, v0 = basis.trial_vector(1/beta.sqrt(),tau)
    v0 = rounded(v0)
    if (basis.reduced*v0)[0,0] < 0:
        v0 = -v0
    x,y = basis.first
    xx,xy,yy = basis.second
    op = (beta*beta*xx+beta*xy+yy, 2*beta*xx+xy, xx)
    if tau is None:
        mass = (beta*x+y,x)
    else:
        mass = (basis.mass,arb_mat(x.nrows(),x.ncols()))
    n = v0.nrows()
    shift = op[0]-value*mass[0]
    normalization = v0.transpose()*mass[0]
    col = -(mass[0]*v0)
    system = arb_mat([row+[col[k,0]] for k,row in enumerate(shift.tolist())]
                    +[normalization.tolist()[0]+[0]])
    inv = system.inv()
    ev,vec = [value.mid()],[v0]
    for k in range(1,order+1):
        rhs = -op[1]*vec[k-1]
        if k >= 2:
            rhs -= op[2]*vec[k-2]
        for j in range(k):
            for i in (0,1):
                l = k-j-i
                if 0 <= l < k:
                    rhs += ev[j]*(mass[i]*vec[l])
        sol = rounded(inv*arb_mat(rhs.tolist()+[[0]]))
        ev.append(sol[n,0])
        vec.append(arb_mat(sol.tolist()[:n]))
    return ev,vec


def residual_bound(basis, beta, eig, vec, low, high, buckling):
    """Bound the full strong residual and the trial normalization."""
    n = len(vec)
    radius = max(low.abs_upper(),high.abs_upper())
    strong = [arb_mat(basis.expand.nrows(),1) for _ in range(2*n+1)]
    lap = [arb_mat(basis.expand.nrows(),1) for _ in range(n+1)]
    raw = [basis.expand*v for v in vec]
    diagonal = beta*beta*basis.xxxx+2*beta*basis.xxyy+basis.yyyy
    linear = 2*beta*basis.xxxx+2*basis.xxyy
    for k,v in enumerate(vec):
        strong[k] += diagonal*v
        strong[k+1] += linear*v
        strong[k+2] += basis.xxxx*v
        lap[k] += (beta*basis.xx+basis.yy)*v
        lap[k+1] += basis.xx*v
    for j,value in enumerate(eig):
        for k,bv in enumerate(lap if buckling else raw):
            strong[j+k] += value*bv if buckling else -value*bv
    res = sum((norm(term,basis.gram)*radius**i for i,term in enumerate(strong)),arb(0))
    if buckling:
        ipc = [arb(0) for _ in range(2*n)]
        for j,v in enumerate(raw):
            for i,lv in enumerate(lap):
                ipc[i+j] -= (v.transpose()*basis.gram*lv)[0,0]
    else:
        ipc = [arb(0) for _ in range(2*n-1)]
        for j,v in enumerate(vec):
            for i in range(j+1):
                ipc[i+j] += (1 if i == j else 2)*(v.transpose()*basis.mass*vec[i])[0,0]
    normalization = interval_poly(ipc,low,high)
    if normalization <= 0:
        raise ValueError("unresolved trial normalization")
    return res.abs_upper(),normalization.sqrt()


def prove(basis, tau, lower_beta, upper_beta, positive_case, order=5):
    beta = ((lower_beta+upper_beta)/2).mid()
    low,high = (lower_beta-beta).lower(),(upper_beta-beta).upper()
    a = (1/lower_beta.sqrt()).upper()
    ev,vec = jets(basis,beta,tau,order)
    if tau is None:
        rectangle = hinged_below(a,None,False,2*ev[0])
    elif a <= arb("6.5"):
        rectangle = hinged_below(a,0,False,2*ev[0])
    else:
        kappa = arb("31.285")
        # The semiclassical bound from the clamped simplicity check applies
        # with the trial upper-bound function there as the test energy.
        rectangle = (kappa+arb("20.688680")/a+arb("33.166466")/(a*a)).lower()
    eig_range = interval_poly(ev,low,high)
    if tau is None and rectangle <= eig_range:
        for margin in ("0.1","0.03","0.01","0.003"):
            test = (eig_range.upper()+arb(margin)).upper()
            if rectangle_count_buckling(a,test,False) <= 1 or (
                rectangle_count_buckling(a,test,False) == 2 and buckling_trace_negative(a,test,False)
            ):
                rectangle = test
                break
    gap = (rectangle-eig_range).lower()
    if gap <= 0:
        return False, "shift"
    res,n = residual_bound(basis,beta,ev,vec,low,high,tau is None)
    rr = (2*res/arb.pi()).abs_upper() if tau is None else res
    s = (rr/(gap*n.lower()))**2
    if not s < arb("0.25"):
        return False, "residual"
    eig_error = rr/(n.lower()*(1-s).sqrt())
    eigen_cap = (eig_range.abs_upper()+eig_error).abs_upper()
    l2error = n.upper()*(s+s*s).sqrt()
    if tau is None:
        gradient_weighted = (eigen_cap*s*s*n.upper()**2+rectangle*(rr/gap)**2).sqrt()
        bilap = eigen_cap*gradient_weighted+eig_error*n.upper()*eigen_cap.sqrt()+res
        l2error *= 2/arb.pi()
    else:
        bilap = eigen_cap*l2error+eig_error*n.upper()+res
    err = (weighted_constant(a)*bilap).abs_upper()
    poly = [basis.reduced*v for v in vec]
    if positive_case:
        grids = [coefficients(c,basis.powers) for c in poly]
        n = len(grids[0])
        range_grid = [
            [interval_poly([g[i][j] for g in grids],low,high) for j in range(n)]
            for i in range(n)
        ]
        ok,count = positive(range_grid,err,max_boxes=1600)
        return ok, f"weighted positivity {count} boxes"
    else:
        centre = interval_poly([v[0,0] for v in poly],low,high)
        tip = interval_poly([sum(v[i,0] for i,(_,y) in enumerate(basis.powers) if y == 0)
                             for v in poly],low,high)
        if centre > err and tip < -err:
            return True, "weighted tip"
        # Plancherel bound on the zero extension, with ||Delta e||²<=||e||||F||.
        err_u = (arb.pi()*a).sqrt()/2*l2error.sqrt()*l2error.sqrt().sqrt()*bilap.sqrt().sqrt()
        if not centre > err_u:
            return False,"centre sign"
        for xs in ("0.99","0.985","0.97","0.95","0.93","0.9","0.85","0.8","0.75","0.7","0.6","0.5"):
            x = arb(xs)
            values = [
                sum(v[i,0]*x**xi for i,(xi,y) in enumerate(basis.powers) if y == 0)
                *(1-x*x)**2 for v in poly
            ]
            if interval_poly(values,low,high) < -err_u:
                return True,f"interior negative at x={xs}"
        return False,"negative point"
