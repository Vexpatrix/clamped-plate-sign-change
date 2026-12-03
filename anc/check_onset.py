"""Certify that the minimum weighted eigenfunction crosses zero once."""

from flint import arb, ctx

from bernstein import coefficients, positive, split
from continuation import jets, norm, residual_bound
from disk_ritz import DiskBasis
from enclosures import hinged_below, weighted_constant


def inner(left, metric, right):
    return (left.transpose()*metric*right)[0,0]


def upper_over(linear0, linear1, halfwidth):
    return (linear0.abs_upper()+halfwidth*linear1.abs_upper()).abs_upper()


def degree_sum(start, step, ratio):
    """Sum (start+step*m)^2 * ratio**m over m>=0."""
    denom = 1-ratio
    return (start*start/denom+2*start*step*ratio/(denom*denom)
            +step*step*ratio*(1+ratio)/(denom**3))


def certify_window(basis, tau, a0, a1):
    bl,br = arb(a1)**-2,arb(a0)**-2
    beta = ((bl+br)/2).mid()
    h = max((br-beta).abs_upper(),(bl-beta).abs_upper())
    a = arb(a1).upper()
    eigen,vectors = jets(basis,beta,tau,1)
    lam,ldot = eigen
    p,v = vectors
    gate = hinged_below(a,tau,False,2*lam)
    gap = (gate-lam).lower()
    assert gap > 0
    A = beta*beta*basis.xxxx+2*beta*basis.xxyy+basis.yyyy
    Ap = 2*beta*basis.xxxx+2*basis.xxyy
    App = basis.xxxx
    B = -(beta*basis.xx+basis.yy) if tau is None else basis.expand
    Bp = -basis.xx if tau is None else 0*basis.expand
    ip = basis.expand.transpose()*basis.gram
    metric,metric_p = ip*B, ip*Bp
    r,n = residual_bound(basis,beta,eigen,vectors,-h,h,tau is None)
    n2 = n*n
    gram = basis.gram
    p2 = n.upper() if tau is not None else (2*n.upper()/arb.pi()).abs_upper()
    vp = upper_over(inner(v,metric,v),inner(v,metric_p,v),h).sqrt()
    brnorm = arb(1) if tau is not None else 2/arb.pi()
    tx = upper_over(lam,ldot,h)
    gap = (gate-(lam+h*ldot.abs_upper())).lower()
    s = (brnorm*r/(gap*n.lower()))**2
    assert s < arb("0.25")
    dl = brnorm*r/(n.lower()*(1-s).sqrt())
    cap = tx+dl
    gap_derivative = (gate-cap).lower()
    assert gap_derivative > 0
    err_d = n.upper()*(s+s*s).sqrt()
    if tau is None:
        err_b = (cap*(n.upper()*s)**2+gate*(brnorm*r/gap)**2).sqrt()
        bu = n.upper()*cap.sqrt()
        bpu = a*a*bu
        bp_e = a*a*err_b
        n_term = a*a*n.upper()*err_d
    else:
        err_b = err_d
        bu = n.upper()
        bpu = bp_e = n_term = arb(0)
    err_a = tx*err_b+dl*bu+r
    m2 = 1+2*arb(2).sqrt()*a*(a+1)*(a+6)/3
    ap_e = 2*a*a*m2*err_a
    f0 = ip*(Ap-lam*Bp-ldot*B)
    f1 = ip*(2*App-2*ldot*Bp)
    form_defect = (inner(p,f0,p).abs_upper()
                   +h*(2*inner(v,f0,p)+inner(p,f1,p)).abs_upper()
                   +h*h*(inner(v,f0,v)+2*inner(v,f1,p)).abs_upper()
                   +h*h*h*inner(v,f1,v).abs_upper())
    dot_err = (form_defect+2*p2*(ap_e+tx*bp_e))/n2.lower()
    if tau is None:
        dot_err += dl*a*a
    r1 = (A-lam*B)*v+(Ap-lam*Bp-ldot*B)*p
    r2 = (Ap-lam*Bp-ldot*B)*v+(App-ldot*Bp)*p
    r3 = (App-ldot*Bp)*v
    rv = norm(r1,gram)+2*h*norm(r2,gram)+3*h*h*norm(r3,gram)
    bv = norm(B*v,gram)+h*norm(Bp*v,gram)
    source = rv+dl*bv+ap_e+tx*bp_e+dl*bpu+ldot.abs_upper()*err_b+dot_err*bu
    first = (n_term+vp*err_d)/n.lower()
    perp = brnorm*source/gap_derivative
    if tau is None:
        err_b_deriv = (cap*first*first+gate*perp*perp).sqrt()
    else:
        err_b_deriv = (first*first+perp*perp).sqrt()
    weight = weighted_constant(a)
    error = (weight*err_a).abs_upper()
    derivative_error = (weight*(source+cap*err_b_deriv)).abs_upper()

    # On x² <= 7/8 the function stays positive. On the complementary
    # region the derivative in beta is uniformly positive.
    v_grid = coefficients(basis.reduced*v,basis.powers)
    p_grid = coefficients(basis.reduced*p,basis.powers)
    p_grid = [[x+arb(0,(h*y).abs_upper()) for x,y in zip(row,drow)] for row,drow in zip(p_grid,v_grid)]
    degree = len(p_grid)-1
    slope_grid = [
        [degree*(x-y) for x,y in zip(row,next_row)]
        for row,next_row in zip(p_grid,p_grid[1:])
    ]
    for _ in range(3):
        low,p_grid = split(p_grid,1)
        assert positive(low,error)[0]
        _,v_grid = split(v_grid,1)
        _,slope_grid = split(slope_grid,1)
    valid,boxes = positive(v_grid,derivative_error)
    assert valid,(derivative_error,boxes)

    # The inverse of A=Delta_beta^2 on clamped polynomials maps degree d
    # to degree d+4. Repeated lambda*A^{-1}*B gives polynomials converging
    # to the first spectral projection of p(t). The increments after
    # division by the squared boundary factor satisfy a geometric bound.
    # Markov's inequality on s=x^2 bounds their derivatives at fixed
    # t=y^2/(1-x^2), and the degree increases by at most two per step.
    ratio = (cap/gate).upper()
    assert ratio < 1
    if tau is None:
        bp = norm(B*p,gram)+h*norm(B*v+Bp*p,gram)+h*h*norm(Bp*v,gram)
        accumulated = (degree+1)**2+(4*cap/arb.pi()**2)*degree_sum(degree+2,1,ratio)
    else:
        bp = n.upper()
        accumulated = degree_sum(degree+2,2,ratio)
    axis_error = (2*weight*(r+dl*bp)*accumulated).abs_upper()
    assert positive(slope_grid,axis_error)[0],axis_error
    parameter_ceiling, axis_ceiling = ("4e-4", "4.8e-11") if tau is None else ("2.5e-3", "1.2e-11")
    assert derivative_error < arb(parameter_ceiling), derivative_error
    assert axis_error < arb(axis_ceiling), axis_error
    print(f"{tau=} {a0=} {a1=} weighted error={error.str(8)} "
          f"parameter derivative error={derivative_error.str(8)} boxes={boxes} "
          f"spatial derivative error={axis_error.str(8)}",flush=True)


if __name__ == "__main__":
    ctx.dps = 95
    basis = DiskBasis(21)
    certify_window(basis,None,"2.0466244449267","2.0466244450124")
    certify_window(basis,0,"3.4709171836579","3.4709171837415")
