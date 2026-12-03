"""Print TikZ coordinates for independent illustrative Ritz profiles."""

from flint import arb, ctx

from disk_ritz import DiskBasis


if __name__ == "__main__":
    ctx.dps = 70
    basis = DiskBasis(11)
    for a,tau in (("2",None),("2.25",None),("3.25",0),("4",0)):
        _,_,p,_ = basis.trial(a,tau)
        print(f"% a={a} tau={tau}")
        for i in range(25):
            x = arb(82)/100+arb(18*i)/2400
            w = sum(p[k,0]*x**j for k,(j,l) in enumerate(basis.powers) if l == 0)
            print(f"({float(x):.5f},{float(100*w/p[0,0]):.6f})",end=" ")
            if i % 5 == 4:
                print()
