# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check time reversal, vanishing reversible current and invariance to a noise-basis rotation."""
def check_properties(port):
    gradient = [1.3,-0.8]
    sigma = [[1.,0.3],[-0.2,1.4]]
    dm, dw = [0.3,0.1], [0.7,-0.2]
    rev, irr, total = port.decompose(gradient,sigma,[0.6],dm,dw)
    rev2, irr2, back = port.decompose(gradient,sigma,[-0.6],dm,[-v for v in dw])
    if max(abs(a-b) for a,b in zip(rev,rev2)) > 1e-10 or max(abs(a+b) for a,b in zip(irr,irr2)) > 1e-10:
        return ["forward and reversed drift split"]
    if max(abs(t+b-2*r) for t,b,r in zip(total,back,rev)) > 1e-10:
        return ["time reversal average"]
    rotated = [[-b,a] for a,b in sigma]
    rate = port.local_epr(irr,sigma)
    if rate <= 0 or abs(port.local_epr(irr,rotated)-rate) > 1e-10 or port.local_epr([0.,0.],sigma) != 0:
        return ["noise basis and EPR"]
    return []
