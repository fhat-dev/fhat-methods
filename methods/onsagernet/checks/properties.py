# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""The skew term does zero work even when the drive injects energy."""
def check_properties(port):
    grad = [1.25, -0.75]
    lower = [[0.5, 0.0], [0.2, 0.7]]
    upper = [[0., -1.6], [0., 0.]]
    force = [0.3, -0.2]
    f = port.drift(grad, lower, upper, force, 0.1)
    work = sum(a*(b-c) for a, b, c in zip(grad, f, force))
    expected = -(0.5*grad[0]+0.2*grad[1])**2 - (0.7*grad[1])**2 - 0.1*sum(a*a for a in grad)
    return [] if abs(work-expected) < 1e-10 else ["unforced dissipation plus external power"]
