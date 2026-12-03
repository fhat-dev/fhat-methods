# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check a drift gradient by independently differentiating the returned likelihood."""
def check_properties(port):
    x,y,f,sigma,dt = [0.3,-0.1],[0.22,0.27],[0.7,-0.25],[[0.5,0.2],[-0.1,0.6]],0.07
    _, grad = port.transition(x,y,dt,f,sigma)
    for j in range(2):
        plus,minus = f.copy(),f.copy()
        plus[j] += 1e-6
        minus[j] -= 1e-6
        fd = (port.transition(x,y,dt,plus,sigma)[0]-port.transition(x,y,dt,minus,sigma)[0])/2e-6
        if abs(fd-grad[j]) > 1e-6:
            return ["negative log-likelihood drift gradient"]
    return []
