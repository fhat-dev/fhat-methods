# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check invariance to reordering and mass-preserving uniform replication."""


def check_properties(port):
    groups = [[[.4,-.7],[.9,.3],[-.5,.8]], [[.2,.65],[-.3,.27]]]
    args = ([[.6,-.2],[-.9,.31]], [.15,.1], [[.2,.7]], [.1])
    original = port.encode(groups, *args)
    reordered = port.encode([list(reversed(g)) for g in groups], *args)
    replicated = port.encode([groups[0]*2,groups[1]*3], *args)
    for result in (reordered, replicated):
        if len(original) != 2 or len(result) != 2:
            return ["one pooled feature per species"]
        if not all(abs(a-b) <= 1e-12 for a, b in zip(original, result)):
            return ["species-preserving permutation or mean pooling"]
    q = [.4,-.5]
    target = port.target_logpdf(groups[0], q, .5)
    replicated_target = port.target_logpdf(list(reversed(groups[0]))*3, q, .5)
    if not abs(target-replicated_target) <= 1e-12:
        return ["normalized target density under reordering and replication"]
    return []
