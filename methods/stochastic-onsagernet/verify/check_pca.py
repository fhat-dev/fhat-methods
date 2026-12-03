# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Verify whitening, projection and rank handling without assuming eigenvector signs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"reference"))
from fit import dot
from pca import whitening

samples = [[3.,3.,0.],[-3.,-3.,0.],[1.,-1.,0.],[-1.,1.,0.]]
p, inverse = whitening(samples,2)
codes = [[dot(row,x) for row in p] for x in samples]
for i in range(2):
    for j in range(2):
        moment = sum(z[i]*z[j] for z in codes)/len(codes)
        assert abs(moment - float(i == j)) < 1e-12
for z,x in zip(codes,samples):
    assert max(abs(dot(row,z)-v) for row,v in zip(inverse,x)) < 1e-12
try:
    whitening(samples,3)
except ValueError:
    pass
else:
    raise AssertionError("rank-deficient whitening accepted")
print("PASS unit covariance, exact reconstruction in the retained space and rank rejection")
