# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Stochastic Onsager heads, whitened PCA skips and the one-step Gaussian objective."""
from math import fsum, log, pi, sqrt
from fit import dot


def covariance(factor):
    return [[dot(a, b) for b in factor] for a in factor]


def cholesky(a):
    n = len(a)
    result = [[0.0]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1):
            remainder = a[i][j] - dot(result[i][:j], result[j][:j])
            if i == j:
                if remainder <= 0:
                    raise ValueError("increment covariance must be positive definite")
                result[i][j] = sqrt(remainder)
            else:
                result[i][j] = remainder / result[j][j]
    return result


def drift(grad_v, lower, skew, alpha=0.0):
    """lower is a lower triangular mobility factor; skew is an already antisymmetric W."""
    n = len(grad_v)
    if alpha < 0 or len(lower) != n or len(skew) != n or any(len(r) != n for r in [*lower, *skew]):
        raise ValueError("invalid transport dimensions or floor")
    if any(lower[i][j] != 0 or abs(skew[i][j]+skew[j][i]) > 1e-12
           for i in range(n) for j in range(i+1,n)) or any(skew[i][i] != 0 for i in range(n)):
        raise ValueError("need lower triangular L and skew-symmetric W")
    m = covariance(lower)
    return [-dot(row,grad_v) - dot(w,grad_v) - alpha*g
            for row,w,g in zip(m,skew,grad_v,strict=True)]


def transition(start, end, dt, velocity, sigma):
    """Return normalized Euler negative log density and its gradient with respect to velocity."""
    if dt <= 0 or not start or len(sigma) != len(start):
        raise ValueError("need a positive lag and one diffusion row per state")
    residual = [y-x-dt*f for x,y,f in zip(start,end,velocity,strict=True)]
    lower = cholesky(covariance(sigma))
    white = []
    for i, r in enumerate(residual):
        white.append((r-dot(lower[i][:i],white))/lower[i][i])
    nll = (len(start)*log(2*pi*dt) + 2*sum(log(row[i]) for i,row in enumerate(lower))
           + dot(white,white)/dt)/2
    grad = [0.0]*len(start)
    for i in reversed(range(len(start))):
        grad[i] = (-white[i]-sum(lower[j][i]*grad[j] for j in range(i+1,len(start))))/lower[i][i]
    return [nll,grad]


def coordinates(x, observed, projection, residual):
    """x is centered with the training mean; observed is a vector in its original units."""
    return list(observed) + [dot(row,x)+r for row,r in zip(projection,residual,strict=True)]


def reconstruct(hidden, inverse, residual):
    return [dot(row,hidden)+r for row,r in zip(inverse,residual,strict=True)]


def rec_loss(x, decoded, pca_decoded, penalty, floor=1e-15):
    if penalty < 0 or floor <= 0:
        raise ValueError("need a nonnegative penalty and positive log floor")
    err = sum((u-v)**2 for u,v in zip(x,decoded,strict=True))
    baseline = sum((u-v)**2 for u,v in zip(x,pca_decoded,strict=True))
    return err + penalty * max(0., log(max(err,floor))-log(max(baseline,floor)))


def joint_loss(pairs, encoder, decoder, pca_decoder, dynamics, weight=0.01, penalty=1.0):
    """Callbacks receive centered samples. decoder takes learned closure variables only."""
    if not pairs or weight < 0:
        raise ValueError("need samples and a nonnegative reconstruction weight")
    values = []
    for x, y, dt in pairs:
        observed, hidden = encoder(x)
        next_observed, next_hidden = encoder(y)
        z = [*observed,*hidden]
        f, sigma = dynamics(z)
        nll, _ = transition(z,[*next_observed,*next_hidden],dt,f,sigma)
        values.append(nll + weight*rec_loss(x,decoder(hidden),pca_decoder(x),penalty))
    return fsum(values)/len(values)


def closure_loss_gradient(pairs, weights, weight, penalty):
    """Fixed two-coordinate model for checking derivatives through encoded pairs."""
    scale, stiffness, noise = weights

    def encode(x):
        return [x[0]], [scale*x[1]]

    def dynamics(z):
        return [-z[0], -stiffness*z[1]], [[1., 0.], [0., noise]]

    loss = joint_loss(
        pairs, encode, lambda h: [0., h[0]], lambda x: [0., x[1]],
        dynamics, weight, penalty,
    )
    derivatives = []
    for x, y, lag in pairs:
        residual = scale*(y[1]-x[1]+lag*stiffness*x[1])
        variance = lag*noise**2
        error = x[0]**2 + ((1-scale)*x[1])**2
        d_scale = residual*(y[1]-x[1]+lag*stiffness*x[1])/variance
        # The fixed case keeps both log arguments above the floor and the penalty active.
        d_scale += weight*(1+penalty/error)*2*(scale-1)*x[1]**2
        d_stiffness = residual*lag*scale*x[1]/variance
        d_noise = (1-residual**2/variance)/noise
        derivatives.append([d_scale, d_stiffness, d_noise])
    return [loss, [fsum(column)/len(pairs) for column in zip(*derivatives)]]
