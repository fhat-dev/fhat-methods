# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""One-dimensional real periodic collocation with normalized forward Fourier coefficients."""
from cmath import exp
from functools import lru_cache
from math import cos, fsum, pi, sin, tanh


@lru_cache(maxsize=16)
def roots(n):
    if n < 2:
        raise ValueError("at least two distinct periodic sites required")
    return tuple(exp(-2j*pi*j/n) for j in range(n))


def forward(u):
    n = len(u)
    table = roots(n)
    return [sum(v*table[(j*k)%n] for j,v in enumerate(u))/n for k in range(n)]


def real_inverse(coeffs):
    n = len(coeffs)
    table = roots(n)
    values = [sum(v*table[(j*k)%n].conjugate() for k,v in enumerate(coeffs)) for j in range(n)]
    if max(abs(v.imag) for v in values) > 1e-10*(1+max(abs(v) for v in values)):
        raise ValueError("Fourier output lacks conjugate symmetry")
    return [v.real for v in values]


def modes(n):
    return [k if k <= n//2 else k-n for k in range(n)]


def functional(u, length, alpha, beta, pointwise, residual):
    """Return V, mu_hat. pointwise returns F,F'. residual returns V2 and its force coefficients."""
    if length <= 0 or alpha < 0 or beta < 0:
        raise ValueError("positive domain length and nonnegative quadratic coefficients required")
    n = len(u)
    coeff = forward(u)
    diag = [alpha+beta*(2*pi*k/length)**2 for k in modes(n)]
    extra, extra_force = residual(coeff,length)
    local, slopes = zip(*(pointwise(x) for x in u), strict=True)
    energy = length*fsum(d*abs(a)**2 for a,d in zip(coeff,diag))/2 + length*fsum(local)/n + extra
    force = [d*a+b+c for d,a,b,c in zip(diag,coeff,forward(slopes),extra_force,strict=True)]
    return energy, force


def cosine_head(local):
    return lambda x: (local*(1-cos(x)), local*sin(x))


def bounded_residual(strength):
    """A bounded function of spectral power with its real-field variational derivative."""
    def residual(coeff,length):
        weights = [k*k/(1+k*k) for k in modes(len(coeff))]
        power = fsum(w*abs(a)**2 for w,a in zip(weights,coeff))/2
        t = tanh(power)
        return (length*strength*t,
                [strength*(1-t*t)*w*a for w,a in zip(weights,coeff)])
    return residual


def energy_force(u, length, alpha, beta, local, spectral):
    energy, force = functional(u,length,alpha,beta,cosine_head(local),bounded_residual(spectral))
    return [energy,real_inverse(force)]


def symbols(n, real_head, imag_head):
    """Heads cover modes 0..floor(n/2). Complete the opposite signs by conjugation."""
    if len(real_head) != n//2+1 or len(imag_head) != len(real_head):
        raise ValueError("one head entry per nonnegative frequency required")
    values = []
    for k in modes(n):
        odd = 0. if k == 0 or (n%2 == 0 and k == n//2) else imag_head[abs(k)]*(1 if k>0 else -1)
        values.append(complex(real_head[abs(k)]**2,odd))
    return values


def transport(mu, real_head, imag_head):
    mult = symbols(len(mu),real_head,imag_head)
    return real_inverse([-g*a for g,a in zip(mult,forward(mu))])


def step(u, dt, length, alpha, beta, pointwise, residual, transport_heads):
    if dt <= 0:
        raise ValueError("time step must be positive")
    _, force = functional(u,length,alpha,beta,pointwise,residual)
    mult = symbols(len(u),*transport_heads(u))
    velocity = real_inverse([-g*a for g,a in zip(mult,force)])
    return [x+dt*v for x,v in zip(u,velocity)]


def window_loss(states, horizon, predict):
    """Eq. (48). Sum all squared physical-grid errors for every valid rollout start."""
    if not 1 <= horizon < len(states):
        raise ValueError("horizon must fit a complete window")
    total = 0.
    for start in range(len(states)-horizon):
        u = states[start]
        for offset in range(1,horizon+1):
            u = predict(u)
            total += fsum((a-b)**2 for a,b in zip(u,states[start+offset],strict=True))
    return total


def rollout_loss(states, horizon, dt, length, alpha, beta, local, spectral, real_head, imag_head):
    local_fn, residual = cosine_head(local), bounded_residual(spectral)
    def predict(u):
        return step(u,dt,length,alpha,beta,local_fn,residual,lambda _: (real_head,imag_head))
    return window_loss(states,horizon,predict)


def wave_loss_gradient(amplitudes, horizon, dt, length, weights):
    """Differentiate a fixed two-stage training example in the fundamental Fourier mode."""
    beta, mobility_head, skew = weights
    states = [[a, b, -a, -b] for a, b in amplitudes]
    loss = rollout_loss(
        states, horizon, dt, length, 1., beta, 0., 0.,
        [0., mobility_head, 0.], [0., skew, 0.],
    )
    wavenumber_squared = (2*pi/length)**2
    energy_symbol = 1+beta*wavenumber_squared
    transport_symbol = complex(mobility_head**2, skew)
    step_factor = 1-dt*energy_symbol*transport_symbol
    factor_derivatives = [
        -dt*transport_symbol*wavenumber_squared,
        -dt*energy_symbol*2*mobility_head,
        -dt*energy_symbol*1j,
    ]
    mode = [complex(a, -b) for a, b in amplitudes]
    gradient = [0., 0., 0.]
    for i in range(len(mode)-horizon):
        for offset in range(1, horizon+1):
            residual = step_factor**offset*mode[i]-mode[i+offset]
            # Four grid sites give 2*abs(residual)**2 in the physical-grid loss.
            scale = 4*residual.conjugate()*offset*step_factor**(offset-1)*mode[i]
            for j, derivative in enumerate(factor_derivatives):
                gradient[j] += (scale*derivative).real
    return [loss, gradient]
