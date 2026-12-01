# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""The port checker accepts two correct implementations and catches porting mistakes."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "checks"))
sys.path.insert(0, str(ROOT / "reference"))
import check_port  # noqa: E402
import make_cases  # noqa: E402
from yoshida4 import integrate  # noqa: E402


def reference_port(q0, p0, h, n_steps, mass, force, scheme):
    _, q, p = integrate(q0, p0, h, n_steps, mass, force, scheme=scheme, every=max(n_steps, 1))[-1]
    return q, p


def make_port(*, positive_middle=False, round_weights=False, swap_scheme=False, drop_tail=False,
              stale_force=False, ignore_mass=False, flip_force=False, absolute_step=False):
    """Build three separate Verlet substeps, with optional single mistakes."""
    a = 1 / (2 - 2 ** (1 / 3))
    b = 1 - 2 * a
    if positive_middle:
        b = abs(b)
    if round_weights:
        a, b = round(a, 3), round(b, 3)

    def port(q0, p0, h, n_steps, mass, force, scheme):
        def kick(dt):
            f = force(q0 if stale_force else q)
            return [pi + sign * dt * fi for pi, fi in zip(p, f, strict=True)]

        def drift(dt):
            return [qi + dt * pi / mi for qi, pi, mi in zip(q, p, mass, strict=True)]

        sign = -1 if flip_force else 1
        if ignore_mass:
            mass = [1.0] * len(mass)
        if absolute_step:
            h = abs(h)
        if swap_scheme:
            scheme = "dkd" if scheme == "kdk" else "kdk"
        q, p = list(q0), list(p0)
        for _ in range(n_steps):
            for index, weight in enumerate((a, b, a)):
                dt = h * weight
                last_shear = not (drop_tail and index == 2)
                if scheme == "kdk":
                    p = kick(dt / 2)
                    q = drift(dt)
                    if last_shear:
                        p = kick(dt / 2)
                else:
                    q = drift(dt / 2)
                    p = kick(dt)
                    if last_shear:
                        q = drift(dt / 2)
        return q, p

    return port


if __name__ == "__main__":
    stored = (ROOT / "checks" / "cases.json").read_text()
    assert stored == json.dumps(make_cases.build(), indent=1) + "\n"
    print("PASS checks/cases.json matches the regenerated cases")

    for name, port in (("reference", reference_port), ("independent three-Verlet port", make_port())):
        log = []
        assert check_port.run_checks(port, out=log.append) == 0, "\n".join(log)
        print(f"PASS {name} passes all {len(log)} port checks")

    mutants = {
        "negative middle coefficient replaced by its magnitude": make_port(positive_middle=True),
        "weights rounded to three decimal places": make_port(round_weights=True),
        "KDK and DKD exchanged": make_port(swap_scheme=True),
        "last half kick or half drift omitted": make_port(drop_tail=True),
        "force evaluated at the initial position at every stage": make_port(stale_force=True),
        "momentum used as velocity": make_port(ignore_mass=True),
        "force sign flipped": make_port(flip_force=True),
        "negative step size replaced by its magnitude": make_port(absolute_step=True),
    }
    for name, port in mutants.items():
        failures = check_port.run_checks(port, out=lambda _: None, fixed_only=True)
        assert failures > 0, name
        print(f"PASS fixed cases catch {name} ({failures} failures)")
