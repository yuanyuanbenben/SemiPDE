"""Simulation cases assembled into runnable ``(spec, config)`` pairs.

The cases are ``rd`` (reaction-diffusion), ``burg`` (forced Burgers with input
``Z``), ``advz`` (advection with ``Z``), ``np`` (Nernst--Planck), ``fhn``
(FitzHugh--Nagumo) and ``ns`` (three-dimensional Navier--Stokes).
"""


from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

from .config import CaseConfig, InputSpec
from .grids import Grid, TimeGrid
from .pde import (
    AdvectionDiffusionThetaZ,
    ForcedBurgers,
    FitzHughNagumo,
    NavierStokes3D,
    NernstPlanck,
    PDESpec,
    ReactionDiffusion,
)

__all__ = ["Case", "CASES", "build", "main_text_cases", "supplement_cases", "summary_table"]

TRAIN_CURVES, VAL_CURVES, TEST_CURVES = 64, 16, 16


@dataclass
class Case:
    """A spec, its configuration, and where it belongs in the paper."""

    key: str
    title: str
    spec: PDESpec
    config: CaseConfig
    placement: str = "main"  # "main" or "supp"
    note: str = ""

    @property
    def n_curves(self) -> int:
        return self.config.M + self.config.n_val + self.config.n_test

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"<Case {self.key}: {self.title} ({self.placement})>"


def _curves(train: int, val: int, test: int) -> Dict[str, int]:
    return {"M": train, "n_val": val, "n_test": test}


def case1_rd(
    n_grid: int = 32,
    sigma: float = 0.1,
    n_t: int = 25,
    alt_ic: bool = False,
    mechanism_inputs: str = "state",
    inner_inputs: Optional[str] = None,
    theta_true: float = 1e-2,
    **extra,
) -> Case:
    grid = Grid.from_ranges([[-1.0, 1.0]], [n_grid], periodic=True)
    spec = ReactionDiffusion(grid, theta_true=theta_true, alt_ic=alt_ic,
                             mechanism_inputs=mechanism_inputs,
                             inner_inputs=inner_inputs)
    config = CaseConfig(
        name=f"rd-n{n_grid}-s{sigma}",
        grid=grid,
        time=TimeGrid(0.0, 2.5, n_t, include_endpoint=True),
        d_y=1,
        sigma=sigma,
        **{**_curves(TRAIN_CURVES, VAL_CURVES, TEST_CURVES), **extra},
    )
    return Case(
        key="rd",
        title="Fisher--KPP reaction--diffusion (Example 1, no Z)",
        spec=spec,
        config=config,
        placement="main",
        note="theta = 1e-2, f(u) = u(1-u).",
    )


def case2_fhn(
    n_grid: int = 8,
    sigma: float = 0.1,
    n_t: int = 25,
    inner_inputs: Optional[str] = None,
    **extra,
) -> Case:
    grid = Grid.from_ranges([[-1.0, 1.0]] * 2, [n_grid, n_grid], periodic=True)
    spec = FitzHughNagumo(grid, inner_inputs=inner_inputs)
    config = CaseConfig(
        name=f"fhn-n{n_grid}-s{sigma}",
        grid=grid,
        time=TimeGrid(0.0, 2.5, n_t, include_endpoint=True),
        d_y=2,
        sigma=sigma,
        n_counted_fields=2,
        **{**_curves(TRAIN_CURVES, VAL_CURVES, TEST_CURVES), **extra},
    )
    return Case(
        key="fhn",
        title="FitzHugh--Nagumo (Case 2, two coupled fields)",
        spec=spec,
        config=config,
        placement="main",
        note="theta = (1e-3, 3e-3).  Both fields are counted in n.",
    )


def case3_np(n_grid: int = 32, sigma: float = 0.1, n_t: int = 25,
             inner_inputs: Optional[str] = None, **extra) -> Case:
    grid = Grid.from_ranges([[-1.0, 1.0]] * 2, [n_grid, n_grid], periodic=True)
    spec = NernstPlanck(grid, inner_inputs=inner_inputs)
    config = CaseConfig(
        name=f"np-n{n_grid}-s{sigma}",
        grid=grid,
        time=TimeGrid(0.0, 2.5, n_t, include_endpoint=True),
        d_y=1,
        sigma=sigma,
        **{**_curves(TRAIN_CURVES, VAL_CURVES, TEST_CURVES), **extra},
    )
    return Case(
        key="np",
        title="Nernst--Planck (Case 3)",
        spec=spec,
        config=config,
        placement="supp",
        note="theta = (7e-3, 5.33e-3).  The unknown mechanism reads x, not u.",
    )


def case4_ns(n_grid: int = 8, sigma: float = 0.1, n_t: int = 25,
             inner_inputs: Optional[str] = None, **extra) -> Case:
    grid = Grid.from_ranges([[-1.0, 1.0]] * 3, [n_grid] * 3, periodic=True)
    spec = NavierStokes3D(grid, inner_inputs=inner_inputs)
    config = CaseConfig(
        name=f"ns-n{n_grid}-s{sigma}",
        grid=grid,
        time=TimeGrid(0.0, 2.5, n_t, include_endpoint=True),
        d_y=3,
        sigma=sigma,
        n_counted_fields=1,
        **{**_curves(TRAIN_CURVES, VAL_CURVES, TEST_CURVES), **extra},
    )
    return Case(
        key="ns",
        title="3-D Navier--Stokes momentum equation (Case 4)",
        spec=spec,
        config=config,
        placement="supp",
        note="theta_1, theta_2 are 3-vectors; only one field is counted in n.",
    )


_BURG_Q0 = ((0.3, "sin"), (0.2, "cos2"), (0.1, "sin3"))


def case_burgers(
    n_grid: int = 32,
    sigma: float = 0.1,
    n_t: int = 25,
    pi: float = 0.5,
    t_end: float = 2.5,
    nu: float = 0.125,
    theta_true: float = 0.2,
    q_modes: Optional[Sequence[tuple]] = None,
    inner_inputs: Optional[str] = None,
    **extra,
) -> Case:
    """The paper's Example 2 with a two-valued input sampled at frequency ``pi``.

    ``pi = 0.5`` is the balanced design; ``pi = 1.0`` is the negative control, in
    which every observation carries the same forcing sign and ``theta`` becomes
    unidentified through ``(theta, q) -> (theta + c, q - c z_0 g)``.  The
    supplement's ``I_eff`` calibration is exact only at the zero background, so
    this case is run with the paper's nonzero ``theta`` and the calibration is
    reported separately.

    **The window is ``[0, 2.5]``**, matching Cases 1--2.  The viscosity is
    ``nu = 0.125`` and the forcing is ``q_0 = 0.12 sin x + 0.08 cos 2x +
    0.04 sin 3x`` on ``[0, 2 pi]``, i.e. the coefficient list ``(0.3, 0.2,
    0.1)`` divided by ``t_end``.

    ``theta_true`` and ``q_modes`` are only ever moved off the paper's values by
    the supplement's zero-background calibration, where ``(theta_0, q_0) =
    (0, 0)`` is the one setting the analytic ``I_eff`` describes.
    """
    grid = Grid.from_ranges([[0.0, 2 * math.pi]], [n_grid], periodic=True)
    spec = ForcedBurgers(
        grid,
        nu=nu,
        theta_true=theta_true,
        q_modes=tuple((a / t_end, kind) for a, kind in _BURG_Q0)
        if q_modes is None
        else tuple(q_modes),
        inner_inputs=inner_inputs,
    )
    inputs = InputSpec.from_pi(pi) if pi < 1.0 else InputSpec((1.0,), (1.0,))
    config = CaseConfig(
        name=f"burg-n{n_grid}-pi{pi}",
        grid=grid,
        time=TimeGrid(0.0, t_end, n_t, include_endpoint=True),
        d_y=1,
        sigma=sigma,
        inputs=inputs,
        **{**_curves(TRAIN_CURVES, VAL_CURVES, TEST_CURVES), **extra},
    )
    return Case(
        key="burg",
        title=f"Forced Burgers with input Z (Example 2, pi={pi})",
        spec=spec,
        config=config,
        placement="main",
        note=(
            "u_z(0,x)=0; nu=0.125; t_end=2.5; g(x)=sin x; "
            "q_0 = 0.12 sin x + 0.08 cos 2x + 0.04 sin 3x "
            "(= (0.3, 0.2, 0.1)/2.5, with nu = 0.05*2.5).  The sin x overlap "
            "between g and q_0 makes theta identifiable only from the "
            "difference between the two forcing directions."
        ),
    )


def case_advz(
    n_grid: int = 32,
    sigma: float = 0.1,
    n_t: int = 25,
    pi: float = 0.5,
    t_end: float = 2.5,
    inner_inputs: Optional[str] = None,
    **extra,
) -> Case:
    """The new case: ``Z`` flips the sign of the advection in a known operator.

    ``d_t u + (v_0 + z v_1) d_x u = theta d_xx u + f(u)`` on the circle, with
    ``v_0 = 0.5``, ``v_1 = 0.4`` known, ``theta`` estimated and ``f`` shared.
    Unlike the Burgers case the initial condition is a random smooth profile per
    trajectory, so the ``M`` curves genuinely differ and the unknown ``f`` must
    be identified from the state rather than from the coordinate.
    """
    grid = Grid.from_ranges([[0.0, 2 * math.pi]], [n_grid], periodic=True)
    spec = AdvectionDiffusionThetaZ(grid, theta_true=5e-2,
                                    inner_inputs=inner_inputs)
    inputs = InputSpec.from_pi(pi) if pi < 1.0 else InputSpec((1.0,), (1.0,))
    config = CaseConfig(
        name=f"advz-n{n_grid}-pi{pi}",
        grid=grid,
        time=TimeGrid(0.0, t_end, n_t, include_endpoint=True),
        d_y=1,
        sigma=sigma,
        inputs=inputs,
        **{**_curves(TRAIN_CURVES, VAL_CURVES, TEST_CURVES), **extra},
    )
    return Case(
        key="advz",
        title=f"Advection--diffusion with input Z (new case, pi={pi})",
        spec=spec,
        config=config,
        placement="main",
        note=(
            "v_0=0.5, v_1=0.4, theta=5e-2, f(u)=u(1-u).  Z changes a known "
            "operator (the advection speed) without entering f."
        ),
    )


CASES = {
    "rd": case1_rd,
    "fhn": case2_fhn,
    "np": case3_np,
    "ns": case4_ns,
    "burg": case_burgers,
    "advz": case_advz,
}

MAIN_KEYS = ("rd", "fhn", "burg", "advz")
SUPP_KEYS = ("np", "ns")


def build(key: str, **overrides) -> Case:
    """Construct a case by key, forwarding ``overrides`` to its factory."""
    try:
        factory = CASES[key]
    except KeyError as exc:
        raise KeyError(f"unknown case {key!r}; known: {sorted(CASES)}") from exc
    return factory(**overrides)


def main_text_cases(**overrides) -> Dict[str, Case]:
    return {k: build(k, **overrides) for k in MAIN_KEYS}


def supplement_cases(**overrides) -> Dict[str, Case]:
    return {k: build(k, **overrides) for k in SUPP_KEYS}


def summary_table(cases: Optional[Dict[str, Case]] = None) -> str:
    """A fixed-width table of the sample-size bookkeeping, for the record.

    Printing this next to any result makes the ``n_traj`` versus ``n_total``
    distinction impossible to misread, which is exactly the ambiguity that made
    the size column of the original tables hard to reconcile.
    """
    cases = CASES if cases is None else cases
    header = (
        f"{'case':<6}{'where':<7}{'grid':<12}{'n_t':<5}{'d_y':<5}"
        f"{'n_traj':<9}{'M':<5}{'n_total':<9}"
    )
    lines = [header, "-" * len(header)]
    for factory in cases.values():
        case = factory() if callable(factory) else factory
        cfg = case.config
        lines.append(
            f"{case.key:<6}{case.placement:<7}{str(cfg.grid.shape):<12}"
            f"{cfg.time.n_obs:<5}{cfg.d_y:<5}{cfg.n_traj:<9}"
            f"{cfg.M:<5}{cfg.n_total:<9}"
        )
    return "\n".join(lines)
