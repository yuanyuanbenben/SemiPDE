"""Case configuration.

The three sample-size quantities are separated:
``n_traj = n_obs * prod(grid.shape) * n_observed_fields`` is the count along
one trajectory, ``M`` is the number of trajectories, and ``n_total = M * n_traj``
is the number of residuals in the empirical loss.
"""


from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional, Sequence, Tuple

from .grids import Grid, TimeGrid


@dataclass(frozen=True)
class InputSpec:
    """The auxiliary variable ``Z``.

    ``values``/``probs`` describe the marginal law of ``Z``.  ``Z`` never enters
    the nonparametric function ``f``; it acts through the known mechanism
    ``L_z``, the forcing, or the known initial/boundary data, per
    Eq. (2) of the paper.
    """

    values: Tuple[float, ...]
    probs: Tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.values) != len(self.probs):
            raise ValueError("values and probs must have the same length")
        s = float(sum(self.probs))
        if abs(s - 1.0) > 1e-9:
            raise ValueError(f"probs must sum to 1, got {s}")

    @classmethod
    def balanced(cls) -> "InputSpec":
        return cls((-1.0, 1.0), (0.5, 0.5))

    @classmethod
    def from_pi(cls, pi: float) -> "InputSpec":
        """``P(Z = 1) = pi`` on ``Z in {-1, 1}``."""
        if not 0.0 <= pi <= 1.0:
            raise ValueError(f"pi must lie in [0, 1], got {pi}")
        return cls((-1.0, 1.0), (1.0 - pi, pi))

    @property
    def n_levels(self) -> int:
        return len(self.values)

    @property
    def pi(self) -> float:
        """``P(Z = 1)`` for the binary case; raises otherwise."""
        if self.values != (-1.0, 1.0):
            raise ValueError("pi is only defined for Z in {-1, 1}")
        return float(self.probs[1])


@dataclass
class CaseConfig:
    """Everything needed to define and fit one simulation case.

    Only the fields that feed the *statistical* notion of size are mandatory;
    the rest have sensible defaults matching the paper's implementation
    details (Euler step 0.001, widths ``[16, 64, 64, 16]``, Adam at 1e-3).
    """

    name: str
    grid: Grid
    time: TimeGrid
    d_y: int = 1

    M: int = 64
    n_val: int = 16
    n_test: int = 16
    inputs: Optional[InputSpec] = None

    sigma: float = 0.1

    hidden: Sequence[int] = (16, 64, 64, 16)
    activation: str = "relu"
    repu_power: int = 1
    normalize: bool = True
    init: str = "gaussian"
    mechanism_shared: bool = True
    theta_init: str = "zero"

    ode_method: str = "rk4"
    ode_step: float = 5e-2
    data_step: float = 5e-2

    epochs: int = 1000
    inner_steps: int = 5
    lr: float = 1e-3
    lambda_n: float = 0.0
    stopping_tau: Optional[float] = None

    n_counted_fields: Optional[int] = None
    n_counted_points: Optional[int] = None
    seed: int = 0
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.hidden = tuple(int(h) for h in self.hidden)
        if self.inputs is not None and self.d_y < 1:
            raise ValueError("d_y must be positive")

    @property
    def n_observed_fields(self) -> int:
        return self.d_y if self.n_counted_fields is None else int(self.n_counted_fields)

    @property
    def n_traj(self) -> int:
        """Scalars per trajectory --- the paper's ``n``."""
        points = (self.grid.size if self.n_counted_points is None
                  else int(self.n_counted_points))
        return self.time.n_obs * points * self.n_observed_fields

    @property
    def n_total(self) -> int:
        """Scalars in the empirical loss --- the ``n`` of Theorems 2--4."""
        return self.M * self.n_traj

    @property
    def dim(self) -> int:
        return self.grid.dim

    def with_(self, **kwargs) -> "CaseConfig":
        """Return a copy with the given fields replaced."""
        return replace(self, **kwargs)

    def size_table(self) -> str:
        """Human-readable summary of the three sizes, for logs and READMEs."""
        return (
            f"{self.name}: n_t={self.time.n_obs}, grid={self.grid.shape}, "
            f"points_counted={self.grid.size if self.n_counted_points is None else self.n_counted_points}, "
            f"fields_counted={self.n_observed_fields} -> n_traj={self.n_traj}; "
            f"M={self.M} -> n_total={self.n_total}"
        )
