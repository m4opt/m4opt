"""Model parameters that take their values from where and when targets are observed."""

from abc import abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.modeling import Fittable1DModel, Model, Parameter
from astropy.time import Time
from astropy.utils.state import ScienceState

error = """\
Unknown target. Please evaluate the model by providing the position and \
observing time in a `with:` statement, like this:
    from m4opt.synphot import observing
    with observing(observer_location=loc, target_coord=coord, obstime=time):
        ...  # evaluate model here\
"""


@dataclass
class State:
    observer_location: EarthLocation
    target_coord: SkyCoord
    obstime: Time
    # Values of variables, each computed once per observing state.
    values: dict = field(default_factory=dict, init=False, repr=False, compare=False)


class state(ScienceState):
    """Context manager for global target coordinates and observing time."""

    _value: State | None = None

    @staticmethod
    def validate(value):
        if value is None:
            raise ValueError(error)
        # Check that observing state elements are broadcastable to a common shape
        np.broadcast_shapes(
            *(
                arg.shape
                for arg in (value.observer_location, value.target_coord, value.obstime)
            )
        )
        return value


def observing(observer_location: EarthLocation, target_coord: SkyCoord, obstime: Time):
    """
    Evaluate models for targets observed from a location at a time.

    Within the ``with`` block, models whose parameters depend on where and when
    targets are observed take their values from these arguments, which must
    broadcast against each other.

    Parameters
    ----------
    observer_location
        Location of the observer.
    target_coord
        Coordinates of the targets.
    obstime
        Time of the observations.

    Returns
    -------
    contextlib.AbstractContextManager
        Context manager that makes the observing state apply.
    """
    return state.set(State(observer_location, target_coord, obstime))


@dataclass(frozen=True)
class Grid:
    """
    Values of a variable at which to tabulate integrals.

    Points are spaced evenly in ``asinh(value / width)``, which is nearly even
    below ``width`` and nearly logarithmic above it, or evenly in the value if
    ``width`` is None.
    """

    start: float
    stop: float
    num: int
    width: float | None = None

    def forward(self, value):
        """Map values of the variable to the coordinates of the grid."""
        value = np.asarray(value, dtype=float)
        return value if self.width is None else np.arcsinh(value / self.width)

    def coordinates(self):
        """Return the grid points in the coordinates used for interpolation."""
        return np.linspace(self.forward(self.start), self.forward(self.stop), self.num)

    def values(self):
        """Return the grid points as values of the variable."""
        values = self.coordinates()
        if self.width is not None:
            values = self.width * np.sinh(values)
        # Exact ends, so that values at the edges of the range are inside it.
        values[0], values[-1] = self.start, self.stop
        return values


@dataclass(frozen=True, eq=False)
class Variable:
    """
    A quantity that depends on the observing state and that models share.

    Variables are compared by identity. Models that share one share an axis of
    any table of their integrals, and it is computed once per observing state.
    A variable with a grid can be tabulated over it; one without, such as a
    scale factor that is never integrated over wavelength, cannot.
    """

    name: str
    resolve: Callable[[State], Any]
    grid: Grid | None = None

    def __call__(self):
        """Return the variable's values for the current observing state."""
        obs = state.get()
        if self not in obs.values:
            obs.values[self] = np.asarray(self.resolve(obs), dtype=float)
        return obs.values[self]

    def __repr__(self):
        return f"Variable({self.name!r})"

    # Astropy deep-copies a model's parameters whenever the model is
    # instantiated, and the copies must refer to the same variable.
    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


class Extrinsic(Parameter):
    """
    A model parameter whose value comes from a variable.

    A model given a value for the parameter keeps it. Otherwise the value is
    NaN, which defers it to the variable within an observing block. The
    variable may be left out and set on each instance as
    ``model.param.variable``.
    """

    def __init__(self, variable: Variable | None = None, **kwargs):
        kwargs.setdefault("default", np.nan)
        kwargs.setdefault("fixed", True)
        super().__init__(**kwargs)
        self.variable = variable

    @property
    def deferred(self) -> bool:
        """Whether the value is left to the variable."""
        return bool(np.all(np.isnan(self.value)))


def deferred_variables(model: Model) -> dict[str, Variable]:
    """Map the names of a leaf model's deferred parameters to their variables."""
    result = {}
    for name in model.param_names:
        param = getattr(model, name)
        if isinstance(param, Extrinsic) and param.deferred:
            if param.variable is None:
                raise ValueError(
                    f"parameter {name!r} of {type(model).__name__} is deferred "
                    "but is not bound to a variable"
                )
            result[name] = param.variable
    return result


def evaluate_leaf(
    model: Model, x, values: Mapping[Variable, np.ndarray] | None = None
) -> np.ndarray:
    """
    Evaluate a model that is not compound.

    Deferred parameters take their values from ``values`` if it is given, or
    else from the observing state. Their values go to ``evaluate`` as they
    are, so they have to broadcast against ``x``.
    """
    variables = deferred_variables(model)
    params = [
        (variables[name]() if values is None else values[variables[name]])
        if name in variables
        else np.asarray(getattr(model, name).value, dtype=float)
        for name in model.param_names
    ]
    return np.asarray(model.evaluate(x, *params))


class ExtrinsicModel(Fittable1DModel):
    """
    Model with :class:`Extrinsic` parameters.

    Astropy cannot call a model whose parameters are arrays shaped like the
    targets, so calling one with deferred parameters goes straight to
    ``evaluate`` with the values for the current observing state.
    """

    def __call__(self, *args, **kwargs):
        if not deferred_variables(self):
            return super().__call__(*args, **kwargs)
        (x,) = args
        return evaluate_leaf(self, x)


class ScaleFactor(ExtrinsicModel):
    """
    Scale factor for spectral models that does not depend on wavelength.

    It comes out of every integral over wavelength, so its variables are never
    tabulated. Subclasses define their parameters and a ``value`` method that
    takes them and returns the factor.
    """

    achromatic = True

    def __call__(self, x):
        return evaluate_leaf(self, x)

    def evaluate(self, x, *params):
        value = np.asarray(self.value(*params), dtype=float)
        return np.broadcast_to(value, np.broadcast_shapes(np.shape(x), value.shape))

    @abstractmethod
    def value(self, *params):
        """Return the scale factor."""
        raise NotImplementedError


class ExtrinsicScaleFactor(ScaleFactor):
    """
    Scale factor for spectral models that depend only on extrinsic parameters.

    Subclasses implement :meth:`at`. Each instance is its own variable, so it
    is computed once per observing state however many models use it.
    """

    scale = Extrinsic()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scale.variable = Variable(type(self).__name__, resolve=self._resolve)

    def _resolve(self, obs: State):
        return self.at(obs.observer_location, obs.target_coord, obs.obstime)

    @staticmethod
    def value(scale):
        return scale

    @abstractmethod
    def at(
        self, observer_location: EarthLocation, target_coord: SkyCoord, obstime: Time
    ) -> float:
        """Evaluate the scale factor at a particular observer location, target coordinate, and time."""
        raise NotImplementedError


class TabularScaleFactor(ScaleFactor):
    """Scale factor given explicitly, for example as an array over targets."""

    scale = Parameter()

    @staticmethod
    def value(scale):
        return scale
