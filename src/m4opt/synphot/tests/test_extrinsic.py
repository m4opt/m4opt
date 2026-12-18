import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.modeling.models import Const1D, Gaussian1D, Scale, Shift
from astropy.time import Time
from synphot import ConstFlux1D

from .._extrinsic import (
    Extrinsic,
    ExtrinsicModel,
    ExtrinsicScaleFactor,
    Grid,
    Variable,
    observing,
)
from .._math import Integral, factorize

LOCATION = EarthLocation(0 * u.m, 0 * u.m, 0 * u.m)
OBSTIME = Time("2024-01-01")
X = np.linspace(0.1, 2, 200)
WEIGHTS = np.full(X.shape, X[1] - X[0])

DEC = Variable(
    "dec", resolve=lambda obs: obs.target_coord.dec.deg, grid=Grid(-90, 90, 32)
)


def targets(dec):
    dec = np.asarray(dec, dtype=float)
    return SkyCoord(np.zeros_like(dec) * u.deg, dec * u.deg)


class Ramp(ExtrinsicModel):
    slope = Extrinsic()

    @staticmethod
    def evaluate(x, slope):
        return slope * x


class Decay(ExtrinsicModel):
    dec = Extrinsic(DEC)

    @staticmethod
    def evaluate(x, dec):
        return np.exp(-x * (1 + dec / 90))


class Latitude(ExtrinsicScaleFactor):
    def at(self, observer_location, target_coord, obstime):
        return 1 + target_coord.dec.deg**2


def ramp(variable):
    model = Ramp()
    model.slope.variable = variable
    return model


def kernel(term):
    return sorted((f.model.name, e) for f, e in term.kernel)


def test_factorize_expands_products_of_sums():
    """Multiply out products of sums and combine like terms."""
    a, b = Gaussian1D(name="a"), Gaussian1D(name="b")
    terms = factorize(Const1D(2) * (a + b) * a)
    assert sorted((t.number, kernel(t)) for t in terms) == [
        (2, [("a", 1), ("b", 1)]),
        (2, [("a", 2)]),
    ]


def test_factorize_separates_achromatic_factors():
    """Achromatic factors come out of the integral, and so do their variables."""
    (term,) = factorize(Latitude() * Decay())
    assert [type(f.model) for f, _ in term.scalars] == [Latitude]
    assert [type(f.model) for f, _ in term.kernel] == [Decay]
    assert term.variables == (DEC,)


def test_factorize_compositions():
    """Composing with Scale by a number multiplies; other compositions stay whole."""
    a = Gaussian1D(name="a")
    (term,) = factorize(a | Scale(3))
    assert (term.number, kernel(term)) == (3, [("a", 1)])

    (term,) = factorize(a | Shift(1))
    assert term.number == 1
    ((factor, _),) = term.kernel
    assert factor.model.op == "|"


def test_subtrees_are_evaluated_whole():
    """Evaluate parts of a spectrum that are not expanded as a whole."""
    model = (Decay() | Shift(1)) + (Decay() + Decay()) / Const1D(2)
    with observing(LOCATION, targets(30), OBSTIME):
        result = Integral(model, X, WEIGHTS)()
    expected = (2 * np.exp(-X * (1 + 30 / 90)) + 1) @ WEIGHTS
    assert result == pytest.approx(expected)


def test_factorize_constants():
    """Const1D is a number, but its subclasses such as ConstFlux1D are not."""
    (term,) = factorize(Const1D(2) * ConstFlux1D(1))
    assert term.number == 2
    assert [type(f.model) for f, _ in term.kernel] == [ConstFlux1D]

    (term,) = factorize(Const1D(2) + Const1D(3))
    assert (term.number, term.kernel) == (5, ())

    a = Gaussian1D(name="a")
    assert factorize(a - a) == []


@pytest.mark.parametrize(
    "model",
    [
        pytest.param(lambda: (Latitude() + Const1D(1)) * Decay(), id="positive"),
        pytest.param(lambda: ramp(DEC), id="signed"),
    ],
)
def test_tabulated_integral_matches_direct(model):
    """An integral interpolated from its table matches direct integration."""
    integral = Integral(model(), X, WEIGHTS)
    dec = np.linspace(-89, 89, 100)
    with observing(LOCATION, targets(dec), OBSTIME):
        tabulated = integral()
    # One target at a time is too few to tabulate.
    direct = []
    for d in dec:
        with observing(LOCATION, targets(d), OBSTIME):
            direct.append(integral())
    np.testing.assert_allclose(tabulated, direct, rtol=1e-6, atol=1e-12)


def test_variables_are_computed_once_per_observing_state():
    """However many models share a variable, it is computed once per block."""
    calls = []

    def resolve(obs):
        calls.append(obs)
        return obs.target_coord.dec.deg

    shared = Variable("shared", resolve)
    a, b = ramp(shared), ramp(shared)
    with observing(LOCATION, targets([10, 20]), OBSTIME):
        np.testing.assert_array_equal(a(1.0), [10, 20])
        np.testing.assert_array_equal(b(2.0), [20, 40])
    with observing(LOCATION, targets(30), OBSTIME):
        assert a(1.0) == 30
    assert len(calls) == 2


def test_values_outside_the_grid():
    """A table refuses values outside its grid and passes NaN through."""
    bounded = Variable(
        "bounded",
        resolve=lambda obs: np.where(
            obs.target_coord.dec.deg > 60, np.nan, obs.target_coord.dec.deg
        ),
        grid=Grid(0, 90, 8),
    )
    integral = Integral(ramp(bounded), X, WEIGHTS)
    with observing(LOCATION, targets(np.linspace(0, 89, 10)), OBSTIME):
        result = integral()
    assert np.all(np.isnan(result) == (np.linspace(0, 89, 10) > 60))

    with (
        observing(LOCATION, targets(np.linspace(-10, 50, 10)), OBSTIME),
        pytest.raises(ValueError, match="outside its grid"),
    ):
        integral()


def test_deferred_parameter_needs_an_observing_state():
    """A deferred parameter outside an observing block says how to supply it."""
    with pytest.raises(ValueError, match="Unknown target"):
        Decay()(1.0)


def test_unbound_parameter():
    """A deferred parameter must be bound to a variable."""
    with pytest.raises(ValueError, match="not bound to a variable"):
        Ramp()(1.0)


def test_given_value_overrides_the_variable():
    """A model given a value for an extrinsic parameter is evaluated as usual."""
    assert Decay(dec=0)(1.0) == pytest.approx(np.exp(-1))
