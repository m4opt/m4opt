import operator
from dataclasses import dataclass
from math import prod
from typing import Any

import numpy as np
import sympy
from astropy import units as u
from astropy.modeling import Model
from astropy.modeling.functional_models import Const1D, Multiply, Scale
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse.linalg import spsolve
from synphot import SourceSpectrum, SpectralElement

from ._extrinsic import Grid, Variable, deferred_variables, evaluate_leaf

# Operators of compound models, applied to their evaluated operands.
_OPERATORS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "**": operator.pow,
}


def _unique(items):
    return tuple(dict.fromkeys(items))


def _variables(model: Model) -> tuple[Variable, ...]:
    if getattr(model, "op", None) is None:
        return _unique(deferred_variables(model).values())
    return _unique((*_variables(model.left), *_variables(model.right)))


def _evaluate(model: Model, x, values) -> np.ndarray:
    op = getattr(model, "op", None)
    if op is None:
        return evaluate_leaf(model, x, values)
    if op == "|":
        return _evaluate(model.right, _evaluate(model.left, x, values), values)
    if op in _OPERATORS:
        return _OPERATORS[op](
            _evaluate(model.left, x, values), _evaluate(model.right, x, values)
        )
    raise NotImplementedError(f"Don't know how to evaluate operator: {op}")


class Factor(sympy.Dummy):
    """
    A part of a spectrum that is evaluated as a whole.

    It is a leaf model, or a compound model whose operator does not distribute
    over addition, such as a composition with ``|`` that redshifts a spectrum.
    """

    def __new__(cls, model: Model):
        obj = super().__new__(cls, model.name or type(model).__name__)
        obj.model = model
        obj.variables = _variables(model)
        obj.achromatic = getattr(model, "op", None) is None and getattr(
            model, "achromatic", False
        )
        return obj

    def __call__(self, x, values):
        return np.asarray(_evaluate(self.model, x, values), dtype=float)


def _number(value) -> sympy.Expr:
    value = float(value)
    return sympy.Integer(int(value)) if value.is_integer() else sympy.Float(value)


def _to_sympy(model: Model, cache: dict[int, sympy.Expr]) -> sympy.Expr:
    if id(model) not in cache:
        op = getattr(model, "op", None)
        left: Any = getattr(model, "left", None)
        right: Any = getattr(model, "right", None)
        if op in ("+", "-", "*"):
            expr = _OPERATORS[op](_to_sympy(left, cache), _to_sympy(right, cache))
        elif (
            op == "|"
            and type(right) in (Scale, Multiply)
            and np.ndim(right.factor.value) == 0
        ):
            # synphot scales a spectrum by a number this way.
            expr = _to_sympy(left, cache) * _number(right.factor.value)
        elif type(model) is Const1D and np.ndim(model.amplitude.value) == 0:
            # Subclasses such as synphot's ConstFlux1D convert units, so only
            # Const1D itself is a number.
            expr = _number(model.amplitude.value)
        else:
            expr = Factor(model)
        cache[id(model)] = expr
    return cache[id(model)]


@dataclass(frozen=True)
class Term:
    """
    One term of a factored spectrum.

    The term is ``number`` times the product of the achromatic factors
    ``scalars`` times the integral of the product of the remaining factors,
    ``kernel``. Each factor comes with an integer exponent.
    """

    number: float
    scalars: tuple[tuple[Factor, int], ...]
    kernel: tuple[tuple[Factor, int], ...]

    @property
    def variables(self) -> tuple[Variable, ...]:
        """The variables that the integral of the kernel depends on."""
        return _unique(v for f, _ in self.kernel for v in f.variables)


def factorize(model: Model) -> list[Term]:
    """
    Expand a spectrum into a sum of terms that each depend on few variables.

    Products of sums are multiplied out, and in each product the factors that
    do not depend on wavelength are separated from those that are integrated.
    The integral of each term then depends only on its own variables.
    """
    terms = []
    for monomial in sympy.Add.make_args(sympy.expand(_to_sympy(model, {}))):
        if monomial == 0:
            continue
        number, rest = monomial.as_coeff_Mul()
        scalars: list[tuple[Factor, int]] = []
        kernel: list[tuple[Factor, int]] = []
        for f in sympy.Mul.make_args(rest) if rest != 1 else ():
            factor, exponent = f.as_base_exp()
            (scalars if factor.achromatic else kernel).append((factor, int(exponent)))
        terms.append(Term(float(number), tuple(scalars), tuple(kernel)))
    return terms


def _grids(variables: tuple[Variable, ...]) -> list[Grid] | None:
    """Return the variables' grids, or None if any of them has none."""
    grids = [v.grid for v in variables if v.grid is not None]
    return grids if len(grids) == len(variables) else None


def _product(items, x, values):
    return prod((f(x, values) ** e for f, e in items), start=1.0)


class Table:
    """An integral tabulated over the grids of its variables, for interpolation."""

    def __init__(self, variables: tuple[Variable, ...], grids: list[Grid], data):
        self.variables = variables
        self.grids = grids
        if not np.all(np.isfinite(data)):
            raise ValueError(
                "The integral is not finite at every point of the grid of "
                + ", ".join(v.name for v in variables)
            )
        # Extinction makes integrals exponential in their variables, so the
        # logarithm, where it exists, is nearly straight. An integral that
        # underflows to zero is dark either way, so floor it.
        self.log = bool(np.all(data >= 0))
        if self.log:
            data = np.log(np.maximum(data, np.finfo(float).tiny))
        # The default iterative solver stops short of an exact fit, with
        # errors near 1e-4; a direct sparse solve is exact.
        self._interp = RegularGridInterpolator(
            [g.coordinates() for g in self.grids], data, method="cubic", solver=spsolve
        )

    def __call__(self, values):
        arrays = np.broadcast_arrays(*(values[v] for v in self.variables))
        missing = np.zeros(arrays[0].shape, dtype=bool)
        coordinates = []
        for variable, grid, array in zip(self.variables, self.grids, arrays):
            missing |= np.isnan(array)
            # Tolerate round-off at the ends of the range.
            tolerance = 1e-9 * (grid.stop - grid.start)
            with np.errstate(invalid="ignore"):
                outside = (array < grid.start - tolerance) | (
                    array > grid.stop + tolerance
                )
            if np.any(outside):
                raise ValueError(
                    f"Values of {variable.name} from {array[outside].min():g} to "
                    f"{array[outside].max():g} are outside its grid, which spans "
                    f"{grid.start:g} to {grid.stop:g}"
                )
            coordinates.append(grid.forward(np.clip(array, grid.start, grid.stop)))
        out = np.full(missing.shape, np.nan)
        present = ~missing
        if np.any(present):
            result = self._interp(np.stack([c[present] for c in coordinates], -1))
            out[present] = np.exp(result) if self.log else result
        return out


class Integral:
    """
    Integral of a spectrum times weights over wavelength, factored by variable.

    The kernel of each term is integrated either directly, once for every
    target, or by interpolating a table over a grid of only its own variables.
    A term is tabulated when its variables all have grids and there are at
    least as many targets as points in its table.
    """

    # Most samples of the spectrum to hold in memory at once.
    chunk_size = 2**22

    def __init__(self, model: Model, x: np.ndarray, weights: np.ndarray):
        self.x = x
        self.weights = weights
        self.terms = factorize(model)
        self._tables: dict[tuple[tuple[Factor, int], ...], Table] = {}

    def __call__(self) -> np.ndarray:
        """Evaluate the integral for every target in the observing state."""
        variables = _unique(
            v
            for term in self.terms
            for f, _ in (*term.scalars, *term.kernel)
            for v in f.variables
        )
        values = {v: v() for v in variables}
        total = np.zeros(np.broadcast_shapes(*(a.shape for a in values.values())))
        for term in self.terms:
            coefficient = term.number * _product(term.scalars, 1.0, values)
            total = total + coefficient * self._integrate(term, values)
        return total

    def _integrate(self, term: Term, values) -> np.ndarray:
        grids = _grids(term.variables)
        if term.variables and grids is not None:
            shape = np.broadcast_shapes(*(values[v].shape for v in term.variables))
            if prod(shape) >= prod(g.num for g in grids):
                return self._table(term, grids)(values)
        return self._direct(term, values)

    def _table(self, term: Term, grids: list[Grid]) -> Table:
        if term.kernel not in self._tables:
            mesh = np.meshgrid(*[g.values() for g in grids], indexing="ij")
            data = self._direct(term, dict(zip(term.variables, mesh)))
            self._tables[term.kernel] = Table(term.variables, grids, data)
        return self._tables[term.kernel]

    def _direct(self, term: Term, values) -> np.ndarray:
        # Factors that depend on no variable are folded into the weights.
        static = [(f, e) for f, e in term.kernel if not f.variables]
        dynamic = [(f, e) for f, e in term.kernel if f.variables]
        weights = self.weights * _product(static, self.x, {})
        if not term.variables:
            return np.asarray(np.sum(weights))
        arrays = np.broadcast_arrays(*(values[v] for v in term.variables))
        flat = [np.ravel(a) for a in arrays]
        n = flat[0].size
        step = max(1, self.chunk_size // self.x.size)
        out = np.empty(n)
        for start in range(0, n, step):
            chunk = {
                v: f[start : start + step, np.newaxis]
                for v, f in zip(term.variables, flat)
            }
            integrand = _product(dynamic, self.x, chunk)
            out[start : start + step] = (
                np.broadcast_to(integrand, (len(chunk[term.variables[0]]), self.x.size))
                @ weights
            )
        return out.reshape(arrays[0].shape)


def countrate(
    spectrum: SourceSpectrum, bandpass: SpectralElement
) -> u.Quantity[1 / (u.s * u.cm**2)]:
    """
    Calculate the integrated count rate of a spectrum observed through a bandpass.

    Examples
    --------
    >>> from astropy.coordinates import EarthLocation, SkyCoord
    >>> from astropy.time import Time
    >>> from m4opt.synphot.background import ZodiacalBackground
    >>> from m4opt.synphot.extinction import DustExtinction
    >>> from m4opt.synphot import observing
    >>> from m4opt.synphot._math import countrate
    >>> import numpy as np
    >>> import synphot
    >>> from astropy import units as u
    >>> spectrum = synphot.SourceSpectrum(synphot.BlackBody1D, temperature=1000 * u.Kelvin) * DustExtinction()
    >>> band = synphot.SpectralElement.from_filter('johnson_r')
    >>> with observing(EarthLocation.of_site('Palomar'), SkyCoord(0 * u.deg, 0 * u.deg), Time('2024-01-01')):
    ...     (spectrum * band)(6000 * u.angstrom)
    <Quantity 1.12409479e+09 PHOTLAM>
    >>> with observing(EarthLocation.of_site('Palomar'), SkyCoord(*np.meshgrid(np.linspace(0, 360, 100), np.linspace(-90, 90, 200)), unit=u.deg), Time('2024-01-01')):
    ...     countrate(spectrum, band)
    <Quantity [[1.15140438e+14, 1.15140438e+14, 1.15140438e+14, ...,
                1.15140438e+14, 1.15140438e+14, 1.15140438e+14],
               [1.24826976e+14, 1.25836843e+14, 1.27159526e+14, ...,
                1.24264912e+14, 1.24506600e+14, 1.24826976e+14],
               [1.32033983e+14, 1.31895443e+14, 1.31395121e+14, ...,
                1.27727678e+14, 1.30232553e+14, 1.32033983e+14],
               ...,
               [9.86638417e+13, 8.70293885e+13, 9.38712128e+13, ...,
                1.12658842e+14, 1.09202848e+14, 9.86638417e+13],
               [1.21382128e+14, 1.19272528e+14, 1.16893607e+14, ...,
                1.16791828e+14, 1.19532294e+14, 1.21382128e+14],
               [1.04625376e+14, 1.04625376e+14, 1.04625376e+14, ...,
                1.04625376e+14, 1.04625376e+14, 1.04625376e+14]] 1 / (s cm2)>
    """
    # The trapezoidal rule on the bandpass's waveset, as synphot's integrate.
    wavelength = bandpass.waveset.to_value(SourceSpectrum._internal_wave_unit)
    half = 0.5 * np.diff(wavelength)
    weights = np.append(half, 0) + np.insert(half, 0, 0)
    weights *= np.asarray(bandpass(wavelength))
    return Integral(spectrum.model, wavelength, weights)() * (1 / (u.s * u.cm**2))
