from functools import reduce
from operator import mul

import numpy as np
import sympy
from astropy import units as u
from astropy.modeling import CompoundModel, Model
from astropy.modeling.functional_models import Scale
from scipy.interpolate import interp1d
from synphot import Observation, SourceSpectrum, SpectralElement
from synphot.exceptions import DisjointError

from ._extrinsic import ScaleFactor, state
from .extinction._dust import DustExtinction, DustExtinctionForSkyCoord, dust_map


class ModelSymbol(sympy.Dummy):
    """A SymPy model to keep track of Astropy models in an expression."""

    def __new__(cls, model: Model):
        obj = super().__new__(cls, name=repr(model), real=True)
        obj.model = model
        return obj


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
    <Quantity [[1.16141414e+14, 1.16141414e+14, 1.16141414e+14, ...,
                1.16141414e+14, 1.16141414e+14, 1.16141414e+14],
               [1.25896666e+14, 1.26913633e+14, 1.28245598e+14, ...,
                1.25330645e+14, 1.25574035e+14, 1.25896666e+14],
               [1.33154095e+14, 1.33014591e+14, 1.32510787e+14, ...,
                1.28817732e+14, 1.31340115e+14, 1.33154095e+14],
               ...,
               [9.95451782e+13, 8.78238681e+13, 9.47170270e+13, ...,
                1.13642029e+14, 1.10161130e+14, 9.95451782e+13],
               [1.22427509e+14, 1.20302953e+14, 1.17907103e+14, ...,
                1.17804598e+14, 1.20564564e+14, 1.22427509e+14],
               [1.05550428e+14, 1.05550428e+14, 1.05550428e+14, ...,
                1.05550428e+14, 1.05550428e+14, 1.05550428e+14]] 1 / (s cm2)>
    """
    count_rate_unit = 1 / (u.s * u.cm**2)
    scale_factors = []
    dust_extinction = None

    def model_to_expr(model):
        match model:
            case CompoundModel(op="+"):
                return model_to_expr(model.left) + model_to_expr(model.right)
            case CompoundModel(op="*"):
                return model_to_expr(model.left) * model_to_expr(model.right)
            case CompoundModel(op="|", right=Scale()):
                # `scalar * SourceSpectrum` composes the scaling as a pipeline
                # (model | Scale(scalar)) rather than as a product, so unwrap
                # it here to a plain numeric coefficient.
                return model_to_expr(model.left) * model.right.factor.value
            case ScaleFactor():
                symbol = ModelSymbol(model)
                scale_factors.append(symbol)
                return symbol
            case DustExtinctionForSkyCoord():
                symbol = ModelSymbol(model)
                nonlocal dust_extinction
                dust_extinction = symbol
                return symbol
            case _:
                return ModelSymbol(model)

    def evaluate_coef(coef):
        match coef:
            case sympy.core.numbers.One():
                return 1
            case sympy.Symbol():
                return coef.model.value
            case _:
                raise NotImplementedError(
                    f"Don't know how to evaluate coefficient symbol: {coef}"
                )

    def base_countrate_no_extinction(spectrum):
        area = 1 * u.cm**2
        try:
            return Observation(spectrum, bandpass, force="taper").countrate(
                wavelengths=bandpass.waveset,
                area=area,
            ) / (area * u.count)
        except DisjointError:
            return 0 / (u.s * u.cm**2)

    def base_countrate(spectrum):
        @np.vectorize(otypes=[float])
        def base_countrate_extinction_for_Ebv(Ebv):
            return base_countrate_no_extinction(
                spectrum * DustExtinction(Ebv)
            ).to_value(count_rate_unit)

        if dust_extinction is not None:
            # The map is float32, whose quantization would swamp the
            # interpolation error, so work in double precision throughout.
            xp = np.asarray(dust_map().query(state.get().target_coord), dtype=float)
            n_samples = 512
            if np.size(xp) >= n_samples:
                # Extinction is exponential in the reddening, so interpolate
                # the logarithm, which is nearly straight, over a grid spaced
                # in asinh. The linear width is the reddening below which the
                # spacing stops refining; 3 sits in a broad optimum, resolving
                # the small reddenings that almost every sightline has while
                # still reaching Ebv_max. Past a reddening of about 120 the
                # count rate falls below the smallest positive double, and such
                # a sightline is dark either way, so floor it.
                linear_width = 3
                x = np.linspace(
                    0,
                    np.arcsinh(float(dust_extinction.model.Ebv_max) / linear_width),
                    n_samples,
                )
                y = base_countrate_extinction_for_Ebv(linear_width * np.sinh(x))
                return (
                    np.exp(
                        interp1d(
                            x,
                            np.log(np.maximum(y, np.finfo(y.dtype).tiny)),
                            kind="cubic",
                            copy=False,
                            assume_sorted=True,
                        )(np.arcsinh(xp / linear_width))
                    )
                    * count_rate_unit
                )
            else:
                return base_countrate_extinction_for_Ebv(xp) * count_rate_unit
        else:
            return base_countrate_no_extinction(spectrum)

    def evaluate_term(term):
        match term:
            case sympy.Add():
                return sum(evaluate_term(arg) for arg in term.args)
            case sympy.Mul():
                numeric_factor = 1
                models = []
                for arg in term.args:
                    if isinstance(arg, sympy.Symbol):
                        models.append(arg.model)
                    elif isinstance(arg, sympy.Number):
                        numeric_factor *= float(arg)
                    else:
                        raise NotImplementedError(
                            f"Don't know how to evaluate factor in term: {arg}"
                        )
                return numeric_factor * base_countrate(
                    SourceSpectrum(reduce(mul, models))
                )
            case sympy.Symbol():
                return base_countrate(SourceSpectrum(term.model))
            case _:
                raise NotImplementedError(
                    f"Don't know how to evaluate term symbol: {term}"
                )

    expr = model_to_expr(spectrum.model)
    if (
        dust_extinction is not None
        and (new_expr := expr.extract_multiplicatively(dust_extinction)) is not None
    ):
        expr = new_expr
    else:
        dust_extinction = None

    return sum(
        evaluate_coef(coef) * evaluate_term(term)
        for coef, term in expr.expand().collect(scale_factors, evaluate=False).items()
    )
