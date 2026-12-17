import warnings
from functools import cache

import numpy as np
from astropy import units as u
from astropy.utils.data import download_file
from dust_extinction.parameter_averages import G23
from extrinsic import Asinh, Extrinsic, ExtrinsicModel, Grid, Variable

try:
    frozendict  # noqa: B018
except NameError:
    # FIXME: remove once we depend on Python >= 3.15
    from frozendict import frozendict

with warnings.catch_warnings():
    # Suppress configuration file warnings from the dustmaps package.
    # We are not using the configuration file.
    warnings.simplefilter("ignore", UserWarning)
    from dustmaps.planck import PlanckGNILCQuery
from synphot.spectrum import BaseSpectrum, SpectralElement

from .._extrinsic import error

reddening_law = G23()

# Largest reddening in the dust map, rounded up. Past a reddening of about 120
# the count rate falls below the smallest positive double, so a sightline this
# dusty is dark whatever the exact value.
_EBV_MAX = 165.0


@cache
def dust_map():
    sources = [
        "https://irsa.ipac.caltech.edu/data/Planck/release_2/all-sky-maps/maps/component-maps/foregrounds/COM_CompMap_Dust-GNILC-Model-Opacity_2048_R2.01.fits",
        "https://pla.esac.esa.int/pla/aio/product-action?MAP.MAP_ID=COM_CompMap_Dust-GNILC-Model-Opacity_2048_R2.01.fits",
    ]
    return PlanckGNILCQuery(download_file(sources[-1], cache=True, sources=sources))


EBV = Variable(
    "Ebv",
    resolve=lambda state: np.asarray(dust_map().query(state.target_coord), dtype=float),
    # Extinction is exponential in the reddening, so its logarithm, which is
    # what is interpolated, is nearly straight. Asinh spacing resolves the
    # small reddenings that almost every sightline has while still reaching
    # the largest; a linear width of 3 sits in a broad optimum.
    grid=Grid(0, _EBV_MAX, 128, Asinh(3)),
    description="Reddening color excess, E(B-V), along the line of sight.",
    missing=error,
)
"""Reddening of the target from the Planck GNILC dust map."""


def DustExtinction(Ebv: float | None = None):
    """
    Milky Way dust extinction.

    Parameters
    ----------
    Ebv
        Reddening color excess, :math:`E(B-V)`.

    Notes
    -----
    We use :class:`dust_extinction.parameter_averages.G23` because of its broad
    wavelength coverage from ultraviolet to infrared.

    Examples
    --------

    You can create an extinction model with an explicitly set value of E(B-V):

    >>> from astropy import units as u
    >>> from m4opt.synphot.extinction import DustExtinction
    >>> extinction = DustExtinction(Ebv=1.0)
    >>> extinction(10 * u.micron)
    <Quantity 0.78756244>

    Or you can leave it unspecified, to evaluate later for a given sky location
    using :meth:`m4opt.synphot.observing`:

    >>> from astropy.coordinates import EarthLocation, SkyCoord
    >>> from astropy.time import Time
    >>> from m4opt.synphot import observing
    >>> extinction = DustExtinction()
    >>> with observing(EarthLocation.of_site("Las Campanas Observatory"), SkyCoord.from_name("NGC 4993"), Time("2017-08-17")):
    ...     extinction(10 * u.micron)
    <Quantity 0.9748155>
    """
    if Ebv is None:
        return SpectralElement(DustExtinctionModel())
    else:
        return SpectralElement(DustExtinctionModel(Ebv=Ebv))


class DustExtinctionModel(ExtrinsicModel):
    Ebv = Extrinsic(EBV)

    input_units = frozendict(x=BaseSpectrum._internal_wave_unit)
    return_units = frozendict(y=u.dimensionless_unscaled)
    input_units_equivalencies = frozendict(x=u.spectral())

    # argh, why!! synphot.BaseSpectrum passes unitless quantities to the underlying model.
    _input_units_allow_dimensionless = True

    @classmethod
    def evaluate(cls, x, Ebv):
        # Handle dimensionless units
        if (
            not hasattr(x, "unit")
            or u.unit is None
            or u.unit is u.dimensionless_unscaled
        ):
            x = x * cls.input_units["x"]

        # Convert to internal units used by dust_extinction package:
        # wavenumber in units of inverse microns.
        x = x.to(1 / u.micron, equivalencies=u.spectral())

        lo, hi = reddening_law.x_range
        good = (x.value >= lo) & (x.value <= hi)
        x[~good] = np.nan
        return reddening_law.extinguish(x, Ebv=Ebv)
