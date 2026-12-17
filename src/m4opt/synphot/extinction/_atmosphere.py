from typing import Literal

import numpy as np
from astropy import units as u
from astropy.coordinates import AltAz
from astropy.table import Table
from astropy.utils.data import download_file
from extrinsic import Extrinsic, ExtrinsicModel, Grid, Variable
from synphot.spectrum import BaseSpectrum, Empirical1D, SpectralElement

from .._extrinsic import State, error

try:
    frozendict  # noqa: B018
except NameError:
    # FIXME: remove once we depend on Python >= 3.15
    from frozendict import frozendict

# Airmass beyond which the cosecant formula stops being worth trusting. A
# target this low is extinguished past any usable depth.
_MAX_AIRMASS = 10.0

type ExtinctionModelName = Literal[
    "ctio", "kpno", "lapalma", "mko", "mtham", "paranal", "apo"
]


def _airmass(state: State):
    frame = AltAz(location=state.observer_location, obstime=state.obstime)
    alt = state.target_coord.transform_to(frame).alt
    # The cosecant formula, matching :class:`~m4opt.constraints.AirmassConstraint`.
    # It runs away at the horizon, so it is capped; without the cap, a target
    # below the horizon would come out amplified rather than extinguished.
    sin_alt = np.sin(alt).to_value(u.dimensionless_unscaled)
    return 1 / np.clip(sin_alt, 1 / _MAX_AIRMASS, None)


AIRMASS = Variable(
    "airmass",
    resolve=_airmass,
    # Extinction is exponential in airmass, so the logarithm that is
    # interpolated is nearly straight in it and a linear grid suffices.
    grid=Grid(1, _MAX_AIRMASS, 16),
    description="Airmass of the line of sight.",
    missing=error,
)
"""Airmass of the target, from its altitude above the observer's horizon."""


def read_extinction_model(
    name: ExtinctionModelName,
):
    url = f"https://raw.githubusercontent.com/astropy/specreduce-data/refs/heads/main/specreduce_data/reference_data/extinction/{name}extinct.dat"
    filename = download_file(url, cache=True)
    table = Table.read(filename, format="ascii")
    return SpectralElement(
        Empirical1D,
        points=(table["col1"] * u.angstrom).to(BaseSpectrum._internal_wave_unit),
        lookup_table=table["col2"],
    )


def AtmosphericExtinction(site: ExtinctionModelName, airmass: float | None = None):
    """
    Atmospheric extinction.

    Parameters
    ----------
    site
        The name of the site from which to use atmospheric extinction data.
        This can be any site
        :doc:`supported by the specreduce package <specreduce:extinction>`.
    airmass
        Airmass.

    Examples
    --------

    The model gives the fraction of light transmitted by the atmosphere. You
    can set the airmass explicitly:

    >>> from astropy import units as u
    >>> from m4opt.synphot.extinction import AtmosphericExtinction
    >>> extinction = AtmosphericExtinction("kpno", airmass=1.0)  # doctest: +REMOTE_DATA
    >>> extinction(5000 * u.angstrom)  # doctest: +REMOTE_DATA
    <Quantity 0.84722741>

    Or you can leave it unspecified, to evaluate later for a given sky location
    using :meth:`m4opt.synphot.observing`:

    >>> from astropy.coordinates import EarthLocation, SkyCoord
    >>> from astropy.time import Time
    >>> from m4opt.synphot import observing
    >>> extinction = AtmosphericExtinction("kpno")  # doctest: +REMOTE_DATA
    >>> with observing(EarthLocation.of_site("Kitt Peak"), SkyCoord.from_name("NGC 4993"), Time("2017-08-17")):  # doctest: +REMOTE_DATA
    ...     extinction(5000 * u.angstrom)
    <Quantity 0.73398752>
    """
    kwargs = {} if airmass is None else {"airmass": airmass}
    return SpectralElement(
        AtmosphericExtinctionModel(read_extinction_model(site), **kwargs)
    )


class AtmosphericExtinctionModel(ExtrinsicModel):
    airmass = Extrinsic(AIRMASS)

    input_units = frozendict(x=BaseSpectrum._internal_wave_unit)
    return_units = frozendict(y=u.dimensionless_unscaled)
    input_units_equivalencies = frozendict(x=u.spectral())

    # synphot.BaseSpectrum passes unitless quantities to the underlying model.
    _input_units_allow_dimensionless = True

    def __init__(self, extinction_curve: SpectralElement, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._extinction_curve = extinction_curve

    def evaluate(self, x, airmass):
        # synphot passes the wavelength through without units.
        if getattr(x, "unit", None) in (None, u.dimensionless_unscaled):
            x = x * self.input_units["x"]

        # The tabulated curve is in magnitudes of extinction per airmass, so
        # it is converted to a transmission here. It is stripped of its
        # dimensionless unit first: multiplying a dimensionless quantity by a
        # magnitude unit converts the value rather than labelling it.
        extinction = airmass * np.asarray(self._extinction_curve(x))
        return np.power(10.0, -0.4 * extinction)
