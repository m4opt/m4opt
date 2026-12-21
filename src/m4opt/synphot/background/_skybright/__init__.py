from functools import cache
from importlib import resources

import astropy.units as u
import numpy as np
from synphot import Empirical1D, SourceSpectrum

from . import data

kpno_sky_tables = {
    "low": "10JunZen.txt",
    "medium": "10FebZen.txt",
    "high": "10Phx.txt",
    "veryhigh": "10Tuc.txt",
}


@cache
def read_kpno_sky_data(key):
    try:
        filename = kpno_sky_tables[key]
    except KeyError:
        raise ValueError(f"option must be one of {kpno_sky_tables.keys()}")

    with resources.files(data).joinpath(filename).open("rb") as f:
        x, y = np.loadtxt(f).T

    # According to per private communication with P. Massey, sky brightness is
    # given in units AB magnitudes/arcsec^2
    x *= u.Angstrom
    y *= u.ABmag

    return SourceSpectrum(Empirical1D, points=x, lookup_table=y)


@cache
def read_rubin_dark_sky_data():
    with resources.files(data).joinpath("darksky.dat").open("rb") as f:
        x, y = np.loadtxt(f).T
    return SourceSpectrum(
        Empirical1D,
        points=x * u.nm,
        lookup_table=y * u.erg / (u.cm**2 * u.s * u.nm),
        fill_value=0,
    )


class SkyBackground:
    """
    Sky Brightness background: sky glow due to scattered and diffuse light.

    Four methods sample a selection of sky brightness conditions from the Kitt
    Peak sky brightness observations of Neugent and Massey (2010) [1]_:

    - :meth:`low`: At zenith in June
    - :meth:`medium` : At zenith in February
    - :meth:`high`: At a zenith angle of 60 degrees towards Phoenix
    - :meth:`veryhigh`: At a zenith angle of 60 degrees towards Tucson

    One method gives the dark sky spectrum that Rubin Observatory uses for its
    limiting magnitudes in :doc:`SMTN-002 <smtn-002:index>`, from the
    `lsst/throughputs <https://github.com/lsst/throughputs>`_ repository [2]_:

    - :meth:`rubin_dark`: At zenith in dark time

    Notes
    -----
    The Kitt Peak spectra cover only the B and V bands (~3750 - ~6875
    Angstrom). The Rubin spectrum covers 3000 - 11000 Angstrom and includes
    zodiacal light. None of the spectra include the effect of lunar phase.

    References
    ----------
    .. [1] Neugent, K. and Massey, P., 2010, "The Spectrum of the Night Sky
           Over Kitt Peak: Changes Over Two Decades". PASP, 122, 1246-1253
           doi:10.1086/656425
    .. [2] Rubin Observatory, ``baseline/darksky.dat`` in
           https://github.com/lsst/throughputs, version 1.9

    Examples
    --------
    >>> from astropy import units as u
    >>> from m4opt.synphot.background import SkyBackground

    >>> background = SkyBackground.low()
    >>> background(5890 * u.angstrom, flux_unit=u.ABmag)
    <Magnitude 20.66945113 mag(AB)>

    >>> background = SkyBackground.veryhigh()
    >>> background(5890 * u.angstrom, flux_unit=u.ABmag)
    <Magnitude 19.09920111 mag(AB)>

    .. plot::
        :caption: Sky background spectra

        from astropy import units as u
        from astropy.visualization import quantity_support
        from matplotlib import pyplot as plt
        import numpy as np

        from m4opt.synphot.background import SkyBackground

        quantity_support()

        ax = plt.axes()
        wave = np.linspace(3000, 10990, 2000) * u.angstrom
        surf = SkyBackground.rubin_dark()(wave, flux_unit=u.ABmag)
        ax.plot(wave, surf, color='gray', linewidth=0.5, label='SkyBackground.rubin_dark')
        wave = np.linspace(3750, 6868) * u.angstrom
        for key in ['veryhigh', 'high', 'medium', 'low']:
            surf = getattr(SkyBackground, key)()(wave, flux_unit=u.ABmag)
            ax.plot(wave, surf, label=f'SkyBackground.{key}')
        ax.legend()
        ax.invert_yaxis()
    """

    @staticmethod
    def low():
        return read_kpno_sky_data("low")

    @staticmethod
    def medium():
        return read_kpno_sky_data("medium")

    @staticmethod
    def high():
        return read_kpno_sky_data("high")

    @staticmethod
    def veryhigh():
        return read_kpno_sky_data("veryhigh")

    @staticmethod
    def rubin_dark():
        return read_rubin_dark_sky_data()
