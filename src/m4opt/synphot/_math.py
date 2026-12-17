import numpy as np
from astropy import units as u
from extrinsic import Integral, trapezoid_weights
from synphot import SourceSpectrum, SpectralElement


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
    # The bandpass's waveset and the trapezoidal rule, as synphot's integrate.
    wavelength = bandpass.waveset.to_value(SourceSpectrum._internal_wave_unit)
    weights = trapezoid_weights(wavelength) * np.asarray(bandpass(wavelength))
    return Integral(spectrum.model, wavelength, weights)() * (1 / (u.s * u.cm**2))
