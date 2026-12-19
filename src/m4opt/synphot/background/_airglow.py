from astropy import constants as c
from astropy import units as u
from synphot import GaussianFlux1D, SourceSpectrum

from ._core import BACKGROUND_SOLID_ANGLE


class AirglowBackground:
    r"""Airglow background: emission lines from the Earth's exosphere.

    The airglow is dominated by the Lyman :math:`\alpha` line at 1216 Å and is
    modeled as a Gaussian with a FWHM of 3 km/s :footcite:`2026cosi.book...18P`.
    The default line strength is 2 kilograyleigh.

    The :meth:`~AirglowBackground.low`, :meth:`~AirglowBackground.average`, and
    :meth:`~AirglowBackground.high` methods scale the airglow background by
    values of 0.1, 0.5, and 1.0 respectively, as in
    :footcite:`2026cosi.book...18P`.

    References
    ----------
    .. footbibliography::
    """

    def __new__(cls):
        return cls.high()

    @classmethod
    def low(cls):
        return 0.1 * cls.high()

    @classmethod
    def average(cls):
        return 0.5 * cls.high()

    @staticmethod
    def high():
        wavelength = 1216 * u.angstrom
        line_width = 3 * u.km / u.s
        strength = 2 * u.kilorayleigh
        return SourceSpectrum(
            GaussianFlux1D,
            mean=wavelength,
            fwhm=line_width / c.c * wavelength,
            total_flux=(strength * BACKGROUND_SOLID_ANGLE).to(
                u.erg * u.cm**-2 * u.s**-1, equivalencies=u.spectral_density(wavelength)
            ),
        )
