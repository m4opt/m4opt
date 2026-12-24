import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import EarthLocation, Galactic, SkyCoord
from astropy.time import Time
from hypothesis import given
from hypothesis.strategies import floats

from .....tests.hypothesis import as_quantity
from .... import observing
from ..._core import BACKGROUND_SOLID_ANGLE
from .. import GalacticBackground

fuv = 1539 * u.angstrom
nuv = 2316 * u.angstrom

north = 1
south = -1

background = GalacticBackground()
observer_location = EarthLocation.from_geocentric(0 * u.m, 0 * u.m, 0 * u.m)
obstime = Time("2026-01-01")


# Copied from Table 4 of :footcite:`2014ApJS..213...32M`
@pytest.mark.parametrize(
    "wavelength,hemisphere,constant,slope",
    [
        pytest.param(fuv, south, -205.5, 401.8, id="FUV-South"),
        pytest.param(nuv, south, 66.7, 356.3, id="NUV-Sorth"),
        pytest.param(fuv, north, 93.4, 133.2, id="FUV-North"),
        pytest.param(nuv, north, 257.5, 185.1, id="NUV-North"),
    ],
)
@given(galactic_latitude=floats(15, 50).map(as_quantity(u.deg)))
def test_galactic_galex_wavelengths(
    wavelength, hemisphere, constant, slope, galactic_latitude
):
    """
    Test that the background matches Murthy (2014) in the GALEX bands.

    Test that the background exactly matches the cosecant law of Murthy (2014)
    at the nominal wavelengths of the GALEX FUV and NUV bands.
    """
    expected_units = u.ph * u.cm**-2 * u.s**-1 * u.sr**-1 * u.angstrom**-1
    sin = np.sin(galactic_latitude).to_value(u.dimensionless_unscaled)
    expected = slope / sin + constant
    target_coord = SkyCoord(0 * u.deg, hemisphere * galactic_latitude, frame=Galactic())
    with observing(
        observer_location=observer_location, target_coord=target_coord, obstime=obstime
    ):
        result = (background(wavelength) / BACKGROUND_SOLID_ANGLE).to_value(
            expected_units, equivalencies=u.spectral_density(wavelength)
        )
    assert expected == pytest.approx(result)


@given(
    wavelength=floats(0, fuv.value, exclude_min=True, exclude_max=True).map(
        as_quantity(u.angstrom)
    )
)
def test_galactic_below_fuv_wavelength(wavelength):
    """Test that the background is held constant below the GALEX FUV band."""
    target_coord = SkyCoord(0 * u.deg, 45 * u.deg, frame=Galactic())
    with observing(
        observer_location=observer_location, target_coord=target_coord, obstime=obstime
    ):
        result = background(wavelength)
        expected = background(fuv)
    assert result.value == pytest.approx(expected.value)


@given(
    wavelength=floats(nuv.value, exclude_min=True, allow_infinity=False).map(
        as_quantity(u.angstrom)
    )
)
def test_galactic_above_nuv_wavelength(wavelength):
    """Test that the background is held constant above the GALEX NUV band."""
    target_coord = SkyCoord(0 * u.deg, 45 * u.deg, frame=Galactic())
    with observing(
        observer_location=observer_location, target_coord=target_coord, obstime=obstime
    ):
        result = background(wavelength)
        expected = background(nuv)
    assert result.value == pytest.approx(expected.value)
