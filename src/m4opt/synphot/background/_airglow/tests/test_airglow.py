from astropy.tests.helper import assert_quantity_allclose
from synphot import GaussianFlux1D
from uvex_imager_etc.backgrounds import make_lyman_spec
from uvex_imager_etc.uvex import UVEX

from ..._core import BACKGROUND_SOLID_ANGLE
from .. import AirglowBackground


def test_airglow():
    uvex = UVEX()
    expected = make_lyman_spec(uvex)
    result = AirglowBackground()
    assert isinstance(result.model, GaussianFlux1D)
    assert isinstance(expected.model, GaussianFlux1D)
    assert_quantity_allclose(result.model.stddev, expected.model.stddev)
    assert_quantity_allclose(result.model.mean, expected.model.mean)
    # Note reduced tolerance of test;
    # uvex_imager_etc uses approximate, rounded values for Rayleigh -> cgs conversion
    assert_quantity_allclose(
        result.model.amplitude,
        expected.model.amplitude
        / (1 + uvex.scattered_light_scaling_lya * BACKGROUND_SOLID_ANGLE / uvex.PIXEL),
        rtol=0.005,
        atol=0.15,
    )
