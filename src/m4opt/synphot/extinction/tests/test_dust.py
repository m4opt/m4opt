import pytest
import synphot
from astropy import units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time
from hypothesis import given, settings
from hypothesis import strategies as st
from pytest_regressions.ndarrays_regression import NDArraysRegressionFixture

from ....missions import ultrasat
from ....tests.hypothesis import earth_locations, obstimes, skycoords
from ..._extrinsic import observing
from .._dust import DustExtinction, dust_map, reddening_law


@settings(deadline=None)
@given(
    earth_locations,
    skycoords,
    obstimes,
    st.floats(0.0912, 32.0).map(lambda _: _ * u.micron),
)
def test_dust_extinction(observer_location, target_coord, obstime, wavelength):
    Ebv = dust_map().query(target_coord)
    expected = reddening_law.extinguish(wavelength, Ebv=Ebv)

    with observing(
        observer_location=observer_location, target_coord=target_coord, obstime=obstime
    ):
        result = DustExtinction()(wavelength)
    assert result.unit == u.dimensionless_unscaled
    assert expected == pytest.approx(result.value)

    result = DustExtinction(Ebv)(wavelength)
    assert result.unit == u.dimensionless_unscaled
    assert expected == pytest.approx(result.value)


@pytest.mark.parametrize(
    "Ebv,wavelength",
    [
        ([0.1, 0.2], [1000]),
        ([[0.1], [0.2]], [1000]),
        ([[0.1], [0.2]], 1000),
        (0.1, [1000, 2000]),
    ],
)
def test_broadcast_dust_extinction(
    ndarrays_regression: NDArraysRegressionFixture, Ebv, wavelength
):
    result = DustExtinction(Ebv=Ebv)(wavelength * u.angstrom).to_value(
        u.dimensionless_unscaled
    )
    ndarrays_regression.check({"extinction": result}, default_tolerance={"atol": 1e-7})


def test_broadcast_dust_extinction_skycoord(
    ndarrays_regression: NDArraysRegressionFixture,
):
    assert ultrasat.detector is not None
    with observing(
        observer_location=EarthLocation(0 * u.m, 0 * u.m, 0 * u.m),
        obstime=Time("2024-01-01"),
        target_coord=SkyCoord([0, 0] * u.deg, [0, 90] * u.deg),
    ):
        result = ultrasat.detector.get_limmag(
            10,
            300 * u.s,
            synphot.SourceSpectrum(synphot.ConstFlux1D, amplitude=0 * u.ABmag)
            * synphot.SpectralElement(DustExtinction()),
        ).to_value(u.mag)
    ndarrays_regression.check({"extinction": result}, default_tolerance={"atol": 1e-7})
