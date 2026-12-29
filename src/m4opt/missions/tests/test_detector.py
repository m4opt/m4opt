"""Test detector exposure time calculators."""

import pytest
import synphot
from astropy import units as u
from astropy.coordinates import AltAz, SkyCoord
from astropy.time import Time
from pytest_regressions.ndarrays_regression import NDArraysRegressionFixture

from ...synphot import observing
from .. import Mission, rubin, ztf


@pytest.mark.parametrize(
    "mission,bands",
    [
        [rubin, "ugrizy"],
        [ztf, "gri"],
    ],
)
def test_ground_based_limmags(
    ndarrays_regression: NDArraysRegressionFixture, mission: Mission, bands: str
):
    """Test 5-sigma limiting magnitudes at zenith."""
    detector = mission.detector
    obstime = Time("2025-03-19T07:00:00")
    loc = mission.observer_location(obstime)
    frame = AltAz(location=loc, obstime=obstime)
    coord = SkyCoord(alt=90 * u.deg, az=0 * u.deg, frame=frame)
    spectrum = synphot.SourceSpectrum(synphot.ConstFlux1D, amplitude=0 * u.ABmag)
    exptime = [30, 300] * u.s
    snr = 5

    assert detector is not None
    assert set(detector.bandpasses.keys()) == set(bands), (
        "include tests for all of the detector's supported bandpasses"
    )

    with observing(loc, coord, obstime):
        actual = {
            band: detector.get_limmag(snr, exptime, spectrum, band).to_value(u.mag)
            for band in bands
        }

    ndarrays_regression.check(actual, default_tolerance={"atol": 1e-7})
