"""Test detector exposure time calculators."""

import numpy as np
import pytest
import synphot
from astropy import units as u
from astropy.coordinates import AltAz, SkyCoord
from astropy.time import Time

from ...synphot import observing
from .. import Mission, rubin, ztf


@pytest.mark.parametrize(
    "mission,bands,desired",
    [
        [
            rubin,
            "ugrizy",
            [
                [24.6912433, 26.4319136],
                [25.5879884, 26.9650580],
                [25.0409481, 26.3593482],
                [24.5489892, 25.8491009],
                [23.9306553, 25.2165343],
                [23.0363337, 24.3167937],
            ],
        ],
        [
            ztf,
            "gri",
            [
                [21.2376353, 22.7739645],
                [20.7986006, 22.1953518],
                [20.1225545, 21.4785973],
            ],
        ],
    ],
)
def test_ground_based_limmags(mission: Mission, bands: str, desired: list[list[float]]):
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
        actual = [
            detector.get_limmag(snr, exptime, spectrum, band).to_value(u.mag)
            for band in bands
        ]

    np.testing.assert_almost_equal(actual, desired)
