import pytest
from astropy import units as u
from synphot import Observation

from .....missions import rubin
from .. import SkyBackground


@pytest.mark.parametrize("band,expected", [("i", 20.46), ("z", 19.61), ("y", 18.6)])
def test_rubin_dark_matches_smtn_002(band, expected):
    """Test the Rubin dark sky in the i, z, and y bands against SMTN-002."""
    bandpass = rubin.detector.bandpasses[band]
    actual = Observation(SkyBackground.rubin_dark(), bandpass).effstim(u.ABmag).value
    assert actual == pytest.approx(expected, abs=0.02)
