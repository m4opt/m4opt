from importlib import resources
from unittest.mock import patch

import pytest
import uvex_imager_etc.backgrounds
import uvex_imager_etc.etc
import uvex_imager_etc.uvex
from astropy import units as u
from astropy.coordinates import EarthLocation
from astropy.tests.helper import assert_quantity_allclose
from hypothesis import given
from hypothesis.strategies import floats
from synphot import ConstFlux1D, SourceSpectrum

from ....synphot import observing
from ....tests.hypothesis import as_quantity
from .. import data, uvex


@pytest.mark.parametrize("bandpass", ["NUV", "FUV"])
@pytest.mark.parametrize("exptime", [300 * u.s, 900 * u.s])
@pytest.mark.parametrize("snr", [5, 10])
def test_etc(bandpass, exptime, snr):
    """Test against the mission-supported uvex-imager-etc."""
    # FIXME: uvex-imager-etc currently has no way to set the CALDB directory.
    # See https://github.com/uvex-mission/uvex-imager-etc/issues/24.
    # For now, monkeypatch it.
    with patch.object(
        uvex_imager_etc.uvex, "response_files_dir", resources.files(data)
    ):
        telescope = uvex_imager_etc.uvex.UVEX()
    etc = uvex_imager_etc.etc.ETC(telescope=telescope)
    expected = etc.get_limiting_mag(
        snr=snr, exptime=exptime, n_frames=1, band=bandpass.lower()
    ).value

    observer_location = EarthLocation.from_geocentric(0 * u.m, 0 * u.m, 0 * u.m)
    source_spectrum = SourceSpectrum(ConstFlux1D, amplitude=0 * u.ABmag)
    with observing(
        target_coord=etc.default_coord,
        obstime=etc.default_obstime,
        observer_location=observer_location,
    ):
        result = uvex.detector.get_limmag(
            snr=snr, exptime=exptime, source_spectrum=source_spectrum, bandpass=bandpass
        ).value

    # FIXME: Decrease test tolerance after we have matched background models.
    assert expected == pytest.approx(result, abs=0.2)


@given(wavelength=floats(0, 10000, exclude_min=True).map(as_quantity(u.angstrom)))
def test_cerenkov(wavelength):
    """Test Cerenkov background model against uvex_imager_etc."""
    result = (
        uvex.detector._get_cerenkov_source_spectrum()(wavelength) / u.photon * u.cm**2
    )
    desired = (
        uvex_imager_etc.backgrounds.gen_cherenkov_spectrum(
            uvex_imager_etc.uvex.UVEX(), wavelength
        )
        / u.angstrom
    )
    assert_quantity_allclose(result, desired)
