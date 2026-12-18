"""Tests for the count rate integral."""

import numpy as np
import pytest
import synphot
from astropy import units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time

from .._extrinsic import observing
from .._math import countrate
from ..extinction import AtmosphericExtinction, DustExtinction

OBSTIME = Time("2024-01-01")

# Batches small enough to take the direct path.
BATCH = 50

# Each kind of extinction, with enough targets to take its interpolated path.
# Both together need more, because their grid is two-dimensional.
EXTINCTIONS = [
    pytest.param(("dust",), 600, id="dust"),
    pytest.param(("atmosphere",), 600, marks=pytest.mark.remote_data, id="atmosphere"),
    pytest.param(
        ("dust", "atmosphere"), 1100, marks=pytest.mark.remote_data, id="both"
    ),
]

# How closely interpolation matches integrating every target.
RTOL = {("dust",): 1e-8, ("atmosphere",): 1e-8, ("dust", "atmosphere"): 1e-5}


@pytest.mark.parametrize(("kinds", "targets"), EXTINCTIONS)
def test_interpolation_matches_direct_integration(kinds, targets):
    """
    Extinction interpolated over a grid matches integrating every target.

    Above a threshold number of targets the spectrum is integrated over a grid
    of reddenings, airmasses, or both, and interpolated onto the targets,
    rather than integrated once for each of them. Evaluating the same targets
    in batches small enough to stay under that threshold takes the direct path
    instead, so the two must agree.
    """
    location = EarthLocation.of_site("Palomar")
    spectrum = _extincted(kinds)
    bandpass = synphot.SpectralElement.from_filter("johnson_r")
    coord = _sightlines(targets, 3)

    with observing(location, coord, OBSTIME):
        interpolated = np.asarray(countrate(spectrum, bandpass).value)

    direct = np.concatenate(
        [
            np.atleast_1d(
                np.asarray(
                    _batch_countrate(
                        location, coord[start : start + BATCH], spectrum, bandpass
                    )
                )
            )
            for start in range(0, targets, BATCH)
        ]
    )

    np.testing.assert_allclose(interpolated, direct, rtol=RTOL[kinds])


@pytest.mark.parametrize(("kinds", "targets"), EXTINCTIONS)
def test_interpolation_ignores_the_other_targets(kinds, targets):
    """
    A sightline's count rate does not depend on what else is evaluated with it.

    The grid is fixed rather than spanning the reddenings and airmasses that
    happen to be present, so the same sightline gives the same count rate
    whichever targets accompany it.
    """
    location = EarthLocation.of_site("Palomar")
    spectrum = _extincted(kinds)
    bandpass = synphot.SpectralElement.from_filter("johnson_r")

    probes = _sightlines(20, 11)
    results = [
        _batch_countrate(
            location,
            np.concatenate([probes, _sightlines(targets, seed)]),
            spectrum,
            bandpass,
        )[: len(probes)]
        for seed in (12, 13)
    ]
    np.testing.assert_array_equal(*results)


def _extincted(kinds):
    spectrum = synphot.SourceSpectrum(synphot.BlackBody1D, temperature=1000 * u.Kelvin)
    if "dust" in kinds:
        spectrum = spectrum * DustExtinction()
    if "atmosphere" in kinds:
        spectrum = spectrum * AtmosphericExtinction("kpno")
    return spectrum


def _sightlines(n, seed):
    rng = np.random.default_rng(seed)
    return SkyCoord(
        rng.uniform(0, 360, n) * u.deg,
        np.degrees(np.arcsin(rng.uniform(-1, 1, n))) * u.deg,
    )


def _batch_countrate(location, coord, spectrum, bandpass):
    with observing(location, coord, OBSTIME):
        return countrate(spectrum, bandpass).value
