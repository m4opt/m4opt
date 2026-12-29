"""Tests for the count rate integral."""

import numpy as np
import synphot
from astropy import units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.modeling.models import Linear1D
from astropy.time import Time

from .._extrinsic import observing
from .._math import countrate
from ..extinction import AtmosphericExtinction, DustExtinction

OBSTIME = Time("2024-01-01")

# Enough targets to take the interpolated path, in batches smaller than the
# reddening grid, which take the direct one.
TARGETS = 600
BATCH = 50


def test_dust_interpolation_matches_direct_integration():
    """
    Dust extinction interpolated over a grid matches integrating every target.

    With at least as many targets as reddening grid points, the spectrum is
    integrated over the grid and interpolated onto the targets, rather than
    integrated once for each of them. Evaluating the same targets in smaller
    batches takes the direct path instead, so the two must agree.
    """
    location = EarthLocation.of_site("Palomar")
    spectrum = (
        synphot.SourceSpectrum(synphot.BlackBody1D, temperature=1000 * u.Kelvin)
        * DustExtinction()
    )
    bandpass = synphot.SpectralElement.from_filter("johnson_r")

    rng = np.random.default_rng(3)
    coord = SkyCoord(
        rng.uniform(0, 360, TARGETS) * u.deg,
        np.degrees(np.arcsin(rng.uniform(-1, 1, TARGETS))) * u.deg,
    )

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
            for start in range(0, TARGETS, BATCH)
        ]
    )

    np.testing.assert_allclose(interpolated, direct, rtol=1e-6)


def test_dust_interpolation_ignores_the_other_targets():
    """
    A sightline's count rate does not depend on what else is evaluated with it.

    The reddening grid is fixed rather than spanning the reddenings that happen
    to be present, so the same sightline gives the same count rate whichever
    targets accompany it.
    """
    location = EarthLocation.of_site("Palomar")
    spectrum = (
        synphot.SourceSpectrum(synphot.BlackBody1D, temperature=1000 * u.Kelvin)
        * DustExtinction()
    )
    bandpass = synphot.SpectralElement.from_filter("johnson_r")

    def sightlines(n, seed):
        rng = np.random.default_rng(seed)
        return SkyCoord(
            rng.uniform(0, 360, n) * u.deg,
            np.degrees(np.arcsin(rng.uniform(-1, 1, n))) * u.deg,
        )

    probes = sightlines(20, 11)
    results = [
        _batch_countrate(
            location,
            np.concatenate([probes, sightlines(TARGETS, seed)]),
            spectrum,
            bandpass,
        )[: len(probes)]
        for seed in (12, 13)
    ]
    np.testing.assert_array_equal(*results)


def _batch_countrate(location, coord, spectrum, bandpass, obstime=OBSTIME):
    with observing(location, coord, obstime):
        return countrate(spectrum, bandpass).value


def test_dust_and_airmass_interpolation_matches_direct_integration():
    """
    Dust and atmospheric extinction tabulated together match direct integration.

    The count rate depends on reddening and airmass through one integral,
    which is tabulated over a grid of both.
    """
    location = EarthLocation.of_site("Kitt Peak")
    spectrum = (
        synphot.SourceSpectrum(synphot.BlackBody1D, temperature=5000 * u.Kelvin)
        * DustExtinction()
        * AtmosphericExtinction("kpno")
    )
    bandpass = synphot.SpectralElement.from_filter("johnson_v")

    rng = np.random.default_rng(5)
    coord = SkyCoord(
        rng.uniform(0, 360, TARGETS) * u.deg,
        np.degrees(np.arcsin(rng.uniform(-1, 1, TARGETS))) * u.deg,
    )
    obstime = OBSTIME + np.linspace(0, 1, 4) * u.day

    with observing(location, coord[:, np.newaxis], obstime):
        tabulated = countrate(spectrum, bandpass).value
    assert tabulated.shape == (TARGETS, 4)

    direct = np.concatenate(
        [
            _batch_countrate(
                location,
                coord[start : start + BATCH, np.newaxis],
                spectrum,
                bandpass,
                obstime,
            )
            for start in range(0, TARGETS, BATCH)
        ]
    )
    np.testing.assert_allclose(tabulated, direct, rtol=1e-5)


def test_terms_negative_in_the_bandpass():
    """The count rate of a sum is that of its total, whatever its terms' signs."""
    bandpass = synphot.SpectralElement.from_filter("johnson_r")
    pivot = bandpass.pivot().to_value(u.angstrom)
    slope = 1e-2
    # Each term is negative over half of the bandpass; together they are flat.
    rising = synphot.SourceSpectrum(Linear1D(slope, 0.5 - slope * pivot))
    falling = synphot.SourceSpectrum(Linear1D(-slope, 0.5 + slope * pivot))
    total = synphot.SourceSpectrum(synphot.ConstFlux1D, amplitude=1)

    result = countrate(rising + falling, bandpass)
    assert result.unit == 1 / (u.s * u.cm**2)
    assert u.allclose(result, countrate(total, bandpass))
