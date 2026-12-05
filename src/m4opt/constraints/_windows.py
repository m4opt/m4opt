"""Convert sampled field-of-regard constraints to observing intervals."""

import numpy as np
from astropy import units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time

from ..utils.numpy import clump_nonzero_inclusive
from ._core import Constraint

__all__ = ("visibility_windows",)


def visibility_windows(
    constraint: Constraint,
    observer_location: EarthLocation,
    target_coord: SkyCoord,
    obstime: Time,
    *,
    min_duration: u.Quantity = 0 * u.s,
) -> list[Time]:
    """
    Find contiguous observing windows on a sampled time grid.

    Parameters
    ----------
    constraint
        Field-of-regard constraint to evaluate.
    observer_location
        Observer location, scalar or sampled at ``obstime``.
    target_coord
        A scalar target or a one-dimensional array of targets.
    obstime
        One-dimensional, strictly increasing sample times.
    min_duration
        Minimum duration between the first and last passing samples.

    Returns
    -------
    list of astropy.time.Time
        One array of closed start/end pairs with shape ``(n_windows, 2)``
        per target.
    """
    if obstime.ndim != 1:
        raise ValueError("obstime must be one-dimensional")
    if target_coord.ndim > 1:
        raise ValueError("target_coord must be scalar or one-dimensional")
    minimum = min_duration.to_value(u.s)
    if np.ndim(minimum) or not np.isfinite(minimum) or minimum < 0:
        raise ValueError("min_duration must be a finite, nonnegative scalar duration")

    offsets = (obstime - obstime[:1]).to_value(u.s)
    if np.ma.is_masked(offsets) or not np.all(np.isfinite(offsets)):
        raise ValueError("obstime must contain finite, unmasked times")
    if np.any(np.diff(offsets) <= 0):
        raise ValueError("obstime must be strictly increasing")

    targets = target_coord.reshape(-1)
    if not len(obstime) or not len(targets):
        return [obstime[:0].reshape(0, 2) for _ in targets]

    passed = constraint(observer_location, targets[:, np.newaxis], obstime)
    if np.ma.is_masked(passed):
        raise ValueError("constraint must return unmasked visibility values")
    passed = np.broadcast_to(passed, (len(targets), len(obstime)))
    return [
        obstime[indices[offsets[indices[:, 1]] - offsets[indices[:, 0]] >= minimum]]
        for indices in clump_nonzero_inclusive(passed)
    ]
