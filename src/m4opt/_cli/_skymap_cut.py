"""Restrict a flattened sky map to its most probable pixels.

Shared by ``m4opt schedule`` and ``m4opt schedule-network``
(``--prob-objective`` and ``--area-objective``).
"""

import numpy as np
from astropy import units as u
from click import UsageError


def cut_skymap_cl(skymap, cl=0.9):
    """
    Keep only the pixels inside the `cl` credible region.

    The probability of the other pixels is set to zero. The map is not
    renormalized: its total probability becomes `cl`.

    Parameters
    ----------
    skymap : astropy.table.Table
        Flattened sky map with a ``PROB`` column (probability per pixel).
    cl : float
        Credible level, between 0 and 1.

    Returns
    -------
    out : astropy.table.Table
        Copy of `skymap` with the probability outside the region set to zero.
    keep : numpy.ndarray
        Indices of the pixels that are kept.

    Examples
    --------
    >>> import numpy as np
    >>> from astropy.table import Table
    >>> from m4opt._cli._skymap_cut import cut_skymap_cl
    >>> skymap = Table({"PROB": [0.1, 0.5, 0.15, 0.25]})
    >>> out, keep = cut_skymap_cl(skymap, cl=0.7)
    >>> np.asarray(out["PROB"])
    array([0.  , 0.5 , 0.  , 0.25])
    """
    prob = np.asarray(skymap["PROB"])
    cl = u.Quantity(cl).to_value(u.dimensionless_unscaled)

    sorted_indices = np.argsort(prob)[::-1]
    cumulative_prob = np.cumsum(prob[sorted_indices])
    cutoff_index = np.searchsorted(cumulative_prob, cl)
    keep = sorted_indices[: cutoff_index + 1]

    limited_prob = np.zeros_like(prob)
    limited_prob[keep] = prob[keep]

    out = skymap.copy()
    out["PROB"][:] = limited_prob
    return out, keep


def cut_skymap_surf(skymap, surf):
    """
    Keep only the most probable pixels that cover the solid angle `surf`.

    The probability of the other pixels is set to zero. The map is not
    renormalized.

    Parameters
    ----------
    skymap : astropy.table.Table
        Flattened sky map with a ``PROB`` column (probability per pixel), in
        an all-sky HEALPix grid (all pixels have the same area).
    surf : astropy.units.Quantity
        Solid angle to keep.

    Returns
    -------
    out : astropy.table.Table
        Copy of `skymap` with the probability outside the region set to zero.
    keep : numpy.ndarray
        Indices of the pixels that are kept.

    Examples
    --------
    >>> import numpy as np
    >>> from astropy import units as u
    >>> from astropy.table import Table
    >>> from m4opt._cli._skymap_cut import cut_skymap_surf
    >>> skymap = Table({"PROB": np.arange(12) / 66})
    >>> out, keep = cut_skymap_surf(skymap, 2 * np.pi * u.sr)
    >>> np.sort(keep)
    array([ 6,  7,  8,  9, 10, 11])
    """
    prob = np.asarray(skymap["PROB"])
    pixel_area = 4 * np.pi * u.sr / len(prob)
    n_keep = int((surf / pixel_area).to_value(u.dimensionless_unscaled))
    keep = np.argsort(prob)[::-1][:n_keep]

    limited_prob = np.zeros_like(prob)
    limited_prob[keep] = prob[keep]

    out = skymap.copy()
    out["PROB"][:] = limited_prob
    return out, keep


def cut_skymap(skymap, prob_objective=None, area_objective=None):
    """
    Apply ``--prob-objective`` or ``--area-objective`` to a flattened sky map.

    Parameters
    ----------
    skymap : astropy.table.Table
        Flattened sky map with a ``PROB`` column (probability per pixel).
    prob_objective : float, optional
        Credible level to keep, see :func:`cut_skymap_cl`.
    area_objective : astropy.units.Quantity, optional
        Solid angle to keep, see :func:`cut_skymap_surf`.

    Returns
    -------
    astropy.table.Table
        `skymap` itself if neither option is given, otherwise the cut copy.

    Raises
    ------
    click.UsageError
        If both options are given.
    """
    if prob_objective is not None and area_objective is not None:
        raise UsageError(
            "Only one of --prob-objective or --area-objective can be specified."
        )
    elif prob_objective is not None:
        skymap, _ = cut_skymap_cl(skymap, cl=prob_objective)
    elif area_objective is not None:
        skymap, _ = cut_skymap_surf(skymap, surf=area_objective)
    return skymap
