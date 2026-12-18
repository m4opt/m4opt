"""Restrict a flattened sky map to its most probable pixels.

Shared by ``m4opt schedule`` and ``m4opt schedule-network``
(``--max-prob`` and ``--max-area``).
"""

import numpy as np
from astropy import units as u


def cut_skymap(skymap, max_prob=None, max_area=None):
    """
    Keep only the most probable pixels of a flattened sky map.

    Pixels are kept from the most probable down, until they reach the
    credible level `max_prob` or cover the solid angle `max_area`, whichever
    comes first. The probability of the other pixels is set to zero; the map
    is not renormalized.

    Parameters
    ----------
    skymap : astropy.table.Table
        Flattened sky map with a ``PROB`` column (probability per pixel), in
        an all-sky HEALPix grid (all pixels have the same area).
    max_prob : float, optional
        Credible level to keep. `None`, or 1 or more (such as ``inf``), keeps
        every pixel.
    max_area : astropy.units.Quantity, optional
        Solid angle to keep. `None`, or the whole sky or more (such as
        ``inf``), keeps every pixel.

    Returns
    -------
    astropy.table.Table
        `skymap` itself if nothing is cut, otherwise the cut copy.

    Examples
    --------
    >>> import numpy as np
    >>> from astropy import units as u
    >>> from astropy.table import Table
    >>> from m4opt._cli._skymap_cut import cut_skymap
    >>> skymap = Table({"PROB": [0.1, 0.5, 0.15, 0.25]})
    >>> np.asarray(cut_skymap(skymap, max_prob=0.7)["PROB"])
    array([0.  , 0.5 , 0.  , 0.25])
    >>> np.asarray(cut_skymap(skymap, max_area=np.pi * u.sr)["PROB"])
    array([0. , 0.5, 0. , 0. ])
    >>> np.asarray(cut_skymap(skymap, 0.7, np.pi * u.sr)["PROB"])
    array([0. , 0.5, 0. , 0. ])
    >>> cut_skymap(skymap, np.inf, np.inf * u.sr) is skymap
    True
    """
    prob = np.asarray(skymap["PROB"])
    order = np.argsort(prob)[::-1]  # most probable first
    n_keep = len(prob)
    if max_prob is not None and max_prob < 1:
        n_keep = np.searchsorted(np.cumsum(prob[order]), max_prob) + 1
    if max_area is not None:
        pixel_area = 4 * np.pi * u.sr / len(prob)
        n_keep = int(min(n_keep, (max_area / pixel_area).to_value(u.one)))
    if n_keep >= len(prob):
        return skymap

    out = skymap.copy()
    out["PROB"][order[n_keep:]] = 0
    return out
