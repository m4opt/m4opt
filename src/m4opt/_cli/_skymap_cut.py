"""The most probable region of a flattened sky map.

Shared by ``m4opt schedule``
(``--max-prob`` and ``--max-area``).
"""

import numpy as np
from astropy import units as u


def region_mask(
    prob: np.ndarray, max_prob: float, max_area: u.Quantity[u.physical.solid_angle]
) -> np.ndarray:
    """
    Select the most probable pixels of a flattened sky map.

    Pixels are selected from the most probable down, until they reach the
    credible level `max_prob` or cover the solid angle `max_area`, whichever
    comes first.

    Parameters
    ----------
    prob
        Probability of each pixel, in an all-sky HEALPix grid (all pixels
        have the same area).
    max_prob
        Credible level of the region. ``inf`` selects every pixel. 1 leaves
        out pixels of zero probability.
    max_area
        Solid angle of the region. ``inf`` selects every pixel.

    Returns
    -------
    :
        Boolean mask, true for the pixels in the region.

    Examples
    --------
    >>> import numpy as np
    >>> from astropy import units as u
    >>> from m4opt._cli._skymap_cut import region_mask
    >>> prob = np.asarray([0.1, 0.5, 0.15, 0.25])
    >>> region_mask(prob, max_prob=0.7, max_area=np.inf * u.sr)
    array([False,  True, False,  True])
    >>> region_mask(prob, max_prob=np.inf, max_area=np.pi * u.sr)
    array([False,  True, False, False])
    >>> region_mask(prob, 0.7, np.pi * u.sr)
    array([False,  True, False, False])
    >>> region_mask(prob, np.inf, np.inf * u.sr)
    array([ True,  True,  True,  True])
    """
    order = np.argsort(prob, descending=True)  # most probable first
    n = len(prob)
    n_keep_prob = np.searchsorted(np.cumsum(prob[order]), max_prob) + 1
    n_keep_area = int(min(n, (max_area * n / u.spat).to(u.dimensionless_unscaled)))
    n_keep = min(n_keep_prob, n_keep_area)
    mask = np.ones(len(prob), dtype=bool)
    mask[order[n_keep:]] = False
    return mask
