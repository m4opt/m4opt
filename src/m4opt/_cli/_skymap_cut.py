"""The most probable region of a flattened sky map.

Shared by ``m4opt schedule`` and ``m4opt schedule-network``
(``--max-prob`` and ``--max-area``).
"""

import numpy as np
from astropy import units as u


def region_mask(prob, max_prob=None, max_area=None):
    """
    Select the most probable pixels of a flattened sky map.

    Pixels are selected from the most probable down, until they reach the
    credible level `max_prob` or cover the solid angle `max_area`, whichever
    comes first.

    Parameters
    ----------
    prob : numpy.ndarray
        Probability of each pixel, in an all-sky HEALPix grid (all pixels
        have the same area).
    max_prob : float, optional
        Credible level of the region. `None`, or 1 or more (such as ``inf``),
        selects every pixel.
    max_area : astropy.units.Quantity, optional
        Solid angle of the region. `None`, or the whole sky or more (such as
        ``inf``), selects every pixel.

    Returns
    -------
    numpy.ndarray
        Boolean mask, true for the pixels in the region.

    Examples
    --------
    >>> import numpy as np
    >>> from astropy import units as u
    >>> from m4opt._cli._skymap_cut import region_mask
    >>> prob = np.asarray([0.1, 0.5, 0.15, 0.25])
    >>> region_mask(prob, max_prob=0.7)
    array([False,  True, False,  True])
    >>> region_mask(prob, max_area=np.pi * u.sr)
    array([False,  True, False, False])
    >>> region_mask(prob, 0.7, np.pi * u.sr)
    array([False,  True, False, False])
    >>> region_mask(prob, np.inf, np.inf * u.sr)
    array([ True,  True,  True,  True])
    """
    order = np.argsort(prob)[::-1]  # most probable first
    n_keep = len(prob)
    if max_prob is not None and max_prob < 1:
        n_keep = np.searchsorted(np.cumsum(prob[order]), max_prob) + 1
    if max_area is not None:
        pixel_area = 4 * np.pi * u.sr / len(prob)
        n_keep = int(min(n_keep, (max_area / pixel_area).to_value(u.one)))
    mask = np.ones(len(prob), dtype=bool)
    mask[order[n_keep:]] = False
    return mask
