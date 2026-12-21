from importlib import resources

import numpy as np
from astropy import units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.table import Table
from astropy.utils.masked import Masked
from regions import PolygonSkyRegion, Regions

from ...constraints import (
    AirmassConstraint,
    AtNightConstraint,
    DeclinationConstraint,
    HourAngleConstraint,
    MoonSeparationConstraint,
)
from ...dynamics import EigenAxisSlew
from ...observer import EarthFixedObserverLocation
from ...synphot import Detector, bandpass_from_svo
from ...synphot.background import SkyBackground
from .._core import Mission
from . import data


def _make_fov():
    # Table 1 from Bellm et al. (2019)
    # http://adsabs.harvard.edu/abs/2019PASP..131a8002B
    ns_nchips = 4
    ew_nchips = 4
    ns_npix = 6144
    ew_npix = 6160
    plate_scale = 1.01 * u.arcsec
    ns_chip_gap = 0.205 * u.deg
    ew_chip_gap = 0.140 * u.deg

    # ns_total = ns_nchips * ns_npix * plate_scale + (ns_nchips - 1) * ns_chip_gap
    # ew_total = ew_nchips * ew_npix * plate_scale + (ew_nchips - 1) * ew_chip_gap

    rcid = np.arange(64)

    chipid, rc_in_chip_id = np.divmod(rcid, 4)
    ns_chip_index, ew_chip_index = np.divmod(chipid, ew_nchips)
    ns_rc_in_chip_index = np.where(rc_in_chip_id <= 1, 1, 0)
    ew_rc_in_chip_index = np.where((rc_in_chip_id == 0) | (rc_in_chip_id == 3), 0, 1)

    ew_offsets = (
        ew_chip_gap * (ew_chip_index - (ew_nchips - 1) / 2)
        + ew_npix * plate_scale * (ew_chip_index - ew_nchips / 2)
        + 0.5 * ew_rc_in_chip_index * plate_scale * ew_npix
    )
    ns_offsets = (
        ns_chip_gap * (ns_chip_index - (ns_nchips - 1) / 2)
        + ns_npix * plate_scale * (ns_chip_index - ns_nchips / 2)
        + 0.5 * ns_rc_in_chip_index * plate_scale * ns_npix
    )

    ew_ccd_corners = 0.5 * plate_scale * np.asarray([ew_npix, 0, 0, ew_npix])
    ns_ccd_corners = 0.5 * plate_scale * np.asarray([ns_npix, ns_npix, 0, 0])

    coords = SkyCoord(
        ew_offsets[:, np.newaxis] + ew_ccd_corners[np.newaxis, :],
        ns_offsets[:, np.newaxis] + ns_ccd_corners[np.newaxis, :],
    )
    return Regions([PolygonSkyRegion(coord) for coord in coords])


def _read_skygrid():
    # The columns are whitespace-aligned but not of a fixed width: a
    # fixed-width reader locks the boundaries to the first row and truncates
    # the right ascension of every row after it.
    table = Table.read(
        resources.files(data) / "ZTF_Fields.txt",
        format="ascii.no_header",
        comment="%",
    )
    # The grid is numbered by ZTF's own field identifiers, which run from 1 to
    # 1897 with one gap over 882-1000; the fields it does not use are masked.
    ids = np.asarray(table["col1"])
    n = ids.max() + 1
    ra = np.zeros(n)
    dec = np.zeros(n)
    mask = np.ones(n, dtype=bool)
    ra[ids] = table["col2"]
    dec[ids] = table["col3"]
    mask[ids] = False
    return SkyCoord(
        Masked(ra * u.deg, mask=mask),
        Masked(dec * u.deg, mask=mask),
    )


ztf = Mission(
    name="ztf",
    fov=_make_fov(),
    constraints=(
        AirmassConstraint(2.5)
        & AtNightConstraint.twilight_astronomical()
        & MoonSeparationConstraint(25 * u.deg)
        &
        # The rest of these are positional constraints from
        # https://github.com/ZwickyTransientFacility/ztf_sim/blob/5176ebaa9e1f8e5448593df4102d077c0e880886/ztf_sim/QueueManager.py#L1235-L1255
        HourAngleConstraint(-5.95 * u.hourangle, 5.95 * u.hourangle)
        & (
            HourAngleConstraint(-17.6 * u.deg, 180 * u.deg)
            | DeclinationConstraint(-22 * u.deg, 90 * u.deg)
        )
        & (
            HourAngleConstraint(-180 * u.deg, -17.6 * u.deg)
            | DeclinationConstraint(-45 * u.deg, 90 * u.deg)
        )
        & (
            HourAngleConstraint(-3 * u.deg, 3 * u.deg)
            | DeclinationConstraint(-46 * u.deg, 90 * u.deg)
        )
        & DeclinationConstraint(-90 * u.deg, 87.5 * u.deg)
    ),
    observer_location=EarthFixedObserverLocation(EarthLocation.of_site("Palomar")),
    skygrid=_read_skygrid(),
    # From Section 4.2:
    #
    # > The new servo motors ... drive the HA axis at 0.4°/s^2 acceleration and
    # > 2.5°/s maximum velocity and the decl. axis at 0.5°/s&2 acceleration and
    # > 3°/s maximum velocity, about twice the speed of the previous drives.
    #
    # FIXME: Implement non-uniform slew rate about different axes.
    slew=EigenAxisSlew(2.5 * u.deg / u.s, 0.4 * u.deg / u.s**2),
    filter_exchange_time=110 * u.s,
    # Table 1 of https://ui.adsabs.harvard.edu/abs/2020PASP..132c8001D
    detector=Detector(
        area=np.pi * np.square(0.5 * 1244.6 * u.mm),
        # Table 3 of https://ui.adsabs.harvard.edu/abs/2020PASP..132c8001D
        plate_scale=(1.01 * u.arcsec) ** 2,
        read_noise=8,
        gain=1 / 6.2,
        # e2v CCD231-C6 typical dark current at 153 K
        # https://www.teledyneimaging.com/media/1317/ccd231-c6.pdf
        dark_noise=3 / u.hr,
        bandpasses={band: bandpass_from_svo(f"Palomar/ZTF.{band}") for band in "gri"},
        background=SkyBackground.rubin_dark(),
    ),
)
ztf.__doc__ = r"""Zwicky Transient Facility (ZTF).

`ZTF <https://www.ztf.caltech.edu>`_ is a ground-based optical survey with a 47
square degree camera on the Samuel Oschin 48 Inch Telescope at Palomar
Observatory.

The FOV region precisely models the layout of ZTF's :math:`4 \times 4` CCD
mosaic including chip gaps as described in Table 1 of
:footcite:`2019PASP..131a8002B`.

Note
----
Dark current is set to the e2v CCD231-C6 typical specification of 3 e-/pixel/hour
at 153 K. Note that ZTF operates at a somewhat warmer temperature (~165 K), so
the actual dark current may be slightly higher.

The sky background is
:meth:`~m4opt.synphot.background.SkyBackground.rubin_dark`.

References
----------
.. footbibliography::

Examples
--------

.. plot::
    :include-source: False
    :caption: ZTF limiting magnitude vs. exposure time at zenith.

    from astropy import units as u
    from astropy.coordinates import AltAz, SkyCoord
    from astropy.time import Time
    from matplotlib import pyplot as plt
    from m4opt.missions import ztf
    from m4opt.synphot import observing
    import numpy as np
    from synphot import ConstFlux1D, SourceSpectrum

    exptime = np.arange(30, 330, 30) * u.s
    obstime = Time("2025-03-19T07:00:00")
    loc = ztf.observer_location(obstime)
    frame = AltAz(location=loc, obstime=obstime)
    coord = SkyCoord(alt=90 * u.deg, az=0 * u.deg, frame=frame)

    ax = plt.axes()
    with observing(loc, coord, obstime):
        for filt in ztf.detector.bandpasses.keys():
            limmag = ztf.detector.get_limmag(
                5,
                exptime,
                SourceSpectrum(ConstFlux1D, amplitude=0 * u.ABmag),
                filt,
            )
            ax.plot(exptime, limmag, "-o", label=filt)
    ax.invert_yaxis()
    ax.legend()
    ax.set_xlabel("Exposure time (s)")
    ax.set_ylabel(r"5-$\sigma$ Limiting magnitude (AB)")
"""
