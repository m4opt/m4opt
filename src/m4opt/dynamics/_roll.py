import numpy as np
from astropy import units as u
from astropy.coordinates import (
    EarthLocation,
    SkyCoord,
    UnitSphericalRepresentation,
    get_body,
)
from astropy.time import Time


def nominal_roll(
    observer_location: EarthLocation, target_coord: SkyCoord, obstime: Time
) -> u.Quantity[u.physical.angle]:
    r"""
    Determine the nominal roll angle for a space telescope.

    This function determines the nominal roll angle for a spacecraft at a given
    location, observing a given target at a given time.

    Many space telescopes have a gross physical configuration that consists of
    a telescope boresight along the +X axis, solar panels that are on the +Y
    axis (which may be free to rotate around that axis to track the sun), and a
    +Z axis that points away from the sun shield toward the "dark" or "cool"
    side of the spacecraft. See below for an example from Chandra.

    .. figure:: https://cxc.harvard.edu/proposer/POG/html/images/sc-config.png
        :alt: Chandra X-ray Observatory spacecraft coordinate system

        Spacecraft coordinate system typical of most space telescopes.
        Reproduced with permission from SAO/CXC (see
        `original <https://cxc.harvard.edu/proposer/POG/html/chap1.html#tth_sEc1.3>`_).

    In space telescopes with this general physical plan, it is common to prefer
    or require that the roll of the telescope about the boresight places the +Y
    axis perpendicular to the direction of the sun, so that the solar array can
    be oriented for optimal power. This is called the nominal roll angle. It is
    assumed that when roll=0, the +Z axis points to celestial north.

    Parameters
    ----------
    observer_location
        Location of the spacecraft.
    target_coord
        Orientation of the boresight of the telescope.
    obstime
        The time of the observation.

    Returns
    -------
    :
        The nominal roll angle for the observation.

    See Also
    --------
    m4opt.constraints.NominalRollConstraint

    Notes
    -----
    .. plot::
        :caption: Roll angle field. The sunward direction is at the center of
            the plot. The ecliptic poles are along the top and bottom edges.
        :include-source: False

        import numpy as np
        from astropy import units as u
        from astropy.coordinates import (
            GCRS,
            EarthLocation,
            SkyCoord,
        )
        from astropy.time import Time
        from astropy.visualization import quantity_support
        from ligo.skymap.plot import sun
        from matplotlib import pyplot as plt

        from m4opt.dynamics import nominal_roll

        obstime = Time("2026-03-20T12:06:05.072")
        observer_location = EarthLocation.from_geocentric(0 * u.m, 0 * u.m, 0 * u.m)
        frame = GCRS(obstime=obstime)

        delta = 10
        ra, dec = np.meshgrid(
            np.arange(-180, 180 + delta, delta) * u.deg,
            np.arange(-90, 90 + delta, delta) * u.deg,
        )
        target_coord = SkyCoord(ra, dec, frame=frame)
        roll = nominal_roll(observer_location, target_coord, obstime)

        ax = plt.axes(aspect=1)
        quantity_support()
        ax.xaxis.set_major_locator(plt.MultipleLocator(45))
        ax.yaxis.set_major_locator(plt.MultipleLocator(30))
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        ax.invert_xaxis()
        bad = ((ra % (180 * u.deg) == 0) & (dec == 0)) | (dec == 90 * u.deg) | (dec == -90 * u.deg)
        ra[bad] = np.nan
        dec[bad] = np.nan
        ax.quiver(
            ra, dec,
            1,
            1,
            angles=roll.to_value(u.deg),
            pivot="middle",
        )
        ax.plot(0, 0, marker=sun, markersize=10, markeredgewidth=2, color='red')
        ax.set_xlabel('Right ascension')
        ax.set_ylabel('Declination')

    The nominal roll angle is degenerate and undefined when the telescope is
    pointed directly sunward, anti-sunward, or toward either celestial
    (equatorial) pole. The spacecraft orientation is degenerate in the sunward
    and anti-sunward directions, whereas the equatorial poles are coordinate
    singularities only where the spacecraft orientation changes smoothly.

    Near all of these points, the nominal roll angle changes very rapidly with
    target sky coordinates. For targets at small angular separation
    :math:`\theta` from these points, the maximum rate of change of the roll
    angle :math:`\phi` is approximately
    :math:`\mathrm{d}\phi/\mathrm{d}\theta = 1 / \theta`.

    .. figure:: /_static/roll-angle-flip.svg
        :alt: Diagram illustrating the degeneracy of the roll angle near the anti-Sun direction
        :width: 50%

        Illustration of the degeneracy of the roll angle near the anti-Sun direction.

    Examples
    --------

    .. plot::
        :caption: Nominal roll angle over one year for a selection of ecliptic latitudes
        :include-source: False

        from astropy.coordinates import EarthLocation, GeocentricMeanEcliptic, SkyCoord
        from astropy.time import Time
        from astropy import units as u
        from matplotlib import pyplot as plt
        from m4opt.dynamics import nominal_roll
        import numpy as np

        # Place the observer at the center of the Earth.
        # Note that for observers in Earth orbit, the impact of the orbital phase
        # is negligible because the orbit is much smaller than the Earth-Sun distance.
        observer_location = EarthLocation.from_geocentric(0, 0, 0, unit=u.m)
        obstime = Time('2024-01-1') + np.linspace(0, 1, 1000) * u.year

        fig, ax = plt.subplots()
        for lat in np.arange(0, 100, 10) * u.deg:
            target_coord = SkyCoord(0 * u.deg, lat, frame=GeocentricMeanEcliptic)
            roll = nominal_roll(observer_location, target_coord, obstime)
            ax.plot(
                obstime.to_datetime(),
                np.unwrap(roll, period=360 * u.deg),
                label=lat.to_string(format='latex'))
        ax.set_xlabel('Date')
        ax.set_ylabel('Nominal roll angle (°)')
        ax.legend(title='Ecliptic latitude')

    .. plot::
        :caption: Maximum rate of change of nominal roll angle as a function of ecliptic latitude
        :include-source: False

        from astropy.coordinates import EarthLocation, GeocentricMeanEcliptic, SkyCoord
        from astropy.time import Time
        from astropy import units as u
        from matplotlib import pyplot as plt
        from m4opt.dynamics import nominal_roll
        import numpy as np

        # Place the observer at the center of the Earth.
        # Note that for observers in Earth orbit, the impact of the orbital phase
        # is negligible because the orbit is much smaller than the Earth-Sun distance.
        observer_location = EarthLocation.from_geocentric(0, 0, 0, unit=u.m)
        obstime = Time('2024-01-1') + np.linspace(0, 1, 1000) * u.year

        lat = np.linspace(0, 90, 2000) * u.deg
        target_coord = SkyCoord(0 * u.deg, lat[:, np.newaxis], frame=GeocentricMeanEcliptic)
        roll = nominal_roll(observer_location, target_coord, obstime)
        d_roll = np.abs(np.diff(np.unwrap(roll, period=360 * u.deg, axis=1), axis=1)).max(axis=1)
        d_t = obstime[1] - obstime[0]

        fig, ax = plt.subplots()
        ax.plot(lat, d_roll / d_t)
        ax.set_yscale('log')
        ax.set_xlabel('Ecliptic latitude')
        ax.set_ylabel('Max rate of chang of roll angle (°/day)')
        ax.grid()
        ax.set_xlim(0, 90)
        ax.set_ylim(1, 1e3)

    You can compute the nominal roll angle for a particular observation:

    >>> from astropy.coordinates import GCRS, EarthLocation, SkyCoord
    >>> from astropy.time import Time
    >>> from astropy import units as u
    >>> from m4opt.dynamics import nominal_roll
    >>> observer_location = EarthLocation.from_geocentric(
    ...     6000 * u.km, 8000 * u.km, -3000 * u.km)
    >>> obstime = Time("2024-12-25 12:00:00")
    >>> target_coord = SkyCoord(197.448711984, -23.38397612351, unit="deg")  # NGC 4993
    >>> roll = nominal_roll(observer_location, target_coord, obstime)
    >>> roll
    <Quantity -72.56082178 deg>

    You can create an appropriately rolled coordinate frame in the spacecraft
    coordinates by using the
    :meth:`~astropy.coordinates.SkyCoord.skyoffset_frame` method:

    >>> obsgeoloc, obsgeovel = observer_location.get_gcrs_posvel(obstime)
    >>> spacecraft_frame = target_coord.transform_to(
    ...     GCRS(obstime=obstime, obsgeoloc=obsgeoloc, obsgeovel=obsgeovel)
    ... ).skyoffset_frame(roll)
    """
    sun = get_body("sun", obstime, observer_location)

    v1 = target_coord.transform_to(sun.frame).represent_as(UnitSphericalRepresentation)
    v2 = v1.cross(sun.data).represent_as(UnitSphericalRepresentation)
    v3 = v1.cross(v2).represent_as(UnitSphericalRepresentation)

    # This is a frame with the spatial origin at the observer
    # and the +x axis pointing to the target.
    frame = target_coord.transform_to(sun.frame).skyoffset_frame()
    y = (
        SkyCoord(90 * u.deg, 0 * u.deg, frame=frame)
        .transform_to(sun.frame)
        .represent_as(UnitSphericalRepresentation)
    )
    return np.arctan2(v3.dot(y), v2.dot(y)).to(u.deg)
