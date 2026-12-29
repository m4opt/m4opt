import json
from importlib import resources

import numpy as np
from astropy import units as u
from astropy.coordinates import Angle, EarthLocation, SkyCoord, get_body
from astropy.time import Time
from regions import RectangleSkyRegion, Regions
from synphot import Observation, PowerLawFlux1D, SourceSpectrum, SpectralElement

from ...constraints import (
    EarthLimbConstraint,
    MoonSeparationConstraint,
    SunSeparationConstraint,
)
from ...dynamics import EigenAxisSlew, nominal_roll
from ...fov import footprint
from ...observer import TleObserverLocation
from ...skygrid._geodesic import for_subdivision
from ...synphot import Detector
from ...synphot.background import (
    AirglowBackground,
    GalacticBackground,
    ZodiacalBackground,
)
from .._core import Mission
from . import data

_data_path = resources.files(data) / "20261208_v1.0.0"
with (_data_path / "config" / "response_files.json").open() as f:
    _json_data = json.load(f)

_angular_pixel_size = _json_data["uvex"]["PLATE_SCALE"]["value"] * u.arcsec
"""Linear extent of one imager pixel in length units"""

_linear_pixel_size = _json_data["uvex"]["PIXEL_UM"]["value"] * u.micron
"""Linear extent of one imager pixel in angle units"""

_chip_angle = _json_data["uvex"]["N_PIXELS"]["value"] * _angular_pixel_size
"""Linear extent of one imager chip in angular units"""

_chip_gap_length = (
    np.asarray(
        [
            _json_data["geometry"]["im_gap_x"]["value"],
            _json_data["geometry"]["im_gap_y"]["value"],
        ]
    )
    * u.mm
)
"""Linear extents of chip gaps in length units"""

_chip_offset = [-1, 0, 1] * (
    _chip_angle
    + _chip_gap_length[:, np.newaxis] * _angular_pixel_size / _linear_pixel_size
)
"""Offses of chip centers in angular units"""

if (_dark_noise := _json_data["dark_current"]["fuv"]["value"]) != _json_data[
    "dark_current"
]["nuv"]["value"]:
    raise NotImplementedError("Per-band values for dark current is not supported")
if (_read_noise := _json_data["read_noise"]["fuv"]["value"]) != _json_data[
    "read_noise"
]["nuv"]["value"]:
    raise NotImplementedError("Per-band values for read noise is not supported")

_slit_x, _slit_y = (
    _json_data["geometry"]["slit_xy"]["value"] * u.arcsec
    - _json_data["geometry"]["im_xy"]["value"] * u.arcsec
)

# FIXME: Refactor this into a property of a detector object for the LSS.
uvex_lss_fov = RectangleSkyRegion(
    SkyCoord(_slit_x, _slit_y),
    width=_json_data["geometry"]["slit_width"]["value"] * u.arcsec,
    height=_json_data["geometry"]["slit_length"]["value"] * u.arcsec,
)
uvex_lss_fov.__doc__ = """The field of view of the UVEX Long Slit Spectrograph (LSS).

The region is specified relative to the center of the imaging field of view,
from which it is offset by 4°.

Example
-------
.. plot::
    :caption: The UVEX imager and LSS fields of view.

    from ligo.skymap import plot  # noqa: F401
    from matplotlib import pyplot as plt

    from m4opt.missions import uvex, uvex_lss_fov

    ax = plt.axes(projection='astro zoom', radius='5 deg')
    for region in [*uvex.fov, uvex_lss_fov]:
        ax.add_patch(region.to_pixel(ax.wcs).as_artist())

.. plot::
    :caption: UVEX LSS footprints resulting from imaging survey observations
              within the region of 30 Dor. Notice that the slit orientations
              (black) trace out 4° circles around the imaging field centers
              (red plus marks).

    from astropy.coordinates import SkyCoord
    from astropy.table import QTable
    from ligo.skymap import plot  # noqa: F401
    from matplotlib import pyplot as plt

    from m4opt.fov import footprint
    from m4opt.missions import uvex_lss_fov

    # Download simulated whole-mission science timeline
    url = "https://github.com/m4opt/uvex-scheduler/raw/refs/tags/v0.6.0/tables/plan.ecsv"
    plan = QTable.read(url, cache=True)

    # Keep only observing dwell rows (not slews or downlinks)
    obs = plan[plan["action"] == "observe"]
    target_coord = obs["target_coord"].unmasked
    roll = obs["roll"].unmasked

    ax = plt.axes(
        projection="astro zoom",
        center=SkyCoord(84.67648916, -69.10090003, unit="deg"),  # 30 Dor
        radius="3 deg",
    )
    for region in footprint(uvex_lss_fov, target_coord, roll):
        ax.add_patch(region.to_pixel(ax.wcs).as_artist())
    ax.plot_coord(target_coord, '+r')
"""


class _UVEXDetector(Detector):
    def _get_cerenkov_count_rate(self, bandpass: str):
        bandpass = SpectralElement.from_file(
            str(
                _data_path
                / "etc"
                / "imager"
                / f"{bandpass.lower()}_cherenkov_bandpass.fits"
            )
        )
        spectrum = self._get_cerenkov_source_spectrum()
        return Observation(spectrum, bandpass).countrate(1 * u.cm**2) / u.count

    @staticmethod
    def _get_cerenkov_source_spectrum():
        # None of the parameters for the source spectrum are in the UVEX configuration files.
        # They are all hardcoded in uvex_imager_etc.
        return SourceSpectrum(PowerLawFlux1D, amplitude=5.53528, x_0=1, alpha=2)

    def _get_count_rates(self, source_spectrum, bandpass):
        src_count_rate, bkg_count_rate = super()._get_count_rates(
            source_spectrum, bandpass
        )
        return src_count_rate, bkg_count_rate + self._get_cerenkov_count_rate(bandpass)


uvex = Mission(
    name="uvex",
    fov=Regions(
        footprint(
            RectangleSkyRegion(
                center=SkyCoord(0 * u.deg, 0 * u.deg),
                width=_chip_angle,
                height=_chip_angle,
            ),
            SkyCoord(*np.meshgrid(*_chip_offset)),
        )
        .ravel()
        .tolist()
    ),
    constraints=(
        EarthLimbConstraint(25 * u.deg)
        & SunSeparationConstraint(46 * u.deg)
        & MoonSeparationConstraint(25 * u.deg)
    ),
    detector=_UVEXDetector(
        npix=_json_data["uvex"]["NPIX_IMG"]["value"],
        plate_scale=np.square(_angular_pixel_size),
        area=np.pi * np.square(0.5 * _json_data["uvex"]["EPD"]["value"] * u.cm),
        bandpasses={
            "FUV": SpectralElement.from_file(
                str(_data_path / "etc" / "imager" / "fuv_bandpass.fits")
            ),
            "NUV": SpectralElement.from_file(
                str(_data_path / "etc" / "imager" / "nuv_bandpass.fits")
            ),
        },
        # The factor of 1.5 includes a scattered light correction which is present in the uvex-imager-etc
        # source code but not (yet) in the response files. See:
        #
        # https://github.com/uvex-mission/uvex-imager-etc/blob/v1.0.0/uvex_imager_etc/uvex.py#L69-L72
        # https://github.com/uvex-mission/uvex-imager-etc/blob/v1.0.0/uvex_imager_etc/backgrounds.py#L228
        # https://github.com/uvex-mission/uvex-imager-etc/blob/v1.0.0/uvex_imager_etc/backgrounds.py#L276
        # https://github.com/uvex-mission/uvex-imager-etc/blob/v1.0.0/uvex_imager_etc/backgrounds.py#L392
        background=1.5
        * (AirglowBackground() + GalacticBackground() + ZodiacalBackground()),
        read_noise=_read_noise,
        dark_noise=_dark_noise * u.Hz,
    ),
    # UVEX will be in a highly elliptical TESS-like orbit.
    # This is the TESS TLE downloaded from Celestrak at 2024-09-10T00:43:57Z.
    observer_location=TleObserverLocation(
        "1 43435U 18038A   24262.33225493 -.00001052  00000+0  00000+0 0  9993",
        "2 43435  51.7454  60.8303 4593193 124.3403   0.2501  0.07594463  1386",
    ),
    # Sky grid optimized for full coverage of the sky by circles circumscribed
    # within the square field of view (so that each field is fully covered
    # at all roll angles).
    skygrid=for_subdivision(20, 4, base="icosahedron"),
    # Made up slew model.
    slew=EigenAxisSlew(
        max_angular_velocity=0.6 * u.deg / u.s,
        max_angular_acceleration=0.006 * u.deg / u.s**2,
        settling_time=60 * u.s,
    ),
)
uvex.__doc__ = r"""UVEX, the UltraViolet EXplorer.

`UVEX <https://www.uvex.caltech.edu/>`_ is a NASA Medium Explorer mission to
map the transient sky in the ultraviolet, expected to launch in 2030. UVEX has
a long-slit spectrograph and a 3.5° square field of view camera with two UV
filters.

The imager consists of a 3x3 chip mosaic. The chip and chip gap dimensions are
from H. P. Earnshaw (private communication). The telescope boresight is
physically offset from the center of the imager by 0.5°, but this model
currently does not include that offset.

Imager bandpasses and detector properties are taken from the published files
at <https://www.uvex.caltech.edu/page/uvex-etc>.

References
----------
.. footbibliography::

Examples
--------

.. plot::
    :include-source: False
    :caption: Median limiting magnitude, averaged over target coordinates and observation time.

    import numpy as np
    from astropy import units as u
    from astropy.coordinates import ICRS, EarthLocation
    from astropy.time import Time
    from astropy_healpix import HEALPix
    from matplotlib import pyplot as plt
    from synphot import ConstFlux1D, SourceSpectrum

    from m4opt.missions import uvex
    from m4opt.synphot import observing

    dwell = u.def_unit("dwell", 900 * u.s)
    exptime = np.arange(1, 11) * dwell
    obstime = Time("2024-01-01") + np.linspace(0, 1) * u.year
    hpx = HEALPix(128, frame=ICRS())
    target_coords = hpx.healpix_to_skycoord(np.arange(hpx.npix))
    observer_location = EarthLocation(0 * u.m, 0 * u.m, 0 * u.m)

    limmags = []
    for filt in uvex.detector.bandpasses:
        with observing(
            observer_location,
            target_coords[np.newaxis, :, np.newaxis],
            obstime[np.newaxis, np.newaxis, :],
        ):
            limmags.append(
                uvex.detector.get_limmag(
                    5 * np.sqrt(dwell / exptime[:, np.newaxis, np.newaxis]),
                    1 * dwell,
                    SourceSpectrum(ConstFlux1D, amplitude=0 * u.ABmag),
                    filt,
                ).to_value(u.mag)
            )
    median_limmags = np.median(limmags, axis=[2, 3])

    ax = plt.axes()
    ax.set_xlim(1, 10)
    ax.set_ylim(24, 26)
    ax.invert_yaxis()
    ax.grid()
    for filt, limmag in zip(uvex.detector.bandpasses.keys(), median_limmags):
        ax.plot(exptime, limmag, "-o", label=filt)
    ax.legend()
    ax.set_xlabel("Number of stacked 900 s dwells")
    ax.set_ylabel(r"5-$\sigma$ Limiting magnitude (AB)")

.. plot::
    :include-source: False
    :caption: UVEX filter bandpasses.

    from astropy.visualization import quantity_support
    from astropy import units as u
    from matplotlib import pyplot as plt
    import numpy as np
    from m4opt.missions import uvex

    wavelength = np.linspace(1250, 3000) * u.angstrom
    with quantity_support():
        ax = plt.axes()
        for label, bandpass in uvex.detector.bandpasses.items():
            ax.plot(wavelength, bandpass(wavelength), label=label)
        ax.legend()

.. plot::
    :include-source: False
    :caption: UVEX slew time model.

    import numpy as np
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from matplotlib import pyplot as plt

    from m4opt.missions import uvex

    angle = np.arange(0, 181) * u.deg
    coords = SkyCoord(angle, 0 * u.deg)
    time = uvex.slew.time(coords[0], coords) - uvex.slew.settling_time
    ax = plt.axes()
    ax.plot(angle, time)
    ax.set_xlim(0, 180)
    ax.set_ylim(0)
    ax.grid()
    ax.set_xlabel("Slew angle (deg)")
    ax.set_ylabel(f"Slew time (s), excluding settling ({uvex.slew.settling_time})")
"""


def uvex_downlink_orientation(
    observer_location: EarthLocation, obstime: Time
) -> tuple[SkyCoord, Angle]:
    r"""
    Get the target coordinates and roll for a UVEX downlink.

    For UVEX, calculate the telescope boresight target coordinate and the roll
    angle of the satellite for a ground contact. This is the orientation that
    points the high gain antenna toward the Earth while maintaining pointing
    constraints.

    Parameters
    ----------
    observer_location
        Position of spacecraft at the time of the downlink.
    obstime
        Time of the downlink.

    Returns
    -------
    :
        Target coordinate and roll angle.

    Notes
    -----
    UVEX's high gain antenna is at a 45° angle to the spacecraft axes, and
    points toward the cool side and opposite the telescope boresight. In terms
    of the unit vector of the axes of the spacecraft coordinate system shown in
    the illustration for the :meth:`~m4opt.dynamics.nominal_roll` method, the
    direction :math:`\hat{\mathbf{a}}` of the antenna is:

    .. math::
        \hat{\mathbf{a}} = -\frac{\sqrt{2}}{2} \hat{\mathbf{x}} + \frac{\sqrt{2}}{2} \hat{\mathbf{z}}.

    For a ground contact, the following conditions should be met, as shown in
    the diagram below:

    * Solar array drive axis is perpendicular to the direction of the Sun and
      the Earth
    * Earth is 135° from the telescope boresight
    * Sun is ≥45° from the telescope boresight

    The example below shows that all of these constraints are met for downlinks
    at any time over the course of a year.

    .. plot::
        :include-source: False
        :caption: Orientation of the UVEX spacecraft for a downlink.

        from matplotlib import pyplot as plt
        from matplotlib import patches
        import numpy as np

        fig = plt.figure(figsize=(4, 3))
        ax = fig.add_subplot(aspect=1)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.xaxis.set_ticks([])
        ax.yaxis.set_ticks([])
        ax.set_frame_on(False)

        # Origin
        ax.plot(0, 0, ".", markersize=10, color="black")

        # Antenna
        ax.text(0.45, -0.05, "Antenna", ha="center", va="top")
        ax.annotate(
            "",
            xy=(0, 0),
            xytext=(0.9, 0),
            xycoords="data",
            textcoords="data",
            arrowprops=dict(arrowstyle="<-"),
        )

        # Earth
        ax.text(1, 0, "    Earth", va="center")
        markersize = 16
        for marker in "o+":
            ax.plot(
                1,
                0,
                marker=marker,
                markerfacecolor="white",
                color="black",
                markeredgewidth=1,
                markersize=markersize,
                clip_on=False,
            )

        # Sun
        # ax.text(-1, 0, "Sun   ", ha="right", va="center")
        for sun_angle in np.arange(15, 180, 15):
            color = str(sun_angle / 180)
            angle = np.deg2rad(180 + sun_angle)
            x = np.cos(angle)
            y = np.sin(angle)
            ax.plot(
                x,
                y,
                marker="o",
                markerfacecolor="white",
                color=color,
                markeredgewidth=1,
                markersize=markersize,
                clip_on=False,
            )
            ax.plot(
                x,
                y,
                marker=".",
                color=color,
                markeredgewidth=1,
                clip_on=False,
            )

        ax.add_patch(
            patches.Arc((0, 0), width=0.5, height=0.5, theta1=135, theta2=180, linestyle="--")
        )
        angle = np.deg2rad((135 + 180) / 2)
        ax.text(0.25 * np.cos(angle), 0.25 * np.sin(angle), "≥45°", ha="right", va="baseline")
        ax.annotate(
            "Sun  ",
            xy=(0, 0),
            xytext=(-0.9, 0),
            xycoords="data",
            textcoords="data",
            ha="right",
            va="center",
            arrowprops=dict(arrowstyle="<-", linestyle="--"),
        )

        # Boresight
        ax.annotate(
            "Boresight",
            xy=(0, 0),
            xytext=(-np.sqrt(2) / 2, np.sqrt(2) / 2),
            xycoords="data",
            textcoords="data",
            arrowprops=dict(arrowstyle="<-"),
            ha="right",
            va="bottom",
            rotation=-45,
            clip_on=False,
        )

        # Mark angle
        ax.add_patch(patches.Arc((0, 0), width=0.5, height=0.5, theta1=0, theta2=135))
        angle = np.deg2rad(135 / 2)
        ax.text(0.25 * np.cos(angle), 0.25 * np.sin(angle), "135°", ha="left", va="bottom")

    .. plot::
        :caption: Satisfaction of downlink constraints as a function of time.

        import numpy as np
        from astropy import units as u
        from astropy.coordinates import (
            SkyCoord,
            CartesianRepresentation,
            get_body,
        )
        from astropy.time import Time
        from m4opt.missions import uvex as mission, uvex_downlink_orientation
        from matplotlib import pyplot as plt

        time = Time("2025-01-01") + np.linspace(0, 1, 1000) * u.year
        observer_location = mission.observer_location(time)
        target, roll = uvex_downlink_orientation(observer_location, time)

        sun = get_body("sun", time, observer_location)
        earth = get_body("earth", time, observer_location)
        spacecraft_frame = target.skyoffset_frame(roll)
        antenna = SkyCoord(
            CartesianRepresentation(-1 / np.sqrt(2), 0, 1 / np.sqrt(2)), frame=spacecraft_frame
        )
        solar_array = SkyCoord(CartesianRepresentation(0, 1, 0), frame=spacecraft_frame)

        fig = plt.figure()
        ax = fig.add_subplot()
        ax.yaxis.set_major_locator(plt.MultipleLocator(45))
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%g°"))
        dt = time.datetime
        ax.plot(dt, target.separation(earth), label=r"Target $\leftrightarrow$ Earth")
        ax.plot(dt, target.separation(sun), label=r"Target $\leftrightarrow$ Sun")
        ax.plot(dt, solar_array.separation(sun), label=r"Solar axis $\leftrightarrow$ Sun")
        ax.plot(dt, antenna.separation(earth), label=r"Target $\leftrightarrow$ antenna")
        ax.legend(title="Separation", loc="center right", bbox_to_anchor=(0.975, 0.25))
    """
    sun_coord = get_body("sun", obstime, observer_location)
    earth_coord = get_body("earth", obstime, observer_location)
    roll = nominal_roll(observer_location, earth_coord, obstime)
    offset_frame = earth_coord.skyoffset_frame(roll)
    target_coord = SkyCoord(180 * u.deg, -45 * u.deg, frame=offset_frame)
    violates_sun_constraint = target_coord.separation(sun_coord) <= 45 * u.deg
    target_coord = SkyCoord(
        180 * u.deg,
        np.where(violates_sun_constraint, 45, -45) * u.deg,
        frame=offset_frame,
    ).transform_to(earth_coord.frame)
    roll = nominal_roll(observer_location, target_coord, obstime)
    roll[~violates_sun_constraint] += 180 * u.deg
    return target_coord, Angle(roll).wrap_at(180 * u.deg)
