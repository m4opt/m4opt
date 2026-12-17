from abc import abstractmethod
from dataclasses import dataclass

import numpy as np
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.modeling import Parameter
from astropy.time import Time
from extrinsic import Achromatic, Extrinsic, Variable, using

error = """\
Unknown target. Please evaluate the model by providing the position and \
observing time in a `with:` statement, like this:
    from m4opt.synphot import observing
    with observing(observer_location=loc, target_coord=coord, obstime=time):
        ...  # evaluate model here\
"""


@dataclass
class State:
    """Where and when targets are observed: the context for extrinsic variables."""

    observer_location: EarthLocation
    target_coord: SkyCoord
    obstime: Time


def observing(observer_location: EarthLocation, target_coord: SkyCoord, obstime: Time):
    """
    Evaluate models for targets observed from a location at a time.

    Within the ``with`` block, models whose parameters depend on where and when
    targets are observed take their values from these arguments, which must
    broadcast against each other.

    Parameters
    ----------
    observer_location
        Location of the observer.
    target_coord
        Coordinates of the targets.
    obstime
        Time of the observations.

    Returns
    -------
    contextlib.AbstractContextManager
        Context manager that makes the observing state apply.
    """
    np.broadcast_shapes(
        *(arg.shape for arg in (observer_location, target_coord, obstime))
    )
    return using(State(observer_location, target_coord, obstime))


class ExtrinsicScaleFactor(Achromatic):
    """
    Scale factor for spectral models that depend only on extrinsic parameters.

    Subclasses implement :meth:`at`. Each instance is its own variable, so it
    is computed once per observing state however many models use it.
    """

    scale = Extrinsic()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scale.variable = Variable(
            type(self).__name__, resolve=self._resolve, missing=error
        )

    def _resolve(self, state: State):
        return self.at(state.observer_location, state.target_coord, state.obstime)

    @staticmethod
    def value(scale):
        return scale

    @abstractmethod
    def at(
        self, observer_location: EarthLocation, target_coord: SkyCoord, obstime: Time
    ) -> float:
        """Evaluate the scale factor at a particular observer location, target coordinate, and time."""
        raise NotImplementedError


class TabularScaleFactor(Achromatic):
    """Scale factor given explicitly, for example as an array over targets."""

    scale = Parameter()

    @staticmethod
    def value(scale):
        return scale
