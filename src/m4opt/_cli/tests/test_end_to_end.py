from importlib import resources

import numpy as np
import pytest
from astropy import units as u
from astropy.table import QTable, unique
from typer._click.exceptions import UsageError

from ... import missions
from .. import app
from . import data

#: Each mission with a bandpass that its detector has, so that the same test
#: bodies run for a space telescope and a ground based one.
MISSIONS = {
    "uvex": ("--mission=uvex", "--bandpass=NUV"),
    "ztf": ("--mission=ztf", "--bandpass=g"),
}


@pytest.fixture(params=MISSIONS)
def mission_args(request):
    return MISSIONS[request.param]


@pytest.fixture
def fits_path():
    with resources.path(data, "800.fits") as path:
        yield str(path)


@pytest.fixture
def ecsv_path(tmp_path):
    return tmp_path / "example.ecsv"


@pytest.fixture
def gif_path(tmp_path):
    return tmp_path / "example.gif"


@pytest.fixture(params=[None, -14])
def run_scheduler(fits_path, ecsv_path, gif_path, run_cli, mission_args, request):
    absmag_mean = request.param

    def func(*args):
        args = [
            *args,
            *mission_args,
            "--nside=128",
            "--deadline=6hour",
            "--no-appmag-dist",
        ]
        if absmag_mean is not None:
            args = [*args, f"--absmag-mean={absmag_mean}"]
        result = run_cli(app, "schedule", fits_path, ecsv_path, *args)
        assert result.exit_code == 0
        table = QTable.read(ecsv_path)

        start_time_diff = table["start_time"][1:] - table["start_time"][:-1]

        assert (start_time_diff >= 0 * u.s).all(), "time intervals must be monotonic"
        assert (start_time_diff - table["duration"][:-1] >= -1e-3 * u.s).all(), (
            "time intervals must be non-overlapping"
        )

        assert (table["action"][::2] == "observe").all(), (
            "even actions must be 'observe'"
        )
        assert (table["action"][1::2] == "slew").all(), "odd actions must be 'slew'"

        observations = table[table["action"] == "observe"]
        num_fields = len(unique(observations["target_coord"].to_table()))
        num_visits = table.meta["args"]["visits"]
        assert len(observations) == num_visits * num_fields, (
            f"there are {num_fields} observations of each field"
        )

        assert (
            observations["duration"] + 1e-3 * u.s
            >= u.Quantity(table.meta["args"]["exptime_min"]).min()
        ).all()
        assert (observations["duration"] <= table.meta["args"]["exptime_max"]).all()

        grid = getattr(missions, table.meta["args"]["mission"]).skygrid
        if isinstance(grid, dict):
            grid = grid[table.meta["args"]["skygrid"]]
        field_ids = observations["field_id"]
        assert not np.any(np.ma.getmaskarray(field_ids)), (
            "an observation names the field it points at"
        )
        # The identifier indexes the grid, so no translation is needed.
        separation = grid[np.asarray(field_ids)].separation(
            observations["target_coord"]
        )
        np.testing.assert_allclose(np.asarray(separation.deg), 0, atol=1e-9)
        assert np.all(
            np.ma.getmaskarray(table[table["action"] == "slew"]["field_id"])
        ), "a slew points at no field"

        result = run_cli(
            app,
            "animate",
            ecsv_path,
            gif_path,
            "--time-step=8hour",
            "--inset-center=35d -31d",
            "--inset-radius=11deg",
        )
        assert result.exit_code == 0
        assert gif_path.read_bytes().startswith(b"GIF89a")
        return table

    return func


def test_end_to_end_no_solution(run_scheduler):
    table = run_scheduler("--timelimit=1s", "--exptime-min=5hour", "--cutoff=0.1")
    assert len(table) == 0
    assert table.meta["solution_status"].startswith("aborted")
    assert table.meta["objective_value"] == pytest.approx(0, abs=1e-7)
    assert table.meta["total_time"]["slack"] == 6 * u.hour


def test_end_to_end_solution(run_scheduler):
    table = run_scheduler("--timelimit=1min", "--exptime-min=300s")
    assert len(table) >= 3


def test_fixed_exptime_with_appmag_dist(fits_path, ecsv_path, run_cli, mission_args):
    """
    Fixed exposure time mode should work when appmag_dist is True (default).

    Regression test for https://github.com/m4opt/m4opt/issues/XXX:
    When --absmag-mean is not provided (fixed exposure time) but appmag_dist
    defaults to True, the scheduler would crash with an UnboundLocalError
    accessing piecewise_breakpoints.
    """
    result = run_cli(
        app,
        "schedule",
        fits_path,
        ecsv_path,
        *mission_args,
        "--nside=128",
        "--deadline=6hour",
        "--exptime-min=300s",
        "--timelimit=1s",
        # Notably: no --no-appmag-dist and no --absmag-mean
    )
    assert result.exit_code == 0


def test_max_fields_limits_the_problem(fits_path, ecsv_path, run_cli):
    """No more fields are scheduled than the cap allows."""
    max_fields = 3
    result = run_cli(
        app,
        "schedule",
        fits_path,
        ecsv_path,
        "--mission=uvex",
        "--bandpass=NUV",
        "--nside=32",
        "--deadline=8hour",
        "--timelimit=30s",
        "--no-appmag-dist",
        f"--max-fields={max_fields}",
        "--exptime-min=300s",
    )
    assert result.exit_code == 0
    table = QTable.read(ecsv_path)
    observations = table[table["action"] == "observe"]
    assert len(unique(observations["target_coord"].to_table())) <= max_fields
    assert table.meta["args"]["max_fields"] == max_fields


@pytest.fixture
def skymap_without_gps_time(tmp_path):
    """A sky map generated locally, which carries no trigger time."""
    import astropy_healpix as ah
    from ligo.skymap.io import write_sky_map

    path = str(tmp_path / "nogps.fits")
    npix = ah.nside_to_npix(8)
    write_sky_map(path, np.full(npix, 1 / npix), moc=False, nest=True)
    return path


def test_event_time_required_when_absent_from_sky_map(
    skymap_without_gps_time, ecsv_path, run_cli
):
    """A sky map with no trigger time says how to supply one."""
    with pytest.raises(UsageError, match="--event-time"):
        run_cli(
            app,
            "schedule",
            skymap_without_gps_time,
            ecsv_path,
            "--mission=uvex",
            "--exptime-min=300s",
        )


def test_event_time_option_supplies_the_trigger_time(
    skymap_without_gps_time, ecsv_path, run_cli
):
    """--event-time schedules a sky map that carries no trigger time."""
    result = run_cli(
        app,
        "schedule",
        skymap_without_gps_time,
        ecsv_path,
        "--mission=uvex",
        "--bandpass=NUV",
        "--nside=32",
        "--deadline=2hour",
        "--timelimit=10s",
        "--no-appmag-dist",
        "--event-time=2026-03-01T00:00:00",
        "--exptime-min=300s",
    )
    assert result.exit_code == 0
    assert QTable.read(ecsv_path).meta["args"]["event_time"] == (
        "2026-03-01T00:00:00.000"
    )


def test_event_time_overrides_the_sky_map(fits_path, ecsv_path, run_cli):
    """An explicit trigger time takes precedence over the sky map header."""
    result = run_cli(
        app,
        "schedule",
        fits_path,
        ecsv_path,
        "--mission=uvex",
        "--bandpass=NUV",
        "--nside=32",
        "--deadline=2hour",
        "--timelimit=10s",
        "--no-appmag-dist",
        "--event-time=2026-03-01T00:00:00",
        "--exptime-min=300s",
    )
    assert result.exit_code == 0
    assert QTable.read(ecsv_path).meta["args"]["event_time"] == (
        "2026-03-01T00:00:00.000"
    )


def test_animate_uses_the_recorded_event_time(
    skymap_without_gps_time, ecsv_path, gif_path, run_cli
):
    """An animation needs no trigger time beyond the one the schedule records."""
    result = run_cli(
        app,
        "schedule",
        skymap_without_gps_time,
        ecsv_path,
        "--mission=uvex",
        "--bandpass=NUV",
        "--nside=32",
        "--deadline=4hour",
        "--timelimit=15s",
        "--no-appmag-dist",
        "--event-time=2026-03-01T00:00:00",
        "--exptime-min=300s",
    )
    assert result.exit_code == 0
    result = run_cli(app, "animate", ecsv_path, gif_path, "--time-step=1hour")
    assert result.exit_code == 0
    assert gif_path.read_bytes().startswith(b"GIF89a")


@pytest.mark.parametrize(
    "extra_args",
    [
        ("--bandpass=g", "--bandpass=r", "--exptime-min=300s"),
        ("--bandpass=g", "--bandpass=r", "--exptime-min=120s", "--exptime-min=300s"),
        # A variable exposure time takes only one bandpass.
        ("--bandpass=g", "--exptime-min=300s", "--absmag-mean=-16"),
    ],
    ids=["one exposure time", "one per bandpass", "variable exposure time"],
)
def test_a_field_observable_in_several_windows(
    fits_path, ecsv_path, run_cli, extra_args
):
    """A field that rises and sets several times still schedules.

    A ground based telescope sees a field in a separate window each night, and
    the exposure times run along the visits rather than along those windows, so
    the two have to be broadcast against each other rather than zipped.
    """
    result = run_cli(
        app,
        "schedule",
        fits_path,
        ecsv_path,
        "--mission=ztf",
        "--visits=2",
        "--nside=16",
        "--max-fields=6",
        # Long enough that each field sets and rises again more than twice.
        "--deadline=96hour",
        "--timelimit=20s",
        "--no-appmag-dist",
        *extra_args,
    )
    assert result.exit_code == 0

    table = QTable.read(ecsv_path)
    observations = table[table["action"] == "observe"]
    if len(observations) == 0:
        pytest.skip("no fields were observable")
    observations.sort("start_time")

    # Each observation lies inside a window, and they do not overlap.
    starts = observations["start_time"].gps
    ends = starts + observations["duration"].to_value(u.s)
    assert (starts[1:] >= ends[:-1]).all()


def test_variable_exptime_solves_one_exposure_time_per_bandpass(
    fits_path, ecsv_path, run_cli
):
    """Each bandpass gets its own exposure time, shared by its visits."""
    result = run_cli(
        app,
        "schedule",
        fits_path,
        ecsv_path,
        "--mission=uvex",
        "--bandpass=NUV",
        "--bandpass=FUV",
        "--visits=3",
        "--nside=32",
        "--max-fields=4",
        # Three 900 s exposures cannot fit, but 600 s, 900 s, 600 s can.
        "--deadline=40min",
        "--cadence=0s",
        "--timelimit=30s",
        "--no-appmag-dist",
        "--absmag-mean=-16",
        "--exptime-min=300s",
        "--exptime-min=900s",
        "--exptime-min=600s",
    )
    assert result.exit_code == 0

    table = QTable.read(ecsv_path)
    assert list(table.meta["args"]["bandpass"]) == ["NUV", "FUV", "NUV"]
    observations = table[table["action"] == "observe"]
    assert len(observations) > 0

    fields = np.unique(observations["field_id"])
    assert len(observations) == 3 * len(fields)
    for field_id in fields:
        field = observations[observations["field_id"] == field_id]
        for bandpass in np.unique(field["bandpass"]):
            durations = field["duration"][field["bandpass"] == bandpass]
            assert (durations == durations[0]).all()

    nuv_durations = observations["duration"][observations["bandpass"] == "NUV"]
    assert (nuv_durations >= 599.999 * u.s).all()
    assert (nuv_durations < 900 * u.s).all()
    assert (
        observations["duration"][observations["bandpass"] == "FUV"] >= 899.999 * u.s
    ).all()


def test_variable_exptime_takes_one_exposure_time_floor_per_bandpass(
    fits_path, ecsv_path, run_cli
):
    """Repeating --exptime-min floors each bandpass separately."""
    result = run_cli(
        app,
        "schedule",
        fits_path,
        ecsv_path,
        "--mission=uvex",
        "--bandpass=NUV",
        "--bandpass=FUV",
        "--exptime-min=300s",
        "--exptime-min=900s",
        "--nside=32",
        "--max-fields=4",
        "--deadline=6hour",
        "--timelimit=30s",
        "--no-appmag-dist",
        "--absmag-mean=-16",
    )
    assert result.exit_code == 0

    observations = (table := QTable.read(ecsv_path))[table["action"] == "observe"]
    assert len(observations) > 0
    durations = observations["duration"] + 1e-3 * u.s
    assert (durations[observations["bandpass"] == "NUV"] >= 300 * u.s).all()
    assert (durations[observations["bandpass"] == "FUV"] >= 900 * u.s).all()


def test_two_bandpasses_tolerate_fields_that_share_no_observing_window(
    skymap_without_gps_time, ecsv_path, run_cli
):
    """Candidate fields that are never up together leave the model feasible."""
    result = run_cli(
        app,
        "schedule",
        skymap_without_gps_time,
        ecsv_path,
        "--mission=ztf",
        "--bandpass=ztfg",
        "--bandpass=ztfr",
        "--visits=2",
        "--nside=32",
        "--max-fields=20",
        "--event-time=2026-09-30T18:56:58",
        # A single night, across which fields far apart on an all sky
        # localization rise and set hours away from one another.
        "--delay=3.6hour",
        "--deadline=18.8hour",
        "--timelimit=30s",
        "--no-appmag-dist",
        "--exptime-min=300s",
    )
    assert result.exit_code == 0

    table = QTable.read(ecsv_path)
    assert table.meta["solution_status"] == "integer optimal solution"
    assert len(table[table["action"] == "observe"]) > 0
