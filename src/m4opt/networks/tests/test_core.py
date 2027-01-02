import pytest
from pydantic import TypeAdapter, ValidationError

from ...missions import rubin, uvex, ztf
from .. import Network, ground


def test_network_accepts_missions_and_names():
    network = Network(
        name="test",
        telescopes=[rubin, "ztf", uvex],
        priorities={"rubin": 5},
    )

    assert len(network) == 3
    assert list(network) == [rubin, ztf, uvex]
    assert network.rubin is rubin
    assert network.ztf is ztf
    assert network.priority("rubin") == 5
    assert network.priority(ztf) == 0
    assert network.by_priority() == [rubin, ztf, uvex]


def test_network_parses_builtin_name():
    assert Network._cli_parse("ground") is ground


def test_network_parses_instance():
    network = Network(name="test", telescopes=[ztf])
    assert Network._cli_parse(network) is network


def test_network_pydantic_validation():
    adapter = TypeAdapter(Network)
    assert adapter.validate_python("ground") is ground
    with pytest.raises(ValidationError, match="'bogus' is not one of 'ground'"):
        adapter.validate_python("bogus")


def test_network_telescopes_lookup():
    telescopes = ground.telescopes
    assert telescopes[0] is ztf
    assert telescopes[:] == [ztf, rubin]
    assert telescopes["ztf"] is ztf
    assert telescopes["ZTF"] is ztf
    assert telescopes.rubin is rubin


def test_network_unknown_mission():
    with pytest.raises(AttributeError, match="'uvex' does not exist in the network"):
        _ = ground.uvex
    with pytest.raises(AttributeError, match="'uvex' does not exist in the network"):
        ground.telescopes["uvex"]


@pytest.mark.parametrize("obj", [ground, ground.telescopes])
def test_network_dir_lists_missions(obj):
    assert {"ztf", "rubin"} <= set(dir(obj))


def test_network_rejects_invalid_name():
    with pytest.raises(TypeError, match="name must be a str, got int"):
        Network(name=1, telescopes=[ztf])


def test_network_rejects_duplicate_missions():
    with pytest.raises(ValueError, match="can't be used twice"):
        Network(name="duplicate", telescopes=[ztf, ztf])


def test_network_rejects_priorities_for_unknown_missions():
    with pytest.raises(ValueError, match="not in the network"):
        Network(name="invalid", telescopes=[ztf], priorities={"rubin": 1})
