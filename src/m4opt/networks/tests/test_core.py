import pytest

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


def test_network_rejects_duplicate_missions():
    with pytest.raises(ValueError, match="can't be used twice"):
        Network(name="duplicate", telescopes=[ztf, ztf])


def test_network_rejects_priorities_for_unknown_missions():
    with pytest.raises(ValueError, match="not in the network"):
        Network(name="invalid", telescopes=[ztf], priorities={"rubin": 1})
