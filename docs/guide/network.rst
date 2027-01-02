*************************************
Telescope Networks (`m4opt.networks`)
*************************************

A `~m4opt.networks.Network` is a named collection of
`~m4opt.missions.Mission` objects. Missions can be given as objects or as names
of built-in missions:

>>> from m4opt.missions import rubin
>>> from m4opt.networks import Network
>>> network = Network(
...     name="example",
...     telescopes=[rubin, "ztf"],
...     priorities={"ztf": 1},
... )

Iterating over a network gives its missions, which are also available as
attributes under their lowercase names:

>>> [mission.name for mission in network]
['rubin', 'ztf']
>>> network.ztf.name
'ztf'

Priorities are optional. The higher the value, the higher the priority;
missions that are not listed have a priority of 0:

>>> [mission.name for mission in network.by_priority()]
['ztf', 'rubin']

.. automodapi:: m4opt.networks
    :include-all-objects:
