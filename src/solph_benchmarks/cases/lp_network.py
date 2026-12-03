# -*- coding: utf-8 -*-

"""
General description
-------------------
A transmission network (LP) that scales in the **number of nodes**
instead of the number of timesteps, in the spirit of the
``electrical/transshipment`` example. Every region has an electricity bus
with a demand, a wind park, a gas power plant (``Converter`` from a shared
gas bus) and an expensive shortage source. Neighbouring regions are
connected by lossy, bidirectional ``Link`` components: a ring through all
regions plus one cross connection for every fifth region.

.. code-block:: text

     region_0 ===== region_1 ===== region_2 ===== ... ===== region_N-1
        ||                            ||                        ||
        ++============================++========================++ (ring)

     each region:   wind --> bus_i --> demand_i
                    gas --> pp_gas_i --> bus_i
                    shortage_i --> bus_i

Building a Pyomo model costs time per element and timestep, while linopy
builds one constraint per block type for all elements at once. This case
shows how both backends scale with the size of the energy system at a
fixed horizon of one week.

Sizes
-----
10, 50, 200 and 500 regions, one week (168 hours) each.

License
-------
SPDX-License-Identifier: MIT
"""

import numpy as np
from oemof import solph

from solph_benchmarks.data import dispatch_data

PROBLEM = "LP"
N_TIMESTEPS = 168
SIZES = {"10r": 10, "50r": 50, "200r": 200, "500r": 500}
SOLVER_OPTIONS = {}


def create_energysystem(n_regions, n_timesteps=N_TIMESTEPS):
    rng = np.random.default_rng(42)
    es = solph.EnergySystem(
        timeindex=solph.create_time_index(2016, number=n_timesteps),
        infer_last_interval=False,
    )
    gas = solph.Bus(label="gas", balanced=False)
    es.add(gas)
    buses = []
    cmp = solph.components
    for r in range(n_regions):
        # every region sees the profiles shifted by a few hours
        data = dispatch_data(n_timesteps, offset=int(rng.integers(0, 48)))
        bus = solph.Bus(label=f"bus_{r}")
        buses.append(bus)
        es.add(
            bus,
            cmp.Sink(
                label=f"demand_{r}",
                inputs={
                    bus: solph.Flow(
                        fix=data["demand_el"],
                        nominal_capacity=50 + 50 * rng.random(),
                    )
                },
            ),
            cmp.Source(
                label=f"wind_{r}",
                outputs={
                    bus: solph.Flow(
                        maximum=data["wind"],
                        nominal_capacity=80 * rng.random(),
                    )
                },
            ),
            cmp.Converter(
                label=f"pp_gas_{r}",
                inputs={gas: solph.Flow()},
                outputs={
                    bus: solph.Flow(
                        nominal_capacity=30 + 40 * rng.random(),
                        variable_costs=40 + 20 * rng.random(),
                    )
                },
                conversion_factors={bus: 0.5},
            ),
            cmp.Source(
                label=f"shortage_{r}",
                outputs={bus: solph.Flow(variable_costs=1000)},
            ),
            cmp.Sink(label=f"excess_{r}", inputs={bus: solph.Flow()}),
        )
    edges = [(r, (r + 1) % n_regions) for r in range(n_regions)]
    edges += [
        (r, (r + n_regions // 2) % n_regions) for r in range(0, n_regions, 5)
    ]
    for k, (a, b) in enumerate(edges):
        ba, bb = buses[a], buses[b]
        capacity = 20 + 30 * rng.random()
        es.add(
            cmp.Link(
                label=f"line_{k}_{a}_{b}",
                inputs={ba: solph.Flow(), bb: solph.Flow()},
                outputs={
                    ba: solph.Flow(nominal_capacity=capacity),
                    bb: solph.Flow(nominal_capacity=capacity),
                },
                conversion_factors={(ba, bb): 0.97, (bb, ba): 0.97},
            )
        )
    return es


def main(backend="linopy", size="50r"):
    es = create_energysystem(SIZES[size])
    model = {
        "pyomo": solph.Model,
        "linopy": solph.LinopyModel,
        "cvxpy": solph.CvxpyModel,
    }[backend](es)
    results = model.solve(solver="highs", cmdline_options=SOLVER_OPTIONS)
    print("objective:", results.solver["objective"])


if __name__ == "__main__":
    main()
