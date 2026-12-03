# -*- coding: utf-8 -*-

"""
General description
-------------------
Pure dispatch (LP) of a small electricity and heat system, taken from the
``simple_dispatch`` example. There are no investment, no storage and no
integer decisions: the model consists of the flow variables, the bus
balances and the converter relations only. It is the baseline for how the
model building time of both backends scales with the number of timesteps.

.. code-block:: text

                    bcoal  bgas  boil  blig   bel   bth
                     |      |     |     |      |     |
    wind (fixed)     |      |     |     |----->|     |
    pv (fixed)       |      |     |     |----->|     |
    demand_el        |      |     |     |<-----|     |
    demand_th        |      |     |     |      |---->|
    excess_el        |      |     |     |<-----|     |
    pp_coal          |----------------------->|     |
    pp_lig                              |----->|     |
    pp_gas                  |----------------->|     |
    pp_oil                         |---------->|     |
    pp_chp                  |----------------->|---->|
    heat_pump                                 |----->|

Sizes
-----
1 day, 1 week, 4 weeks, 16 weeks and 1 year (hourly).

License
-------
SPDX-License-Identifier: MIT
"""

from oemof import solph

from solph_benchmarks.data import HORIZONS
from solph_benchmarks.data import dispatch_data

PROBLEM = "LP"
SIZES = HORIZONS
SOLVER_OPTIONS = {}


def create_energysystem(n_timesteps):
    data = dispatch_data(n_timesteps)
    es = solph.EnergySystem(
        timeindex=solph.create_time_index(2016, number=n_timesteps),
        infer_last_interval=False,
    )
    Flow = solph.Flow

    bcoal = solph.Bus(label="coal", balanced=False)
    bgas = solph.Bus(label="gas", balanced=False)
    boil = solph.Bus(label="oil", balanced=False)
    blig = solph.Bus(label="lignite", balanced=False)
    bel = solph.Bus(label="bel")
    bth = solph.Bus(label="bth")
    b_heat_source = solph.Bus(label="b_heat_source")
    es.add(bcoal, bgas, boil, blig, bel, bth, b_heat_source)

    cmp = solph.components
    es.add(
        cmp.Sink(label="excess_el", inputs={bel: Flow()}),
        cmp.Source(
            label="wind",
            outputs={bel: Flow(fix=data["wind"], nominal_capacity=66.3)},
        ),
        cmp.Source(
            label="pv",
            outputs={bel: Flow(fix=data["pv"], nominal_capacity=65.3)},
        ),
        cmp.Sink(
            label="demand_el",
            inputs={bel: Flow(fix=data["demand_el"], nominal_capacity=85)},
        ),
        cmp.Sink(
            label="demand_th",
            inputs={bth: Flow(fix=data["demand_th"], nominal_capacity=40)},
        ),
        # expensive back-up so that every horizon is feasible
        cmp.Source(
            label="shortage_el",
            outputs={bel: Flow(variable_costs=1000)},
        ),
        cmp.Source(
            label="shortage_th",
            outputs={bth: Flow(variable_costs=1000)},
        ),
    )
    for label, bus, capacity, costs, eta in (
        ("pp_coal", bcoal, 20.2, 25, 0.39),
        ("pp_lig", blig, 11.8, 19, 0.41),
        ("pp_gas", bgas, 41, 40, 0.50),
        ("pp_oil", boil, 5, 50, 0.28),
    ):
        es.add(
            cmp.Converter(
                label=label,
                inputs={bus: Flow()},
                outputs={
                    bel: Flow(nominal_capacity=capacity, variable_costs=costs)
                },
                conversion_factors={bel: eta},
            )
        )
    es.add(
        cmp.Converter(
            label="pp_chp",
            inputs={bgas: Flow()},
            outputs={
                bel: Flow(nominal_capacity=30, variable_costs=42),
                bth: Flow(nominal_capacity=40),
            },
            conversion_factors={bel: 0.3, bth: 0.4},
        ),
        cmp.Source(label="heat_source", outputs={b_heat_source: Flow()}),
    )
    cop = 3
    es.add(
        cmp.Converter(
            label="heat_pump",
            inputs={bel: Flow(), b_heat_source: Flow()},
            outputs={bth: Flow(nominal_capacity=10)},
            conversion_factors={bel: 1 / cop, b_heat_source: (cop - 1) / cop},
        )
    )
    return es


def main(backend="linopy", size="1w"):
    es = create_energysystem(SIZES[size])
    model = {
        "pyomo": solph.Model,
        "linopy": solph.LinopyModel,
        "cvxpy": solph.CvxpyModel,
    }[backend](es)
    results = model.solve(solver="highs", cmdline_options=SOLVER_OPTIONS)
    print(results["flow"].sum())
    print("objective:", results.solver["objective"])


if __name__ == "__main__":
    main()
