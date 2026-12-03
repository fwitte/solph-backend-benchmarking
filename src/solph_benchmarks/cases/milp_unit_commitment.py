# -*- coding: utf-8 -*-

"""
General description
-------------------
Unit commitment (MILP) of a thermal power plant fleet, combining the
``start_and_shutdown_costs`` and ``min_max_runtimes`` examples. Eight
plants with different minimum loads, start-up and shut-down costs and
minimum up- and down-times cover the residual load of a system with wind
and pv. Several plants also have gradient (ramping) limits.

These ``NonConvex`` options create the inter-temporal constraints with the
most terms per row in solph (minimum up-/downtime look several hours back)
and many binary variables (status, startup, shutdown).

.. code-block:: text

                         bel
                          |
    wind, pv (fixed)  --->|
    plant_0 .. plant_7 -->|   NonConvex: minimum load, start-up/shut-down
    shortage -----------> |   costs, minimum up-/downtime, gradients
    demand_el  <----------|
    excess_el  <----------|

Sizes
-----
1 day, 1 week, 4 weeks and 16 weeks (hourly), solved to a MIP gap of 5 %
within at most 300 s (the backends are compared, not the solver).

License
-------
SPDX-License-Identifier: MIT
"""

from oemof import solph

from solph_benchmarks.data import HORIZONS
from solph_benchmarks.data import dispatch_data

PROBLEM = "MILP"
SIZES = {k: v for k, v in HORIZONS.items() if v <= 2688}
# the benchmark compares the backends, not the solver: a loose gap keeps
# every solve short (at most a few minutes)
SOLVER_OPTIONS = {"mip_rel_gap": 0.05, "time_limit": 300}

#   capacity, min load, costs, startup, shutdown, min up, min down, gradient
PLANTS = [
    (40, 0.5, 18, 400, 100, 8, 6, None),
    (40, 0.5, 19, 400, 100, 8, 6, None),
    (30, 0.4, 25, 150, 50, 4, 4, 0.3),
    (30, 0.4, 26, 150, 50, 4, 4, 0.3),
    (20, 0.3, 35, 50, 10, 2, 2, 0.5),
    (20, 0.3, 36, 50, 10, 2, 2, 0.5),
    (10, 0.2, 50, 10, 0, 1, 1, None),
    (10, 0.2, 55, 10, 0, 1, 1, None),
]


def create_energysystem(n_timesteps):
    data = dispatch_data(n_timesteps)
    es = solph.EnergySystem(
        timeindex=solph.create_time_index(2017, number=n_timesteps),
        infer_last_interval=False,
    )
    bel = solph.Bus(label="bel")
    es.add(bel)
    cmp = solph.components
    es.add(
        cmp.Sink(
            label="demand_el",
            inputs={
                bel: solph.Flow(fix=data["demand_el"], nominal_capacity=200)
            },
        ),
        cmp.Source(
            label="wind",
            outputs={bel: solph.Flow(fix=data["wind"], nominal_capacity=60)},
        ),
        cmp.Source(
            label="pv",
            outputs={bel: solph.Flow(fix=data["pv"], nominal_capacity=40)},
        ),
        cmp.Source(
            label="shortage", outputs={bel: solph.Flow(variable_costs=500)}
        ),
        cmp.Sink(label="excess_el", inputs={bel: solph.Flow()}),
    )
    for k, (cap, pmin, costs, su, sd, up, down, grad) in enumerate(PLANTS):
        gradient = {}
        if grad is not None:
            gradient = {
                "positive_gradient_limit": grad,
                "negative_gradient_limit": grad,
            }
        es.add(
            cmp.Source(
                label=f"plant_{k}",
                outputs={
                    bel: solph.Flow(
                        nominal_capacity=cap,
                        minimum=pmin,
                        maximum=1.0,
                        variable_costs=costs,
                        nonconvex=solph.NonConvex(
                            startup_costs=su,
                            shutdown_costs=sd,
                            minimum_uptime=up,
                            minimum_downtime=down,
                            initial_status=1 if k < 2 else 0,
                        ),
                        **gradient,
                    )
                },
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
