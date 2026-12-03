# -*- coding: utf-8 -*-

"""
Your own benchmark case
-----------------------
Replace the energy system in :func:`create_energysystem` by your model and
run it on all backends::

    solph-bench --cases my_case.py --quick --repeats 1   # first try
    solph-bench --cases my_case.py --plot                # all sizes

The runner builds the energy system once per size and backend, builds the
model with ``solph.Model``, ``solph.LinopyModel`` and ``solph.CvxpyModel``,
solves it with HiGHS and processes the results, each in a fresh process
(see the README for the measured phases).

What the runner needs from this file:

* ``PROBLEM``: "LP" or "MILP" (MILPs run last),
* ``SIZES``: size label -> number passed to ``create_energysystem``
  (usually the number of timesteps; any number that makes the model grow),
* ``SOLVER_OPTIONS``: HiGHS options for every backend, e.g.
  ``{"mip_rel_gap": 0.01, "time_limit": 300}`` (``mip_rel_gap`` also sets
  how far the objectives of the backends may differ),
* ``create_energysystem(size)``: returns a ``solph.EnergySystem``.

Optional:

* ``NAME``: name in the tables (default: the file name),
* ``add_constraints(model, backend)``: called right after the model is
  built (part of the build time), for constraints that are not part of
  the energy system. ``backend`` is "pyomo", "linopy" or "cvxpy"; the
  functions in ``solph.constraints`` work on all three.
* ``SKIP``: set of (size, backend, variant) that never run, e.g.
  ``{("1y", "pyomo", "single")}``.

Your own input data: read it in ``create_energysystem`` (e.g. with
``pandas.read_csv`` relative to ``Path(__file__).parent``) and cut it to
``size`` timesteps.

SPDX-License-Identifier: MIT
"""

import numpy as np
from oemof import solph

PROBLEM = "LP"
SIZES = {"1d": 24, "1w": 168, "4w": 672, "1y": 8760}
SOLVER_OPTIONS = {}


def create_energysystem(n_timesteps):
    """An electricity system with wind, a gas plant, a battery and a
    demand, over `n_timesteps` hours. Replace by your model."""
    hours = np.arange(n_timesteps)
    demand = 0.6 + 0.3 * np.sin(2 * np.pi * hours / 24)
    wind = np.clip(0.4 + 0.3 * np.sin(2 * np.pi * hours / 97), 0, 1)

    es = solph.EnergySystem(
        timeindex=solph.create_time_index(2025, number=n_timesteps),
        infer_last_interval=False,
    )
    bus = solph.Bus(label="electricity")
    gas = solph.Bus(label="gas")
    es.add(bus, gas)
    es.add(
        solph.components.Source(
            label="gas source",
            outputs={gas: solph.Flow(variable_costs=30)},
        ),
        solph.components.Source(
            label="wind",
            outputs={bus: solph.Flow(nominal_capacity=100, fix=wind)},
        ),
        solph.components.Converter(
            label="gas plant",
            inputs={gas: solph.Flow()},
            outputs={bus: solph.Flow(nominal_capacity=80, variable_costs=2)},
            conversion_factors={bus: 0.5},
        ),
        solph.components.GenericStorage(
            label="battery",
            nominal_capacity=200,
            inputs={bus: solph.Flow(nominal_capacity=50)},
            outputs={bus: solph.Flow(nominal_capacity=50)},
            loss_rate=0.001,
            inflow_conversion_factor=0.95,
            outflow_conversion_factor=0.95,
        ),
        solph.components.Sink(
            label="excess",
            inputs={bus: solph.Flow(variable_costs=0.1)},
        ),
        solph.components.Sink(
            label="demand",
            inputs={bus: solph.Flow(nominal_capacity=100, fix=demand)},
        ),
    )
    return es


def main(backend="linopy", size="1w"):
    """Build and solve once, without the runner (e.g. to test the model)."""
    model_class = {
        "pyomo": solph.Model,
        "linopy": solph.LinopyModel,
        "cvxpy": solph.CvxpyModel,
    }[backend]
    model = model_class(create_energysystem(SIZES[size]))
    results = model.solve(solver="highs", cmdline_options=SOLVER_OPTIONS)
    print("objective:", results.solver["objective"])


if __name__ == "__main__":
    main()
