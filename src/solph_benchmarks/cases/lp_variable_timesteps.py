# -*- coding: utf-8 -*-

"""
General description
-------------------
The storage investment system of ``lp_storage_invest`` on a
**non-equidistant** time index, as in the ``time_index_example``
(``non_equidistant_time_step_example.py``): the first quarter of the
timesteps is resolved in 15 minutes, the next half hourly and the last
quarter in 4-hour steps. The storage has relative and absolute losses, so
the length of every timestep (``timeincrement``) enters the storage
balance and the objective.

Sizes
-----
The number of timesteps is the same as for the hourly cases (24 ... 8760);
the covered period is longer than the number of hours suggests because of
the 4-hour steps.

License
-------
SPDX-License-Identifier: MIT
"""

import numpy as np
import pandas as pd
from oemof import solph
from oemof.tools import economics

from solph_benchmarks.data import HORIZONS
from solph_benchmarks.data import storage_investment_data

PROBLEM = "LP"
SIZES = HORIZONS
SOLVER_OPTIONS = {}


def time_index(n_timesteps, start="2012-01-01"):
    """`n_timesteps` intervals: 1/4 at 15 min, 1/2 at 1 h, 1/4 at 4 h."""
    n_fine = n_timesteps // 4
    n_coarse = n_timesteps // 4
    n_hourly = n_timesteps - n_fine - n_coarse
    steps = np.concatenate(
        [
            np.full(n_fine, 0.25),
            np.full(n_hourly, 1.0),
            np.full(n_coarse, 4.0),
        ]
    )
    hours = np.concatenate([[0.0], np.cumsum(steps)])
    index = pd.Timestamp(start) + pd.to_timedelta(hours, unit="h")
    return pd.DatetimeIndex(index), steps


def create_energysystem(n_timesteps):
    index, steps = time_index(n_timesteps)
    covered_hours = int(np.ceil(steps.sum()))
    hourly = storage_investment_data(covered_hours)
    # value of the hour each timestep starts in
    start_hour = np.floor(np.concatenate([[0.0], np.cumsum(steps)])[:-1])
    data = {k: v[start_hour.astype(int)] for k, v in hourly.items()}

    es = solph.EnergySystem(timeindex=index, infer_last_interval=False)
    share = covered_hours / 8760
    epc = economics.annuity(capex=1000, n=20, wacc=0.05) * share

    bgas = solph.Bus(label="natural_gas")
    bel = solph.Bus(label="electricity")
    es.add(bgas, bel)
    cmp = solph.components
    es.add(
        cmp.Sink(label="excess_bel", inputs={bel: solph.Flow()}),
        cmp.Source(
            label="rgas", outputs={bgas: solph.Flow(variable_costs=0.04)}
        ),
        cmp.Source(
            label="wind",
            outputs={
                bel: solph.Flow(
                    fix=data["wind"],
                    nominal_capacity=solph.Investment(ep_costs=epc),
                )
            },
        ),
        cmp.Source(
            label="pv",
            outputs={
                bel: solph.Flow(
                    fix=data["pv"],
                    nominal_capacity=solph.Investment(ep_costs=epc),
                )
            },
        ),
        cmp.Sink(
            label="demand",
            inputs={
                bel: solph.Flow(fix=data["demand_el"], nominal_capacity=1)
            },
        ),
        cmp.Converter(
            label="pp_gas",
            inputs={bgas: solph.Flow()},
            outputs={bel: solph.Flow(nominal_capacity=10e10)},
            conversion_factors={bel: 0.58},
        ),
        cmp.GenericStorage(
            label="storage",
            inputs={bel: solph.Flow(nominal_capacity=solph.Investment())},
            outputs={bel: solph.Flow(nominal_capacity=solph.Investment())},
            loss_rate=0.001,  # per hour, scaled with the timeincrement
            fixed_losses_relative=0.0005,
            initial_storage_level=0,
            invest_relation_input_capacity=1 / 6,
            invest_relation_output_capacity=1 / 6,
            outflow_conversion_factor=0.8,
            nominal_capacity=solph.Investment(ep_costs=epc),
        ),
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
    print(results["invest"])
    print("objective:", results.solver["objective"])


if __name__ == "__main__":
    main()
