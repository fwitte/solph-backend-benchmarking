# -*- coding: utf-8 -*-

"""
General description
-------------------
The storage investment system of ``lp_storage_invest`` with several
**capacity periods** (``EnergySystem(investment_times=...)``, as in the
``capacity_periods`` example): the horizon is split into four periods and
the wind, pv and storage capacities can be extended at the start of each
period. This adds the period dimension (``CAPACITY_PERIODS``,
``TIMEINDEX = (p, t)``) to the investment variables and constraints.

Sizes
-----
1 week, 4 weeks, 16 weeks and 1 year (hourly), each split into four
capacity periods of equal length.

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
SIZES = {k: v for k, v in HORIZONS.items() if v >= 168}
SOLVER_OPTIONS = {}
N_PERIODS = 4


def create_energysystem(n_timesteps):
    data = storage_investment_data(n_timesteps)
    index = pd.date_range("2012-01-01", periods=n_timesteps + 1, freq="h")
    period_length = n_timesteps // N_PERIODS
    investment_times = [index[p * period_length] for p in range(N_PERIODS)]
    investment_times.append(index[-1])
    es = solph.EnergySystem(
        timeindex=index,
        infer_last_interval=False,
        investment_times=investment_times,
    )
    share = n_timesteps / 8760 / N_PERIODS
    epc = economics.annuity(capex=1000, n=20, wacc=0.05) * share

    bgas = solph.Bus(label="natural_gas")
    bel = solph.Bus(label="electricity")
    es.add(bgas, bel)
    cmp = solph.components
    # demand grows from period to period
    growth = np.repeat(np.linspace(1.0, 1.3, N_PERIODS), period_length)
    growth = np.concatenate(
        [growth, np.full(n_timesteps - len(growth), growth[-1])]
    )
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
                bel: solph.Flow(
                    fix=data["demand_el"] * growth, nominal_capacity=1
                )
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
            invest_relation_input_capacity=1 / 6,
            invest_relation_output_capacity=1 / 6,
            outflow_conversion_factor=0.8,
            nominal_capacity=solph.Investment(ep_costs=epc),
        ),
    )
    return es


def main(backend="linopy", size="4w"):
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
