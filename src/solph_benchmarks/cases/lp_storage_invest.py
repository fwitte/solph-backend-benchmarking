# -*- coding: utf-8 -*-

"""
General description
-------------------
Capacity expansion (LP) of wind, pv and a battery storage, taken from the
``storage_investment`` example (variation 1). Compared to the dispatch
case it adds ``Investment`` flows, an investment storage
(``GenericInvestmentStorageBlock``) with fixed relations between storage
capacity and charge/discharge power, and the coupling of every timestep
through the storage balance.

.. code-block:: text

                    input/output  bgas     bel
                         |          |        |
     wind(FixedSource)   |------------------>|
     pv(FixedSource)     |------------------>|
     gas_resource        |--------->|        |
     demand(Sink)        |<------------------|
     excess(Sink)        |<------------------|
     pp_gas(Converter)   |<---------|        |
                         |------------------>|
     storage(Storage)    |<------------------|
                         |------------------>|

Sizes
-----
1 day, 1 week, 4 weeks, 16 weeks and 1 year (hourly). The investment
annuities are scaled with the horizon so that every size invests.

License
-------
SPDX-License-Identifier: MIT
"""

from oemof import solph
from oemof.tools import economics

from solph_benchmarks.data import HORIZONS
from solph_benchmarks.data import storage_investment_data

PROBLEM = "LP"
SIZES = HORIZONS
SOLVER_OPTIONS = {}


def create_energysystem(n_timesteps):
    data = storage_investment_data(n_timesteps)
    es = solph.EnergySystem(
        timeindex=solph.create_time_index(2012, number=n_timesteps),
        infer_last_interval=False,
    )
    # annuities for the part of the year that is modelled
    share = n_timesteps / 8760
    epc_wind = economics.annuity(capex=1000, n=20, wacc=0.05) * share
    epc_pv = economics.annuity(capex=1000, n=20, wacc=0.05) * share
    epc_storage = economics.annuity(capex=1000, n=20, wacc=0.05) * share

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
                    nominal_capacity=solph.Investment(ep_costs=epc_wind),
                )
            },
        ),
        cmp.Source(
            label="pv",
            outputs={
                bel: solph.Flow(
                    fix=data["pv"],
                    nominal_capacity=solph.Investment(ep_costs=epc_pv),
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
            inputs={
                bel: solph.Flow(
                    variable_costs=0.0001,
                    nominal_capacity=solph.Investment(),
                )
            },
            outputs={bel: solph.Flow(nominal_capacity=solph.Investment())},
            loss_rate=0.00,
            initial_storage_level=0,
            invest_relation_input_capacity=1 / 6,
            invest_relation_output_capacity=1 / 6,
            inflow_conversion_factor=1,
            outflow_conversion_factor=0.8,
            nominal_capacity=solph.Investment(ep_costs=epc_storage),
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
