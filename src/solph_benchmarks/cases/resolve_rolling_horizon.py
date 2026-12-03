# -*- coding: utf-8 -*-

"""
General description
-------------------
**Rolling horizon** dispatch of a district heating system (LP): the year
is optimised week by week, each window looking one day ahead
(168 + 24 hours), and the heat storage content at the end of a week is the
initial content of the next window. Structure and parameters follow the
OWP tool (``milp_district_heating``) with fixed capacities and without
minimum part loads, so that every window is an LP.

From one window to the next only data changes, the structure stays the
same:

* ``variable_costs`` of the gas and electricity source and the spot
  market revenue (prices of the new window),
* ``fix`` of the heat demand and the solar thermal profile,
* ``initial_storage_level`` of the heat storage.

The benchmark runner solves the windows in two ways per backend:

``rebuild``
    build a new energy system and model for every window (what a solph
    user has to do with Pyomo today),
``inplace``
    build once, then change the parameters of the built model and solve
    again with a persistent HiGHS object. linopy: ``model.update()`` +
    ``model.resolve()``. Pyomo: change bounds/fixings and the objective of
    the built model (see ``_pyomo_inplace.py``) and let appsi pass the
    changes to HiGHS (no change to solph).

Sizes
-----
4, 16 and 52 windows of one week (+1 day look-ahead).

License
-------
SPDX-License-Identifier: MIT
"""

import numpy as np
from oemof import solph

from solph_benchmarks.data import owp_data

PROBLEM = "LP"
KIND = "resolve"
SIZES = {"4w": 4, "16w": 16, "1y": 52}
SOLVER_OPTIONS = {}

STEP = 168  # hours a window advances
LOOKAHEAD = 24
WINDOW = STEP + LOOKAHEAD
OPT = {
    "ef_gas": 0.2012,
    "elec_consumer_charges_grid": 52.52,
    "elec_consumer_charges_self": 20.50,
    "heat_price": 76.74,
    "energy_tax": 5.50,
    "vNNE": 7.0,
}
STORAGE_CAPACITY = 2000  # MWh
INITIAL_LEVEL = 0.5


def n_steps(size):
    return size


def _parameters(n_timesteps, offset):
    """All parameters that change from window to window."""
    data = owp_data(n_timesteps, offset=offset)
    return {
        "gas_costs": (
            data["gas_price"] + data["co2_price"] * OPT["ef_gas"]
        ).to_numpy(),
        "el_costs": (
            OPT["elec_consumer_charges_grid"]
            - OPT["elec_consumer_charges_self"]
            + data["el_spot_price"]
        ).to_numpy(),
        "spot_revenue": (-data["el_spot_price"] - OPT["vNNE"]).to_numpy(),
        "heat_profile": (data["heat_demand"] / 400).to_numpy(),
        "solar_profile": (data["solar_heat_flow"] * 0.3).to_numpy(),
    }


def create_energysystem(size, step=0, state=None):
    """The energy system of window `step`; `state` is the initial storage
    level (None: the default level)."""
    level = INITIAL_LEVEL if state is None else state
    return build_system(WINDOW, offset=step * STEP, initial_level=level)


def build_system(n_timesteps, offset=0, initial_level=INITIAL_LEVEL):
    """The district heating system for `n_timesteps` hours starting at
    hour `offset` of the year."""
    par = _parameters(n_timesteps, offset)
    level = initial_level
    es = solph.EnergySystem(
        timeindex=solph.create_time_index(2019, number=n_timesteps),
        infer_last_interval=False,
    )
    gnw = solph.Bus(label="gas network")
    enw = solph.Bus(label="electricity network")
    hnw = solph.Bus(label="heat network")
    chp_node = solph.Bus(label="chp node")
    es.add(gnw, enw, hnw, chp_node)
    cmp = solph.components
    Flow = solph.Flow
    es.add(
        cmp.Source(
            label="gas source",
            outputs={gnw: Flow(variable_costs=par["gas_costs"])},
        ),
        cmp.Source(
            label="electricity source",
            outputs={enw: Flow(variable_costs=par["el_costs"])},
        ),
        cmp.Sink(
            label="spotmarket",
            inputs={chp_node: Flow(variable_costs=par["spot_revenue"])},
        ),
        cmp.Sink(
            label="heat demand",
            inputs={
                hnw: Flow(
                    fix=par["heat_profile"],
                    nominal_capacity=400,
                    variable_costs=-OPT["heat_price"],
                )
            },
        ),
        cmp.Source(
            label="sol1",
            outputs={
                hnw: Flow(
                    fix=par["solar_profile"],
                    nominal_capacity=50000,
                    variable_costs=0.22,
                )
            },
        ),
        cmp.Converter(
            label="ccet1",
            inputs={gnw: Flow()},
            outputs={
                chp_node: Flow(variable_costs=4.4),
                hnw: Flow(nominal_capacity=150),
            },
            conversion_factors={chp_node: 0.35, hnw: 0.5},
        ),
        cmp.Converter(
            label="chp internal",
            inputs={chp_node: Flow()},
            outputs={enw: Flow(nominal_capacity=9999)},
        ),
        cmp.Converter(
            label="gb1",
            inputs={gnw: Flow(variable_costs=OPT["energy_tax"])},
            outputs={hnw: Flow(nominal_capacity=353, variable_costs=1.1)},
            conversion_factors={gnw: 1 / 0.95},
        ),
        cmp.Converter(
            label="hp1",
            inputs={
                enw: Flow(variable_costs=OPT["elec_consumer_charges_self"])
            },
            outputs={hnw: Flow(nominal_capacity=100, variable_costs=1.2)},
            conversion_factors={enw: 1 / 3.0},
        ),
        cmp.GenericStorage(
            label="tes1",
            nominal_capacity=STORAGE_CAPACITY,
            inputs={
                hnw: Flow(
                    nominal_capacity=STORAGE_CAPACITY / 24, variable_costs=0.01
                )
            },
            outputs={
                hnw: Flow(
                    nominal_capacity=STORAGE_CAPACITY / 24, variable_costs=0.01
                )
            },
            initial_storage_level=level,
            loss_rate=5e-5,
            balanced=False,
        ),
        cmp.Sink(label="heat excess", inputs={hnw: Flow(variable_costs=1)}),
    )
    return es


def changes(es, size, step, state):
    """The parameter changes from the built window to window `step`, in
    the format of ``LinopyModel.update(flows=..., nodes=...)``."""
    par = _parameters(WINDOW, step * STEP)
    g = es.groups
    gnw, enw, hnw, chp_node = (
        g["gas network"],
        g["electricity network"],
        g["heat network"],
        g["chp node"],
    )
    flows = {
        (g["gas source"], gnw): {"variable_costs": par["gas_costs"]},
        (g["electricity source"], enw): {"variable_costs": par["el_costs"]},
        (chp_node, g["spotmarket"]): {"variable_costs": par["spot_revenue"]},
        (hnw, g["heat demand"]): {"fix": par["heat_profile"]},
        (g["sol1"], hnw): {"fix": par["solar_profile"]},
    }
    nodes = {g["tes1"]: {"initial_storage_level": state}}
    return flows, nodes


def next_state(results, es):
    """Storage level after the first STEP hours (end of the control
    horizon) = initial level of the next window."""
    content = results["storage_content"]
    series = np.asarray(content.iloc[:, 0], dtype=float)
    level = series[STEP] / STORAGE_CAPACITY
    return float(np.clip(level, 0.0, 1.0))


def main(backend="linopy", size="4w"):
    state = None
    total = 0.0
    for step in range(n_steps(SIZES[size])):
        es = create_energysystem(SIZES[size], step, state)
        model = {
            "pyomo": solph.Model,
            "linopy": solph.LinopyModel,
            "cvxpy": solph.CvxpyModel,
        }[backend](es)
        results = model.solve(solver="highs")
        total += results.solver["objective"]
        state = next_state(results, es)
        print(f"week {step}: storage level at the end {state:.3f}")
    print("sum of objectives:", total)


if __name__ == "__main__":
    main()
