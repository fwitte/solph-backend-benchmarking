# -*- coding: utf-8 -*-

"""
General description
-------------------
A district heating system as built by the **OWP tool**
(``owp-tool/src/owp_tool/model.py``), rebuilt here without the tool so
that only oemof.solph is measured. The parameters are the tool's shipped
defaults (``param_units.json``, ``param_opt.json``), the time series its
input data (heat load of Flensburg, spot market, gas and CO2 prices, solar
irradiation; year 2019).

All heat generators have a minimum part load and therefore a binary
status (``NonConvex``). The heat pump, the gas engine (``ice``), the
solar thermal field and the heat storage are investment decisions, which
makes the heat pump and the gas engine ``InvestNonConvexFlowBlock``
members; the combined cycle plant (``ccet``), the gas boiler and the
electric boiler have fixed capacities.

.. code-block:: text

                 gas network  el. network  chp node  heat network
                      |           |           |           |
    gas source        |---->      |           |           |
    elec. source                  |---->      |           |
    ccet1, ice1 (CHP) |<----      |           |---->      |---->
    chp internal                  |<----------|           |
    spotmarket                    |           |---->      |
    gb1 (boiler)      |<----------------------------------|---->
    hp1, eb1                      |<----------------------|---->
    sol1 (solar)                                          |<----
    tes1 (storage)                                        |<--->
    heat demand                                           |---->

Sizes
-----
1 day, 1 week, 4 weeks and 16 weeks (hourly). The OWP tool's MIP gap
(2 %) and a time limit of 300 s are used. The investment annuities are
scaled with the modelled share of the year.

License
-------
SPDX-License-Identifier: MIT
"""

from oemof import solph

from solph_benchmarks.data import HORIZONS
from solph_benchmarks.data import owp_data

PROBLEM = "MILP"
SIZES = {k: v for k, v in HORIZONS.items() if v <= 2688}
# OWP tool gap; the time limit keeps every solve at a few minutes at most
SOLVER_OPTIONS = {"mip_rel_gap": 0.02, "time_limit": 300}

PARAM_OPT = {
    "ef_gas": 0.2012,
    "elec_consumer_charges_grid": 52.52,
    "elec_consumer_charges_self": 20.50,
    "heat_price": 76.74,
    "energy_tax": 5.50,
    "vNNE": 7.0,
    "capital_interest": 0.05,
    "lifetime": 20,
}

_COMMON = {"op_cost_bonus_rel": 0.0, "inv_bonus_rel": 0.0}
PARAM_UNITS = {
    "hp1": dict(
        cap_N=100,
        Q_rel_max=1.0,
        Q_rel_min=0.3,
        cop=3.0,
        op_cost_var=1.20,
        op_cost_fix=4000.0,
        inv_spez=510000.0,
        invest_mode=True,
        cap_max=150,
        cap_min=0,
        **_COMMON,
    ),
    "ccet1": dict(
        cap_N=150,
        Q_rel_max=1.0,
        Q_rel_min=0.15,
        eta_th=0.5,
        eta_el=0.35,
        op_cost_var=4.40,
        op_cost_fix=29300.0,
        inv_spez=880000.0,
        invest_mode=False,
        cap_max=353,
        cap_min=0,
        **_COMMON,
    ),
    "gb1": dict(
        cap_N=353,
        Q_rel_max=1.0,
        Q_rel_min=0.15,
        eta=0.95,
        op_cost_var=1.10,
        op_cost_fix=1950.0,
        inv_spez=60000.0,
        invest_mode=False,
        cap_max=353,
        cap_min=0,
        **_COMMON,
    ),
    "ice1": dict(
        cap_N=50,
        Q_rel_max=1.0,
        Q_rel_min=0.15,
        eta_th=0.45,
        eta_el=0.30,
        op_cost_var=7.50,
        op_cost_fix=9750.0,
        inv_spez=950000.0,
        invest_mode=True,
        cap_max=100,
        cap_min=0,
        **_COMMON,
    ),
    "eb1": dict(
        cap_N=50,
        Q_rel_max=1.0,
        Q_rel_min=0.15,
        eta=0.95,
        op_cost_var=0.90,
        op_cost_fix=1070.0,
        inv_spez=150000.0,
        invest_mode=False,
        cap_max=353,
        cap_min=0,
        **_COMMON,
    ),
    "sol1": dict(
        A_N=50000,
        eta_col=0.3,
        op_cost_var=0.22,
        op_cost_fix=0.04,
        inv_spez=199,
        invest_mode=True,
        A_max=150000,
        A_min=0,
        **_COMMON,
    ),
    "tes1": dict(
        Q_N=5000,
        op_cost_var=0.01,
        op_cost_fix=3.0,
        inv_spez=580,
        invest_mode=True,
        Q_max=8472,
        Q_min=0,
        Q_in_to_cap=1 / 24,
        Q_out_to_cap=1 / 24,
        Q_rel_loss=5e-05,
        balanced=True,
        init_storage=0.5,
        **_COMMON,
    ),
}


def calc_bwsf(i, n):
    """Present value factor (Barwertsummenfaktor), as in the OWP tool."""
    q = 1 + i
    return (q**n - 1) / (q**n * i)


def create_energysystem(n_timesteps, units=None, opt=None):
    units = PARAM_UNITS if units is None else units
    opt = PARAM_OPT if opt is None else opt
    data = owp_data(n_timesteps)
    data.index = solph.create_time_index(2019, number=n_timesteps)[:-1]
    es = solph.EnergySystem(
        timeindex=data.index.append(
            data.index[-1:] + (data.index[1] - data.index[0])
        ),
        infer_last_interval=False,
    )
    bwsf = calc_bwsf(opt["capital_interest"], opt["lifetime"])
    share = n_timesteps / 8760

    def investment(p, maximum, minimum):
        ep_costs = (
            p["inv_spez"] / bwsf * (1 - p["inv_bonus_rel"]) + p["op_cost_fix"]
        )
        return solph.Investment(
            ep_costs=ep_costs * share, maximum=maximum, minimum=minimum
        )

    def var_costs(p):
        return p["op_cost_var"] * (1 - p["op_cost_bonus_rel"])

    gnw = solph.Bus(label="gas network")
    enw = solph.Bus(label="electricity network")
    hnw = solph.Bus(label="heat network")
    chp_node = solph.Bus(label="chp node")
    es.add(gnw, enw, hnw, chp_node)
    cmp = solph.components
    Flow = solph.flows.Flow

    es.add(
        cmp.Source(
            label="gas source",
            outputs={
                gnw: Flow(
                    variable_costs=data["gas_price"]
                    + data["co2_price"] * opt["ef_gas"]
                )
            },
        ),
        cmp.Source(
            label="electricity source",
            outputs={
                enw: Flow(
                    variable_costs=opt["elec_consumer_charges_grid"]
                    - opt["elec_consumer_charges_self"]
                    + data["el_spot_price"]
                )
            },
        ),
        cmp.Sink(
            label="heat demand",
            inputs={
                hnw: Flow(
                    variable_costs=-opt["heat_price"],
                    nominal_capacity=data["heat_demand"].max(),
                    fix=data["heat_demand"] / data["heat_demand"].max(),
                )
            },
        ),
        cmp.Sink(
            label="spotmarket",
            inputs={
                chp_node: Flow(
                    variable_costs=-data["el_spot_price"] - opt["vNNE"]
                )
            },
        ),
        cmp.Converter(
            label="chp internal",
            inputs={chp_node: Flow()},
            outputs={enw: Flow(nominal_capacity=9999, maximum=1.0)},
            conversion_factors={enw: 1},
        ),
    )

    for unit, p in units.items():
        cat = unit.rstrip("0123456789")
        if cat == "sol":
            nominal = (
                investment(p, p["A_max"], p["A_min"])
                if p["invest_mode"]
                else p["A_N"]
            )
            es.add(
                cmp.Source(
                    label=unit,
                    outputs={
                        hnw: Flow(
                            variable_costs=var_costs(p),
                            nominal_capacity=nominal,
                            fix=data["solar_heat_flow"] * p["eta_col"],
                        )
                    },
                )
            )
        elif cat in ("ccet", "ice"):
            nominal = (
                investment(p, p["cap_max"], p["cap_min"])
                if p["invest_mode"]
                else p["cap_N"]
            )
            es.add(
                cmp.Converter(
                    label=unit,
                    inputs={gnw: Flow()},
                    outputs={
                        chp_node: Flow(variable_costs=var_costs(p)),
                        hnw: Flow(
                            nominal_capacity=nominal,
                            maximum=p["Q_rel_max"],
                            minimum=p["Q_rel_min"],
                            nonconvex=solph.NonConvex(),
                        ),
                    },
                    conversion_factors={
                        chp_node: p["eta_el"],
                        hnw: p["eta_th"],
                    },
                )
            )
        elif cat in ("hp", "gb", "eb"):
            eff, bus, input_cost = {
                "hp": ("cop", enw, opt["elec_consumer_charges_self"]),
                "gb": ("eta", gnw, opt["energy_tax"]),
                "eb": ("eta", enw, opt["elec_consumer_charges_self"]),
            }[cat]
            nominal = (
                investment(p, p["cap_max"], p["cap_min"])
                if p["invest_mode"]
                else p["cap_N"]
            )
            es.add(
                cmp.Converter(
                    label=unit,
                    inputs={bus: Flow(variable_costs=input_cost)},
                    outputs={
                        hnw: Flow(
                            nominal_capacity=nominal,
                            maximum=p["Q_rel_max"],
                            minimum=p["Q_rel_min"],
                            nonconvex=solph.NonConvex(),
                            variable_costs=var_costs(p),
                        )
                    },
                    conversion_factors={bus: 1 / p[eff]},
                )
            )
        elif cat == "tes":
            if p["invest_mode"]:
                nominal = investment(p, p["Q_max"], p["Q_min"])
                nominal_in = solph.Investment()
                nominal_out = solph.Investment()
                relations = {
                    "invest_relation_input_capacity": p["Q_in_to_cap"],
                    "invest_relation_output_capacity": p["Q_out_to_cap"],
                }
            else:
                nominal = p["Q_N"]
                nominal_in = p["Q_N"] * p["Q_in_to_cap"]
                nominal_out = p["Q_N"] * p["Q_out_to_cap"]
                relations = {}
            es.add(
                cmp.GenericStorage(
                    label=unit,
                    nominal_capacity=nominal,
                    inputs={
                        hnw: Flow(
                            nominal_capacity=nominal_in,
                            variable_costs=var_costs(p),
                        )
                    },
                    outputs={
                        hnw: Flow(
                            nominal_capacity=nominal_out,
                            variable_costs=var_costs(p),
                        )
                    },
                    initial_storage_level=p["init_storage"],
                    loss_rate=p["Q_rel_loss"],
                    balanced=p["balanced"],
                    **relations,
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
    print(results["invest"])
    print("objective:", results.solver["objective"])


if __name__ == "__main__":
    main()
