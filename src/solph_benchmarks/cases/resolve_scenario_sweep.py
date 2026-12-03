# -*- coding: utf-8 -*-

"""
General description
-------------------
**Scenario sweep** on one built model: the district heating system of
``resolve_rolling_horizon`` (LP, one fixed horizon) is solved for ten
scenarios of fuel prices and heat pump efficiency, e.g. for a sensitivity
analysis. Scenario ``k`` scales

* the gas price (``variable_costs`` of the gas source, objective) and the
  electricity price (``variable_costs`` of the electricity source),
* the heat pump COP (``conversion_factors`` of the heat pump: a
  **coefficient inside a constraint**).

The price change is an objective change for both backends. The COP change
is the interesting part: linopy changes the coefficient in place, while a
Pyomo solph model has the COP as a number inside the converter
constraints, so the in-place Pyomo variant has to rebuild the whole
``ConverterBlock`` (see ``_pyomo_inplace.py`` and the README for what
solph would need to avoid that).

Variants: ``rebuild`` (new energy system and model per scenario) and
``inplace`` (one model, changed and solved again with a persistent HiGHS
object), for both backends. Pyomo additionally runs ``inplace_patched``:
the conversion factors as mutable ``Param`` (prototype in
``_solph_patch.py``), which appsi changes in HiGHS without removing rows.

Sizes
-----
1 week, 4 weeks and 16 weeks, ten scenarios each.

License
-------
SPDX-License-Identifier: MIT
"""

import numpy as np
from oemof import solph

from solph_benchmarks.cases import resolve_rolling_horizon as base
from solph_benchmarks.data import HORIZONS

PROBLEM = "LP"
KIND = "resolve"
SIZES = {k: HORIZONS[k] for k in ("1w", "4w", "16w")}
SOLVER_OPTIONS = {}
N_SCENARIOS = 10
# also run Pyomo with the mutable-Param ConverterBlock (_solph_patch.py)
PYOMO_PATCH_VARIANT = True
# (size, backend, variant) never run: with --pyomo-inplace, Pyomo in place
# without the patch grows roughly quadratically (appsi removes and re-adds
# every changed row), ~45 min at 16 weeks; 1 and 4 weeks show the same
SKIP = {("16w", "pyomo", "inplace")}
COP = 3.0


def n_steps(size):
    return N_SCENARIOS


def _scenario(step):
    rng = np.random.default_rng(step)
    return {
        "gas_factor": 0.6 + 0.8 * rng.random(),
        "el_factor": 0.6 + 0.8 * rng.random(),
        "cop": COP * (0.8 + 0.4 * rng.random()) if step else COP,
    }


def _prices(n_timesteps, scenario):
    data = base.owp_data(n_timesteps)
    opt = base.OPT
    gas = (data["gas_price"] + data["co2_price"] * opt["ef_gas"]).to_numpy()
    el = (
        opt["elec_consumer_charges_grid"]
        - opt["elec_consumer_charges_self"]
        + data["el_spot_price"].to_numpy()
    )
    return gas * scenario["gas_factor"], el * scenario["el_factor"]


def create_energysystem(size, step=0, state=None):
    """The system with the parameters of scenario `step` (for the
    rebuild variant)."""
    es = base.build_system(size)
    flows, nodes = changes(es, size, step, state)
    for (s, t), attrs in flows.items():
        for name, value in attrs.items():
            setattr(es.flows()[s, t], name, value)
    for node, attrs in nodes.items():
        for name, value in attrs.items():
            merged = dict(getattr(node, name))
            merged.update(value)
            setattr(node, name, merged)
    return es


def changes(es, size, step, state):
    scenario = _scenario(step)
    gas, el = _prices(size, scenario)
    g = es.groups
    enw = g["electricity network"]
    flows = {
        (g["gas source"], g["gas network"]): {"variable_costs": gas},
        (g["electricity source"], enw): {"variable_costs": el},
    }
    nodes = {g["hp1"]: {"conversion_factors": {enw: 1 / scenario["cop"]}}}
    return flows, nodes


def next_state(results, es):
    return None


def main(backend="linopy", size="1w"):
    for step in range(N_SCENARIOS):
        es = create_energysystem(SIZES[size], step)
        model = {
            "pyomo": solph.Model,
            "linopy": solph.LinopyModel,
            "cvxpy": solph.CvxpyModel,
        }[backend](es)
        results = model.solve(solver="highs")
        print(
            f"scenario {step}: {_scenario(step)} -> objective "
            f"{results.solver['objective']:.0f}"
        )


if __name__ == "__main__":
    main()
