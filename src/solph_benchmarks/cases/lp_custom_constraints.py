# -*- coding: utf-8 -*-

"""
General description
-------------------
The dispatch system of ``lp_dispatch`` with constraints added **after**
the model is built, as in the ``emission_constraint`` and
``flexible_modelling/add_constraints`` examples:

1. ``solph.constraints.emission_limit`` - a global limit on the weighted
   sum of the fuel flows (works for both backends unchanged),
2. ``solph.constraints.generic_integral_limit`` - a lower limit on the
   heat pump's electricity use (keyword ``"hp_bonus"``),
3. a user-written constraint per timestep: the CHP has to cover at least
   20 % of the heat demand,
4. a user-written inter-temporal constraint: the coal plant can change its
   output by at most 3 MW per hour (ramping, written by hand instead of
   using the ``positive_gradient_limit`` of the Flow).

Constraints 3 and 4 have to be written once per backend: with Pyomo as a
rule over ``TIMESTEPS``, with linopy vectorised over the ``timestep``
dimension, with cvxpy as cvxpy expressions on the flow vectors (added
when the cvxpy problem is built; see :func:`add_constraints`). The time
for adding them is part of the measured build time.

Sizes
-----
1 day, 1 week, 4 weeks, 16 weeks and 1 year (hourly).

License
-------
SPDX-License-Identifier: MIT
"""

from oemof import solph
from oemof.solph import constraints

from solph_benchmarks.cases import lp_dispatch

PROBLEM = "LP"
SIZES = lp_dispatch.SIZES
SOLVER_OPTIONS = {}

EMISSION_FACTORS = {"coal": 0.34, "lignite": 0.40, "gas": 0.20, "oil": 0.27}
CHP_HEAT_SHARE = 0.2
COAL_RAMP = 3.0  # MW per hour


def create_energysystem(n_timesteps):
    es = lp_dispatch.create_energysystem(n_timesteps)
    # the integral limits read Flow.custom_properties[keyword]
    for (source, target), flow in es.flows().items():
        factor = EMISSION_FACTORS.get(source.label)
        if factor is not None:
            flow.custom_properties["emission_factor"] = factor
        if source.label == "bel" and target.label == "heat_pump":
            flow.custom_properties["hp_bonus"] = 1.0
    es.emission_budget = 20.0 * n_timesteps  # t CO2
    es.hp_minimum = 0.5 * n_timesteps  # MWh
    return es


def _nodes(es):
    g = es.groups
    return g["bth"], g["pp_chp"], g["demand_th"], g["pp_coal"], g["bel"]


def add_constraints(model, backend):
    """Add all four constraints to a built model of either backend."""
    es = model.es
    constraints.emission_limit(model, limit=es.emission_budget)
    constraints.generic_integral_limit(
        model, keyword="hp_bonus", lower_limit=es.hp_minimum
    )
    if backend == "pyomo":
        _user_constraints_pyomo(model)
    elif backend == "cvxpy":
        model.add_cvxpy_constraints(_user_constraints_cvxpy)
    else:
        model.add_custom_constraints(_user_constraints_linopy)


def _user_constraints_pyomo(om):
    import pyomo.environ as po

    bth, chp, demand, coal, bel = _nodes(om.es)

    def chp_share(m, t):
        return m.flow[chp, bth, t] >= CHP_HEAT_SHARE * m.flow[bth, demand, t]

    om.chp_heat_share = po.Constraint(om.TIMESTEPS, rule=chp_share)

    def ramp_up(m, t):
        if t == 0:
            return po.Constraint.Skip
        return m.flow[coal, bel, t] - m.flow[coal, bel, t - 1] <= COAL_RAMP

    def ramp_down(m, t):
        if t == 0:
            return po.Constraint.Skip
        return m.flow[coal, bel, t - 1] - m.flow[coal, bel, t] <= COAL_RAMP

    om.coal_ramp_up = po.Constraint(om.TIMESTEPS, rule=ramp_up)
    om.coal_ramp_down = po.Constraint(om.TIMESTEPS, rule=ramp_down)


def _user_constraints_linopy(m):
    bth, chp, demand, coal, bel = _nodes(m.es)
    m.linopy.add_constraints(
        m.flow_var(chp, bth) >= CHP_HEAT_SHARE * m.flow_var(bth, demand),
        name="chp_heat_share",
    )
    p = m.flow_var(coal, bel)
    delta = p - p.shift(timestep=1)
    not_first = p.labels.coords["timestep"] > 0
    m.linopy.add_constraints(
        delta <= COAL_RAMP, name="coal_ramp_up", mask=not_first
    )
    m.linopy.add_constraints(
        delta >= -COAL_RAMP, name="coal_ramp_down", mask=not_first
    )


def _user_constraints_cvxpy(m):
    """The same constraints as cvxpy expressions (one vector per flow)."""
    bth, chp, demand, coal, bel = _nodes(m.es)
    flow = m.cvxpy_var
    p = flow(m.flow_var(coal, bel))
    return [
        flow(m.flow_var(chp, bth))
        >= CHP_HEAT_SHARE * flow(m.flow_var(bth, demand)),
        p[1:] - p[:-1] <= COAL_RAMP,
        p[:-1] - p[1:] <= COAL_RAMP,
    ]


def main(backend="linopy", size="1w"):
    es = create_energysystem(SIZES[size])
    model = {
        "pyomo": solph.Model,
        "linopy": solph.LinopyModel,
        "cvxpy": solph.CvxpyModel,
    }[backend](es)
    add_constraints(model, backend)
    results = model.solve(solver="highs", cmdline_options=SOLVER_OPTIONS)
    print(results["flow"].sum())
    print("objective:", results.solver["objective"])


if __name__ == "__main__":
    main()
