# -*- coding: utf-8 -*-

"""Prototype: what solph's Pyomo backend would need for fast in-place
coefficient updates - shown for the ``ConverterBlock``.

solph writes every parameter as a plain number into the Pyomo
expressions. A changed conversion factor therefore means a changed
constraint, which Pyomo's persistent appsi interface handles as
"remove + add" of the constraint (and the bookkeeping for the removal is
O(model size) per constraint, see README).

With a **mutable** ``pyo.Param`` as coefficient, appsi keeps the
constraint and only updates the coefficient in HiGHS (``changeCoeff``)
when the parameter value changes. This module patches
``ConverterBlock._create`` at runtime (nothing in ``src/`` is changed) so
that the conversion factors become a mutable ``Param``
``ConverterBlock.conversion_factor[n, bus, t]``, and offers
:func:`set_conversion_factors` to change them.

Doing this for real in solph means the same for every parameter that ends
up inside a constraint or the objective (see README.md).

SPDX-License-Identifier: MIT
"""

from oemof.solph.components import _converter
from pyomo.core import BuildAction
from pyomo.core import Constraint
from pyomo.core import Param
from pyomo.core import Set

_original_create = _converter.ConverterBlock._create


def _create(self, group=None):
    if group is None:
        return None
    m = self.parent_block()
    in_flows = {n: list(n.inputs) for n in group}
    out_flows = {n: list(n.outputs) for n in group}

    self.CONVERSION_INDEX = Set(
        initialize=[
            (n, k, t)
            for n in group
            for k in in_flows[n] + out_flows[n]
            for t in m.TIMESTEPS
        ],
        dimen=3,
    )
    self.conversion_factor = Param(
        self.CONVERSION_INDEX,
        mutable=True,
        initialize=lambda b, n, k, t: n.conversion_factors[k][t],
    )
    self.relation = Constraint(
        [
            (n, i, o, t)
            for t in m.TIMESTEPS
            for n in group
            for o in out_flows[n]
            for i in in_flows[n]
        ],
        noruleinit=True,
    )

    def _input_output_relation(block):
        cf = block.conversion_factor
        for t in m.TIMESTEPS:
            for n in group:
                for o in out_flows[n]:
                    for i in in_flows[n]:
                        block.relation.add(
                            (n, i, o, t),
                            m.flow[i, n, t] * cf[n, o, t]
                            == m.flow[n, o, t] * cf[n, i, t],
                        )

    self.relation_build = BuildAction(rule=_input_output_relation)


def enable():
    """Use the Param-based ConverterBlock for models built from now on."""
    _converter.ConverterBlock._create = _create


def disable():
    _converter.ConverterBlock._create = _original_create


def is_patched(om):
    block = getattr(om, "ConverterBlock", None)
    return block is not None and hasattr(block, "conversion_factor")


def set_conversion_factors(om, node):
    """Write the (changed) conversion factors of `node` into the Params."""
    cf = om.ConverterBlock.conversion_factor
    for k in list(node.inputs) + list(node.outputs):
        seq = node.conversion_factors[k]
        for t in om.TIMESTEPS:
            cf[node, k, t] = seq[t]
