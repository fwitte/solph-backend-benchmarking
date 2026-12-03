# -*- coding: utf-8 -*-

"""Change a built Pyomo ``solph.Model`` in place, without changing solph.

The change specification is the one of ``LinopyModel.update``::

    flows = {(source, target): {"variable_costs": prices, "fix": profile}}
    nodes = {storage: {"initial_storage_level": 0.4},
             heat_pump: {"conversion_factors": {el_bus: 1 / cop}}}

What works without touching solph, and how:

=========================  ==============================================
attribute                  in-place mechanism on the Pyomo model
=========================  ==============================================
Flow.variable_costs        rebuild the objective (``_add_objective(update=
                           True)``), the blocks read the costs again
Flow.fix                   new value + ``fix()`` of ``flow[o, i, t]``
Flow.maximum / minimum     ``setub`` / ``setlb`` of ``flow[o, i, t]``
Storage.initial_storage_   new value + ``fix()`` of ``storage_content[n, 0]``
level                      (only the non-investment ``GenericStorageBlock``)
Converter.conversion_      *structural on Pyomo*: delete and rebuild the
factors                    whole ``ConverterBlock`` (the factors are
                           numbers inside the constraint expressions)
anything else              not supported -> :class:`NotInPlace`
=========================  ==============================================

The table is also the answer to "what would solph need for real in-place
updates on Pyomo": every parameter that ends up inside a constraint
expression (conversion factors, loss rates, efficiencies, nominal
capacities in constraints, ...) would have to become a mutable
``pyo.Param`` (or be set via ``set_value`` on the constraint), see
README.md.

SPDX-License-Identifier: MIT
"""

from oemof.solph.components._converter import ConverterBlock


class NotInPlace(Exception):
    """The change needs a full rebuild of the Pyomo model."""


def _set(obj, name, value):
    current = getattr(obj, name, None)
    if isinstance(value, dict) and hasattr(current, "keys"):
        merged = dict(current)
        merged.update(value)
        value = merged
    setattr(obj, name, value)


def _flow_vars(om, o, i):
    return [om.flow[o, i, t] for t in om.TIMESTEPS]


def _nominal(om, o, i):
    """Nominal capacity of a non-investment flow (first period)."""
    nom = om.flows[o, i].nominal_capacity
    if nom is None:
        return None
    return nom[0] if hasattr(nom, "__getitem__") else nom


def _reset_converter_relations(om, node):
    """Write the relations of one converter again with its (changed)
    conversion factors: ``set_value`` on the existing constraint objects,
    the same expression as in ``ConverterBlock._create``."""
    block = om.ConverterBlock
    for i in node.inputs:
        for o in node.outputs:
            cf_i = node.conversion_factors[i]
            cf_o = node.conversion_factors[o]
            for t in om.TIMESTEPS:
                block.relation[node, i, o, t].set_value(
                    om.flow[i, node, t] * cf_o[t]
                    == om.flow[node, o, t] * cf_i[t]
                )


def apply(om, flows=None, nodes=None, converter_strategy="set_value"):
    """Apply the changes to the energy system and to the built model.

    `converter_strategy` is "set_value" (replace the expressions of the
    affected converter constraints) or "block" (delete and rebuild the
    whole ConverterBlock).

    Returns a set with the kinds of updates done (for the report).
    """
    done = set()
    objective_dirty = False
    rebuild_blocks = set()

    for (o, i), changes in (flows or {}).items():
        flow = om.flows[o, i]
        for name, value in changes.items():
            _set(flow, name, value)
            if name == "variable_costs":
                objective_dirty = True
                done.add("objective")
            elif name == "fix":
                nom = _nominal(om, o, i)
                if nom is None:
                    raise NotInPlace("fix without nominal capacity")
                for t, var in zip(om.TIMESTEPS, _flow_vars(om, o, i)):
                    var.fix(flow.fix[t] * nom)
                done.add("bounds")
            elif name in ("maximum", "minimum"):
                nom = _nominal(om, o, i)
                if nom is None or flow.fix is not None:
                    raise NotInPlace(f"{name} on this flow")
                for t, var in zip(om.TIMESTEPS, _flow_vars(om, o, i)):
                    if name == "maximum":
                        var.setub(flow.maximum[t] * nom)
                    else:
                        var.setlb(flow.minimum[t] * nom)
                done.add("bounds")
            else:
                raise NotInPlace(f"Flow.{name}")

    for node, changes in (nodes or {}).items():
        for name, value in changes.items():
            _set(node, name, value)
            if name == "initial_storage_level":
                block = getattr(om, "GenericStorageBlock", None)
                if block is None or node not in block.STORAGES:
                    raise NotInPlace("initial level of an investment storage")
                var = block.storage_content[node, 0]
                var.fix(value * node.nominal_storage_capacity)
                done.add("bounds")
            elif name == "conversion_factors" and hasattr(
                om, "ConverterBlock"
            ):
                from solph_benchmarks.solph_patch import is_patched
                from solph_benchmarks.solph_patch import set_conversion_factors

                if is_patched(om):
                    set_conversion_factors(om, node)
                    done.add("mutable Param")
                elif converter_strategy == "block":
                    rebuild_blocks.add(ConverterBlock)
                    done.add("block rebuild")
                else:
                    _reset_converter_relations(om, node)
                    done.add("constraint set_value")
            else:
                raise NotInPlace(f"{type(node).__name__}.{name}")

    for block_class in rebuild_blocks:
        name = block_class.__name__
        om.del_component(name)
        block = block_class()
        om.add_component(name, block)
        block._create(group=om.es.groups.get(block_class))
        # a rebuilt block may carry objective terms
        objective_dirty = True

    if objective_dirty:
        om._add_objective(update=True)
    return done
