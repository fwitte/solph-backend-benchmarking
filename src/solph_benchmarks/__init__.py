# -*- coding: utf-8 -*-

"""Benchmarks of the oemof.solph model backends: Pyomo (``solph.Model``),
linopy (``solph.LinopyModel``) and cvxpy (``solph.CvxpyModel``).

Run them with ``solph-bench`` (see :mod:`solph_benchmarks.run`); each case
in :mod:`solph_benchmarks.cases` also runs on its own, e.g.
``python -m solph_benchmarks.cases.lp_dispatch``.

SPDX-License-Identifier: MIT
"""

__version__ = "0.1.0"
