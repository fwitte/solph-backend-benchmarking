# -*- coding: utf-8 -*-

"""Measuring tools shared by the benchmark runner.

* :class:`HighsProbe` wraps ``highspy.Highs.run`` to time the solver itself
  and to read the size of the problem that reached HiGHS. Both backends
  create ``highspy.Highs`` objects, so the same probe works for both and
  splits the public ``model.solve()`` call into

  - handover in  (solph/backend -> HiGHS, until ``run()`` starts),
  - solver       (``Highs.run()``),
  - handover out (after ``run()``: loading the solution back, status).

* :func:`build_model`, :func:`solve`, :func:`process_results` are the three
  timed phases of a one-shot benchmark.

* :class:`PyomoPersistentHighs` keeps Pyomo's appsi HiGHS object alive
  between solves, so changes to an already built Pyomo model are handed to
  HiGHS incrementally (``solph.Model.solve`` creates a new solver object on
  every call). It uses only public Pyomo API and does not change solph.

SPDX-License-Identifier: MIT
"""

import gc
import resource
import time
import warnings
from contextlib import contextmanager

import highspy
import pandas as pd
from oemof import solph

BACKENDS = ("pyomo", "linopy", "cvxpy")


# --------------------------------------------------------------------------
# timing helpers
# --------------------------------------------------------------------------
class Timer:
    """Collects named wall-clock durations (seconds)."""

    def __init__(self):
        self.times = {}

    @contextmanager
    def __call__(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.times[name] = self.times.get(name, 0.0) + (
                time.perf_counter() - start
            )


def peak_rss_mb():
    """Peak resident memory of this process so far (MB, Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


class PeakMemory:
    """Peak resident memory of a section of the run, above the memory in
    use when it starts (MB).

    On Linux the kernel's high-water mark is reset at the start (writing
    5 to ``/proc/self/clear_refs``) and read from ``/proc/self/status``
    (``VmHWM``) at the end, so the peak is that of the section only, not
    of the imports or the warm-up. Elsewhere ``above_start`` is NaN.
    ``process_peak`` is the peak of the whole process (as ``ru_maxrss``
    before the reset)."""

    def __init__(self):
        collect()
        self._process_peak = peak_rss_mb()
        self.start = current_rss_mb()
        self._ok = _reset_peak()

    @staticmethod
    def _hwm():
        try:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1]) / 1024
        except OSError:
            pass
        return float("nan")

    def above_start(self):
        if not self._ok:
            return float("nan")
        return self._hwm() - self.start

    def process_peak(self):
        hwm = self._hwm() if self._ok else float("nan")
        values = [
            v for v in (self._process_peak, hwm, peak_rss_mb()) if v == v
        ]
        return max(values)


def _reset_peak():
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        return True
    except OSError:
        return False


def current_rss_mb():
    try:
        import psutil
    except ImportError:
        return float("nan")
    return psutil.Process().memory_info().rss / 2**20


# --------------------------------------------------------------------------
# HiGHS probe
# --------------------------------------------------------------------------
class HighsProbe:
    """Times every ``highspy.Highs.run`` call and records problem sizes.

    Use as a context manager around ``model.solve(...)``. After the block,
    ``runs`` holds one dict per ``run()`` call (normally one).
    """

    _original = highspy._core._Highs.run

    def __init__(self):
        self.runs = []

    def __enter__(self):
        probe = self

        def run(h):
            lp = h.getLp()
            n_int = 0
            if len(lp.integrality_):
                n_int = sum(
                    1
                    for v in lp.integrality_
                    if v != highspy.HighsVarType.kContinuous
                )
            entry = {
                "n_cols": h.getNumCol(),
                "n_rows": h.getNumRow(),
                "n_nz": h.getNumNz(),
                "n_int": n_int,
                "start": time.perf_counter(),
            }
            status = HighsProbe._original(h)
            entry["end"] = time.perf_counter()
            info = h.getInfo()
            entry["highs_objective"] = info.objective_function_value
            entry["mip_gap"] = info.mip_gap if n_int else 0.0
            entry["highs_run_time"] = h.getRunTime()
            probe.runs.append(entry)
            return status

        highspy.Highs.run = run
        return self

    def __exit__(self, *exc):
        # drop the instance attribute again, back to the C++ method
        if "run" in highspy.Highs.__dict__:
            del highspy.Highs.run
        return False


# --------------------------------------------------------------------------
# phases of a one-shot benchmark
# --------------------------------------------------------------------------
def model_class(backend):
    if backend == "pyomo":
        return solph.Model
    if backend == "linopy":
        return solph.LinopyModel
    if backend == "cvxpy":
        return solph.CvxpyModel
    raise ValueError(f"unknown backend {backend!r}")


def build_model(backend, es):
    return model_class(backend)(es)


def solve(model, solver_options, timer, persistent=None):
    """Solve with HiGHS through solph's public API and split the time.

    `persistent` is None for ``model.solve()``; for re-solve cases it is a
    :class:`PyomoPersistentHighs` (Pyomo) or ``True`` (linopy/cvxpy first
    solve) or ``"resolve"`` (linopy/cvxpy follow-up solves).
    """
    with HighsProbe() as probe:
        start = time.perf_counter()
        if persistent is None:
            results = model.solve(
                solver="highs", cmdline_options=dict(solver_options)
            )
        elif persistent is True:
            results = model.solve(
                solver="highs",
                cmdline_options=dict(solver_options),
                persistent=True,
            )
        elif persistent == "resolve":
            results = model.resolve()
        else:
            results = persistent.solve(model)
        end = time.perf_counter()
    if not probe.runs:
        raise RuntimeError("HiGHS was not called")
    first, last = probe.runs[0], probe.runs[-1]
    solver_time = sum(r["end"] - r["start"] for r in probe.runs)
    timer.times["handover_in"] = timer.times.get("handover_in", 0.0) + (
        first["start"] - start
    )
    timer.times["solve"] = timer.times.get("solve", 0.0) + solver_time
    timer.times["handover_out"] = timer.times.get("handover_out", 0.0) + (
        end - last["end"]
    )
    size = {k: last[k] for k in ("n_cols", "n_rows", "n_nz", "n_int")}
    solver_info = {
        "objective": float(results.solver["objective"]),
        "highs_objective": last["highs_objective"],
        "mip_gap": last["mip_gap"],
        "highs_run_time": sum(r["highs_run_time"] for r in probe.runs),
        "termination_condition": str(
            results.solver.get("termination_condition", "")
        ),
    }
    return results, size, solver_info


def process_results(model, results, timer):
    """The result processing a user does after a solve: every key of the
    Results object as DataFrame, plus the legacy ``processing.results``
    dictionary (still used by many scripts)."""
    with timer("results"):
        frames = {}
        for key in results.keys():
            try:
                frames[key] = results[key]
            except (KeyError, ValueError, TypeError):
                continue
    errors = {}
    start = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            solph.processing.results(model)
        timer.times["results_legacy"] = time.perf_counter() - start
    except Exception as exc:  # report, but do not abort the benchmark
        errors["results_legacy"] = f"{type(exc).__name__}: {exc}"
    return frames, errors


def collect():
    """Free the memory of the previous step before measuring the next."""
    gc.collect()


# --------------------------------------------------------------------------
# persistent HiGHS for Pyomo (no change to solph)
# --------------------------------------------------------------------------
class PyomoPersistentHighs:
    """Keep one appsi HiGHS object for repeated solves of one Pyomo model.

    The first :meth:`solve` hands the whole model over
    (``set_instance``); later calls let appsi detect what changed on the
    Pyomo model (``update()``: variable bounds and fixings, added/removed
    constraints, the objective) and pass only that to HiGHS.

    This mirrors ``solph.Model._solve_highs`` but keeps ``opt`` alive.
    """

    def __init__(self, options=None):
        from pyomo.contrib import appsi

        self._appsi = appsi
        self.opt = appsi.solvers.Highs()
        self.opt.config.load_solution = False
        self.opt.highs_options = dict(options or {})
        self.opt.highs_options.setdefault("output_flag", False)

    def solve(self, om):
        from oemof.solph._models import SolverResults
        from oemof.solph._results import Results

        res = self.opt.solve(om)
        tc = res.termination_condition
        optimal = tc == self._appsi.base.TerminationCondition.optimal
        if not optimal:
            raise RuntimeError(f"not optimal: {tc}")
        res.solution_loader.load_vars()
        om.solver_return = res
        om._solver_results = res.__dict__
        info = SolverResults(
            objective=res.best_feasible_objective,
            solver="highs",
            optimal=optimal,
            termination_condition=tc.name,
            status=tc.value,
            wallclock_time=res.wallclock_time,
            best_objective_bound=res.best_objective_bound,
            best_feasible_objective=res.best_feasible_objective,
            gap=None,
            message="persistent appsi HiGHS (benchmark helper)",
        )
        return Results(om, solver_info=pd.Series(info.__dict__))
