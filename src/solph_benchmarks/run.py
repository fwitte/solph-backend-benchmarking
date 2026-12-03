# -*- coding: utf-8 -*-

"""Benchmark the Pyomo, linopy and cvxpy backends of oemof.solph.

Every case in :mod:`solph_benchmarks.cases` is built, handed over to HiGHS,
solved and its results are processed with every backend, for all of its sizes.
Every run happens in a fresh Python process (one per repetition), after an
untimed warm-up build of the smallest size of the same case, so that imports
and caches do not end up in the measurements and peak memory is per run.

Measured phases (seconds, median over the repetitions):

=================  ========================================================
``build``          ``solph.Model(es)`` / ``solph.LinopyModel(es)`` /
                   ``solph.CvxpyModel(es)``, including constraints added
                   after the build
``handover_in``    from ``model.solve()`` until HiGHS starts solving
                   (Pyomo: appsi walks the expressions and fills HiGHS;
                   linopy: matrices are built and passed; cvxpy: the
                   cvxpy problem is created, canonicalized and passed)
``solve``          ``highspy.Highs.run()`` (the solver itself)
``handover_out``   after HiGHS has finished until ``solve()`` returns
                   (loading the solution back into the model)
``results``        every key of the returned ``Results`` as DataFrame
``results_legacy`` ``solph.processing.results(model)`` (reported, not part
                   of ``total``)
``update``         re-solve cases, ``inplace``: changing the built model
``prepare``        re-solve cases: creating the energy system (rebuild) or
                   the changes (inplace); part of ``total`` there
=================  ========================================================

Usage::

    solph-bench                      # everything, 3 repeats
    solph-bench --cases lp_dispatch lp_storage_invest --sizes 1d 1w \\
        --repeats 1
    solph-bench --quick              # two smallest sizes
    solph-bench --list

(or ``python -m solph_benchmarks`` instead of ``solph-bench``). Results go
to ``results/<timestamp>/`` in the current directory (``--out`` to
choose): ``runs/*.json`` (one file per
case, size, backend and variant with all repetitions), ``overview.csv``,
``overview.md``, ``dashboard.html`` (offline) and, with ``--plot``,
``scaling.png``. MILP cases always run last.

SPDX-License-Identifier: MIT
"""

import argparse
import importlib
import importlib.util
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
import warnings
from datetime import datetime
from pathlib import Path

# MILP cases run last (their solves dominate the run time)
CASES = [
    "lp_dispatch",
    "lp_storage_invest",
    "lp_variable_timesteps",
    "lp_multi_period",
    "lp_custom_constraints",
    "lp_network",
    "resolve_rolling_horizon",
    "resolve_scenario_sweep",
    "milp_district_heating",
    "milp_unit_commitment",
]
BACKENDS = ("pyomo", "linopy", "cvxpy")
NAMES = {"pyomo": "Pyomo", "linopy": "linopy", "cvxpy": "cvxpy"}
# (slower reference, compared backend) for the speed-up tables
SPEEDUP_PAIRS = [("pyomo", "linopy"), ("pyomo", "cvxpy"), ("linopy", "cvxpy")]
PHASES = [
    "prepare",
    "build",
    "update",
    "handover_in",
    "solve",
    "handover_out",
    "results",
]
ONE_SHOT_TOTAL = ["build", "handover_in", "solve", "handover_out", "results"]
RESOLVE_TOTAL = PHASES


# what a case module has to define (see the README, "Your own model")
REQUIRED = {
    "single": ("PROBLEM", "SIZES", "SOLVER_OPTIONS", "create_energysystem"),
    "resolve": (
        "PROBLEM",
        "SIZES",
        "SOLVER_OPTIONS",
        "create_energysystem",
        "changes",
        "next_state",
        "n_steps",
    ),
}


def case_ref(ref):
    """`ref` (a built-in case name, a dotted module name or a path to a
    .py file) in a form that works from any working directory."""
    if ref.endswith(".py") or os.sep in ref or "/" in ref:
        return str(Path(ref).resolve())
    return ref


def load_case(ref):
    """The case module for `ref`: a built-in case (``lp_dispatch``), an
    importable module (``mypackage.my_case``) or a file (``my_case.py``)."""
    if ref.endswith(".py"):
        path = Path(ref)
        if not path.is_file():
            raise SystemExit(f"Case file not found: {ref}")
        name = "solph_bench_case_" + path.stem
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            # the case's own folder, for imports of its helper modules
            sys.path.insert(0, str(path.parent))
            spec.loader.exec_module(module)
        case = sys.modules[name]
    elif "." in ref:
        case = importlib.import_module(ref)
    else:
        try:
            case = importlib.import_module(f"solph_benchmarks.cases.{ref}")
        except ModuleNotFoundError:
            raise SystemExit(
                f"Unknown case {ref!r}. Built-in cases: {', '.join(CASES)}; "
                "or give a path to a .py file or a module name."
            ) from None
    kind = getattr(case, "KIND", "single")
    missing = [a for a in REQUIRED.get(kind, ()) if not hasattr(case, a)]
    if missing:
        raise SystemExit(
            f"Case {ref!r} is missing {', '.join(missing)} "
            "(see the README, 'Your own model')."
        )
    return case


def case_name(ref, case):
    """Name of a case in tables and file names."""
    name = getattr(case, "NAME", None)
    if name:
        return str(name)
    if ref.endswith(".py"):
        return Path(ref).stem
    return ref.rsplit(".", 1)[-1]


def variants(case, backend, pyomo_inplace=False):
    """Variants of a case for `backend`.

    solph's Pyomo model has no in-place update, so Pyomo is only rebuilt
    by default. ``pyomo_inplace`` adds the experiments of
    ``_pyomo_inplace.py`` (and ``_solph_patch.py`` where the case asks
    for it), which are the basis of the README section on what solph
    would need.
    """
    if getattr(case, "KIND", "single") != "resolve":
        return ["single"]
    if backend in ("linopy", "cvxpy"):
        return ["rebuild", "inplace"]
    result = ["rebuild"]
    if pyomo_inplace:
        result.append("inplace")
        if getattr(case, "PYOMO_PATCH_VARIANT", False):
            result.append("inplace_patched")
    return result


# ==========================================================================
# worker: one run in its own process
# ==========================================================================
def worker(spec):
    import logging

    warnings.simplefilter("ignore")
    # _add_objective(update=True) makes Pyomo warn about replaced
    # Expression components; harmless here
    logging.getLogger("pyomo").setLevel(logging.ERROR)
    from solph_benchmarks import bench as _bench

    if spec["variant"] == "inplace_patched":
        from solph_benchmarks import solph_patch as _solph_patch

        _solph_patch.enable()

    case = load_case(spec["case"])
    key = (spec["size"], spec["backend"], spec["variant"])
    pyomo_inplace = spec["backend"] == "pyomo" and spec["variant"].startswith(
        "inplace"
    )
    if pyomo_inplace and not spec.get("pyomo_inplace"):
        print("SKIPPED: Pyomo in place needs --pyomo-inplace", file=sys.stderr)
        sys.exit(3)
    if key in getattr(case, "SKIP", ()):
        print("SKIPPED: excluded by the case's SKIP list", file=sys.stderr)
        sys.exit(3)
    size_value = case.SIZES[spec["size"]]
    smallest = min(case.SIZES.values())
    if getattr(case, "KIND", "single") == "resolve":
        _resolve_run(case, smallest, spec["backend"], "rebuild", steps=1)
        _bench.collect()
        return _resolve_run(case, size_value, spec["backend"], spec["variant"])
    _single_run(case, smallest, spec["backend"])  # warm-up
    _bench.collect()
    return _single_run(case, size_value, spec["backend"])


def _single_run(case, size_value, backend):
    from solph_benchmarks import bench as _bench

    timer = _bench.Timer()
    with timer("prepare"):
        es = case.create_energysystem(size_value)
    memory = _bench.PeakMemory()
    rss_before = memory.start
    with timer("build"):
        model = _bench.build_model(backend, es)
        if hasattr(case, "add_constraints"):
            case.add_constraints(model, backend)
    rss_built = _bench.current_rss_mb()
    results, size, info = _bench.solve(model, case.SOLVER_OPTIONS, timer)
    _, errors = _bench.process_results(model, results, timer)
    return {
        "times": timer.times,
        "size": size,
        "objective": info["objective"],
        "highs_objective": info["highs_objective"],
        "mip_gap": info["mip_gap"],
        "highs_run_time": info["highs_run_time"],
        "termination_condition": info["termination_condition"],
        "rss_model_mb": rss_built - rss_before,
        "mem_model_mb": memory.above_start(),
        "peak_rss_mb": memory.process_peak(),
        "errors": errors,
    }


def _resolve_run(case, size_value, backend, variant, steps=None):
    from solph_benchmarks import bench as _bench
    from solph_benchmarks import pyomo_inplace as _pyomo_inplace

    timer = _bench.Timer()
    n = case.n_steps(size_value) if steps is None else steps
    state = None
    model = None
    persistent = None
    per_step = []
    errors = {}
    memory = _bench.PeakMemory()
    for step in range(n):
        before = dict(timer.times)
        notes = {}
        inplace = variant.startswith("inplace")
        if not inplace or step == 0:
            with timer("prepare"):
                es = case.create_energysystem(size_value, step, state)
            with timer("build"):
                model = _bench.build_model(backend, es)
            if inplace:
                if backend == "pyomo":
                    persistent = _bench.PyomoPersistentHighs(
                        case.SOLVER_OPTIONS
                    )
                else:
                    persistent = True
            else:
                persistent = None
        else:
            with timer("prepare"):
                flows, nodes = case.changes(model.es, size_value, step, state)
            with timer("update"):
                if backend == "pyomo":
                    try:
                        kinds = _pyomo_inplace.apply(model, flows, nodes)
                        notes["pyomo_update"] = ", ".join(sorted(kinds))
                    except _pyomo_inplace.NotInPlace as exc:
                        raise RuntimeError(f"no in-place update: {exc}")
                else:
                    model.update(flows=flows, nodes=nodes)
            if backend in ("linopy", "cvxpy"):
                persistent = "resolve"
        results, size, info = _bench.solve(
            model, case.SOLVER_OPTIONS, timer, persistent=persistent
        )
        if backend == "linopy" and inplace and step > 0:
            reason = model._persistent._last_rebuild_reason
            notes["linopy_rebuild_reason"] = (
                None if reason is None else str(reason)
            )
        if backend == "cvxpy" and inplace and step > 0:
            reason = model.rebuild_reason
            notes["cvxpy_rebuild_reason"] = (
                None if reason is None else str(reason)
            )
        _, err = _bench.process_results(model, results, timer)
        errors.update(err)
        state = case.next_state(results, model.es)
        step_times = {
            k: v - before.get(k, 0.0) for k, v in timer.times.items()
        }
        per_step.append(
            {
                "step": step,
                "objective": info["objective"],
                "times": step_times,
                **notes,
            }
        )
    return {
        "times": timer.times,
        "size": size,
        "objective": sum(s["objective"] for s in per_step),
        "highs_objective": None,
        "mip_gap": info["mip_gap"],
        "highs_run_time": None,
        "termination_condition": info["termination_condition"],
        "rss_model_mb": None,
        "mem_model_mb": memory.above_start(),
        "peak_rss_mb": memory.process_peak(),
        "n_steps": n,
        "steps": per_step,
        "errors": errors,
    }


# ==========================================================================
# orchestrator
# ==========================================================================
def run_one(spec, timeout):
    """Run `spec` in a subprocess, return the worker's result dict."""
    cmd = [sys.executable, "-m", "solph_benchmarks.run", "--worker"]
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            input=json.dumps(spec),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"failed": f"timeout after {timeout} s"}
    wall = time.perf_counter() - start
    marker = "@@RESULT@@"
    for line in proc.stdout.splitlines():
        if line.startswith(marker):
            result = json.loads(line[len(marker) :])
            result["process_wall"] = wall
            return result
    tail = (proc.stderr or proc.stdout).strip().splitlines()[-15:]
    return {"failed": "\n".join(tail)}


def aggregate(repeats):
    """Median of every phase over the successful repetitions."""
    ok = [r for r in repeats if "failed" not in r]
    if not ok:
        return {"failed": repeats[-1]["failed"]}
    phases = sorted({k for r in ok for k in r["times"]})
    times = {
        p: statistics.median(r["times"].get(p, 0.0) for r in ok)
        for p in phases
    }
    first = ok[0]
    keys = (
        "size",
        "objective",
        "mip_gap",
        "termination_condition",
        "errors",
        "n_steps",
    )
    out = {k: first.get(k) for k in keys}
    out["times"] = times
    out["peak_rss_mb"] = max(r["peak_rss_mb"] for r in ok)
    for key in ("rss_model_mb", "mem_model_mb"):
        values = [
            r[key] for r in ok if r.get(key) is not None and r[key] == r[key]
        ]
        out[key] = statistics.median(values) if values else None
    out["n_ok"] = len(ok)
    if "steps" in first:
        notes = {}
        for step in first["steps"]:
            for k in (
                "pyomo_update",
                "linopy_rebuild_reason",
                "cvxpy_rebuild_reason",
            ):
                if k in step:
                    notes.setdefault(k, set()).add(str(step[k]))
        out["notes"] = {k: sorted(v) for k, v in notes.items()}
    return out


def total(row):
    phases = RESOLVE_TOTAL if row["variant"] != "single" else ONE_SHOT_TOTAL
    return sum(row["times"].get(p, 0.0) for p in phases)


def check_objectives(rows):
    """Compare the objectives of all backends/variants of one case/size."""
    groups = {}
    for row in rows:
        if "failed" in row:
            continue
        groups.setdefault((row["case"], row["size_label"]), []).append(row)
    for _, group in groups.items():
        gap = group[0].get("mip_rel_gap_option", 0.0)
        tol = 1e-6 + 2 * gap
        ref = group[0]["objective"]
        for row in group:
            rel = abs(row["objective"] - ref) / max(abs(ref), 1e-9)
            row["objective_rel_diff"] = rel
            row["objective_ok"] = rel <= tol


def fmt(value, digits=3):
    if value is None:
        return "-"
    if isinstance(value, float):
        if value != value:
            return "n/a"
        if abs(value) >= 1000:
            return f"{value:,.0f}"
        return f"{value:.{digits}f}"
    return str(value)


def write_overview(rows, out_dir):
    import pandas as pd

    records = []
    for row in rows:
        rec = {
            "case": row["case"],
            "problem": row["problem"],
            "size": row["size_label"],
            "size_value": row["size_value"],
            "backend": row["backend"],
            "variant": row["variant"],
        }
        if "failed" in row:
            rec["status"] = "failed"
            rec["error"] = row["failed"].splitlines()[-1][:200]
            records.append(rec)
            continue
        rec["status"] = "ok"
        for p in PHASES + ["results_legacy"]:
            rec[p] = row["times"].get(p, float("nan"))
        rec["total"] = total(row)
        rec.update(row["size"])
        rec["objective"] = row["objective"]
        rec["objective_rel_diff"] = row.get("objective_rel_diff")
        rec["objective_ok"] = row.get("objective_ok")
        rec["mip_gap"] = row["mip_gap"]
        rec["peak_rss_mb"] = row["peak_rss_mb"]
        rec["rss_model_mb"] = row["rss_model_mb"]
        rec["mem_model_mb"] = row.get("mem_model_mb")
        rec["n_steps"] = row.get("n_steps")
        rec["n_repeats_ok"] = row["n_ok"]
        rec["notes"] = json.dumps(row.get("notes")) if row.get("notes") else ""
        rec["errors"] = "; ".join(
            f"{k}: {v}" for k, v in row["errors"].items()
        )
        records.append(rec)
    df = pd.DataFrame.from_records(records)
    df.to_csv(out_dir / "overview.csv", index=False)

    # speed-up tables: time of backend a / time of backend b per phase,
    # matched by case/size/variant
    ok = df[df["status"] == "ok"]
    speed = {}
    for pair in SPEEDUP_PAIRS:
        rows = []
        for (case, size, variant), g in ok.groupby(
            ["case", "size", "variant"], sort=False
        ):
            b = g.set_index("backend")
            if not set(pair) <= set(b.index):
                continue
            rec = {"case": case, "size": size, "variant": variant}
            for p in ["build", "handover_in", "solve", "results", "total"]:
                num, den = b.loc[pair[0], p], b.loc[pair[1], p]
                rec[p] = num / den if den and den == den and den > 0 else None
            rows.append(rec)
        if rows:
            speed[pair] = rows

    lines = [
        "# oemof.solph backend benchmark: "
        + " vs. ".join(NAMES[b] for b in BACKENDS if b in set(df["backend"])),
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M}.",
        "",
    ]
    lines += _environment_lines()
    lines += [
        "",
        "## Times per phase (median, seconds)",
        "",
        "`total` = build + handover in + solve + handover out + results "
        "(re-solve cases: all phases including prepare and update). "
        "`legacy` = `processing.results`, not in `total`.",
        "",
    ]
    cols = [
        "case",
        "size",
        "backend",
        "variant",
        "build",
        "update",
        "handover_in",
        "solve",
        "handover_out",
        "results",
        "total",
        "results_legacy",
        "n_cols",
        "n_rows",
        "n_int",
        "mem_model_mb",
        "peak_rss_mb",
        "objective_ok",
    ]
    header = [
        "case",
        "size",
        "backend",
        "variant",
        "build",
        "update",
        "hand. in",
        "solve",
        "hand. out",
        "results",
        "**total**",
        "legacy",
        "vars",
        "cons",
        "int",
        "model MB",
        "peak MB",
        "obj ok",
    ]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for _, r in df.iterrows():
        if r["status"] != "ok":
            lines.append(
                f"| {r['case']} | {r['size']} | {r['backend']} | "
                f"{r['variant']} | failed: {r.get('error', '')} |"
            )
            continue
        cells = []
        for c in cols:
            v = r.get(c)
            if c in ("n_cols", "n_rows", "n_int"):
                cells.append(f"{int(v):,}")
            elif c in ("peak_rss_mb", "mem_model_mb"):
                cells.append("-" if v is None or v != v else f"{v:.0f}")
            elif c == "objective_ok":
                cells.append("yes" if v else "**NO**")
            elif c == "variant":
                cells.append("" if v == "single" else v)
            elif c == "total":
                cells.append(f"**{fmt(v)}**")
            else:
                cells.append(fmt(v))
        lines.append("| " + " | ".join(cells) + " |")

    for (slow, fast), rows in speed.items():
        lines += [
            "",
            f"## Speed-up {NAMES[fast]} vs. {NAMES[slow]} "
            f"(time {NAMES[slow]} / time {NAMES[fast]})",
            "",
            f"> 1 means {NAMES[fast]} is faster.",
            "",
            "| case | size | variant | build | handover in | solve | "
            "results | **total** |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for s in rows:
            v = "" if s["variant"] == "single" else s["variant"]
            vals = [
                "-" if s[p] is None else f"{s[p]:.2f}"
                for p in ["build", "handover_in", "solve", "results"]
            ]
            tot = "-" if s["total"] is None else f"**{s['total']:.2f}**"
            lines.append(
                f"| {s['case']} | {s['size']} | {v} | "
                + " | ".join(vals)
                + f" | {tot} |"
            )

    notes = df[(df["status"] == "ok") & (df["notes"].fillna("") != "")]
    errs = df[(df["status"] == "ok") & (df["errors"].fillna("") != "")]
    if len(notes) or len(errs):
        lines += ["", "## Notes", ""]
        for _, r in notes.iterrows():
            lines.append(
                f"- {r['case']} {r['size']} {r['backend']} {r['variant']}: "
                f"`{r['notes']}`"
            )
        for _, r in errs.iterrows():
            lines.append(
                f"- {r['case']} {r['size']} {r['backend']}: {r['errors']}"
            )
    (out_dir / "overview.md").write_text("\n".join(lines) + "\n")
    return df


def _environment_lines():
    from importlib.metadata import version

    import highspy  # noqa: F401

    def v(pkg):
        try:
            return version(pkg)
        except Exception:
            return "?"

    return [
        f"- Python {platform.python_version()}, {platform.system()} "
        f"{platform.machine()}, {platform.processor() or ''}".rstrip(", "),
        f"- oemof.solph {v('oemof.solph')}, pyomo {v('pyomo')}, "
        f"linopy {v('linopy')}, cvxpy {v('cvxpy')}, highspy {v('highspy')}, "
        f"pandas {v('pandas')}, xarray {v('xarray')}",
    ]


def plot(df, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = df[(df["status"] == "ok") & (df["variant"] == "single")]
    cases = [c for c in ok["case"].unique()]
    fig, axes = plt.subplots(
        2, len(cases), figsize=(3.2 * len(cases), 6), squeeze=False
    )
    for j, case in enumerate(cases):
        g = ok[ok["case"] == case]
        for i, metric in enumerate(["build", "total"]):
            ax = axes[i, j]
            for backend, style in (
                ("pyomo", "o-"),
                ("linopy", "s-"),
                ("cvxpy", "^-"),
            ):
                b = g[g["backend"] == backend].sort_values("size_value")
                ax.loglog(b["size_value"], b[metric], style, label=backend)
            ax.set_title(f"{case}\n{metric}", fontsize=8)
            ax.grid(True, which="both", alpha=0.3)
            if j == 0:
                ax.set_ylabel("seconds")
            if i == 1:
                ax.set_xlabel("size (timesteps / regions)")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "scaling.png", dpi=120)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--cases",
        nargs="+",
        default=CASES,
        help="built-in case names, paths to your own case files (.py) or "
        "importable module names",
    )
    parser.add_argument(
        "--new-case",
        metavar="FILE",
        help="write a template for your own case to FILE and exit",
    )
    parser.add_argument("--sizes", nargs="+", help="size labels, e.g. 1d 1w")
    parser.add_argument("--backends", nargs="+", default=list(BACKENDS))
    parser.add_argument(
        "--variants", nargs="+", help="rebuild / inplace / inplace_patched"
    )
    parser.add_argument(
        "--pyomo-inplace",
        action="store_true",
        help="also run the Pyomo in-place experiments (not in solph)",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="only the two smallest sizes of every case",
    )
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse the successful runs already saved in --out",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="only write overview and dashboard from the runs in --out",
    )
    parser.add_argument("--list", action="store_true")
    parser.add_argument(
        "--worker", action="store_true", help=argparse.SUPPRESS
    )
    args = parser.parse_args(argv)

    if args.worker:
        spec = json.loads(sys.stdin.read())
        try:
            result = worker(spec)
        except Exception:
            traceback.print_exc()
            sys.exit(1)
        print("@@RESULT@@" + json.dumps(result, default=str))
        return

    if args.new_case:
        target = Path(args.new_case)
        if target.exists():
            parser.error(f"{target} exists already")
        template = Path(__file__).resolve().parent / "case_template.py"
        target.write_text(template.read_text())
        print(
            f"wrote {target}: edit create_energysystem(), then run\n"
            f"  solph-bench --cases {target} --quick --repeats 1"
        )
        return

    jobs = []
    for ref in args.cases:
        ref = case_ref(ref)
        case = load_case(ref)
        name = case_name(ref, case)
        labels = list(case.SIZES)
        if args.quick:
            labels = sorted(labels, key=case.SIZES.get)[:2]
        if args.sizes:
            labels = [s for s in labels if s in args.sizes]
        for label in labels:
            for backend in args.backends:
                for variant in variants(case, backend, args.pyomo_inplace):
                    if (
                        args.variants
                        and variant != "single"
                        and (variant not in args.variants)
                    ):
                        continue
                    jobs.append((name, case, label, backend, variant, ref))
    # MILPs last, also for a user-given --cases order (stable sort)
    jobs = [
        job
        for job in jobs
        if (job[2], job[3], job[4]) not in getattr(job[1], "SKIP", ())
    ]
    jobs.sort(key=lambda job: job[1].PROBLEM == "MILP")
    if args.list:
        for name, case, label, backend, variant, _ in jobs:
            print(name, label, backend, variant)
        return

    if (args.resume or args.report_only) and args.out is None:
        parser.error("--resume and --report-only need --out <result folder>")
    out_dir = args.out or Path("results") / datetime.now().strftime(
        "%Y%m%d-%H%M%S"
    )
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} runs x {args.repeats} repeats -> {out_dir}")

    rows = []
    for k, (name, case, label, backend, variant, ref) in enumerate(jobs, 1):
        spec = {
            "case": ref,
            "size": label,
            "backend": backend,
            "variant": variant,
            "pyomo_inplace": args.pyomo_inplace,
        }
        tag = f"{name}__{label}__{backend}" + (
            "" if variant == "single" else f"__{variant}"
        )
        saved = out_dir / "runs" / f"{tag}.json"
        previous = None
        if (args.resume or args.report_only) and saved.exists():
            previous = json.loads(saved.read_text())
            if "failed" in previous["median"]:
                previous = None  # run failed runs again
        if previous is None and args.report_only:
            continue
        if previous is not None:
            repeats = previous["repeats"]
            agg = previous["median"]
        else:
            repeats = []
            for _ in range(args.repeats):
                result = run_one(spec, args.timeout)
                repeats.append(result)
                if "failed" in result:
                    break
            agg = aggregate(repeats)
        row = {
            **agg,
            "case": name,
            "problem": case.PROBLEM,
            "mip_rel_gap_option": case.SOLVER_OPTIONS.get("mip_rel_gap", 0.0),
            "size_label": label,
            "size_value": case.SIZES[label],
            "backend": backend,
            "variant": variant,
        }
        rows.append(row)
        if previous is None:
            saved.write_text(
                json.dumps(
                    {"spec": spec, "median": agg, "repeats": repeats},
                    indent=2,
                    default=str,
                )
            )
        if previous is not None:
            status = "(saved) "
        else:
            status = ""
        if "failed" in agg:
            status += "FAILED: " + agg["failed"].splitlines()[-1][:120]
        else:
            t = agg["times"]
            status += (
                f"build {t.get('build', 0):7.3f}  "
                f"handover {t.get('handover_in', 0):7.3f}  "
                f"solve {t.get('solve', 0):7.3f}  "
                f"results {t.get('results', 0):7.3f}  "
                f"total {total(row):8.3f}"
            )
        v = "" if variant == "single" else f" {variant}"
        print(
            f"[{k:3d}/{len(jobs)}] {name:24s} {label:5s} {backend:6s}{v:9s}"
            f" {status}",
            flush=True,
        )

    check_objectives(rows)
    df = write_overview(rows, out_dir)
    bad = df[(df["status"] == "ok") & (df["objective_ok"] == False)]  # noqa
    if len(bad):
        print("\nWARNING: objectives differ between backends/variants:")
        print(bad[["case", "size", "backend", "variant", "objective"]])
    if args.plot:
        plot(df, out_dir)
    from solph_benchmarks import dashboard as make_dashboard

    make_dashboard.write(out_dir)
    print(f"\noverview:  {out_dir / 'overview.md'}")
    print(f"dashboard: {out_dir / 'dashboard.html'}")


if __name__ == "__main__":
    main()
