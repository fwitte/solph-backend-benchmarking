# -*- coding: utf-8 -*-

"""Input data for the benchmark cases.

All cases take their time series from the CSV files in this folder, cut
(or repeated) to the requested number of timesteps. They are copies of
data that ship with oemof.solph and the OWP tool (both MIT licensed),
reduced to the columns used here, see ``NOTICE.md``:

* ``storage_investment.csv``: one year of demand, wind and pv (hourly),
  from oemof.solph ``examples/storage_investment``,
* ``simple_dispatch.csv``: one year of electricity and heat demand, wind
  and pv (hourly), from oemof.solph ``examples/simple_dispatch``,
* ``owp_2019.csv``: district heating load of Flensburg, spot market, gas
  and CO2 prices and solar heat flow of 2019 (hourly), from the OWP tool
  (``src/owp_tool/input/heat_load.csv`` and ``eco_data.csv``).

SPDX-License-Identifier: MIT
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent

# the horizons used by most cases: label -> number of hourly timesteps
HORIZONS = {
    "1d": 24,
    "1w": 168,
    "4w": 672,
    "16w": 2688,
    "1y": 8760,
}


def fit(values, n):
    """`values` cut or tiled to length `n` (as numpy array)."""
    values = np.asarray(values, dtype=float)
    reps = -(-n // len(values))
    return np.tile(values, reps)[:n]


@lru_cache
def _storage_investment():
    return pd.read_csv(DATA / "storage_investment.csv")


@lru_cache
def _simple_dispatch():
    return pd.read_csv(DATA / "simple_dispatch.csv")


def storage_investment_data(n, offset=0):
    """demand_el, wind, pv for `n` hours starting at hour `offset`."""
    data = _storage_investment()
    return {
        col: fit(np.roll(data[col].to_numpy(), -offset), n)
        for col in ("demand_el", "wind", "pv")
    }


def dispatch_data(n, offset=0):
    """demand_el, demand_th, wind, pv (normalised) for `n` hours."""
    data = _simple_dispatch()
    return {
        col: fit(np.roll(data[col].to_numpy(), -offset), n)
        for col in ("demand_el", "demand_th", "wind", "pv")
    }


@lru_cache
def _owp(year=2019):
    if year != 2019:
        raise ValueError("Only the OWP tool data of 2019 is included.")
    data = pd.read_csv(DATA / "owp_2019.csv", index_col=0, parse_dates=True)
    return data.interpolate().fillna(0.0)


def owp_data(n, offset=0, year=2019):
    """The OWP tool's input time series for `n` hours of `year`."""
    data = _owp(year)
    return pd.DataFrame(
        {
            col: fit(np.roll(data[col].to_numpy(), -offset), n)
            for col in data.columns
        }
    )
