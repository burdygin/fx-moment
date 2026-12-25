"""Календарное правило без пакета fxmoment: сверка чисел отчёта вторым кодом.

uv run python experiments/forward-check/independent.py"""

from pathlib import Path

import numpy as np
import pandas as pd

raw = pd.read_csv(Path(__file__).with_name("cbr_daily.csv"), parse_dates=["eff_date"])
panel = raw.pivot(index="eff_date", columns="currency", values="unit_rate")
panel.index -= pd.Timedelta(days=1)  # дата публикации — накануне даты действия
panel = panel.sort_index().ffill()


def cell(rate: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> tuple[float, ...]:
    """Сигналов, сумма выгоды сверх случайного дня, удачных сигналов, удачных среди случайных дней."""
    ahead = pd.concat([rate.shift(-k) for k in range(1, 21)], axis=1).mean(axis=1, skipna=False)
    gain = ((ahead / rate - 1) * 1e4).loc[start:end].dropna()
    good = (ahead >= rate * (1 - 25e-4)).loc[gain.index]
    late = rate.loc[start:end].index
    late = late[late.day >= 25]
    first = late[~late.to_period("M").duplicated()].intersection(gain.index)
    n = len(first)
    return n, gain[first].sum() - n * gain.mean(), good[first].sum(), n * good.mean()


def pooled(first: str, last: str) -> str:
    halves = pd.date_range(first, last, freq="6MS")
    cells = [
        cell(panel[c].dropna(), h, h + pd.DateOffset(months=6) - pd.Timedelta(days=1))
        for c in ("TJS", "UZS", "KGS", "AMD", "KZT")
        for h in halves
    ]
    n, excess, hits, base = np.array(cells).sum(axis=0)
    return f"сигналов {n:.0f}, lift {hits / base:.4f}, выгода {excess / n:+.2f} бп"


for label, first, last in (
    ("2015-H2…2020-H2", "2015-07-01", "2020-07-01"),
    ("2021-H1…2026-H1", "2021-01-01", "2026-01-01"),
    ("2026-H2", "2026-07-01", "2026-07-01"),
):
    print(f"{label}: {pooled(first, last)}")
