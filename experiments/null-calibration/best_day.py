"""Сколько добавляет выбор числа месяца: лучшее из 28 календарных правил на случайных рядах.

    uv run python experiments/null-calibration/best_day.py

Справка вне порога ADR-0014. Правило «первый день публикации с N-го числа», мера прежняя (h = 20,
«по среднему»). Свой код меры; контроль — опубликованная выгода правила «с 25-го», +70,6 бп."""

from __future__ import annotations

import numpy as np
import pandas as pd
from run import LAST, REAL, synthetic  # соседний скрипт: тот же ряд и те же случайные истории

DAYS = range(1, 29)
HISTORIES = 200
CURRENCIES = ["TJS", "UZS", "KGS", "AMD", "KZT"]
HALVES = [(h, h + pd.DateOffset(months=6)) for h in pd.date_range("2021-01-01", "2026-01-01", freq="6MS")]

months = REAL.index.to_period("M")
picks = []  # для каждого числа и полугодия — номера дней с сигналом
for n in DAYS:
    late = np.flatnonzero(REAL.index.day >= n)
    first = late[~months[late].duplicated()]
    picks.append([first[(REAL.index[first] >= a) & (REAL.index[first] < b)] for a, b in HALVES])
spans = [np.flatnonzero((REAL.index >= a) & (REAL.index < b)) for a, b in HALVES]


def gains(panel: pd.DataFrame) -> np.ndarray:
    """Выгода каждого из 28 правил сверх случайного дня того же полугодия, бп."""
    x = panel[CURRENCIES].to_numpy()
    total = np.vstack([np.zeros(x.shape[1]), x.cumsum(axis=0)])
    n = len(x) - 20
    gain = ((total[21 : 21 + n] - total[1 : 1 + n]) / 20 / x[:n] - 1) * 1e4
    out = []
    for halves in picks:
        cells = [
            (len(p), gain[p].sum(axis=0) - len(p) * gain[s].mean(axis=0))
            for p, s in zip(halves, spans, strict=True)
        ]
        out.append(sum(c.sum() for _, c in cells) / (sum(k for k, _ in cells) * x.shape[1]))
    return np.array(out)


real = gains(REAL)
assert LAST == len(REAL)
print(
    "настоящий ряд, выгода по числу месяца:",
    " ".join(f"{n}:{v:+.1f}" for n, v in zip(DAYS, real, strict=True)),
)
print(f"контроль: с 25-го {real[24]:+.2f} бп; лучшее — с {DAYS[real.argmax()]}-го, {real.max():+.1f} бп")
for kind in ("day", "block"):
    null = np.array([gains(synthetic(kind, s)) for s in range(HISTORIES)])
    best = null.max(axis=1)
    print(
        f"{kind}: правило «с 25-го» — 95-й перцентиль {np.percentile(null[:, 24], 95):+.1f}; лучшее из 28 — "
        f"среднее {best.mean():+.1f}, 95-й перцентиль {np.percentile(best, 95):+.1f}, "
        f"доля историй не ниже {real[24]:.1f}: {(best >= real[24]).mean():.1%}"
    )
